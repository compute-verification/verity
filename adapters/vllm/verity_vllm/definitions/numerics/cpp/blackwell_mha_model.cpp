// CPU model of the two dense-MHA prefill kernels vLLM runs on a B300 (cc 10.3) for GLM-5.3 (qk 256, v 256, bf16), one output row
// (query row x head) at a time, from their SASS and PTX:
//
//   * trt_rows: FlashInfer's TRT-LLM-gen context kernels fmhaSm103aKernel_QkvBfloat16OBfloat16H256SeparateQkv{Causal,Dense}VarSeq
//     Q128Kv128PersistentContext (`trtllm_ragged_attention_deepseek`): 128-key tiles in ascending order, S the k16 chain from +0,
//     masked keys -FLT_MAX, an FTZ running max from -FLT_MAX, P = ex2(fma(s, scale_log2, m * -scale_log2)), the tile's sum over
//     four packed accumulators, l = fma(corr, l, tile_sum), O = O * corr + bf16(P) V, out = bf16(O * rcp(l));
//   * fa4_rows: vLLM's CuTe DSL sm100_hd256_2cta_fmha_forward: the same tiles, masked keys -inf, a 0.5-seeded row sum over four
//     packed accumulators of one 32-key fragment each, a quarter of each fragment's ex2 by the polynomial, O * (1 / l).
//
// Build: g++ -O2 -std=c++17 -fopenmp -fPIC -shared -ffp-contract=off -o libblackwell_mha_model.so blackwell_mha_model.cpp

#include "fa2_model.cpp"  // tc_step, HOPPER_BF16_WGMMA, mufu_ex2, mufu_rcp, the FTZ ops (anonymous namespace)

#include <cfloat>

namespace {

const float NEG_MAX = -FLT_MAX;
const int BN = 128;

inline float fmax_ftz(float a, float b) {
    a = ftz(a);
    b = ftz(b);
    return a > b ? a : b;
}

// One TRT-LLM-gen context row.  nvis: the keys the row sees (causal: its position + 1; context: the chunk's keys).  stats: the
// (m * scale_log2 * ln2, l) pair the kernel's softmax-stats store writes, which FlashInfer's ComputeLSEFromMD reads.
void trt_row(const uint16_t* q, const uint16_t* K, const uint16_t* V, int D, int DV, int nvis, float scale, const uint32_t* T,
             const uint32_t* R, uint16_t* out, float* stats) {
    const Params& P = HOPPER_BF16_WGMMA;
    float m = NEG_MAX, l = 0.f;
    std::vector<float> o(DV, 0.f), s(BN), p(BN);
    std::vector<uint16_t> pb(BN);
    uint16_t vcol[16];
    const int ntiles = (nvis + BN - 1) / BN;
    for (int t = 0; t < ntiles; ++t) {
        float m_new = m;
        for (int c = 0; c < BN; ++c) {
            int k = t * BN + c;
            s[c] = k < nvis ? s_word(P, q, K + (long)k * D, D / 16) : NEG_MAX;
            m_new = fmax_ftz(m_new, s[c]);
        }
        float nm = fmul_ftz(m_new, -scale);
        for (int c = 0; c < BN; ++c)
            p[c] = mufu_ex2(c < 2 ? ffma_ftz(s[c], scale, nm) : std::fmaf(s[c], scale, nm), T);
        float a[4][2];
        for (int pp = 0; pp < BN / 2; ++pp)
            for (int h = 0; h < 2; ++h) {
                float x = p[2 * pp + h];
                a[pp % 4][h] = pp < 4 ? 0.f + x : a[pp % 4][h] + x;
            }
        for (int h = 0; h < 2; ++h) {
            a[0][h] += a[1][h];
            a[2][h] += a[3][h];
            a[0][h] += a[2][h];
        }
        float ts = fadd_ftz(0.f, fadd_ftz(a[0][0], a[0][1]));
        float d = fsub_ftz(m, m_new);
        float corr = d != 0.f ? mufu_ex2(fmul_ftz(d, scale), T) : 1.f;
        l = ffma_ftz(corr, l, ts);
        if (corr != 1.f)
            for (int j = 0; j < DV; ++j) o[j] *= corr;
        for (int c = 0; c < BN; ++c) pb[c] = f32_to_bf16_rne(u32(p[c]), 0x7FFF);
        for (int j = 0; j < DV; ++j) {
            Term acc = fp32_term(u32(o[j]));
            for (int i = 0; i < BN / 16; ++i) {
                for (int u = 0; u < 16; ++u) {
                    int k = t * BN + 16 * i + u;
                    vcol[u] = k < nvis ? V[(long)k * DV + j] : (uint16_t)0;
                }
                if (tc_step<true>(acc, pb.data() + 16 * i, vcol, P)) break;
            }
            o[j] = f32(pack_fp32(acc));
        }
        m = m_new;
    }
    float lt = fadd_ftz(l, 0.f);
    if (stats) {
        stats[0] = fmul_ftz(m, fmul_ftz(scale, 0.69314718246459960938f));
        stats[1] = lt;
    }
    float r = fmul_ftz(mufu_rcp(lt, R), 1.f);
    for (int j = 0; j < DV; ++j) out[j] = f32_to_bf16_rne(u32(o[j] * r), 0x7FFF);
}

}  // namespace

extern "C" {

// Rows of one (request, head): Q [nrows, D], K [nkeys, D], V [nkeys, DV] words; row i sees keys [0, nvis[i]).  out [nrows, DV];
// stats [nrows, 2] or null.
void trt_rows(const uint16_t* Q, const uint16_t* K, const uint16_t* V, int D, int DV, int nrows, const int* nvis, float scale_log2,
              const uint32_t* ex2_tab, const uint32_t* rcp_tab, uint16_t* out, float* stats) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < nrows; ++i)
        trt_row(Q + (long)i * D, K, V, D, DV, nvis[i], scale_log2, ex2_tab, rcp_tab, out + (long)i * DV,
                stats ? stats + 2L * i : nullptr);
}

}  // extern "C"

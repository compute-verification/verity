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

// FA4's ex2 by the degree-3 polynomial (utils.ex2_emulation_2): x clamped at -127, split into floor and fraction by add.rm and
// sub.rn against 2^23 + 2^22, the fraction's polynomial by fma.rn, and floor << 23 added to its bits.
inline float fa4_ex2_emu(float x) {
    const float C = 12582912.f;
    float xc = std::fmax(x, -127.f);
    float rb = std::floor(xc);
    float r = C + rb;  // add.rm(xc, C): exact at ulp 1 in [2^23, 2^24)
    float f = xc - rb;
    float o = 0.077119089663028717041015625f;
    o = std::fmaf(o, f, 0.227564394474029541015625f);
    o = std::fmaf(o, f, 0.695146143436431884765625f);
    o = std::fmaf(o, f, 1.f);
    return f32((u32(r) << 23) + u32(o));
}

// Whether FA4 computes element e of a row's 128 by the polynomial: ex2_emu_freq 14, ex2_emu_res 6, ex2_emu_start_frg 0 over four
// fragments of 32, the last on MUFU.
inline bool fa4_emulated(int e) {
    int j = e / 32, k = (e % 32) & ~1;
    return j < 3 && k % 14 >= 8;
}

// One FA4 row over its visible keys `keys[0..nk)` (ascending, < the K/V rows): blocks of 128 keys with no visible key change no
// state and are skipped.  stats: the row's (m, l), from which the kernel's lse is fma(scale, m, lg2(l) * ln2), -inf at l = 0.
void fa4_row(const uint16_t* q, const uint16_t* K, const uint16_t* V, int D, int DV, const int* keys, int nk, float scale_log2,
             const uint32_t* T, uint16_t* out, float* stats) {
    const Params& P = HOPPER_BF16_WGMMA;
    const float NEG_INF = -INFINITY;
    float m = NEG_INF, l = 0.f;
    std::vector<float> o(DV, 0.f), s(BN), p(BN);
    std::vector<uint16_t> pb(BN);
    std::vector<char> vis(BN);
    uint16_t vcol[16];
    bool first = true;
    for (int i = 0; i < nk;) {
        int b = keys[i] / BN;
        std::fill(vis.begin(), vis.end(), 0);
        for (; i < nk && keys[i] / BN == b; ++i) vis[keys[i] % BN] = 1;
        float old = m;
        for (int c = 0; c < BN; ++c) {
            s[c] = vis[c] ? s_word(P, q, K + (long)(b * BN + c) * D, D / 16) : NEG_INF;
            m = std::fmax(m, s[c]);
        }
        float safe = m == NEG_INF ? 0.f : m;
        float minus = (0.f - safe) * scale_log2;
        for (int e = 0; e < BN; ++e) {
            float x = std::fmaf(s[e], scale_log2, minus);
            p[e] = fa4_emulated(e) ? fa4_ex2_emu(x) : mufu_ex2(x, T);
            pb[e] = f32_to_bf16_rne(u32(p[e]), 0x7FFF);
        }
        float corr = mufu_ex2(scale_log2 * (old - safe), T);
        float rs = l * (corr * 0.5f);
        float a[4][2] = {{rs, rs}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
        for (int f = 0; f < 4; ++f)
            for (int j = 0; j < 32; j += 2) {
                a[f][0] += p[32 * f + j];
                a[f][1] += p[32 * f + j + 1];
            }
        for (int h = 0; h < 2; ++h) {
            a[0][h] += a[1][h];
            a[2][h] += a[3][h];
            a[0][h] += a[2][h];
        }
        l = a[0][0] + a[0][1];
        for (int j = 0; j < DV; ++j) {
            Term acc = fp32_term(first ? 0u : u32(o[j] * corr));
            for (int t = 0; t < BN / 16; ++t) {
                for (int u = 0; u < 16; ++u) vcol[u] = vis[16 * t + u] ? V[(long)(b * BN + 16 * t + u) * DV + j] : (uint16_t)0;
                if (tc_step<true>(acc, pb.data() + 16 * t, vcol, P)) break;
            }
            o[j] = f32(pack_fp32(acc));
        }
        first = false;
    }
    float inv = (l == 0.f || l != l) ? 0.f : 1.f / l;
    for (int j = 0; j < DV; ++j) out[j] = f32_to_bf16_rne(u32(o[j] * inv), 0x7FFF);
    if (stats) {
        stats[0] = m;
        stats[1] = l;
    }
}

}  // namespace

extern "C" {

// FA4 rows: row i of Q [nrows, D] over its visible keys keys[ptr[i] .. ptr[i + 1]) of K [., D] / V [., DV].  out [nrows, DV];
// stats [nrows, 2] or null.
void fa4_rows(const uint16_t* Q, const uint16_t* K, const uint16_t* V, int D, int DV, int nrows, const long* ptr, const int* keys,
              float scale_log2, const uint32_t* ex2_tab, uint16_t* out, float* stats) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < nrows; ++i)
        fa4_row(Q + (long)i * D, K, V, D, DV, keys + ptr[i], (int)(ptr[i + 1] - ptr[i]), scale_log2, ex2_tab,
                out + (long)i * DV, stats ? stats + 2L * i : nullptr);
}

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

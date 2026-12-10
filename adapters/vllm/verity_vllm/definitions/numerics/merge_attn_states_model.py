"""CPU twin of vLLM d9105ea80's `merge_attn_states_kernel<__nv_bfloat16, __nv_bfloat16, 128, false>`, read from its SASS (sm_90, and
the same words on sm_103) independently of `registry.merge_attn_states`."""
from __future__ import annotations

import numpy as np

from verity_vllm.definitions.numerics import derived_rows as DR
from verity_vllm.definitions.numerics.moe_twins import nv_expf_bits

U32 = np.uint32
NEG_INF, POS_INF = U32(0xFF800000), U32(0x7F800000)


def kernel_sums(p_lse, s_lse):
    """The SASS up to the weights' sum, on f32 word arrays: (whether the max is infinite, p_se, s_se, tot).  FSETP.NEU |x|, +INF /
    FSEL (an infinite lse is -inf), FMNMX (fmaxf), FADD of the negated max, `__nv_expf`, FADD."""
    def neg_inf_if_inf(x):
        x = np.asarray(x, U32)
        return np.where((x & U32(0x7FFFFFFF)) == POS_INF, NEG_INF, x)

    pl, sl = neg_inf_if_inf(p_lse), neg_inf_if_inf(s_lse)
    m = DR.as_u32(np.fmax(DR.as_f32(pl), DR.as_f32(sl)))
    expf = np.vectorize(nv_expf_bits, otypes=[U32])
    p_se = expf(DR.add_rn(pl, m ^ U32(0x80000000)))
    s_se = expf(DR.add_rn(sl, m ^ U32(0x80000000)))
    return (m & U32(0x7FFFFFFF)) == POS_INF, p_se, s_se, DR.add_rn(p_se, s_se)


def widen(w, weight):
    """bf16 words [..., D] widened, and a weight [...] made to broadcast against them."""
    return DR.bf16_to_f32_words(w), np.asarray(weight, U32)[..., None]


def kernel_merge(p, s, p_se, s_se, tot):
    """The two div.rn, FMUL of the suffix's term, FFMA of the prefix's: the f32 words F2FP rounds."""
    (pf, ps), (sf, ss) = widen(p, DR.div_rn(p_se, tot)), widen(s, DR.div_rn(s_se, tot))
    return DR.fma_rn(pf, ps, DR.mul_rn(sf, ss))


def kernel_twin(p, p_lse, s, s_lse):
    """The kernel's SASS on word arrays, independent of the Definition: p, s [..., NH, D] bf16 words, p_lse, s_lse [..., NH] f32
    words -> [..., NH, D] bf16 words; the prefix's words where the max is infinite, else F2FP of `kernel_merge`."""
    empty, p_se, s_se, tot = kernel_sums(p_lse, s_lse)
    return np.where(empty[..., None], np.asarray(p, np.uint16), DR.f2fp_bf16(kernel_merge(p, s, p_se, s_se, tot)))

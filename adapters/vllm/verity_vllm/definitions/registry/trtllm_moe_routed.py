"""[GLM-5.3] One token through FlashInfer's `trtllm_fp8_block_scale_moe` (DeepSeekFp8, block [128, 128]) as vLLM d9105ea80 calls it
on cc 10.x: `registry.trtllm_moe`'s routing, GEMM1, activation, GEMM2 and finalize chained over the token's TOPK slots, the expert
of each slot gathered from the whole stack inside the body, since a slot's expert is the router's output (data), not structure.

    MoeFfnTrtllm{E,TOPK,SCALE,H,I}
        (logits: E f32, bias: E f32, x: H e4m3, sx: H/128 f32,
         w13: E x 2I x H e4m3, s13: E x 2I/128 x H/128 f32, w2: E x H x I e4m3, s2: E x H/128 x I/128 f32) -> H bf16

    (g, ids) = MoeRouterSigmoidBiasTrtllm{E,TOPK,SCALE}(logits, bias)
    per slot k, e = ids[k]:
        (q1, t1) = MoeExpertFp8BlockGemmQuantTrtllm{K=H,N=2I}(x, sx, w13[e], s13[e])
        (q2, t2) = SiluMulFp8BlockQuantTrtllm{I}(q1, t1)
        y_k      = MoeExpertFp8BlockGemmTrtllm{K=I,N=H}(q2, t2, w2[e], s2[e])
    out[h] = MoeSumCoordinateWTrtllm{TOPK}(g, (y_0[h], ..., y_{TOPK-1}[h]))

`w13` and `s13` are in FlashInfer's w31 order (the linear half's rows first), as vLLM stores them for the call; x and sx are the
prepare step's `deepgemm.Fp8GroupQuantUe8m0_v1` row.  The fold reads the stored 4-D BlockMajorK weights through a strided view
that undoes `shuffle_matrix_a`'s row map and the K blocking (`observe.fold.patterns.trtllm_moe`), so no gate reorders a weight.
"""
from __future__ import annotations

import numpy as np
from verity.circuits.defs import bind, composite
from verity.circuits.evaluation import register_kernel
from verity.circuits.refs import Coll, concat, strided_view
from verity.circuits.types import Array

from verity_vllm.definitions.numerics import trtllm_moe_twins as T
from verity_vllm.definitions.registry import trtllm_moe as TM
from verity_vllm.definitions.registry.fp8 import E4M3
from verity_vllm.definitions.registry.fp8_moe_experts import (
    MoeExpertFp8Row,
    MoeExpertFp8ScaleRow,
)
from verity_vllm.definitions.registry.prims import BF16, F32

G = TM.GROUP
_CONF = ("model-untested as one call: the composition of `registry.trtllm_moe`'s exact-model-tested routing, GEMM1, activation, "
         "GEMM2 and finalize Definitions over gathered expert rows; the B300 stand-in's Match capture is its hardware check")


def _sig(S):
    E, H, NI = S.E, S.H, S.I
    return ((("logits", Array(E, F32)), ("bias", Array(E, F32)), ("x", Array(H, E4M3)), ("sx", Array(H // G, F32)),
             ("w13", Array(E, Array(2 * NI, Array(H, E4M3)))), ("s13", Array(E, Array(2 * NI // G, Array(H // G, F32)))),
             ("w2", Array(E, Array(H, Array(NI, E4M3)))), ("s2", Array(E, Array(H // G, Array(NI // G, F32))))), Array(H, BF16))


def _expert(B, e, stack, E: int, N: int, K: int, word, row) -> Coll:
    """`stack[e]` of a row-major [E][N][K] stack: per row n, `row` over the E experts' row n (`MoeExpertFp8Row`'s gather)."""
    L = word.leaves
    rows = [B.call(bind(row, E=E, K=K), e, Coll(Array(E, Array(K, word)), strided_view(stack, L * n * K, L * K, L * N * K, 1, L * E * K)))
            for n in range(N)]
    return Coll(Array(N, Array(K, word)), concat([r.refs for r in rows]))


@composite("MoeFfnTrtllm", 1, ["E", "TOPK", "SCALE", "H", "I"], _sig, conformance=_CONF)
def MoeFfnTrtllm(B, S, logits, bias, x, sx, w13, s13, w2, s2):
    """The module docstring's chain on one token."""
    E, H, NI = S.E, S.H, S.I
    if H % G or NI % G:
        raise ValueError(f"the routed experts need H and I multiples of {G} (H={H}, I={NI})")
    r = B.call(bind(TM.MoeRouterSigmoidBiasTrtllm, E=E, TOPK=S.TOPK, SCALE=S.SCALE), logits, bias)
    g, ids = r[0], r[1]
    ys = []
    for k in range(S.TOPK):
        e = ids[k]
        g1 = B.call(bind(TM.MoeExpertFp8BlockGemmQuantTrtllm, K=H, N=2 * NI), x, sx, _expert(B, e, w13, E, 2 * NI, H, E4M3, MoeExpertFp8Row),
                    _expert(B, e, s13, E, 2 * NI // G, H // G, F32, MoeExpertFp8ScaleRow))
        a = B.call(bind(TM.SiluMulFp8BlockQuantTrtllm, I=NI), g1[0], g1[1])
        ys.append(B.call(bind(TM.MoeExpertFp8BlockGemmTrtllm, K=NI, N=H), a[0], a[1], _expert(B, e, w2, E, H, NI, E4M3, MoeExpertFp8Row),
                         _expert(B, e, s2, E, H // G, NI // G, F32, MoeExpertFp8ScaleRow)))
    fin = bind(TM.MoeSumCoordinateWTrtllm, K=S.TOPK)
    out = [B.call(fin, g, Coll(Array(S.TOPK, BF16), concat([y[h].refs for y in ys]))) for h in range(H)]
    return Coll(Array(H, BF16), concat([o.refs for o in out]))


def routed_rows(logits, bias, x, sx, w13, s13, w2, s2, **statics):
    """`MoeFfnTrtllm_v1` on N tokens with `trtllm_moe_twins`, each slot's expert indexed: every input."""
    E, TOPK, SCALE, H, NI = (statics[k] for k in ("E", "TOPK", "SCALE", "H", "I"))
    n = np.asarray(logits).shape[0]
    out = np.zeros((n, H), dtype=np.uint16)
    for t in range(n):
        g, ids = T.router_rows(np.asarray(logits[t:t + 1], np.uint32), np.asarray(bias[t], np.uint32), TOPK, SCALE)
        W13 = np.asarray(w13[t], np.uint8).reshape(E, 2 * NI, H)
        S13 = np.asarray(s13[t], np.uint32).reshape(E, 2 * NI // G, H // G)
        W2 = np.asarray(w2[t], np.uint8).reshape(E, H, NI)
        S2 = np.asarray(s2[t], np.uint32).reshape(E, H // G, NI // G)
        xt, st = np.asarray(x[t:t + 1], np.uint8), np.asarray(sx[t:t + 1], np.uint32)
        ys = []
        for e in ids[0].tolist():
            q1, t1 = T.gemm1_quant_rows(T.dsfp8_accs(xt, st, W13[e], S13[e]))
            q2, t2 = T.swiglu_rows(q1, t1)
            ys.append(T.bf16_satfinite(T.dsfp8_accs(q2, t2, W2[e], S2[e]))[0])
        out[t] = T.finalize_rows(g, np.stack(ys)[None])[0]
    return out, None


register_kernel(MoeFfnTrtllm, routed_rows, domain="every token")

TRTLLM_MOE_ROUTED_COMPOSITES = [MoeFfnTrtllm]

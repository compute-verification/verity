"""One token through the routed experts: the router, each slot's two expert matmuls around the gated activation, and the
combine.

    ExpertFfn_v1{experts, k, scale, depth, width, routine}
        (logits: experts f32, bias: experts f32, x: depth e4m3, x_scale: depth/128 f32,
         w13: experts x 2 width x depth e4m3, s13: experts x 2 width/128 x depth/128 f32,
         w2: experts x depth x width e4m3, s2: experts x depth/128 x width/128 f32) -> depth bf16

``routine`` "trtllm" is FlashInfer's `trtllm_fp8_block_scale_moe` (block 128): `ExpertRouter_v1` (sigmoid_bias, trtllm), then
per slot j with expert ids[j], `ExpertMatmul_v1` (trtllm, quantization e4m3) over w13, `GatedActivation_v1` (silu, trtllm) on
its halves, `ExpertMatmul_v1` (trtllm) over w2, and `ExpertCombine_v1` (trtllm) of the k rows by the router's weights.
``depth`` is the model's hidden width and ``width`` the expert's intermediate width; w13 holds the up rows first, then the
gate rows, as the kernel reads them.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.refs import Coll, concat
from verity.circuits.types import Array

from operations.activation.gated import GatedActivation
from operations.moe.combine import ExpertCombine
from operations.moe.experts import TRTLLM_BLOCK, ExpertMatmul, launch
from operations.moe.router import ExpertRouter

__all__ = ["ExpertFfn"]

BF16, F32, E4M3 = Array(16, BL.BIT), Array(32, BL.BIT), Array(8, BL.BIT)
G = TRTLLM_BLOCK


def _signature(S):
    E, H, NI = S.experts, S.depth, S.width
    if S.routine != "trtllm" or H % G or NI % G:
        raise ValueError(f"ExpertFfn: routine 'trtllm' with depth and width multiples of {G} (routine={S.routine!r}, depth={H}, width={NI})")
    return ((("logits", Array(E, F32)), ("bias", Array(E, F32)), ("x", Array(H, E4M3)), ("x_scale", Array(H // G, F32)),
             ("w13", Array(E, Array(2 * NI, Array(H, E4M3)))), ("s13", Array(E, Array(2 * NI // G, Array(H // G, F32)))),
             ("w2", Array(E, Array(H, Array(NI, E4M3)))), ("s2", Array(E, Array(H // G, Array(NI // G, F32))))), Array(H, BF16))


def _body(B, S, logits, bias, x, x_scale, w13, s13, w2, s2):
    E, H, NI, k = S.experts, S.depth, S.width, S.k
    route = B.call(bind(ExpertRouter, experts=E, k=k, score="sigmoid_bias", renormalize=True, scale=S.scale, routine="trtllm",
                        values_per_thread=None), logits, bias)
    weight, ids = route[0], route[1]
    up = bind(ExpertMatmul, **launch(routine="trtllm", capability=(10, 0), experts=E, depth=H, width=2 * NI, quantization="e4m3"))
    act = bind(GatedActivation, width=NI, activation="silu", routine="trtllm", gated=True, quantization=("e4m3", G, "trtllm"))
    down = bind(ExpertMatmul, **launch(routine="trtllm", capability=(10, 0), experts=E, depth=NI, width=H))
    n = NI // G
    rows = []
    for j in range(k):
        q, t = B.call(up, x, x_scale, ids[j], w13, s13)
        a = B.call(act, q[NI:2 * NI], q[0:NI], t[n:2 * n], t[0:n])
        rows.append(B.call(down, a[0], a[1], ids[j], w2, s2))
    return B.call(bind(ExpertCombine, k=k, width=H, routine="trtllm"), weight, Coll(Array(k, Array(H, BF16)), concat([r.refs for r in rows])))


ExpertFfn = CompositeDefinition("ExpertFfn", 1, ("experts", "k", "scale", "depth", "width", "routine"), _signature, _body,
                                doc=_body.__doc__ or "", conformance="exact-model-tested")

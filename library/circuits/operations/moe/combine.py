"""The routed experts' outputs combined into one token row, and the shared expert's row added to it.

    ExpertCombine_v1{TOPK, H, ROUTINE}
        ROUTINE "add": (parts: TOPK x H bf16) -> H bf16                      y[h] = bf16(sum_k f32(parts[k][h]))
        ROUTINE "fma": (weights: TOPK bf16, parts: TOPK x H bf16) -> H bf16  y[h] = bf16(sum_k f32(weights[k]) * f32(parts[k][h]))
    SharedExpertCombine_v1{H, SCALE}
        (routed: H bf16, shared: H bf16) -> H bf16                            y[h] = bf16(f32(shared[h]) + f32(bf16(f32(routed[h]) * SCALE)))

``ROUTINE`` is the kernel's sum: "add" (`moe_sum`: FADD from +0, ascending k, no flush, one RN conversion) or "fma" (TRT-LLM's
finalize: FFMA.FTZ from +0 over the slots in order, F2FP). Each column is one `ExpertCombineCoordinate_v1{TOPK, ROUTINE}`, each
element of the shared expert's one `SharedExpertCombineElement_v1{SCALE}`; every NaN is 0x7FFF. The reference is
`combine_reference`.
"""
from __future__ import annotations

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import const_bits, or_reduce
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import softmax as SM
from verity.circuits.silicon import fp
from verity.circuits.types import Array

from operations.moe.router import traced

__all__ = ["ExpertCombine", "ExpertCombineCoordinate", "ROUTINES", "SharedExpertCombine", "SharedExpertCombineElement",
           "combine_launch"]

BF16 = Array(16, BL.BIT)
NAN_F2FP = 0x7FFF
ROUTINES = ("add", "fma")


def _coordinate_signature(S):
    if S.ROUTINE not in ROUTINES:
        raise ValueError(f"ExpertCombine: no routine {S.ROUTINE!r} (routines: {ROUTINES})")
    col = ("col", Array(S.TOPK, BF16))
    return ((("w", Array(S.TOPK, BF16)), col) if S.ROUTINE == "fma" else (col,)), BF16


def _coordinate(C, S, *args):
    """"add": ``bf16_rn(((+0 + f32(col[0])) + f32(col[1])) + ...)``; "fma": ``acc = FFMA.FTZ(f32(w[k]), f32(col[k]), acc)`` from +0."""
    if S.ROUTINE == "add":
        col = args
        acc = fp.bf16_to_f32(list(col[0][:-1]) + [C.AND(col[0][-1], or_reduce(C, col[0][:-1]))])
        for c in col[1:]:
            acc = fp.f32_add(C, acc, fp.bf16_to_f32(c))
        return fp.f32_to_bf16(C, acc, NAN_F2FP)
    w, col = args[:S.TOPK], args[S.TOPK:]
    acc = const_bits(0, 32)
    for a, c in zip(w, col):
        acc = SM.f32_fma_ftz_gpu(C, fp.bf16_to_f32(a), fp.bf16_to_f32(c), acc)
    return fp.f32_to_bf16(C, acc, NAN_F2FP)


ExpertCombineCoordinate = traced("ExpertCombineCoordinate", ("TOPK", "ROUTINE"), _coordinate_signature, _coordinate,
                                 "One output word: the TOPK slots' words of its column summed in f32, one bf16 conversion")


def _signature(S):
    _coordinate_signature(S)
    parts = ("parts", Array(S.TOPK, Array(S.H, BF16)))
    return ((("weights", Array(S.TOPK, BF16)), parts) if S.ROUTINE == "fma" else (parts,)), Array(S.H, BF16)


def _body(B, S, *args):
    """y[h] = `ExpertCombineCoordinate_v1`(column h of the parts), the weights shared."""
    coordinate = bind(ExpertCombineCoordinate, TOPK=S.TOPK, ROUTINE=S.ROUTINE)
    if S.ROUTINE == "fma":
        return B.batch(coordinate, args[0], args[1], axes=(None, 1))
    return B.batch(coordinate, args[0], axes=(1,))


ExpertCombine = CompositeDefinition("ExpertCombine", 1, ("TOPK", "H", "ROUTINE"), _signature, _body, doc=_body.__doc__,
                                    conformance="exact-model-tested")


def _scale_bits(scale: float) -> int:
    return int(np.float32(scale).view(np.uint32))


def _element(C, S, routed, shared):
    return EW.bf16_add_f2fp(C, shared, EW.bf16_mul_f32(C, routed, const_bits(_scale_bits(S.SCALE), 32)))


SharedExpertCombineElement = traced("SharedExpertCombineElement", ("SCALE",),
                                    lambda S: ((("routed", BF16), ("shared", BF16)), BF16), _element,
                                    "bf16(f32(shared) + f32(bf16(f32(routed) * SCALE))), SCALE rounded to f32")


def _shared(B, S, routed, shared):
    """y[h] = `SharedExpertCombineElement_v1`(routed[h], shared[h])."""
    return B.batch(bind(SharedExpertCombineElement, SCALE=S.SCALE), routed, shared, axes=(0, 0))


SharedExpertCombine = CompositeDefinition("SharedExpertCombine", 1, ("H", "SCALE"),
                                          lambda S: ((("routed", Array(S.H, BF16)), ("shared", Array(S.H, BF16))), Array(S.H, BF16)),
                                          _shared, doc=_shared.__doc__, conformance="exact-model-tested")


def combine_launch(op: str, topk: int, hidden: int) -> dict:
    """`ExpertCombine_v1`'s statics for one token of ``op``: "moe_sum" (`_moe_C.moe_sum`) or "trtllm_finalize" (FlashInfer's
    `finalizeKernel`, the routing weights multiplied in)."""
    routine = {"moe_sum": "add", "trtllm_finalize": "fma"}.get(op)
    if routine is None:
        raise ValueError(f"combine_launch: no combine {op!r}")
    return dict(TOPK=topk, H=hidden, ROUTINE=routine)

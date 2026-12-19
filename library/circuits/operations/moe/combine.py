"""The routed experts' outputs combined into one token row, and the shared expert's row added to it.

    ExpertCombine_v1{k, width, routine}
        routine "vllm":   (parts: k x width bf16) -> width bf16                 out[h] = bf16(sum_j f32(parts[j][h]))
        routine "trtllm": (weight: k bf16, parts: k x width bf16) -> width bf16 out[h] = bf16(sum_j f32(weight[j]) * f32(parts[j][h]))
    SharedExpertCombine_v1{width, scale}
        (routed: width bf16, shared: width bf16) -> width bf16    out[h] = bf16(f32(shared[h]) + f32(bf16(f32(routed[h]) * scale)))

``routine`` is the kernel's sum: "vllm" (`moe_sum`: FADD from +0 over the k slots in order, no flush, one RN conversion) or
"trtllm" (FlashInfer's finalize, the routing weight multiplied in: FFMA.FTZ from +0 over the slots in order, F2FP). Each column
is one `ExpertCombineElement_v1{k, routine}`, each element of the shared expert's one `SharedExpertCombineElement_v1{scale}`;
every NaN is 0x7FFF. The reference is `combine_reference`.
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

__all__ = ["ExpertCombine", "ExpertCombineElement", "ROUTINES", "SharedExpertCombine", "SharedExpertCombineElement",
           "combine_launch"]

BF16 = Array(16, BL.BIT)
NAN_F2FP = 0x7FFF
ROUTINES = ("vllm", "trtllm")


def _coordinate_signature(S):
    if S.routine not in ROUTINES:
        raise ValueError(f"ExpertCombine: no routine {S.routine!r} (routines: {ROUTINES})")
    col = ("col", Array(S.k, BF16))
    return ((("weight", Array(S.k, BF16)), col) if S.routine == "trtllm" else (col,)), BF16


def _coordinate(C, S, *args):
    """"vllm": ``bf16_rn(((+0 + f32(col[0])) + f32(col[1])) + ...)``; "trtllm": ``acc = FFMA.FTZ(f32(weight[j]), f32(col[j]),
    acc)`` from +0."""
    if S.routine == "vllm":
        col = args
        acc = fp.bf16_to_f32(list(col[0][:-1]) + [C.AND(col[0][-1], or_reduce(C, col[0][:-1]))])
        for c in col[1:]:
            acc = fp.f32_add(C, acc, fp.bf16_to_f32(c))
        return fp.f32_to_bf16(C, acc, NAN_F2FP)
    w, col = args[:S.k], args[S.k:]
    acc = const_bits(0, 32)
    for a, c in zip(w, col):
        acc = SM.f32_fma_ftz_gpu(C, fp.bf16_to_f32(a), fp.bf16_to_f32(c), acc)
    return fp.f32_to_bf16(C, acc, NAN_F2FP)


ExpertCombineElement = traced("ExpertCombineElement", ("k", "routine"), _coordinate_signature, _coordinate,
                                 "One output word: the k slots' words of its column summed in f32, one bf16 conversion")


def _signature(S):
    _coordinate_signature(S)
    parts = ("parts", Array(S.k, Array(S.width, BF16)))
    return ((("weight", Array(S.k, BF16)), parts) if S.routine == "trtllm" else (parts,)), Array(S.width, BF16)


def _body(B, S, *args):
    """out[h] = `ExpertCombineElement_v1`(column h of the parts), the weight shared."""
    coordinate = bind(ExpertCombineElement, k=S.k, routine=S.routine)
    if S.routine == "trtllm":
        return B.batch(coordinate, args[0], args[1], axes=(None, 1))
    return B.batch(coordinate, args[0], axes=(1,))


ExpertCombine = CompositeDefinition("ExpertCombine", 1, ("k", "width", "routine"), _signature, _body, doc=_body.__doc__,
                                    conformance="exact-model-tested")


def _scale_bits(scale: float) -> int:
    return int(np.float32(scale).view(np.uint32))


def _element(C, S, routed, shared):
    return EW.bf16_add_f2fp(C, shared, EW.bf16_mul_f32(C, routed, const_bits(_scale_bits(S.scale), 32)))


SharedExpertCombineElement = traced("SharedExpertCombineElement", ("scale",),
                                    lambda S: ((("routed", BF16), ("shared", BF16)), BF16), _element,
                                    "bf16(f32(shared) + f32(bf16(f32(routed) * scale))), scale rounded to f32")


def _shared(B, S, routed, shared):
    """out[h] = `SharedExpertCombineElement_v1`(routed[h], shared[h])."""
    return B.batch(bind(SharedExpertCombineElement, scale=S.scale), routed, shared, axes=(0, 0))


SharedExpertCombine = CompositeDefinition("SharedExpertCombine", 1, ("width", "scale"),
                                          lambda S: ((("routed", Array(S.width, BF16)), ("shared", Array(S.width, BF16))), Array(S.width, BF16)),
                                          _shared, doc=_shared.__doc__, conformance="exact-model-tested")


def combine_launch(op: str, topk: int, hidden: int) -> dict:
    """`ExpertCombine_v1`'s statics for one token of ``op``: "moe_sum" (`_moe_C.moe_sum`) or "trtllm_finalize" (FlashInfer's
    `finalizeKernel`, the routing weights multiplied in)."""
    routine = {"moe_sum": "vllm", "trtllm_finalize": "trtllm"}.get(op)
    if routine is None:
        raise ValueError(f"combine_launch: no combine {op!r}")
    return dict(k=topk, width=hidden, routine=routine)

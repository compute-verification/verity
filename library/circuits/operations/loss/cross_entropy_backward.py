"""Cross-entropy's backward on a row of bf16 logits: the negative log-likelihood's gradient scattered to the target, then
log-softmax's backward and ``.float()``'s rounding to bf16, as torch's CUDA kernels compute them fused.

    CrossEntropyBackwardRow_v1{width}       (x: width bf16, target: u32, max, logsum, gradient: f32) -> width bf16
    CrossEntropyBackwardTargets_v1{width}           (target: u32, gradient: f32) -> (position: 32 u32, sum: f32)
    CrossEntropyBackwardTile_v1{width}      (x: width/32 bf16, position: u32, max, logsum, sum, gradient: f32) -> width/32 bf16
    CrossEntropyBackwardElement_v1          (x: bf16, hit: bit, max, logsum, sum, gradient: f32) -> bf16

``nll_loss_backward`` writes the gradient into the target's entry of a zeroed row; ``cunn_SoftMaxBackward`` sums the row to s
and writes ``gI_j = fma(-expf(out_j), s, gO_j)``. Only one gO_j is nonzero, so every order of the sum gives s = +0 + gradient
for a valid target (+0 for a target not below ``width`` unsigned). ``out_j`` is the forward's ``(x_j - max) - logsum``
recomputed, so the f32 log-probabilities are never committed. It is one Definition because no framework call computes the
log-softmax backward of this row apart from the scatter: the zeroed row with one entry is never a value.
`CrossEntropyBackwardTargets_v1` places the target in its tile (0xFFFFFFFF in the others) and gives s; `CrossEntropyBackwardTile_v1`
decodes the position (`TopKOneHot_v1`) and runs the element on each logit of its tile (`log_softmax.tile_columns`). The numpy
reference is `cross_entropy_backward_reference`."""
from __future__ import annotations

from typing import Any

from verity.circuits.boolean.forms import NOT, ZERO, and_reduce, const_bits, mux
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.scalar import gt_u
from verity.circuits.refs import Coll, concat, strided_view
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from operations.loss.log_softmax import (
    BF16,
    BIT,
    F32,
    LANES,
    NAN,
    SPAN,
    TORCH,
    U32,
    VECTOR,
    add,
    checked,
    element,
    expf,
    refusal,
    tile_type,
    tiles,
    width_refusal,
)
from operations.select.topk import TopKOneHot

__all__ = ["NO_POSITION", "CrossEntropyBackwardElement", "CrossEntropyBackwardRow", "CrossEntropyBackwardTargets",
           "CrossEntropyBackwardTile", "launch"]

#: a tile position no logit has: the target is not in the tile
NO_POSITION = 0xFFFFFFFF


def _targets(C, S, t, g):
    """Tile (t >> 7) mod 32's position 128k + (t mod 128), k = t >> 12, NO_POSITION in the others; s = +0 + g. An invalid t:
    NO_POSITION everywhere and s = +0."""
    valid = gt_u(C, const_bits(S.width, 32), t)
    pos = list(t[:7]) + list(t[12:]) + [ZERO] * 5
    w = t[7:12]
    out = []
    for k in range(LANES):
        here = C.AND(valid, and_reduce(C, [b if (k >> i) & 1 else NOT(b) for i, b in enumerate(w)]))
        out.append(mux(C, here, pos, const_bits(NO_POSITION, 32)))
    return out + [[C.AND(valid, b) for b in add(C, fp.f32_const(0), g)]]


def _element_backward(C, x, hit, mx, ls, s, g):
    e = expf(C, element(C, x, mx, ls))
    go = [C.AND(hit[0], b) for b in g]
    return fp.f32_to_bf16(C, fp.f32_fma(C, fp.f32_neg(e), s, go, nan_word=NAN), W.BF16_NAN_F2FP)


CrossEntropyBackwardTargets = specialized(
    "CrossEntropyBackwardTargets", 1, ("width",), lambda S: lambda C, t, g: _targets(C, S, t, g),
    lambda S: ((("target", U32), ("gradient", F32)), Tuple(Array(LANES, U32), F32)),
    doc="A row's target as each tile reads it: its position in its tile, 0xFFFFFFFF in the others (all 32 for an invalid "
        "target), and the row's gradient sum +0 + gradient (+0 for an invalid target).", refuse=refusal, conformance=TORCH)
CrossEntropyBackwardElement = definition(
    "CrossEntropyBackwardElement", 1, _element_backward,
    (("x", BF16), ("hit", BIT), ("max", F32), ("logsum", F32), ("sum", F32), ("gradient", F32)), BF16,
    doc="One logit's gradient: bf16(fma(-expf((f32(x) - max) - logsum), sum, hit ? gradient : +0)).", conformance=TORCH)


def _tile_backward(B, S, x, position, mx, ls, s, g):
    hits = B.call(bind(TopKOneHot, keys=S.width // LANES), position)
    return B.batch(CrossEntropyBackwardElement, x, hits, mx, ls, s, g, axes=(0, 0, None, None, None, None))


CrossEntropyBackwardTile = CompositeDefinition(
    "CrossEntropyBackwardTile", 1, ("width",),
    lambda S: ((("x", tile_type(S)), ("position", U32), ("max", F32), ("logsum", F32), ("sum", F32), ("gradient", F32)),
               tile_type(S)), _tile_backward,
    doc="A tile's gradient: TopKOneHot of the target's position, then CrossEntropyBackwardElement on each logit.",
    conformance=TORCH, refuse=refusal)


def _row_backward(B, S, x, target, mx, ls, g):
    width, L, run = S.width, BF16.leaves, LANES * VECTOR
    tg = B.call(bind(CrossEntropyBackwardTargets, width=width), target, g)
    d = B.batch(bind(CrossEntropyBackwardTile, width=width), tiles(width, x), tg[0], mx, ls, tg[1], g,
                axes=(0, 0, None, None, None, None))
    return Coll(Array(width, BF16), concat([strided_view(d, L * run * k, L * run, L * width // LANES, 1, L * SPAN)
                                            for k in range(width // SPAN)]))


def _row_type(S) -> Array:
    return Array(checked(S).width, BF16)


CrossEntropyBackwardRow = CompositeDefinition(
    "CrossEntropyBackwardRow", 1, ("width",),
    lambda S: ((("x", _row_type(S)), ("target", U32), ("max", F32), ("logsum", F32), ("gradient", F32)), _row_type(S)),
    _row_backward,
    doc="A row's backward: CrossEntropyBackwardTargets, then CrossEntropyBackwardTile on each tile, the gradient in column order.",
    conformance=TORCH, refuse=refusal)


def launch(shape: tuple[int, ...], dtype: str, *, device: str, source_dtype: str | None = None) -> Any:
    """The bound Definition the tracer emits a row for ``aten._log_softmax_backward_data`` on CUDA whose gradient is
    ``aten.nll_loss_backward``'s and whose output ``.float()``'s backward rounds to bf16: ``shape`` [rows, width], ``dtype``
    "float32" widened from ``source_dtype`` "bfloat16"."""
    width = shape[-1]
    r = width_refusal(width)
    if device != "cuda" or dtype != "float32" or source_dtype != "bfloat16" or r:
        raise ValueError(f"CrossEntropyBackwardRow: f32 logits widened from bf16 on CUDA; {r or 'got otherwise'}")
    return bind(CrossEntropyBackwardRow, width=width)

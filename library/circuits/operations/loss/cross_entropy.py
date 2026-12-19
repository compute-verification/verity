"""Cross-entropy's forward on a row: log-softmax of bf16 logits widened to f32, read at the target, as torch's CUDA kernel
computes it (`log_softmax`'s pieces).

    CrossEntropyRow_v1{width}     (x: width bf16, target: u32) -> (max, logsum, log_probability: f32)
    CrossEntropyRowEnd_v1         (tile_max, tile_sum: 32 f32, x_target: bf16) -> (max, logsum, log_probability: f32)

The row runs `LogSoftmaxTileMax_v1` and `LogSoftmaxTileSumExp_v1` on each of its 32 tiles; `CrossEntropyRowEnd_v1` reduces
the tiles' maxes and sums (`WarpReduceF32_v1{max}`, `WarpReduceF32_v1{add}`), takes ``logsum = logf(sum)`` (`LogF32_v1{cuda_logf}`) and
the target's `LogSoftmaxElement_v1`, x_target `Gather_v1{rows=width, format="bf16"}` of the row (0x7FFF for a target not
below ``width`` unsigned). Max and logsum are what the backward reads (`cross_entropy_backward`); the loss over the rows is
`negative_log_likelihood`'s. The numpy reference is `cross_entropy_reference`."""
from __future__ import annotations

from typing import Any

from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.refs import Coll, concat
from verity.circuits.types import Array, Tuple

from operations.loss.log_softmax import (
    BF16,
    F32,
    LANES,
    TORCH,
    U32,
    LogSoftmaxElement,
    LogSoftmaxTileMax,
    LogSoftmaxTileSumExp,
    checked,
    refusal,
    tiles,
    width_refusal,
)
from operations.math.float import WarpReduceF32
from operations.math.libdevice import LogF32
from operations.select.gather import Gather

__all__ = ["CrossEntropyRow", "CrossEntropyRowEnd", "launch"]

_LOGF = bind(LogF32, routine="cuda_logf")


_WARP_MAX = bind(WarpReduceF32, operation="max")
_WARP_SUM = bind(WarpReduceF32, operation="add")


def _row_end(B, S, tile_max, tile_sum, x_target):
    mx = B.call(_WARP_MAX, tile_max)
    ls = B.call(_LOGF, B.call(_WARP_SUM, tile_sum))
    lp = B.call(LogSoftmaxElement, x_target, mx, ls)
    return Coll(Tuple(F32, F32, F32), concat([mx.refs, ls.refs, lp.refs]))


CrossEntropyRowEnd = CompositeDefinition(
    "CrossEntropyRowEnd", 1, (),
    lambda S: ((("tile_max", Array(LANES, F32)), ("tile_sum", Array(LANES, F32)), ("x_target", BF16)),
               Tuple(F32, F32, F32)), _row_end,
    doc="(max, logsum, the target's log-probability) from the 32 tiles' maxes and sums: WarpReduceF32_v1{max}, WarpReduceF32_v1{add}, "
        "LogF32{cuda_logf}, LogSoftmaxElement.", conformance=TORCH)


def _row(B, S, x, target):
    ts = tiles(S.width, x)
    m = B.batch(bind(LogSoftmaxTileMax, width=S.width), ts, axes=(0,))
    s = B.batch(bind(LogSoftmaxTileSumExp, width=S.width), ts, m, axes=(0, None))
    return B.call(CrossEntropyRowEnd, m, s, B.call(bind(Gather, rows=S.width, format="bf16"), target, x))


CrossEntropyRow = CompositeDefinition(
    "CrossEntropyRow", 1, ("width",),
    lambda S: ((("x", Array(checked(S).width, BF16)), ("target", U32)), Tuple(F32, F32, F32)), _row,
    doc="A row's forward: LogSoftmaxTileMax and LogSoftmaxTileSumExp on each tile, then CrossEntropyRowEnd on the target's "
        "logit: (max, logsum, the target's log-probability).", conformance=TORCH, refuse=refusal)


def launch(shape: tuple[int, ...], dtype: str, *, device: str, source_dtype: str | None = None,
           half_to_float: bool = False) -> Any:
    """The bound Definition the tracer emits a row for ``aten._log_softmax`` on CUDA whose output only
    ``aten.nll_loss_forward`` reads: ``shape`` [rows, width], ``dtype`` "float32" widened from ``source_dtype`` "bfloat16"
    (``logits.float()``)."""
    width = shape[-1]
    r = width_refusal(width)
    if device != "cuda" or dtype != "float32" or source_dtype != "bfloat16" or half_to_float or r:
        raise ValueError(f"CrossEntropyRow: f32 logits widened from bf16 on CUDA, half_to_float false; {r or 'got otherwise'}")
    return bind(CrossEntropyRow, width=width)

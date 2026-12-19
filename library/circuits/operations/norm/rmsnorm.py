"""RMSNorm of one bf16 row, optionally after a residual add: ``y = bf16((x * rsqrt(mean(x^2) + eps)) * w)``.

    RmsNorm_v1{width, routine, block, warps, residual}
        residual None:  (x: width bf16, weight: width bf16, eps: f32) -> y: width bf16
        residual "add": (x, weight, eps, residual: width bf16) -> (y, residual': width bf16),
                        residual' = bf16(x + residual) the row normed
        routine "aten": (x, weight, eps) -> (y, normed: width bf16, rstd: f32), what the gradients read

``routine`` is the kernel family, which fixes the order of the sum of squares and the epilogue (`ROUTINES`); ``block`` its launch's block,
threads for CUDA, columns for Triton; ``warps`` a Triton launch's warps (None for CUDA); `launch` binds them. The pieces are Calls a served Program can
hold: one lane per thread (its squares, and each element's decode for the output, so no element is decoded twice), the
warps' shuffles, the warp sums with ``eps``, the MUFU, then the output row. ``"aten"`` is torch's eager chain of ATen
kernels, ``block`` the lanes of `Reduce.cuh`'s float4 sum of squares (`RmsNormMeanSquare_v1`, with the mean's factor
RN(1 / width) and eps), ``rsqrt.approx``, then ``normed = bf16(f32(x) * rstd)`` and ``y = bf16(f32(weight) * f32(normed))``
(`RmsNormNormed_v1`). The gradients are `rmsnorm_backward`'s. The reference is `rmsnorm_reference`.
"""
from __future__ import annotations

from functools import cache
from typing import Callable

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.boolean import trace as TR
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.evaluation import evaluate
from verity.circuits.ops import fp32 as W
from verity.circuits.ops import mufu as MW
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import mufu as MU
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.prims import const
from verity.circuits.refs import Coll, Explicit, array_of, coll_concat, concat, strided_view, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from operations.math.float import row_sum
from operations.replay import own_gates, replay_traced, replayed, split
from operations.steps import bit_ops

__all__ = ["ROUTINES", "RmsNorm", "RmsNormApply", "RmsNormBlockApply", "RmsNormMeanSquare", "RmsNormNormed", "RmsNormScale",
           "launch", "reduce_lanes"]

BIT = BL.BIT
F32 = Array(32, BIT)
BF16 = Array(16, BIT)

#: lanes per warp, elements per CUDA vector, columns per Triton thread, Triton threads per column block
WARP, VECTOR, TRITON_COLUMNS, TRITON_THREADS = 32, 8, 8, 128
#: CUDA's largest block, its block from SMALL_FROM_TOKENS tokens on; Triton's column block
LARGE_BLOCK, SMALL_BLOCK, SMALL_FROM_TOKENS, TRITON_BLOCK = 1024, 256, 256, 1024

#: routine -> (the family of its shared pieces' routine, the elements a thread's step reads, the residual choices)
ROUTINES = {
    "cuda_scalar": ("cuda", 1, (None, "add")),
    "cuda_vector": ("cuda", VECTOR, (None, "add")),
    "triton_chunked": ("triton", TRITON_COLUMNS, (None,)),
    "triton_block": ("block", 1, (None,)),
    "aten": ("aten", 4, (None,)),
}
#: the sum of squares' threads under "aten": `Reduce.cuh`'s largest block, and its rows from this width vectorize along input
ATEN_THREADS, ATEN_WIDTH = 512, 128


def launch(routine: str, tokens: int, n: int, residual: str | None, warps: int | None = None) -> dict:
    """`RmsNorm_v1`'s statics for a launch over ``tokens`` rows of ``n`` columns. ``BLOCK``: vLLM's CUDA kernels take
    min(their work items, 1024), the vector kernels 256 from 256 tokens on (a work item: an element, or without residual a
    vector of 8); the chunked Triton kernel its 1024 columns on 4 warps; a Triton block kernel the power of two at least n
    on the launch's ``warps``."""
    if routine not in ROUTINES or tokens < 1 or n < 1:
        raise ValueError(f"RmsNorm: no launch of {routine!r} over {tokens} rows of {n}")
    if routine == "aten":
        block, warps = reduce_lanes(n, tokens), None
    elif routine == "triton_chunked":
        block, warps = TRITON_BLOCK, TRITON_THREADS // WARP
    elif routine == "triton_block":
        if warps is None:
            raise ValueError("RmsNorm: a Triton block launch names its warps")
        block = 1 << (n - 1).bit_length()
    else:
        unit = VECTOR if routine == "cuda_vector" and residual is None else 1
        block, warps = min(n // unit, LARGE_BLOCK if routine == "cuda_scalar" or tokens < SMALL_FROM_TOKENS else SMALL_BLOCK), None
    return {"width": n, "routine": routine, "block": block, "warps": warps, "residual": residual}


def reduce_lanes(width: int, rows: int) -> int:
    """`Reduce.cuh`'s block width for an f32 sum over the contiguous last dimension of ``rows`` rows of ``width``: the lanes
    of one row; refuses a launch that reduces through shared memory or splits a row across warps."""
    if width < ATEN_WIDTH or width % 4:
        raise ValueError(f"RmsNorm: width {width}: Reduce.cuh vectorizes along input only from {ATEN_WIDTH} in whole float4s")
    d0 = min(1 << ((width // 4).bit_length() - 1), ATEN_THREADS)
    height = min(1 << (rows.bit_length() - 1), ATEN_THREADS, ATEN_THREADS // min(d0, WARP))
    lanes = min(d0, ATEN_THREADS // height)
    if lanes > WARP:
        raise ValueError(f"RmsNorm: width {width} at {rows} rows: a row of {lanes} threads reduces through shared memory first")
    if -(-width // lanes) >= min(height * 16, 256):
        raise ValueError(f"RmsNorm: width {width} at {rows} rows: the row is split across warps")
    return lanes


def _f32(x: float) -> int:
    return W.bits_of(float(x))


def _bits(n: int) -> Array:
    return Array(n, BIT)


class _Consts:
    """Constant words in one body, from the two constant bits (each emitted once, when first read)."""

    def __init__(self, B) -> None:
        self.B, self.bit = B, {}

    def __call__(self, value: int, width: int = 32) -> Coll:
        refs = []
        for j in range(width):
            b = (value >> j) & 1
            if b not in self.bit:
                self.bit[b] = self.B.call(BL.constant(b)).refs[0]
            refs.append(self.bit[b])
        return Coll(Array(width, BIT), Explicit(tuple(refs)))


def _traced(name: str, statics: tuple[str, ...], sig: Callable, make: Callable[..., TR.Traced], doc: str) -> CompositeDefinition:
    """The Boolean Definition whose body, at the bindings ``S``, is the gate circuit ``make(S)``, made once per binding."""
    made: dict[tuple, TR.Traced] = {}

    def traced(S) -> TR.Traced:
        key = tuple(getattr(S, k) for k in statics)
        if key not in made:
            made[key] = make(S)
        return made[key]

    def body(B, S, *colls):
        params, ret = sig(S)
        return TR.emit(traced(S), [t for _, t in params], ret, B, *colls)

    return CompositeDefinition(name, 1, statics, sig, body, doc=doc, conformance="exact-model-tested")


def _routine(S) -> str:
    if S.routine not in ("cuda", "triton"):
        raise ValueError(f"RmsNorm: no routine {S.routine!r} (routines: cuda, triton)")
    return S.routine


# --- the output word, split: the scale's own gates, the element's own gates (its decode), the rest ----------------------------

def _output_cuda(C, z, s, w):
    return fp.f32_to_bf16(C, fp.f32_mul(C, fp.f32_mul(C, fp.bf16_to_f32(z), s, ir_nan=True), fp.bf16_to_f32(w), ir_nan=True),
                          W.BF16_NAN_F2FP)


def _output_triton(C, inv, x, w):
    return fp.f32_to_bf16(C, fp.f32_mul(C, fp.f32_mul(C, inv, fp.bf16_to_f32(x), ir_nan=True), fp.bf16_to_f32(w), ir_nan=True),
                          W.BF16_NAN_F2FP)


@cache
def _output_parts(routine: str) -> tuple[TR.Traced, TR.Traced, TR.Traced]:
    """(scale part, element decode, rest) of the output word: CUDA's bf16((f32(z) * s) * f32(w)) over (z, s, w), Triton's
    bf16((inv * f32(x)) * f32(w)) over (inv, x, w)."""
    if routine == "cuda":
        return split(TR.trace(_output_cuda, [BF16, F32, BF16], BF16), [16, 32, 16], shared=1, own=0)
    return split(TR.trace(_output_triton, [F32, BF16, BF16], BF16), [32, 16, 16], shared=0, own=1)


def _scale_bits(routine: str) -> int:
    return len(_output_parts(routine)[0].outputs)


def _decode_bits(routine: str) -> int:
    return len(_output_parts(routine)[1].outputs)


RmsNormScaleGates = _traced(
    "RmsNormScaleGates", ("routine",), lambda S: ((("scale", F32),), _bits(_scale_bits(_routine(S)))),
    lambda S: _output_parts(S.routine)[0], "The gates of an output word that read only the scale, once per row.")


def _output_signature(S):
    r = _routine(S)
    element = (("element", BF16), ("element_decode", _bits(_decode_bits(r))))
    scale = (("scale", F32), ("scale_decode", _bits(_scale_bits(r))))
    return (element + scale if r == "cuda" else scale + element) + (("weight", BF16),), BF16


RmsNormElement = _traced("RmsNormElement", ("routine",), _output_signature, lambda S: _output_parts(S.routine)[2],
                        "One output word from the element's decode and the scale's (`RmsNormScaleGates_v1`): the gates that "
                        "read the element or the weight.")


def _output_row_signature(S):
    params, ret = _output_signature(S)
    row = {"element", "element_decode", "weight"}
    return tuple((n, Array(S.width, t) if n in row else t) for n, t in params), Array(S.width, ret)


def _output_row(B, S, *ports):
    """`RmsNormElement_v1` of every element of the row."""
    names = [n for n, _ in _output_signature(S)[0]]
    axes = tuple(0 if n in ("element", "element_decode", "weight") else None for n in names)
    return B.batch(bind(RmsNormElement, routine=S.routine), *ports, axes=axes)


RmsNormElementRow = CompositeDefinition("RmsNormElementRow", 1, ("width", "routine"), _output_row_signature, _output_row,
                                       doc=_output_row.__doc__, conformance="exact-model-tested")


def _output_row_call(B, routine: str, n: int, row: Coll, decodes: Coll, scale: Coll, w: Coll) -> Coll:
    gates = B.call(bind(RmsNormScaleGates, routine=routine), scale)
    d = bind(RmsNormElementRow, width=n, routine=routine)
    if routine == "cuda":
        return B.call(d, row, decodes, scale, gates, w)
    return B.call(d, scale, gates, row, decodes, w)


RmsNormDecode = _traced("RmsNormDecode", (), lambda S: ((("x", BF16),), _bits(_decode_bits("cuda"))),
                        lambda S: _output_parts("cuda")[1],
                        "z's decode for the CUDA `RmsNormElement_v1` without its square, for a cut whose squares another Call "
                        "computes.")


def _apply_signature(S):
    if S.residual not in (None, "add"):
        raise ValueError(f"RmsNormApply: residual None or 'add', not {S.residual!r}")
    row = Array(S.width, BF16)
    ins = (("x", row),) + ((("residual", row),) if S.residual == "add" else ()) + (("weight", row), ("scale", F32))
    return ins, (row if S.residual is None else Tuple(row, row))


def _apply(B, S, x, *rest):
    """A CUDA norm cut at its scale: width output words from the scale, each element decoded here (`RmsNormDecode_v1`), under
    residual "add" after its residual add, returned beside them."""
    residual, w, scale = rest if S.residual == "add" else (None, *rest)
    r = x if residual is None else B.batch(EW.Bf16AddF2fp, x, residual, axes=(0, 0))
    y = _output_row_call(B, "cuda", S.width, r, B.batch(RmsNormDecode, r, axes=(0,)), scale, w)
    return y if residual is None else tuple_of(y, r)


RmsNormApply = CompositeDefinition("RmsNormApply", 1, ("width", "residual"), _apply_signature, _apply, doc=_apply.__doc__,
                                   conformance="exact-model-tested")


# --- the squares, each returning its element's decode ----------------------------------------------------------------------------

def _square(C, z):
    zf = fp.bf16_to_f32(z)
    return [fp.f32_mul(C, zf, zf, ir_nan=True), replay_traced(_output_parts("cuda")[1], C, z)]


def _square_accumulate(C, z, acc):
    zf = fp.bf16_to_f32(z)
    return [fp.f32_fma(C, zf, zf, acc), replay_traced(_output_parts("cuda")[1], C, z)]


def _eight_squares(C, *x):
    xf = [fp.bf16_to_f32(v) for v in x]
    acc = fp.f32_fma(C, xf[0], xf[0], fp.f32_mul(C, xf[1], xf[1], ir_nan=True))
    for j in range(2, TRITON_COLUMNS):
        acc = fp.f32_fma(C, xf[j], xf[j], acc)
    return [acc] + [replay_traced(_output_parts("triton")[1], C, v) for v in x]


def _square_return(S=None):
    return Tuple(F32, _bits(_decode_bits("cuda")))


def _eight_signature(S):
    return (("x", Array(TRITON_COLUMNS, BF16)),), Tuple(F32, Array(TRITON_COLUMNS, _bits(_decode_bits("triton"))))


RmsNormSquare = _traced("RmsNormSquare", (), lambda S: ((("x", BF16),), _square_return()),
                        lambda S: TR.trace(_square, [BF16], _square_return()),
                        "(f32(z) * f32(z), z's decode for the CUDA `RmsNormElement_v1`): a thread's first square.")
RmsNormSquareAccumulate = _traced("RmsNormSquareAccumulate", (), lambda S: ((("x", BF16), ("acc", F32)), _square_return()),
                                  lambda S: TR.trace(_square_accumulate, [BF16, F32], _square_return()),
                                  "(fma(f32(z), f32(z), acc), z's decode for the CUDA `RmsNormElement_v1`): a thread's next square.")
RmsNormEightSquares = _traced("RmsNormEightSquares", (), _eight_signature,
                              lambda S: TR.trace(_eight_squares, [Array(TRITON_COLUMNS, BF16)], _eight_signature(S)[1]),
                              "One Triton thread's 8 columns: x1 * x1, then fma of x0, x2, ..., x7, and each column's decode "
                              "for the Triton `RmsNormElement_v1`.")


# --- one CUDA thread --------------------------------------------------------------------------------------------------------------

#: a CUDA thread's sum: "chain" one fma chain from its first square; "pairs" each vector's four adjacent pair sums added left to
#: right, the vectors added in visit order
SUMS = ("chain", "pairs")


def _lane_signature(S):
    if S.summation not in SUMS or S.residual not in (None, "add") or (S.summation, S.residual) == ("pairs", None):
        raise ValueError(f"RmsNormLane: no lane summation={S.summation!r}, residual={S.residual!r}")
    if S.width < 1 or S.summation == "pairs" and S.width % VECTOR:
        raise ValueError(f"RmsNormLane: width={S.width} elements (pairs: a multiple of {VECTOR})")
    row, dec = Array(S.width, BF16), Array(S.width, _bits(_decode_bits("cuda")))
    if S.residual is None:
        return (("x", row),), Tuple(dec, F32)
    return (("x", row), ("residual", row)), Tuple(row, dec, F32)


def _lane(B, S, x, residual=None):
    """One CUDA thread's width elements: under residual "add" first r = bf16(x + residual) each; then its sum of squares (`SUMS`) and
    each element's decode. Returns ([r,] decodes, partial)."""
    r = x if residual is None else B.batch(EW.Bf16AddF2fp, x, residual, axes=(0, 0))
    dec, acc = [], None
    if S.summation == "chain":
        for z in r:
            sq = B.call(RmsNormSquare, z) if acc is None else B.call(RmsNormSquareAccumulate, z, acc)
            acc, dec = sq[0], dec + [sq[1]]
    else:
        for v in range(S.width // VECTOR):
            pairs = []
            for j in range(0, VECTOR, 2):
                a, b = B.call(RmsNormSquare, r[VECTOR * v + j]), B.call(RmsNormSquare, r[VECTOR * v + j + 1])
                dec += [a[1], b[1]]
                pairs.append(B.call(EW.F32Add, a[0], b[0]))
            part = pairs[0]
            for pair in pairs[1:]:
                part = B.call(EW.F32Add, part, pair)
            acc = part if acc is None else B.call(EW.F32Add, acc, part)
    return tuple_of(array_of(dec), acc) if residual is None else tuple_of(r, array_of(dec), acc)


RmsNormLane = CompositeDefinition("RmsNormLane", 1, ("width", "summation", "residual"), _lane_signature, _lane, doc=_lane.__doc__,
                                  conformance="exact-model-tested")


# --- every thread ------------------------------------------------------------------------------------------------------------------

def _thread_runs(items: int, block: int) -> list[tuple[int, int, int]]:
    """(first thread, end, items per thread) of each run of threads holding equally many of ``items`` work items, thread t
    holding t, t + T, ... on T = min(items, block) threads."""
    T = min(items, block)
    runs: list[tuple[int, int, int]] = []
    for t in range(T):
        J = -(-(items - t) // T)
        if runs and runs[-1][2] == J:
            runs[-1] = (runs[-1][0], t + 1, J)
        else:
            runs.append((t, t + 1, J))
    return runs


def _check(S) -> tuple[str, int]:
    if S.routine not in ROUTINES:
        raise ValueError(f"RmsNorm: no routine {S.routine!r} (routines: {sorted(ROUTINES)})")
    routine, unit, residuals = ROUTINES[S.routine]
    if S.residual not in residuals:
        raise ValueError(f"RmsNorm: {S.routine} takes residual in {residuals}, not {S.residual!r}")
    if routine == "aten":
        _aten_lanes(S)
        return routine, unit
    if S.width < unit or S.width % unit:
        raise ValueError(f"RmsNorm: {S.routine} reads width in whole steps of {unit} (width={S.width})")
    if routine == "triton" and (S.block, S.warps) != (TRITON_BLOCK, TRITON_THREADS // WARP):
        raise ValueError(f"RmsNorm: triton_chunked's column block is {TRITON_BLOCK} on {TRITON_THREADS // WARP} warps, not "
                         f"block={S.block}, warps={S.warps}")
    if routine == "cuda" and S.warps is not None:
        raise ValueError(f"RmsNorm: a CUDA block is its threads, block; warps is None, not {S.warps}")
    if routine == "block":
        _live_registers(S.width, S.block, S.warps)
    if routine == "cuda" and not 1 <= S.block <= LARGE_BLOCK:
        raise ValueError(f"RmsNorm: a CUDA block has 1 to {LARGE_BLOCK} threads, not {S.block}")
    return routine, unit


def _threads(S) -> int:
    """The threads holding a partial."""
    if S.routine == "triton_chunked":
        return S.width // TRITON_COLUMNS
    return min(S.width // ROUTINES[S.routine][1], S.block)


def _lanes_signature(S):
    routine, _unit = _check(S)
    if routine == "block":
        raise ValueError("RmsNormLanes: a Triton block kernel's registers are batches of the row's body, not lanes")
    row = Array(S.width, BF16)
    ins = (("x", row),) if S.residual is None else (("x", row), ("residual", row))
    dec = Array(S.width, _bits(_decode_bits(routine)))
    if routine == "triton":
        return ins, Tuple(Array(_threads(S), F32), dec)
    return ins, Tuple(row, dec, Array(_threads(S), F32))


def _lanes(B, S, x, residual=None):
    """Every thread's partial and every element's decode: CUDA's (row, decodes, partials), the row r = bf16(x + residual) under
    residual "add" and x without, one batch of `RmsNormLane_v1` per run of threads holding as many items; Triton's (partials,
    decodes), one batch of `RmsNormEightSquares_v1`."""
    if S.routine == "triton_chunked":
        n = S.width // TRITON_COLUMNS
        out = B.batch(RmsNormEightSquares, x.reshape(Array(n, Array(TRITON_COLUMNS, BF16))), axes=(0,))
        return tuple_of(array_of([out[t][0] for t in range(n)]),
                        array_of([out[t][1][j] for t in range(n) for j in range(TRITON_COLUMNS)]))
    unit = ROUTINES[S.routine][1]
    sum_ = "pairs" if unit == VECTOR and S.residual == "add" else "chain"
    T = _threads(S)
    row: dict[int, Coll] = {}
    dec: dict[int, Coll] = {}
    partials: list[Coll] = []
    for t0, t1, J in _thread_runs(S.width // unit, S.block):
        M = t1 - t0
        els = [unit * (t0 + m + k * T) + j for m in range(M) for k in range(J) for j in range(unit)]
        shape = Array(M, Array(unit * J, BF16))
        lane = bind(RmsNormLane, width=unit * J, summation=sum_, residual=S.residual)
        xs = coll_concat(shape, [x[e] for e in els])
        out = (B.batch(lane, xs, axes=(0,)) if residual is None
               else B.batch(lane, xs, coll_concat(shape, [residual[e] for e in els]), axes=(0, 0)))
        for m in range(M):
            if residual is None:
                values, decoded, partial = xs[m], out[m][0], out[m][1]
            else:
                values, decoded, partial = out[m][0], out[m][1], out[m][2]
            for q in range(unit * J):
                e = els[m * unit * J + q]
                row[e], dec[e] = values[q], decoded[q]
            partials.append(partial)
    return tuple_of(array_of([row[e] for e in range(S.width)]), array_of([dec[e] for e in range(S.width)]), array_of(partials))


RmsNormLanes = CompositeDefinition("RmsNormLanes", 1, ("width", "routine", "block", "warps", "residual"), _lanes_signature, _lanes,
                                   doc=_lanes.__doc__, conformance="exact-model-tested")


# --- the warps --------------------------------------------------------------------------------------------------------------------

#: "down": cub's WarpReduceShfl, lane i adding lane i + offset for offsets 1, 2, ..., 16 when it exists; "xor": Triton's
#: butterfly 16, 8, ..., 1, lane i adding lane i ^ mask, lanes from L on idle (+0, their adds dropped), lane 0's cone
SHUFFLES = ("down", "xor")


def _add0(B, a: Coll | None, b: Coll | None) -> Coll | None:
    """``a + b``, an idle +0 (None) dropped: a partial is never -0 or a signalling NaN, so adding +0 returns it unchanged."""
    if a is None or b is None:
        return b if a is None else a
    return B.call(EW.F32Add, a, b)


def _warp_signature(S):
    if S.shuffle not in SHUFFLES or not 1 <= S.lanes <= WARP:
        raise ValueError(f"RmsNormWarp: shuffle in {SHUFFLES} over 1 to {WARP} lanes (shuffle={S.shuffle!r}, lanes={S.lanes})")
    return (("partials", Array(S.lanes, F32)),), F32


def _warp(B, S, p):
    """Lane 0's sum of the lanes' partials after the warp's shuffles (`SHUFFLES`)."""
    if S.shuffle == "down":
        lanes = {i: p[i] for i in range(S.lanes)}
        for off in (1, 2, 4, 8, 16):
            lanes = {i: (B.call(EW.F32Add, v, lanes[i + off]) if i + off in lanes else v)
                     for i, v in lanes.items() if i % (2 * off) == 0}
        return lanes[0]
    masks = (16, 8, 4, 2, 1)
    memo: dict[tuple[int, int], Coll | None] = {}

    def lane(k: int, i: int) -> Coll | None:
        if k == 0:
            return p[i] if i < S.lanes else None
        if (k, i) not in memo:
            memo[(k, i)] = _add0(B, lane(k - 1, i), lane(k - 1, i ^ masks[k - 1]))
        return memo[(k, i)]

    return lane(len(masks), 0)


RmsNormWarp = CompositeDefinition("RmsNormWarp", 1, ("lanes", "shuffle"), _warp_signature, _warp, doc=_warp.__doc__,
                                  conformance="exact-model-tested")


def _warps(B, S, p):
    """Each warp's `RmsNormWarp_v1` of the T partials, 32 a warp, the last warp possibly partial."""
    full, rest = divmod(S.threads, WARP)
    sums: list[Coll] = []
    if full:
        out = B.batch(bind(RmsNormWarp, lanes=WARP, shuffle=S.shuffle), p[:WARP * full].reshape(Array(full, Array(WARP, F32))), axes=(0,))
        sums += [out[i] for i in range(full)]
    if rest:
        sums.append(B.call(bind(RmsNormWarp, lanes=rest, shuffle=S.shuffle), p[WARP * full:]))
    return array_of(sums)


RmsNormWarps = CompositeDefinition("RmsNormWarps", 1, ("threads", "shuffle"),
                                   lambda S: ((("partials", Array(S.threads, F32)),), Array(-(-S.threads // WARP), F32)), _warps,
                                   doc=_warps.__doc__, conformance="exact-model-tested")


# --- the warp sums with eps ------------------------------------------------------------------------------------------------------

def _rcp_n(N: int) -> int:
    (v,) = evaluate(MW.DivFullRcp, _f32(float(N)))
    return int(v)


def _eps_cuda(S):
    n = fp.f32_const(_f32(float(S.width)))
    return TR.trace(lambda C, v, e: fp.f32_add(C, fp.f32_div(C, v, n, ir_nan=True), e, ir_nan=True), [F32, F32], F32)


def _eps_triton(S):
    r = fp.f32_const(_rcp_n(S.width))
    return TR.trace(lambda C, t, e: fp.f32_fma(C, r, t, e), [F32, F32], F32)


def _eps_signature(S):
    _routine(S)
    return (("total", F32), ("eps", F32)), F32


RmsNormEps = _traced("RmsNormEps", ("width", "routine"), _eps_signature,
                     lambda S: (_eps_cuda if S.routine == "cuda" else _eps_triton)(S),
                     "The mean plus eps on bits, N folded: CUDA's div.rn(total, N) + eps, Triton's fma(rcp(N), total, eps).")


def _variance(B, S, s, eps):
    """``mean(x^2) + eps`` from the warp sums: CUDA's added in order from warp 0 (cub's ApplyWarpAggregates); Triton's
    ``(w0 + w2) + (w1 + w3)`` per column block (idle warps +0), the blocks added in order; then `RmsNormEps_v1`."""
    if _routine(S) == "cuda":
        total = s[0]
        for i in range(1, S.warps):
            total = B.call(EW.F32Add, total, s[i])
    else:
        warps, total = TRITON_THREADS // WARP, None
        for c0 in range(0, S.warps, warps):
            w = [s[c0 + i] if c0 + i < S.warps else None for i in range(warps)]
            total = _add0(B, total, _add0(B, _add0(B, w[0], w[2]), _add0(B, w[1], w[3])))
    return B.call(bind(RmsNormEps, width=S.width, routine=S.routine), total, eps)


RmsNormVariance = CompositeDefinition("RmsNormVariance", 1, ("width", "warps", "routine"),
                                      lambda S: ((("sums", Array(S.warps, F32)), ("eps", F32)), F32), _variance,
                                      doc=_variance.__doc__, conformance="exact-model-tested")


# --- a Triton block kernel: `tl.sum` over a masked block of block columns on 32 warps threads -----------------------------------

def _layout(block: int, threads: int) -> list[list[int]]:
    """Thread t's columns in register order: E = block / threads of them, runs of V = min(E, 8) contiguous ones threads * V
    apart."""
    E = block // threads
    V = min(E, 8)
    return [[(k // V) * threads * V + V * t + k % V for k in range(E)] for t in range(threads)]


def _live_registers(N: int, block: int, warps) -> list[bool | None]:
    """Whether each register holds a live column in every thread (True), in none (False) or in some (None); a ValueError
    unless the first two are live in every thread."""
    if not (isinstance(warps, int) and warps > 0 and warps & (warps - 1) == 0 and block >= 2 * WARP * warps
            and block & (block - 1) == 0 and 0 < N <= block):
        raise ValueError(f"RmsNorm: a Triton block is a power of two of at least two columns a thread on a power-of-two warp "
                         f"count, holding the row (width={N}, block={block}, warps={warps})")
    regs = _layout(block, WARP * warps)
    live = [True if regs[-1][k] < N else False if regs[0][k] >= N else None for k in range(len(regs[0]))]
    if not (live[0] and live[1]):
        raise ValueError(f"RmsNorm: width={N} leaves a thread's first two registers of block={block} on {warps} warps masked")
    return live


def _piece(name: str, statics: tuple[str, ...], signature, body) -> CompositeDefinition:
    """``name_v1{statics}``, ``body`` (Calls over `bit_ops`) compiled and traced as one circuit per binding, Flock lowering an
    activation by its own gates."""
    inner = CompositeDefinition(name, 1, statics, signature, body, doc=body.__doc__ or "", conformance="exact-model-tested",
                                register=False)
    d = EW.specialized(name, 1, statics, replayed(inner, statics, signature), signature, doc=body.__doc__ or "")
    d.build = own_gates(d)  # type: ignore[attr-defined]
    return d


def _register_squares(B, S, x0, x1):
    """A thread's first two registers: ``fma(f32(x0), f32(x0), f32(x1) * f32(x1))``."""
    o = bit_ops(B)
    v0, v1 = o.cvt(x0), o.cvt(x1)
    return o.fma(v0, v0, o.mul(v1, v1))


def _register_square_accumulate(B, S, x, s):
    """A thread's next register: ``fma(f32(x), f32(x), s)``."""
    o = bit_ops(B)
    v = o.cvt(x)
    return o.fma(v, v, s)


def _block_scale_body(B, S, total, eps):
    """``rsqrt.approx.ftz(fma(DivFullScaleA(sum, N), DivFullRcp(N), eps))``, ptxas's contraction of ``eps + div.full(sum, N)``,
    N folded."""
    o = bit_ops(B)
    n = o.word(W.bits_of(float(S.width)))
    return o.rsqrt(o.fma(o.scale_a(total, n), o.rcp(n), eps))


RmsNormRegisterSquares = _piece("RmsNormRegisterSquares", (), lambda S: ((("x0", BF16), ("x1", BF16)), F32), _register_squares)
RmsNormRegisterSquareAccumulate = _piece("RmsNormRegisterSquareAccumulate", (), lambda S: ((("x", BF16), ("s", F32)), F32),
                                         _register_square_accumulate)
RmsNormBlockScale = _piece("RmsNormBlockScale", ("width",), lambda S: ((("sum", F32), ("eps", F32)), F32), _block_scale_body)

_ELEMENT = (("x", BF16), ("weight", BF16), ("scale", F32))


def _block_element(B, S, x, w, r):
    """One output word: ``bf16(r * f32(x) * f32(w))``, the products in that order."""
    o = bit_ops(B)
    xf = o.cvt(x)
    return Coll(BF16, B.call(BG.F2fpBf16, o.mul(o.mul(r, xf), o.cvt(w))).refs)


def _block_element_gates(C, *elements):
    inner = CompositeDefinition("RmsNormBlockElement", 1, (), lambda S: (_ELEMENT, BF16), _block_element,
                                doc=_block_element.__doc__, conformance="exact-model-tested", register=False)
    return replayed(inner, (), lambda S: (_ELEMENT, BF16))(None)(C, *elements)


RmsNormBlockScaleGates, RmsNormBlockElement = EW.shared_operand(
    ("RmsNormBlockScaleGates", "RmsNormBlockElement"), 1, _block_element_gates, _ELEMENT, BF16, 2,
    ("The gates of bf16(scale * f32(x) * f32(weight)) that read only the scale, once for the elements that share it.",
     "bf16(scale * f32(x) * f32(weight)), one output word, from the scale's own gates scaled (`RmsNormBlockScaleGates_v1`)."))
RmsNormBlockScaleGates.build = own_gates(RmsNormBlockScaleGates)  # type: ignore[attr-defined]
RmsNormBlockElement.build = own_gates(RmsNormBlockElement)  # type: ignore[attr-defined]


def _block_apply(B, S, x, w, r):
    """width output words from the scale: `RmsNormBlockScaleGates_v1` once, then a batch of `RmsNormBlockElement_v1`."""
    return B.batch(RmsNormBlockElement, x, w, r, B.call(RmsNormBlockScaleGates, r), axes=(0, 0, None, None))


RmsNormBlockApply = CompositeDefinition("RmsNormBlockApply", 1, ("width",),
                                        lambda S: ((("x", Array(S.width, BF16)), ("weight", Array(S.width, BF16)), ("scale", F32)), Array(S.width, BF16)),
                                        _block_apply, doc=_block_apply.__doc__, conformance="exact-model-tested")


def _block_scale(B, S, x, eps):
    """The row's scale: register k of every thread one row of a batch of `RmsNormRegisterSquares_v1` (k = 0, 1) or
    `RmsNormRegisterSquareAccumulate_v1` (+0 where masked, in every thread or in some), each warp's xor butterfly and the warp sums' as halving trees,
    then `RmsNormBlockScale_v1`."""
    threads = WARP * S.warps
    live = _live_registers(S.width, S.block, S.warps)
    regs = _layout(S.block, threads)
    step = regs[1][0] - regs[0][0]

    def register(k: int) -> Coll:
        return Coll(Array(threads, BF16), strided_view(x, 16 * regs[0][k], 16, 16 * step, 1, 16 * threads))

    s = B.batch(RmsNormRegisterSquares, register(0), register(1), axes=(0, 0))
    plus0 = None
    for k in range(2, len(live)):
        if live[k]:
            s = B.batch(RmsNormRegisterSquareAccumulate, register(k), s, axes=(0, 0))
        elif live[k] is None:
            plus0 = plus0 or B.call(boolean_version(const(16, 0)))
            words = [x[regs[t][k]].refs if regs[t][k] < S.width else plus0.refs for t in range(threads)]
            s = B.batch(RmsNormRegisterSquareAccumulate, Coll(Array(threads, BF16), concat(words)), s, axes=(0, 0))
        else:
            plus0 = plus0 or B.call(boolean_version(const(16, 0)))
            s = B.batch(RmsNormRegisterSquareAccumulate, plus0, s, axes=(None, 0))
    add = bit_ops(B).add
    warps = [_halving_tree([s[t] for t in range(WARP * g, WARP * (g + 1))], add) for g in range(S.warps)]
    return B.call(bind(RmsNormBlockScale, width=S.width), _halving_tree(warps, add), eps)


def _halving_tree(vals: list, op):
    """``op`` over a power-of-two count as lane 0 of an xor butterfly takes it: slot t < h becomes op(v[t], v[t + h])."""
    while len(vals) > 1:
        h = len(vals) // 2
        vals = [op(vals[t], vals[t + h]) for t in range(h)]
    return vals[0]


# --- the operation ------------------------------------------------------------------------------------------------------------------

def _signature(S):
    routine, _unit = _check(S)
    row = Array(S.width, BF16)
    ins = (("x", row), ("weight", row), ("eps", F32))
    if routine == "aten":
        return ins, Tuple(row, row, F32)
    if S.residual is None:
        return ins, row
    return ins + (("residual", row),), Tuple(row, row)


def _scale(B, S, x, eps, residual=None) -> tuple[Coll | None, Coll | None, Coll]:
    """(the normed row, its decodes, the scale): `RmsNormLanes_v1`, `RmsNormWarps_v1` of their partials, `RmsNormVariance_v1`
    with eps; CUDA's scale is rsqrt.approx of it, the chunked Triton kernel's ``div.full(1, sqrt.approx.ftz(.))`` as its two MUFU
    pieces and their product. A Triton block kernel's is `_block_scale`, with no row or decodes."""
    routine, _unit = _check(S)
    if routine == "aten":
        return None, None, B.call(MU.RsqrtApprox, B.call(bind(RmsNormMeanSquare, width=S.width, block=S.block), x, eps))
    if routine == "block":
        return None, None, _block_scale(B, S, x, eps)
    lanes = bind(RmsNormLanes, width=S.width, routine=S.routine, block=S.block, warps=S.warps, residual=S.residual)
    out = B.call(lanes, x) if residual is None else B.call(lanes, x, residual)
    T = _threads(S)
    partials, decodes, row = (out[0], out[1], x) if routine == "triton" else (out[2], out[1], out[0])
    sums = B.call(bind(RmsNormWarps, threads=T, shuffle="down" if routine == "cuda" else "xor"), partials)
    var = B.call(bind(RmsNormVariance, width=S.width, warps=-(-T // WARP), routine=routine), sums, eps)
    if routine == "cuda":
        return row, decodes, B.call(MU.RsqrtApprox, var)
    rms = B.call(MU.MufuSqrtFtz, var)
    return row, decodes, B.call(EW.F32Mul, B.call(MU.DivFullScaleA, _Consts(B)(_f32(1.0)), rms), B.call(MU.DivFullRcp, rms))


def _body(B, S, x, w, eps, residual=None):
    """The row's scale (`_scale`), then `RmsNormRow_v1` over the row and the decodes its lanes returned; a Triton block
    kernel's `RmsNormBlockApply_v1` of the row; under "aten", `RmsNormNormed_v1` and (y, normed, rstd)."""
    row, decodes, scale = _scale(B, S, x, eps, residual)
    if S.routine == "aten":
        out = B.call(bind(RmsNormNormed, width=S.width), x, w, scale)
        return tuple_of(out[0], out[1], scale)
    if row is None:
        return B.call(bind(RmsNormBlockApply, width=S.width), x, w, scale)
    y = _output_row_call(B, ROUTINES[S.routine][0], S.width, row, decodes, scale, w)
    return y if residual is None else tuple_of(y, row)


# --- torch's eager chain ("aten") ----------------------------------------------------------------------------------------------

def _aten_lanes(S) -> int:
    if not isinstance(S.width, int) or S.width < ATEN_WIDTH or S.width % 4:
        raise ValueError(f"RmsNorm: aten's width {S.width} is whole float4s from {ATEN_WIDTH}")
    if not isinstance(S.block, int) or not 1 <= S.block <= WARP or S.block & (S.block - 1) or S.warps is not None:
        raise ValueError(f"RmsNorm: aten's block is its lanes, a power of two up to {WARP}, and warps None, not "
                         f"block={S.block}, warps={S.warps}")
    return S.block


def _mean_square(C, x, eps, lanes: int):
    x32 = [fp.bf16_to_f32(v) for v in x]
    s = row_sum(C, [fp.f32_mul(C, a, a, nan_word=fp.F32_NAN_PTX) for a in x32], lanes)
    mean = fp.f32_mul(C, s, fp.f32_const(int((np.float32(1) / np.float32(len(x))).view(np.uint32))), nan_word=fp.F32_NAN_PTX)
    return fp.f32_add(C, mean, list(eps), nan_word=fp.F32_NAN_PTX)


def _mean_square_signature(S):
    _aten_lanes(type("S", (), {"width": S.width, "block": S.block, "warps": None}))
    return (("x", Array(S.width, BF16)), ("eps", F32)), F32


RmsNormMeanSquare = EW.specialized(
    "RmsNormMeanSquare", 1, ("width", "block"),
    lambda S: lambda C, *e: [_mean_square(C, e[:S.width], e[S.width], S.block)], _mean_square_signature,
    doc="RN(RN(sum RN(f32(x)^2) * RN(1 / width)) + eps), the sum in Reduce.cuh's float4 order at block lanes; NaN 0x7FFFFFFF")


def _normed(C, x, weight, rstd):
    normed = [fp.f32_to_bf16(C, fp.f32_mul(C, fp.bf16_to_f32(v), rstd, nan_word=fp.F32_NAN_PTX), W.BF16_NAN_F2FP) for v in x]
    y = [fp.f32_to_bf16(C, fp.f32_mul(C, fp.bf16_to_f32(a), fp.bf16_to_f32(b), nan_word=fp.F32_NAN_PTX), W.BF16_NAN_F2FP)
         for a, b in zip(weight, normed, strict=True)]
    return y + normed


def _normed_signature(S):
    row = Array(S.width, BF16)
    return (("x", row), ("weight", row), ("rstd", F32)), Tuple(row, row)


RmsNormNormed = EW.specialized(
    "RmsNormNormed", 1, ("width",),
    lambda S: lambda C, *e: _normed(C, e[:S.width], e[S.width:2 * S.width], e[2 * S.width]), _normed_signature,
    doc="(y, normed): normed = bf16(RN(f32(x) * rstd)), y = bf16(RN(f32(weight) * f32(normed))); NaN 0x7FFF")


def _scale_signature(S):
    _check(S)
    row = Array(S.width, BF16)
    return (("x", row), ("eps", F32)) + ((("residual", row),) if S.residual == "add" else ()), F32


def _scale_body(B, S, x, eps, residual=None):
    """`RmsNorm_v1` cut at its scale, the one word every output reads (`RmsNormApply_v1` and `RmsNormBlockApply_v1` take it)."""
    return _scale(B, S, x, eps, residual)[2]


RmsNormScale = CompositeDefinition("RmsNormScale", 1, ("width", "routine", "block", "warps", "residual"), _scale_signature,
                                   _scale_body, doc=_scale_body.__doc__, conformance="exact-model-tested")


RmsNorm = CompositeDefinition("RmsNorm", 1, ("width", "routine", "block", "warps", "residual"), _signature, _body, doc=_body.__doc__,
                              conformance="exact-model-tested")

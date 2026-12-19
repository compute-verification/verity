"""RMSNorm of one bf16 row, optionally after a residual add: ``y = bf16((x * rsqrt(mean(x^2) + eps)) * w)``.

    RmsNorm_v1{N, REDUCTION, BLOCK, RESIDUAL}
        RESIDUAL "none": (x: N bf16, w: N bf16, eps: f32) -> y: N bf16
        RESIDUAL "add":  (x: N bf16, w: N bf16, eps: f32, residual: N bf16) -> (y: N bf16, residual': N bf16),
                         residual' = bf16(x + residual) the row normed

``REDUCTION`` is the kernel's order of the sum of squares and of its epilogue (`REDUCTIONS`); ``BLOCK`` its launch's block,
threads for CUDA (`launch_block` binds it), the column block for Triton (1024). The pieces are Calls a served Program can
hold: one lane per thread (its squares, and each element's decode for the output, so no element is decoded twice), the
warps' shuffles, the warp sums with ``eps``, the MUFU, then the output row. The reference is `rmsnorm_reference`.
"""
from __future__ import annotations

from functools import cache
from typing import Callable

from verity.circuits import boolean as BL
from verity.circuits.boolean import trace as TR
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.evaluation import evaluate
from verity.circuits.ops import fp32 as W
from verity.circuits.ops import mufu as MW
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import mufu as MU
from verity.circuits.refs import Coll, Explicit, array_of, coll_concat, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from op_circuits.registry.traced_parts import replay, split

__all__ = ["REDUCTIONS", "RmsNorm", "launch_block"]

BIT = BL.BIT
F32 = Array(32, BIT)
BF16 = Array(16, BIT)

#: lanes per warp, elements per CUDA vector, columns per Triton thread, Triton threads per column block
WARP, VECTOR, TRITON_COLUMNS, TRITON_THREADS = 32, 8, 8, 128
#: CUDA's largest block, its block from SMALL_FROM_TOKENS tokens on; Triton's column block
LARGE_BLOCK, SMALL_BLOCK, SMALL_FROM_TOKENS, TRITON_BLOCK = 1024, 256, 256, 1024

#: REDUCTION -> (the routine of its shared pieces, the elements a thread's step reads, the residual choices)
REDUCTIONS = {
    "cuda_scalar": ("cuda", 1, ("none", "add")),
    "cuda_vector": ("cuda", VECTOR, ("none", "add")),
    "triton": ("triton", TRITON_COLUMNS, ("none",)),
}


def launch_block(reduction: str, tokens: int, n: int, residual: str) -> int:
    """The launch's ``BLOCK`` for ``tokens`` rows of ``n`` columns: vLLM's CUDA kernels take min(their work items, 1024), the
    vector kernels 256 from 256 tokens on (a work item: an element, or without residual a vector of 8); Triton its 1024."""
    if reduction == "triton":
        return TRITON_BLOCK
    if reduction == "cuda_scalar":
        return min(n, LARGE_BLOCK)
    if tokens < 1 or n < VECTOR or n % VECTOR:
        raise ValueError(f"RmsNorm: a vector launch has tokens >= 1 and N a multiple of {VECTOR} (tokens={tokens}, N={n})")
    return min(n if residual == "add" else n // VECTOR, LARGE_BLOCK if tokens < SMALL_FROM_TOKENS else SMALL_BLOCK)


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
    if S.ROUTINE not in ("cuda", "triton"):
        raise ValueError(f"RmsNorm: no routine {S.ROUTINE!r} (routines: cuda, triton)")
    return S.ROUTINE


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
    "RmsNormScaleGates", ("ROUTINE",), lambda S: ((("scale", F32),), _bits(_scale_bits(_routine(S)))),
    lambda S: _output_parts(S.ROUTINE)[0], "The gates of an output word that read only the scale, once per row.")


def _output_signature(S):
    r = _routine(S)
    element = (("element", BF16), ("element_decode", _bits(_decode_bits(r))))
    scale = (("scale", F32), ("scale_decode", _bits(_scale_bits(r))))
    return (element + scale if r == "cuda" else scale + element) + (("weight", BF16),), BF16


RmsNormOutput = _traced("RmsNormOutput", ("ROUTINE",), _output_signature, lambda S: _output_parts(S.ROUTINE)[2],
                        "One output word from the element's decode and the scale's (`RmsNormScaleGates_v1`): the gates that "
                        "read the element or the weight.")


def _output_row_signature(S):
    params, ret = _output_signature(S)
    row = {"element", "element_decode", "weight"}
    return tuple((n, Array(S.N, t) if n in row else t) for n, t in params), Array(S.N, ret)


def _output_row(B, S, *ports):
    """`RmsNormOutput_v1` of every element of the row."""
    names = [n for n, _ in _output_signature(S)[0]]
    axes = tuple(0 if n in ("element", "element_decode", "weight") else None for n in names)
    return B.batch(bind(RmsNormOutput, ROUTINE=S.ROUTINE), *ports, axes=axes)


RmsNormOutputRow = CompositeDefinition("RmsNormOutputRow", 1, ("N", "ROUTINE"), _output_row_signature, _output_row,
                                       doc=_output_row.__doc__, conformance="exact-model-tested")


def _output_row_call(B, routine: str, n: int, row: Coll, decodes: Coll, scale: Coll, w: Coll) -> Coll:
    gates = B.call(bind(RmsNormScaleGates, ROUTINE=routine), scale)
    d = bind(RmsNormOutputRow, N=n, ROUTINE=routine)
    if routine == "cuda":
        return B.call(d, row, decodes, scale, gates, w)
    return B.call(d, scale, gates, row, decodes, w)


# --- the squares, each returning its element's decode ----------------------------------------------------------------------------

def _square(C, z):
    zf = fp.bf16_to_f32(z)
    return [fp.f32_mul(C, zf, zf, ir_nan=True), replay(_output_parts("cuda")[1], C, z)]


def _square_accumulate(C, z, acc):
    zf = fp.bf16_to_f32(z)
    return [fp.f32_fma(C, zf, zf, acc), replay(_output_parts("cuda")[1], C, z)]


def _eight_squares(C, *x):
    xf = [fp.bf16_to_f32(v) for v in x]
    acc = fp.f32_fma(C, xf[0], xf[0], fp.f32_mul(C, xf[1], xf[1], ir_nan=True))
    for j in range(2, TRITON_COLUMNS):
        acc = fp.f32_fma(C, xf[j], xf[j], acc)
    return [acc] + [replay(_output_parts("triton")[1], C, v) for v in x]


def _square_return(S=None):
    return Tuple(F32, _bits(_decode_bits("cuda")))


def _eight_signature(S):
    return (("x", Array(TRITON_COLUMNS, BF16)),), Tuple(F32, Array(TRITON_COLUMNS, _bits(_decode_bits("triton"))))


RmsNormSquare = _traced("RmsNormSquare", (), lambda S: ((("z", BF16),), _square_return()),
                        lambda S: TR.trace(_square, [BF16], _square_return()),
                        "(f32(z) * f32(z), z's decode for the CUDA `RmsNormOutput_v1`): a thread's first square.")
RmsNormSquareAccumulate = _traced("RmsNormSquareAccumulate", (), lambda S: ((("z", BF16), ("acc", F32)), _square_return()),
                                  lambda S: TR.trace(_square_accumulate, [BF16, F32], _square_return()),
                                  "(fma(f32(z), f32(z), acc), z's decode for the CUDA `RmsNormOutput_v1`): a thread's next square.")
RmsNormEightSquares = _traced("RmsNormEightSquares", (), _eight_signature,
                              lambda S: TR.trace(_eight_squares, [Array(TRITON_COLUMNS, BF16)], _eight_signature(S)[1]),
                              "One Triton thread's 8 columns: x1 * x1, then fma of x0, x2, ..., x7, and each column's decode "
                              "for the Triton `RmsNormOutput_v1`.")


# --- one CUDA thread --------------------------------------------------------------------------------------------------------------

#: a CUDA thread's sum: "chain" one fma chain from its first square; "pairs" each vector's four adjacent pair sums added left to
#: right, the vectors added in visit order
SUMS = ("chain", "pairs")


def _lane_signature(S):
    if S.SUM not in SUMS or S.RESIDUAL not in ("none", "add") or (S.SUM, S.RESIDUAL) == ("pairs", "none"):
        raise ValueError(f"RmsNormLane: no lane SUM={S.SUM!r}, RESIDUAL={S.RESIDUAL!r}")
    if S.J < 1 or S.SUM == "pairs" and S.J % VECTOR:
        raise ValueError(f"RmsNormLane: J={S.J} elements (pairs: a multiple of {VECTOR})")
    row, dec = Array(S.J, BF16), Array(S.J, _bits(_decode_bits("cuda")))
    if S.RESIDUAL == "none":
        return (("x", row),), Tuple(dec, F32)
    return (("x", row), ("residual", row)), Tuple(row, dec, F32)


def _lane(B, S, x, residual=None):
    """One CUDA thread's J elements: under RESIDUAL "add" first r = bf16(x + residual) each; then its sum of squares (`SUMS`) and
    each element's decode. Returns ([r,] decodes, partial)."""
    r = x if residual is None else B.batch(EW.Bf16AddF2fp, x, residual, axes=(0, 0))
    dec, acc = [], None
    if S.SUM == "chain":
        for z in r:
            sq = B.call(RmsNormSquare, z) if acc is None else B.call(RmsNormSquareAccumulate, z, acc)
            acc, dec = sq[0], dec + [sq[1]]
    else:
        for v in range(S.J // VECTOR):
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


RmsNormLane = CompositeDefinition("RmsNormLane", 1, ("J", "SUM", "RESIDUAL"), _lane_signature, _lane, doc=_lane.__doc__,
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
    if S.REDUCTION not in REDUCTIONS:
        raise ValueError(f"RmsNorm: no reduction {S.REDUCTION!r} (reductions: {sorted(REDUCTIONS)})")
    routine, unit, residuals = REDUCTIONS[S.REDUCTION]
    if S.RESIDUAL not in residuals:
        raise ValueError(f"RmsNorm: {S.REDUCTION} takes RESIDUAL in {residuals}, not {S.RESIDUAL!r}")
    if S.N < unit or S.N % unit:
        raise ValueError(f"RmsNorm: {S.REDUCTION} reads N in whole steps of {unit} (N={S.N})")
    if routine == "triton" and S.BLOCK != TRITON_BLOCK:
        raise ValueError(f"RmsNorm: triton's column block is {TRITON_BLOCK}, not {S.BLOCK}")
    if routine == "cuda" and not 1 <= S.BLOCK <= LARGE_BLOCK:
        raise ValueError(f"RmsNorm: a CUDA block has 1 to {LARGE_BLOCK} threads, not {S.BLOCK}")
    return routine, unit


def _threads(S) -> int:
    """The threads holding a partial."""
    if S.REDUCTION == "triton":
        return S.N // TRITON_COLUMNS
    return min(S.N // REDUCTIONS[S.REDUCTION][1], S.BLOCK)


def _lanes_signature(S):
    routine, _unit = _check(S)
    row = Array(S.N, BF16)
    ins = (("x", row),) if S.RESIDUAL == "none" else (("x", row), ("residual", row))
    dec = Array(S.N, _bits(_decode_bits(routine)))
    if routine == "triton":
        return ins, Tuple(Array(_threads(S), F32), dec)
    return ins, Tuple(row, dec, Array(_threads(S), F32))


def _lanes(B, S, x, residual=None):
    """Every thread's partial and every element's decode: CUDA's (row, decodes, partials), the row r = bf16(x + residual) under
    RESIDUAL "add" and x without, one batch of `RmsNormLane_v1` per run of threads holding as many items; Triton's (partials,
    decodes), one batch of `RmsNormEightSquares_v1`."""
    if S.REDUCTION == "triton":
        n = S.N // TRITON_COLUMNS
        out = B.batch(RmsNormEightSquares, x.reshape(Array(n, Array(TRITON_COLUMNS, BF16))), axes=(0,))
        return tuple_of(array_of([out[t][0] for t in range(n)]),
                        array_of([out[t][1][j] for t in range(n) for j in range(TRITON_COLUMNS)]))
    unit = REDUCTIONS[S.REDUCTION][1]
    sum_ = "pairs" if unit == VECTOR and S.RESIDUAL == "add" else "chain"
    T = _threads(S)
    row: dict[int, Coll] = {}
    dec: dict[int, Coll] = {}
    partials: list[Coll] = []
    for t0, t1, J in _thread_runs(S.N // unit, S.BLOCK):
        M = t1 - t0
        els = [unit * (t0 + m + k * T) + j for m in range(M) for k in range(J) for j in range(unit)]
        shape = Array(M, Array(unit * J, BF16))
        lane = bind(RmsNormLane, J=unit * J, SUM=sum_, RESIDUAL=S.RESIDUAL)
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
    return tuple_of(array_of([row[e] for e in range(S.N)]), array_of([dec[e] for e in range(S.N)]), array_of(partials))


RmsNormLanes = CompositeDefinition("RmsNormLanes", 1, ("N", "REDUCTION", "BLOCK", "RESIDUAL"), _lanes_signature, _lanes,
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
    if S.SHUFFLE not in SHUFFLES or not 1 <= S.L <= WARP:
        raise ValueError(f"RmsNormWarp: SHUFFLE in {SHUFFLES} over 1 to {WARP} lanes (SHUFFLE={S.SHUFFLE!r}, L={S.L})")
    return (("partials", Array(S.L, F32)),), F32


def _warp(B, S, p):
    """Lane 0's sum of the L partials after the warp's shuffles (`SHUFFLES`)."""
    if S.SHUFFLE == "down":
        lanes = {i: p[i] for i in range(S.L)}
        for off in (1, 2, 4, 8, 16):
            lanes = {i: (B.call(EW.F32Add, v, lanes[i + off]) if i + off in lanes else v)
                     for i, v in lanes.items() if i % (2 * off) == 0}
        return lanes[0]
    masks = (16, 8, 4, 2, 1)
    memo: dict[tuple[int, int], Coll | None] = {}

    def lane(k: int, i: int) -> Coll | None:
        if k == 0:
            return p[i] if i < S.L else None
        if (k, i) not in memo:
            memo[(k, i)] = _add0(B, lane(k - 1, i), lane(k - 1, i ^ masks[k - 1]))
        return memo[(k, i)]

    return lane(len(masks), 0)


RmsNormWarp = CompositeDefinition("RmsNormWarp", 1, ("L", "SHUFFLE"), _warp_signature, _warp, doc=_warp.__doc__,
                                  conformance="exact-model-tested")


def _warps(B, S, p):
    """Each warp's `RmsNormWarp_v1` of the T partials, 32 a warp, the last warp possibly partial."""
    full, rest = divmod(S.T, WARP)
    sums: list[Coll] = []
    if full:
        out = B.batch(bind(RmsNormWarp, L=WARP, SHUFFLE=S.SHUFFLE), p[:WARP * full].reshape(Array(full, Array(WARP, F32))), axes=(0,))
        sums += [out[i] for i in range(full)]
    if rest:
        sums.append(B.call(bind(RmsNormWarp, L=rest, SHUFFLE=S.SHUFFLE), p[WARP * full:]))
    return array_of(sums)


RmsNormWarps = CompositeDefinition("RmsNormWarps", 1, ("T", "SHUFFLE"),
                                   lambda S: ((("partials", Array(S.T, F32)),), Array(-(-S.T // WARP), F32)), _warps,
                                   doc=_warps.__doc__, conformance="exact-model-tested")


# --- the warp sums with eps ------------------------------------------------------------------------------------------------------

def _rcp_n(N: int) -> int:
    (v,) = evaluate(MW.DivFullRcp, _f32(float(N)))
    return int(v)


def _eps_cuda(S):
    n = fp.f32_const(_f32(float(S.N)))
    return TR.trace(lambda C, v, e: fp.f32_add(C, fp.f32_div(C, v, n, ir_nan=True), e, ir_nan=True), [F32, F32], F32)


def _eps_triton(S):
    r = fp.f32_const(_rcp_n(S.N))
    return TR.trace(lambda C, t, e: fp.f32_fma(C, r, t, e), [F32, F32], F32)


def _eps_signature(S):
    _routine(S)
    return (("total", F32), ("eps", F32)), F32


RmsNormEps = _traced("RmsNormEps", ("N", "ROUTINE"), _eps_signature,
                     lambda S: (_eps_cuda if S.ROUTINE == "cuda" else _eps_triton)(S),
                     "The mean plus eps on bits, N folded: CUDA's div.rn(total, N) + eps, Triton's fma(rcp(N), total, eps).")


def _variance(B, S, s, eps):
    """``mean(x^2) + eps`` from the warp sums: CUDA's added in order from warp 0 (cub's ApplyWarpAggregates); Triton's
    ``(w0 + w2) + (w1 + w3)`` per column block (idle warps +0), the blocks added in order; then `RmsNormEps_v1`."""
    if _routine(S) == "cuda":
        total = s[0]
        for i in range(1, S.NW):
            total = B.call(EW.F32Add, total, s[i])
    else:
        warps, total = TRITON_THREADS // WARP, None
        for c0 in range(0, S.NW, warps):
            w = [s[c0 + i] if c0 + i < S.NW else None for i in range(warps)]
            total = _add0(B, total, _add0(B, _add0(B, w[0], w[2]), _add0(B, w[1], w[3])))
    return B.call(bind(RmsNormEps, N=S.N, ROUTINE=S.ROUTINE), total, eps)


RmsNormVariance = CompositeDefinition("RmsNormVariance", 1, ("N", "NW", "ROUTINE"),
                                      lambda S: ((("warps", Array(S.NW, F32)), ("eps", F32)), F32), _variance,
                                      doc=_variance.__doc__, conformance="exact-model-tested")


# --- the operation ------------------------------------------------------------------------------------------------------------------

def _signature(S):
    _check(S)
    row = Array(S.N, BF16)
    ins = (("x", row), ("w", row), ("eps", F32))
    if S.RESIDUAL == "none":
        return ins, row
    return ins + (("residual", row),), Tuple(row, row)


def _body(B, S, x, w, eps, residual=None):
    """`RmsNormLanes_v1`, `RmsNormWarps_v1` of their partials, `RmsNormVariance_v1` with eps; CUDA's scale is rsqrt.approx of it,
    Triton's ``div.full(1, sqrt.approx.ftz(.))`` as its two MUFU pieces and their product; then `RmsNormOutputRow_v1`."""
    routine, _unit = _check(S)
    lanes = bind(RmsNormLanes, N=S.N, REDUCTION=S.REDUCTION, BLOCK=S.BLOCK, RESIDUAL=S.RESIDUAL)
    out = B.call(lanes, x) if residual is None else B.call(lanes, x, residual)
    T = _threads(S)
    nw = -(-T // WARP)
    partials, decodes = (out[0], out[1]) if routine == "triton" else (out[2], out[1])
    sums = B.call(bind(RmsNormWarps, T=T, SHUFFLE="down" if routine == "cuda" else "xor"), partials)
    var = B.call(bind(RmsNormVariance, N=S.N, NW=nw, ROUTINE=routine), sums, eps)
    if routine == "cuda":
        scale = B.call(MU.RsqrtApprox, var)
        y = _output_row_call(B, routine, S.N, out[0], decodes, scale, w)
        return y if residual is None else tuple_of(y, out[0])
    rms = B.call(MU.MufuSqrtFtz, var)
    inv = B.call(EW.F32Mul, B.call(MU.DivFullScaleA, _Consts(B)(_f32(1.0)), rms), B.call(MU.DivFullRcp, rms))
    return _output_row_call(B, routine, S.N, x, decodes, inv, w)


RmsNorm = CompositeDefinition("RmsNorm", 1, ("N", "REDUCTION", "BLOCK", "RESIDUAL"), _signature, _body, doc=_body.__doc__,
                              conformance="exact-model-tested")

"""The linear ``y = x @ W^T (+ b)`` of one activation row against W's N rows, as the hardware's GEMM routines compute it.

    MatrixMultiply_v1{K, N, B, DOT, SCHEDULE, OUT, BIAS}
        (x: Array<K, E>, w: Array<N, Array<K, E>>[, b: Array<N, BF16>]) -> Array<N, OUT>
        B an int:   every port gains a leading axis of B members, each member its own GEMM (a batched matmul)

``E`` is DOT's operand word (bf16, or f32 for a TF32 step); under ``("lanes", ...)`` DOT is None and E is bf16. ``OUT`` is "f32"
(the accumulator) or "bf16" (rounded once, `F2fpBf16`); ``BIAS`` adds b in bf16 after it. ``SCHEDULE`` is the routine:

    "tile"                                  one DOT chain from +0 over K per W row; K past whole steps pads x and each row
                                            with +0 words at the back
    ("splitk", S, WORKSPACE)                S contiguous chunks (`split_bounds`), one chain each, then the partials meet by
    ("splitk", S, WORKSPACE, ALIGN, TILE_K)  WORKSPACE: "f32" (an ordered f32 sum), "bf16" (each partial rounded to bf16 and
                                            widened first) or "none" (each chunk added to the previous chunk's bf16 output and
                                            rounded); with ALIGN, `aligned_bounds`' chunks, each taken residue tile first
                                            (`residue_first`)
    ("lanes", LANES, VEC, MATH)             LANES f32 chains over k as `lane_order` deals it, each step one FFMA (MATH "fma") or
                                            an FMUL then an FADD ("mul_add"), each warp's butterfly (below 32 lanes, one of
                                            LANES), the warp sums in order from +0
    ("cluster", S, TILE_K, WARPS)           S ranks take K's tiles of TILE_K round robin, WARPS warps each the k16 blocks
                                            round robin, one DOT chain per (rank, warp); the warps' then the ranks' sums in
                                            order from +0

Where DOT has a cut at x's own gates (`SHARED_STEPS`) and K is whole steps, each step runs over every W row at once and x's
own gates once (`MatrixMultiplyStepShared_v1{STEP}` beside `MatrixMultiplyStep_v1{STEP}`, and the `MatrixMultiplyFirstStep`
pair from the +0 accumulator); otherwise each row is one `MatrixMultiplyRow_v1`. `CreditedLinearInput_v1` and
`CreditedLinearOutput_v1` are the two ends of a linear whose product PoUW credits. The reference is `gemm_reference`;
`launch_statics` binds the statics from a launch.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Mapping

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import const_bits
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import prims as P
from verity.circuits.ops.boolean import cast as BCAST
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.scalar import U32Hi16
from verity.circuits.refs import Coll, array_of, broadcast, concat, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

__all__ = ["CreditedLinearInput", "CreditedLinearOutput", "MatrixMultiply", "MatrixMultiplyFirstStep",
           "MatrixMultiplyFirstStepShared", "MatrixMultiplyRow", "MatrixMultiplyStep", "MatrixMultiplyStepShared", "SHARED_STEPS",
           "WARP", "aligned_bounds", "lane_order", "launch_statics", "residue_first", "split_bounds"]

BF16, F32 = Array(16, BL.BIT), Array(32, BL.BIT)
WARP = 32
WORKSPACES = ("f32", "bf16", "none")
MATHS = ("fma", "mul_add")


# --- the chain step, cut at x's own gates ----------------------------------------------------------------------------------

def _scalar_step(math: str):
    if math == "fma":
        return lambda C, acc, x, w: fp.f32_fma(C, fp.bf16_to_f32(x), fp.bf16_to_f32(w), acc)
    return lambda C, acc, x, w: fp.f32_add(C, acc, fp.f32_mul(C, fp.bf16_to_f32(x), fp.bf16_to_f32(w), ir_nan=True), ir_nan=True)


#: the k16 steps with a cut at x's own gates, by the builder that traces them
SHARED_STEPS = {d.id: d.build for d in (BG.HopperBF16WgmmaDot16, BG.HopperBF16WgmmaDot16V3)}


def _step_build(STEP):
    return _scalar_step(STEP) if isinstance(STEP, str) else SHARED_STEPS[STEP.id]


def _step_params(STEP):
    x = BF16 if isinstance(STEP, str) else Array(16, BF16)
    return (("acc", F32), ("x", x), ("w", x))


_ZERO = const_bits(0, 32)
MatrixMultiplyFirstStepShared, MatrixMultiplyFirstStep = EW.shared_specialized(
    ("MatrixMultiplyFirstStepShared", "MatrixMultiplyFirstStep"), 1, ("STEP",),
    lambda S: (lambda C, *els: _step_build(S.STEP)(C, _ZERO, *els)), lambda S: (_step_params(S.STEP)[1:], F32), 0,
    ("the gates of the chain's first step, from acc = +0, that read only x, once per x",
     "the chain's first step from acc = +0, from x's own gates"))
MatrixMultiplyStepShared, MatrixMultiplyStep = EW.shared_specialized(
    ("MatrixMultiplyStepShared", "MatrixMultiplyStep"), 1, ("STEP",), lambda S: _step_build(S.STEP),
    lambda S: (_step_params(S.STEP), F32), 1,
    ("the gates of a chain step that read only x, once per x", "a chain step, from x's own gates"))


def _step(B, STEP, acc, x, w):
    """One step over every W row: ``w`` and ``acc`` (None: the chain's first) hold one member per row, x and its gates shared."""
    if acc is None:
        xd = B.call(bind(MatrixMultiplyFirstStepShared, STEP=STEP), x)
        return B.batch(bind(MatrixMultiplyFirstStep, STEP=STEP), x, w, xd, axes=(None, 0, None))
    xd = B.call(bind(MatrixMultiplyStepShared, STEP=STEP), x)
    return B.batch(bind(MatrixMultiplyStep, STEP=STEP), acc, x, w, xd, axes=(0, None, 0, None))


# --- chunks of K ---------------------------------------------------------------------------------------------------------

def split_bounds(K: int, S: int) -> list[tuple[int, int]]:
    """cuBLAS 12's contiguous split-K chunks: ceil(K / S) rounded up to 64, then the remainder; where that is not S chunks,
    the k16 blocks dealt evenly."""
    if K <= 0 or K % 16:
        raise ValueError(f"MatrixMultiply: split-K needs K a positive multiple of 16 (K={K})")
    blocks = K // 16
    if not 1 < S <= blocks:
        raise ValueError(f"MatrixMultiply: split-K needs 2 <= S <= K/16 (S={S}, K={K})")
    chunk = ((K + S - 1) // S + 63) // 64 * 64
    bounds = list(range(0, K, chunk)) + [K]
    if len(bounds) != S + 1:
        bounds = [16 * (z * blocks // S) for z in range(S)] + [K]
    return list(zip(bounds, bounds[1:]))


def aligned_bounds(K: int, S: int, align: int) -> list[tuple[int, int]]:
    """cuBLAS 13's grid.z chunks: ceil(K / S) rounded up to ``align``, then the remainder; refuses statics that do not make S."""
    if K <= 0 or align <= 0 or S < 2:
        raise ValueError(f"MatrixMultiply: aligned split-K needs K, ALIGN positive and S >= 2 (K={K}, S={S}, ALIGN={align})")
    chunk = -(-(-(-K // S)) // align) * align
    bounds = list(range(0, K, chunk)) + [K]
    if len(bounds) != S + 1:
        raise ValueError(f"MatrixMultiply: K={K} at ALIGN={align} does not make S={S} chunks")
    return list(zip(bounds, bounds[1:]))


def residue_first(lo: int, hi: int, tile_k: int) -> tuple[int, int]:
    """The chunk [lo, hi) as predicated k-tiles take it: (r, z), its first r = (hi - lo) mod ``tile_k`` words, then z +0 words to
    a whole tile, then the rest in whole tiles."""
    if tile_k <= 0 or tile_k % 16:
        raise ValueError(f"MatrixMultiply: TILE_K={tile_k} is not whole k16 steps")
    r = (hi - lo) % tile_k
    return r, (tile_k - r) % tile_k


def lane_order(K: int, LANES: int, VEC: int) -> list[list[int]]:
    """Each lane's k in its order: K's whole tiles of VEC LANES at k = VEC LANES i + VEC t + v (i, then v); then likewise at width
    VEC/2 on what is left; then rounds of LANES, one k per lane, the last on the lanes below what remains."""
    lanes: list[list[int]] = [[] for _ in range(LANES)]
    k0 = 0
    for width in (VEC, VEC // 2):
        tiles = (K - k0) // (width * LANES) if width else 0
        for t, ks in enumerate(lanes):
            ks += [k0 + width * (LANES * i + t) + v for i in range(tiles) for v in range(width)]
        k0 += tiles * width * LANES
    for t, ks in enumerate(lanes):
        ks += range(k0 + t, K, LANES)
    return lanes


# --- statics -------------------------------------------------------------------------------------------------------------

def _kind(SCHEDULE) -> str:
    return SCHEDULE if isinstance(SCHEDULE, str) else SCHEDULE[0]


def _operand(DOT):
    """DOT's x operand type, Array<k, E>."""
    return (bind(DOT) if isinstance(DOT, CompositeDefinition) else DOT).signature()[0][1][1]


def _step_width(DOT) -> int:
    return _operand(DOT).n


def _element(DOT):
    return _operand(DOT).elem if DOT is not None else BF16


def _shared(S) -> bool:
    return S.DOT is not None and S.DOT.id in SHARED_STEPS and S.K % 16 == 0


def _refuse(b: dict) -> str | None:
    if not {"K", "N", "DOT", "SCHEDULE", "OUT", "BIAS"} <= b.keys():
        return None
    S = SimpleNamespace(**{"B": None, **b})
    kind = _kind(S.SCHEDULE)
    if S.OUT not in ("f32", "bf16"):
        return f"OUT={S.OUT!r}: f32 or bf16"
    if S.BIAS and S.OUT != "bf16":
        return "BIAS: the bias is added in bf16, after the bf16 rounding"
    if S.K <= 0 or S.N <= 0 or (S.B is not None and S.B <= 0):
        return f"K={S.K}, N={S.N}, B={S.B}: positive"
    if kind == "lanes":
        _, lanes, vec, math = S.SCHEDULE
        if S.DOT is not None or math not in MATHS:
            return f"SCHEDULE={S.SCHEDULE!r}: lanes take no DOT and MATH in {MATHS}"
        if not (lanes in (1, 2, 4, 8, 16) or (lanes > 0 and lanes % WARP == 0)) or vec <= 0 or S.K < lanes:
            return f"SCHEDULE={S.SCHEDULE!r}: LANES a power of two to 16 or whole warps, VEC positive, K >= LANES"
        return None
    if S.DOT is None:
        return f"SCHEDULE={S.SCHEDULE!r} needs a DOT step"
    if kind == "tile":
        return None
    if S.DOT.id not in SHARED_STEPS:
        return f"SCHEDULE={S.SCHEDULE!r} needs a k16 DOT with a shared cut ({sorted(SHARED_STEPS)})"
    try:
        if kind == "splitk":
            if S.SCHEDULE[2] not in WORKSPACES:
                return f"WORKSPACE={S.SCHEDULE[2]!r}: one of {WORKSPACES}"
            if S.SCHEDULE[2] != "f32" and S.OUT != "bf16":
                return f"WORKSPACE={S.SCHEDULE[2]!r} rounds to bf16: OUT bf16"
            if len(S.SCHEDULE) == 3:
                split_bounds(S.K, S.SCHEDULE[1])
            else:
                for lo, hi in aligned_bounds(S.K, S.SCHEDULE[1], S.SCHEDULE[3]):
                    residue_first(lo, hi, S.SCHEDULE[4])
            return None
        if kind == "cluster":
            _, s, tile_k, warps = S.SCHEDULE
            if not (tile_k % 16 == 0 and S.K % tile_k == 0 and warps > 0 and (tile_k // 16) % warps == 0
                    and 0 < s <= S.K // tile_k):
                return f"SCHEDULE={S.SCHEDULE!r}: K whole tiles of TILE_K, TILE_K whole k16 blocks per warp, 1 <= S <= tiles"
            return None
    except ValueError as e:
        return str(e)
    return f"SCHEDULE={S.SCHEDULE!r}: one of tile, splitk, lanes, cluster"


def _signature(S):
    why = _refuse(vars(S))
    if why:
        raise ValueError(f"MatrixMultiply: {why}")
    E = _element(S.DOT)
    out = F32 if S.OUT == "f32" else BF16
    ins = [("x", Array(S.K, E)), ("w", Array(S.N, Array(S.K, E)))] + ([("b", Array(S.N, BF16))] if S.BIAS else [])
    if S.B is not None:
        return tuple((n, Array(S.B, t)) for n, t in ins), Array(S.B, Array(S.N, out))
    return tuple(ins), Array(S.N, out)


# --- one row, stepped on its own -----------------------------------------------------------------------------------------

def _row_signature(S):
    E = _element(S.DOT)
    ins = (("x", Array(S.K, E)), ("w", Array(S.K, E))) + ((("b", BF16),) if S.BIAS else ())
    return ins, F32 if S.OUT == "f32" else BF16


def _row(B, S, x, w, b=None):
    """One output word: x and w padded with +0 words to whole steps at the back, the DOT chain from +0, then OUT's rounding and
    b's bf16 add."""
    k, E = _step_width(S.DOT), _element(S.DOT)
    pad = -S.K % k
    if pad:
        space, idx, leaf = B.call(BL.constant(0)).refs[0]
        zeros = broadcast(space, idx, leaf, E.n * pad)
        x, w = (Coll(Array(S.K + pad, E), concat([a.refs, zeros])) for a in (x, w))
    space, idx, leaf = B.call(BL.constant(0)).refs[0]
    acc = Coll(F32, broadcast(space, idx, leaf, 32))
    for s in range((S.K + pad) // k):
        acc = B.call(S.DOT, acc, x[k * s:k * s + k], w[k * s:k * s + k])
    if S.OUT == "f32":
        return acc
    y = B.call(BG.F2fpBf16, acc)
    return B.call(EW.Bf16Add, y, b) if S.BIAS else y


MatrixMultiplyRow = CompositeDefinition("MatrixMultiplyRow", 1, ("K", "DOT", "OUT", "BIAS"), _row_signature, _row,
                                        doc=_row.__doc__, conformance="exact-model-tested")


# --- the routines over every row -------------------------------------------------------------------------------------------

def _zero(B, rows: int) -> Coll:
    space, idx, leaf = B.call(BL.constant(0)).refs[0]
    return Coll(Array(rows, F32), broadcast(space, idx, leaf, 32 * rows))


def _add(B, a, b):
    return B.batch(EW.F32Add, a, b, axes=(0, 0))


def _chain(B, DOT, x, w, K: int, N: int):
    """The DOT chain from +0 over K of every W row, each step over the rows at once."""
    blocks = w.reshape(Array(N, Array(K // 16, Array(16, BF16))))
    acc = None
    for s in range(K // 16):
        acc = _step(B, DOT, acc, x[16 * s:16 * s + 16], blocks.take(1, s))
    return acc


def _chunks(B, S, x, w):
    """The split's chunks of x and of each W row, (k, x's chunk, W's), each laid out residue tile first under ALIGN."""
    if len(S.SCHEDULE) == 3:
        for lo, hi in split_bounds(S.K, S.SCHEDULE[1]):
            yield hi - lo, x[lo:hi], array_of([w[n][lo:hi] for n in range(S.N)])
        return
    _, s, _, align, tile_k = S.SCHEDULE
    leaf = None
    for lo, hi in aligned_bounds(S.K, s, align):
        r, z = residue_first(lo, hi, tile_k)
        if not z:
            yield hi - lo, x[lo:hi], array_of([w[n][lo:hi] for n in range(S.N)])
            continue
        leaf = leaf or B.call(BL.constant(0)).refs[0]
        zeros, k = broadcast(*leaf, 16 * z), hi - lo + z
        yield (k, Coll(Array(k, BF16), concat([x[lo:lo + r].refs, zeros, x[lo + r:hi].refs])),
               Coll(Array(S.N, Array(k, BF16)),
                    concat([p for n in range(S.N) for p in (w[n][lo:lo + r].refs, zeros, w[n][lo + r:hi].refs)])))


def _cast(B, y):
    return B.batch(BG.F2fpBf16, y, axes=(0,))


def _widen(B, y):
    return B.batch(BCAST.Bf16ToF32, y, axes=(0,))


def _splitk(B, S, x, w):
    """The chunks' chains, then the workspace's meeting; returns (y, whether y still takes OUT's rounding)."""
    workspace = S.SCHEDULE[2]
    if workspace == "none":
        out = None
        for k, xs, ws in _chunks(B, S, x, w):
            p = _chain(B, S.DOT, xs, ws, k, S.N)
            if out is not None:
                p = _add(B, p, _widen(B, out))
            out = _cast(B, p)
        return out, False
    parts = []
    for k, xs, ws in _chunks(B, S, x, w):
        p = _chain(B, S.DOT, xs, ws, k, S.N)
        parts.append(_widen(B, _cast(B, p)) if workspace == "bf16" else p)
    acc = parts[0]
    for p in parts[1:]:
        acc = _add(B, acc, p)
    return acc, True


def _ordered_sum(B, N: int, parts):
    out = _zero(B, N)
    for p in parts:
        out = _add(B, out, p)
    return out


def _lanes(B, S, x, w):
    _, lanes, vec, math = S.SCHEDULE
    sums = []
    chains = []
    for ks in lane_order(S.K, lanes, vec):
        acc = None
        for k in ks:
            acc = _step(B, math, acc, x[k], w.take(1, k))
        chains.append(acc)
    warp = min(lanes, WARP)
    for j in range(lanes // warp):
        vals = chains[warp * j:warp * (j + 1)]
        o = warp // 2
        while o:
            vals = [_add(B, vals[i], vals[i + o]) for i in range(o)]
            o //= 2
        sums.append(vals[0])
    return _ordered_sum(B, S.N, sums)


def _cluster(B, S, x, w):
    _, s, tile_k, warps = S.SCHEDULE
    tiles, blocks = S.K // tile_k, tile_k // 16
    wb = w.reshape(Array(S.N, Array(S.K // 16, Array(16, BF16))))
    ranks = []
    for z in range(s):
        parts = []
        for j in range(warps):
            acc = None
            for t in range(z, tiles, s):
                for ki in range(blocks // warps):
                    k0 = tile_k * t + 16 * (j + warps * ki)
                    acc = _step(B, S.DOT, acc, x[k0:k0 + 16], wb.take(1, k0 // 16))
            parts.append(acc)
        ranks.append(_ordered_sum(B, S.N, parts))
    return _ordered_sum(B, S.N, ranks)


def _accumulate(B, S, x, w):
    """The routine's words before OUT's rounding: (y, whether y still takes it)."""
    kind = _kind(S.SCHEDULE)
    if kind == "splitk":
        return _splitk(B, S, x, w)
    if kind == "lanes":
        return _lanes(B, S, x, w), True
    if kind == "cluster":
        return _cluster(B, S, x, w), True
    return _chain(B, S.DOT, x, w, S.K, S.N), True


def _body(B, S, x, w, b=None):
    """Per row `MatrixMultiplyRow_v1` where DOT has no shared cut or K is not whole steps; else the routine over every row at
    once, then OUT's rounding and b's bf16 add. With B, each member's f32 words, then the rounding and the add over all
    members."""
    if not _shared(S) and _kind(S.SCHEDULE) == "tile":
        row = bind(MatrixMultiplyRow, K=S.K, DOT=S.DOT, OUT=S.OUT, BIAS=S.BIAS)
        if S.B is not None:
            one = bind(MatrixMultiply, K=S.K, N=S.N, B=None, DOT=S.DOT, SCHEDULE=S.SCHEDULE, OUT=S.OUT, BIAS=S.BIAS)
            return B.batch(one, x, w, *([b] if S.BIAS else []), axes=(0,) * (3 if S.BIAS else 2))
        return B.batch(row, x, w, *([b] if S.BIAS else []), axes=(None, 0, 0)[:3 if S.BIAS else 2])
    if S.B is not None:
        kind = _kind(S.SCHEDULE)
        rounds = not (kind == "splitk" and S.SCHEDULE[2] != "f32")
        inner = "f32" if rounds else S.OUT
        one = bind(MatrixMultiply, K=S.K, N=S.N, B=None, DOT=S.DOT, SCHEDULE=S.SCHEDULE, OUT=inner, BIAS=False)
        y = B.batch(one, x, w, axes=(0, 0))
        flat = y.reshape(Array(S.B * S.N, F32 if inner == "f32" else BF16))
        if rounds and S.OUT == "bf16":
            flat = _cast(B, flat)
        if S.BIAS:
            flat = B.batch(EW.Bf16Add, flat, b.reshape(Array(S.B * S.N, BF16)), axes=(0, 0))
        return flat.reshape(Array(S.B, Array(S.N, F32 if S.OUT == "f32" else BF16)))
    y, rounds = _accumulate(B, S, x, w)
    if rounds and S.OUT == "bf16":
        y = _cast(B, y)
    return B.batch(EW.Bf16Add, y, b, axes=(0, 0)) if S.BIAS else y


MatrixMultiply = CompositeDefinition("MatrixMultiply", 1, ("K", "N", "B", "DOT", "SCHEDULE", "OUT", "BIAS"), _signature, _body,
                                     doc=_body.__doc__, conformance="exact-model-tested", refuse=_refuse)


# --- the launch rule -------------------------------------------------------------------------------------------------------

def launch_statics(route: Mapping[str, Any], *, K: int, N: int, DOT: Any = None, OUT: str = "bf16", BIAS: bool = False,
                   B: int | None = None) -> dict[str, Any]:
    """`MatrixMultiply_v1`'s statics for one launch: ``route`` is the kernel the library launched and its parameters, as the route
    tables and the cuteDSL dispatch name them: {"kernel": "nosplit"}, {"kernel": "splitk", "SPLIT_K", "partial": "f32" |
    "bf16"[, "align", "tile_k"]}, {"kernel": "serialk", "SPLIT_K"[, "align", "tile_k"]}, {"kernel": "gemv", "LANES"},
    {"kernel": "dotprod" | "skinny", "BS", "VEC"[, "FMA"]} or {"kernel": "ll_splitk", "SPLIT_K", "TILE_K", "WARPS"}."""
    kind = route["kernel"]
    statics = {"K": K, "N": N, "B": B, "DOT": DOT, "OUT": OUT, "BIAS": BIAS}
    if kind == "nosplit":
        schedule: Any = "tile"
    elif kind in ("splitk", "serialk"):
        workspace = "none" if kind == "serialk" else route.get("partial", "f32")
        schedule = ("splitk", int(route["SPLIT_K"]), workspace)
        if "align" in route:
            schedule += (int(route["align"]), int(route["tile_k"]))
    elif kind == "gemv":
        schedule, statics["DOT"] = ("lanes", int(route["LANES"]), 1, "fma"), None
    elif kind in ("dotprod", "skinny"):
        bs, vec = int(route["BS"]), int(route["VEC"])
        if kind == "skinny" and K % (bs * vec):
            raise ValueError(f"launch_statics: the skinny GEMM has no tail loop (K={K}, BS={bs}, VEC={vec})")
        schedule, statics["DOT"] = ("lanes", bs, vec, "fma" if route.get("FMA", 1) else "mul_add"), None
    elif kind == "ll_splitk":
        schedule = ("cluster", int(route["SPLIT_K"]), int(route["TILE_K"]), int(route["WARPS"]))
    else:
        raise ValueError(f"launch_statics: no schedule for kernel {kind!r}")
    statics["SCHEDULE"] = schedule
    why = _refuse(statics)
    if why:
        raise ValueError(f"launch_statics: {why}")
    return statics


# --- a linear cut at its ends ------------------------------------------------------------------------------------------------

def _input_refuse(b: dict) -> str | None:
    K, R = b.get("K"), b.get("R")
    if isinstance(K, int) and isinstance(R, int) and (R <= 0 or K % R):
        return f"K={K}, R={R}: x is R rows of K/R words"
    return None


def _output_refuse(b: dict) -> str | None:
    N, W = b.get("N"), b.get("W")
    if isinstance(N, int) and isinstance(W, int) and (W <= 0 or N % W):
        return f"N={N}, W={W}: y is handed on in rows of W"
    return None


def _input(B, S, x):
    """x's K bf16 words, read as R rows in order, each widened to f32 exactly."""
    return B.batch(boolean_version(P.Bf16ToF32), Coll(Array(S.K, BF16), x.refs), axes=(0,))


def _output(B, S, y):
    """Each committed f32 word's high half, its bf16 encoding (a wire), as N / W rows of W in order."""
    h = B.batch(boolean_version(U32Hi16), y, axes=(0,))
    return tuple_of(*(h[k * S.W:(k + 1) * S.W] for k in range(S.N // S.W)))


CreditedLinearInput = CompositeDefinition(
    "CreditedLinearInput", 1, ("K", "R"), lambda S: ((("x", Array(S.R, Array(S.K // S.R, BF16))),), Array(S.K, F32)), _input,
    doc="The f32 input row of a linear whose product PoUW credits: " + _input.__doc__,
    conformance="protocol-defined", refuse=_input_refuse)
CreditedLinearOutput = CompositeDefinition(
    "CreditedLinearOutput", 1, ("N", "W"), lambda S: ((("y", Array(S.N, F32)),), Tuple(*[Array(S.W, BF16)] * (S.N // S.W))),
    _output, doc="A credited linear's y as its call commits it: " + _output.__doc__, conformance="protocol-defined",
    refuse=_output_refuse)

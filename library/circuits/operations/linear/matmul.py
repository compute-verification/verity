"""The linear ``out = x @ weight^T (+ bias)`` of one activation row against the weight's width rows, as GEMM routines compute it.

    Matmul_v1{depth, width, batch, step, routine, output, bias}
        (x: Array<depth, E>, weight: Array<width, Array<depth, E>>[, bias: Array<width, BF16>]) -> Array<width, output>
        batch an int:   every port gains a leading axis of batch members, each member its own product (a batched matmul)

``E`` is step's operand word (bf16, or f32 for a TF32 step); under ``("lanes", ...)`` step is None and E is bf16. ``output``
is "f32" (the accumulator) or "bf16" (rounded once, `F2fpBf16`); ``bias`` adds the bias port in bf16 after
it. ``routine`` is the code that computes it:

    "tiled"                                      one step chain from +0 over depth per weight row; depth past whole steps pads x
                                                 and each row with +0 words at the back
    ("split_k", splits, workspace)               contiguous chunks (`split_bounds`), one chain each, the partials meeting by
    ("split_k", splits, workspace, align, tile)  workspace: "f32" (an ordered f32 sum), "bf16" (each partial rounded to bf16
                                                 and widened first) or None (each chunk added to the previous chunk's bf16
                                                 output and rounded); with align, `aligned_bounds`' chunks, each taken residue
                                                 tile first (`residue_first`)
    ("lanes", lanes, vector, math)               f32 chains over depth as `lane_order` deals it, each step one FFMA (math
                                                 "fma") or an FMUL then an FADD ("mul_add"), each warp's butterfly (below 32
                                                 lanes, one of lanes), the warp sums in order from +0
    ("cluster_split_k", splits, tile, warps)     ranks take depth's tiles round robin, warps each the k16 blocks round robin, one
                                                 chain per (rank, warp); the warps' then the ranks' sums in order from +0

Where step has a cut at x's own gates (`SHARED_STEPS`) and depth is whole steps, each step runs over every weight row at once and
x's own gates once (`MatmulStepShared_v1{step}` beside `MatmulStep_v1{step}`, and the `MatmulFirstStep` pair from the +0
accumulator); otherwise each row is one `MatmulRow_v1`. `CreditedLinearInput_v1` and `CreditedLinearOutput_v1` are the two ends
of a linear whose product PoUW credits. The reference is `matmul_reference`; `launch_statics` binds the statics from a launch.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Mapping

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import OR, add, and_reduce, const_bits, mux, or_reduce
from verity.circuits.boolean.trace import definition
from verity.circuits.census import silicon_step
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import prims as P
from verity.circuits.ops.boolean import cast as BCAST
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.scalar import U32Hi16
from verity.circuits.refs import Affine, Coll, Strided, array_of, broadcast, concat, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.silicon.models import HOPPER_BF16_WGMMA_K16, GroupSum
from verity.circuits.types import Array, Tuple

__all__ = ["CreditedLinearInput", "CreditedLinearOutput", "HopperTf32WgmmaDot8", "Matmul", "MatmulFirstStep",
           "MatmulFirstStepShared", "MatmulRow", "MatmulStep", "MatmulStepShared", "SHARED_STEPS", "TF32_STEP", "TRAINING_STEP",
           "WARP", "aligned_bounds", "lane_order", "launch_statics", "residue_first", "split_bounds"]

BF16, F32 = Array(16, BL.BIT), Array(32, BL.BIT)
WARP = 32
WORKSPACES = ("f32", "bf16", None)
MATHS = ("fma", "mul_add")
OUTPUTS = ("f32", "bf16")
ROUTINES = ("tiled", "split_k", "lanes", "cluster_split_k")
#: the k16 step of torch's bf16 mm and bmm in a training step: total on every encoding
TRAINING_STEP = BG.HopperBF16WgmmaDot16V3


# --- the TF32 step ---------------------------------------------------------------------------------------------------------

#: the sm_90 ``wgmma.mma_async.sync.aligned.m64nNk8.f32.tf32.tf32`` step's grouped sum: the eight products and acc in one group
#: through the BF16 step's truncating adder
TF32_STEP = GroupSum(name="hopper_tf32_wgmma_k8_candidate", arch=HOPPER_BF16_WGMMA_K16.arch, dtype="tf32", operand_bits=19,
                     groups=(8,), width=26, zero_exponent=-133, validated="a probe on a cc 9.0 GPU fitted this step alone")


def _tf32(C, w):
    """An f32 word rounded to nearest even to TF32's sign, exponent and ten mantissa bits; a NaN stays one."""
    high = list(w[13:])
    special = and_reduce(C, w[23:31])
    nan = C.AND(special, or_reduce(C, w[:23]))
    inc = C.AND(w[12], OR(C, or_reduce(C, w[:12]), high[0]))
    rounded = add(C, high, [inc], width=19)
    kept = list(high)
    kept[0] = OR(C, kept[0], nan)
    return mux(C, special, kept, rounded)


HopperTf32WgmmaDot8 = silicon_step(definition(
    "HopperTf32WgmmaDot8", 2,
    lambda C, acc, *ab: fp.tc_dot_tf32(C, acc, [_tf32(C, x) for x in ab[:8]], [_tf32(C, y) for y in ab[8:16]],
                                       TF32_STEP.groups, TF32_STEP.width, TF32_STEP.zero_exponent),
    (("acc", F32), ("a", Array(8, F32)), ("b", Array(8, F32))), F32, register=False,
    doc="one accumulator coordinate of the k8 TF32 step on f32 operand words: each rounded to TF32, then `TF32_STEP`'s sum"),
    TF32_STEP)


# --- the chain step, cut at x's own gates ----------------------------------------------------------------------------------

def _scalar_step(math: str):
    if math == "fma":
        return lambda C, acc, x, w: fp.f32_fma(C, fp.bf16_to_f32(x), fp.bf16_to_f32(w), acc)
    return lambda C, acc, x, w: fp.f32_add(C, acc, fp.f32_mul(C, fp.bf16_to_f32(x), fp.bf16_to_f32(w), ir_nan=True), ir_nan=True)


#: the k16 steps with a cut at x's own gates, by the builder that traces them
SHARED_STEPS = {d.id: d.build for d in (BG.HopperBF16WgmmaDot16, BG.HopperBF16WgmmaDot16V3)}


def _step_build(step):
    return _scalar_step(step) if isinstance(step, str) else SHARED_STEPS[step.id]


def _step_params(step):
    x = BF16 if isinstance(step, str) else Array(16, BF16)
    return (("acc", F32), ("x", x), ("weight", x))


_ZERO = const_bits(0, 32)
MatmulFirstStepShared, MatmulFirstStep = EW.shared_specialized(
    ("MatmulFirstStepShared", "MatmulFirstStep"), 1, ("step",),
    lambda S: (lambda C, *els: _step_build(S.step)(C, _ZERO, *els)), lambda S: (_step_params(S.step)[1:], F32), 0,
    ("the gates of the chain's first step, from acc = +0, that read only x, once per x",
     "the chain's first step from acc = +0, from x's own gates"))
MatmulStepShared, MatmulStep = EW.shared_specialized(
    ("MatmulStepShared", "MatmulStep"), 1, ("step",), lambda S: _step_build(S.step), lambda S: (_step_params(S.step), F32), 1,
    ("the gates of a chain step that read only x, once per x", "a chain step, from x's own gates"))


def _step(B, step, acc, x, w):
    """One step over every weight row: ``w`` and ``acc`` (None: the chain's first) hold one member per row, x and its gates
    shared."""
    if acc is None:
        xd = B.call(bind(MatmulFirstStepShared, step=step), x)
        return B.batch(bind(MatmulFirstStep, step=step), x, w, xd, axes=(None, 0, None))
    xd = B.call(bind(MatmulStepShared, step=step), x)
    return B.batch(bind(MatmulStep, step=step), acc, x, w, xd, axes=(0, None, 0, None))


# --- chunks of k ---------------------------------------------------------------------------------------------------------

def split_bounds(k: int, splits: int) -> list[tuple[int, int]]:
    """cuBLAS 12's contiguous split-K chunks: ceil(k / splits) rounded up to 64, then the remainder; where that is not
    ``splits`` chunks, the k16 blocks dealt evenly."""
    if k <= 0 or k % 16:
        raise ValueError(f"Matmul: split_k needs k a positive multiple of 16 (k={k})")
    blocks = k // 16
    if not 1 < splits <= blocks:
        raise ValueError(f"Matmul: split_k needs 2 <= splits <= k/16 (splits={splits}, k={k})")
    chunk = ((k + splits - 1) // splits + 63) // 64 * 64
    bounds = list(range(0, k, chunk)) + [k]
    if len(bounds) != splits + 1:
        bounds = [16 * (z * blocks // splits) for z in range(splits)] + [k]
    return list(zip(bounds, bounds[1:]))


def aligned_bounds(k: int, splits: int, align: int) -> list[tuple[int, int]]:
    """cuBLAS 13's grid.z chunks: ceil(k / splits) rounded up to ``align``, then the remainder; refuses statics that do not
    make ``splits`` chunks."""
    if k <= 0 or align <= 0 or splits < 2:
        raise ValueError(f"Matmul: aligned split_k needs k, align positive and splits >= 2 "
                         f"(k={k}, splits={splits}, align={align})")
    chunk = -(-(-(-k // splits)) // align) * align
    bounds = list(range(0, k, chunk)) + [k]
    if len(bounds) != splits + 1:
        raise ValueError(f"Matmul: k={k} at align={align} does not make {splits} chunks")
    return list(zip(bounds, bounds[1:]))


def residue_first(lo: int, hi: int, tile: int) -> tuple[int, int]:
    """The chunk [lo, hi) as predicated k-tiles take it: (r, z), its first r = (hi - lo) mod ``tile`` words, then z +0 words to
    a whole tile, then the rest in whole tiles."""
    if tile <= 0 or tile % 16:
        raise ValueError(f"Matmul: tile={tile} is not whole k16 steps")
    r = (hi - lo) % tile
    return r, (tile - r) % tile


def lane_order(k: int, lanes: int, vector: int) -> list[list[int]]:
    """Each lane's k in its order: k's whole tiles of vector * lanes at vector (lanes i + t) + v (i, then v); then likewise at
    width vector/2 on what is left; then rounds of lanes, one k per lane, the last on the lanes below what remains."""
    out: list[list[int]] = [[] for _ in range(lanes)]
    k0 = 0
    for width in (vector, vector // 2):
        tiles = (k - k0) // (width * lanes) if width else 0
        for t, ks in enumerate(out):
            ks += [k0 + width * (lanes * i + t) + v for i in range(tiles) for v in range(width)]
        k0 += tiles * width * lanes
    for t, ks in enumerate(out):
        ks += range(k0 + t, k, lanes)
    return out


# --- statics -------------------------------------------------------------------------------------------------------------

def _kind(routine) -> str:
    return routine if isinstance(routine, str) else routine[0]


def _operand(step):
    """step's x operand type, Array<k-step, E>."""
    return (bind(step) if isinstance(step, CompositeDefinition) else step).signature()[0][1][1]


def _step_width(step) -> int:
    return _operand(step).n


def _element(step):
    return _operand(step).elem if step is not None else BF16


def _shared(S) -> bool:
    return S.step is not None and S.step.id in SHARED_STEPS and S.depth % 16 == 0


def _refuse(b: dict) -> str | None:
    if not {"depth", "width", "step", "routine", "output", "bias"} <= b.keys():
        return None
    S = SimpleNamespace(**{"batch": None, **b})
    kind = _kind(S.routine)
    if S.output not in OUTPUTS:
        return f"output={S.output!r}: one of {OUTPUTS}"
    if S.bias and S.output != "bf16":
        return "bias: the bias is added in bf16, after the bf16 rounding"
    if S.depth <= 0 or S.width <= 0 or (S.batch is not None and S.batch <= 0):
        return f"depth={S.depth}, width={S.width}, batch={S.batch}: positive"
    if kind == "lanes":
        _, lanes, vector, math = S.routine
        if S.step is not None or math not in MATHS:
            return f"routine={S.routine!r}: lanes take no step and math in {MATHS}"
        if not (lanes in (1, 2, 4, 8, 16) or (lanes > 0 and lanes % WARP == 0)) or vector <= 0 or S.depth < lanes:
            return f"routine={S.routine!r}: lanes a power of two to 16 or whole warps, vector positive, k >= lanes"
        return None
    if S.step is None:
        return f"routine={S.routine!r} needs a step"
    if kind == "tiled":
        return None
    if S.step.id not in SHARED_STEPS:
        return f"routine={S.routine!r} needs a k16 step with a shared cut ({sorted(SHARED_STEPS)})"
    try:
        if kind == "split_k":
            if S.routine[2] not in WORKSPACES:
                return f"workspace={S.routine[2]!r}: one of {WORKSPACES}"
            if S.routine[2] != "f32" and S.output != "bf16":
                return f"workspace={S.routine[2]!r} rounds to bf16: output bf16"
            if len(S.routine) == 3:
                split_bounds(S.depth, S.routine[1])
            else:
                for lo, hi in aligned_bounds(S.depth, S.routine[1], S.routine[3]):
                    residue_first(lo, hi, S.routine[4])
            return None
        if kind == "cluster_split_k":
            _, splits, tile, warps = S.routine
            if not (tile % 16 == 0 and S.depth % tile == 0 and warps > 0 and (tile // 16) % warps == 0
                    and 0 < splits <= S.depth // tile):
                return f"routine={S.routine!r}: k whole tiles, a tile whole k16 blocks per warp, 1 <= splits <= tiles"
            return None
    except ValueError as e:
        return str(e)
    return f"routine={S.routine!r}: one of {ROUTINES}"


def _signature(S):
    why = _refuse(vars(S))
    if why:
        raise ValueError(f"Matmul: {why}")
    E = _element(S.step)
    out = F32 if S.output == "f32" else BF16
    ins = [("x", Array(S.depth, E)), ("weight", Array(S.width, Array(S.depth, E)))]
    ins += [("bias", Array(S.width, BF16))] if S.bias else []
    if S.batch is not None:
        return tuple((name, Array(S.batch, t)) for name, t in ins), Array(S.batch, Array(S.width, out))
    return tuple(ins), Array(S.width, out)


# --- one row, stepped on its own -----------------------------------------------------------------------------------------

def _row_signature(S):
    E = _element(S.step)
    ins = (("x", Array(S.depth, E)), ("weight", Array(S.depth, E))) + ((("bias", BF16),) if S.bias else ())
    return ins, F32 if S.output == "f32" else BF16


def _row(B, S, x, w, b=None):
    """One output word: x and the weight row padded with +0 words to whole steps at the back, the step chain from +0, then
    output's rounding and the bias's bf16 add."""
    width, E = _step_width(S.step), _element(S.step)
    pad = -S.depth % width
    if pad:
        space, idx, leaf = B.call(BL.constant(0)).refs[0]
        zeros = broadcast(space, idx, leaf, E.n * pad)
        x, w = (Coll(Array(S.depth + pad, E), concat([a.refs, zeros])) for a in (x, w))
    space, idx, leaf = B.call(BL.constant(0)).refs[0]
    acc = Coll(F32, broadcast(space, idx, leaf, 32))
    for s in range((S.depth + pad) // width):
        acc = B.call(S.step, acc, x[width * s:width * s + width], w[width * s:width * s + width])
    if S.output == "f32":
        return acc
    y = B.call(BG.F2fpBf16, acc)
    return B.call(EW.Bf16Add, y, b) if S.bias else y


MatmulRow = CompositeDefinition("MatmulRow", 1, ("depth", "step", "output", "bias"), _row_signature, _row, doc=_row.__doc__,
                                conformance="exact-model-tested")


# --- the routines over every row -------------------------------------------------------------------------------------------

def _zero(B, rows: int) -> Coll:
    space, idx, leaf = B.call(BL.constant(0)).refs[0]
    return Coll(Array(rows, F32), broadcast(space, idx, leaf, 32 * rows))


def _add(B, a, b):
    return B.batch(EW.F32Add, a, b, axes=(0, 0))


def _columns(w: Coll, n: int, k: int, lo: int, length: int) -> Coll:
    """Words lo..lo + length of each of the n rows of k bf16 words of ``w``: one strided run where ``w``'s rows lie at one
    stride, so a view over every row costs no reference a row."""
    r, t = w.refs, Array(n, Array(length, BF16))
    if isinstance(r, Affine):
        return Coll(t, Strided(r.space, r.idx, r.base + 16 * lo, 16 * length, 16 * k, 1, 16 * length * n))
    if isinstance(r, Strided) and r.inner_stride == 1 and r.inner == 16 * k:
        return Coll(t, Strided(r.space, r.idx, r.base + 16 * lo, 16 * length, r.outer_stride, 1, 16 * length * n))
    return array_of([w[i][lo:lo + length] for i in range(n)])


def _chain(B, step, x, w, k: int, n: int):
    """The step chain from +0 over k of every weight row, each step over the rows at once."""
    acc = None
    for s in range(k // 16):
        acc = _step(B, step, acc, x[16 * s:16 * s + 16], _columns(w, n, k, 16 * s, 16))
    return acc


def _chunks(B, S, x, w):
    """The split's chunks of x and of each weight row, (length, x's chunk, the weight's), residue tile first under align."""
    if len(S.routine) == 3:
        for lo, hi in split_bounds(S.depth, S.routine[1]):
            yield hi - lo, x[lo:hi], _columns(w, S.width, S.depth, lo, hi - lo)
        return
    _, splits, _, align, tile = S.routine
    leaf = None
    for lo, hi in aligned_bounds(S.depth, splits, align):
        r, z = residue_first(lo, hi, tile)
        if not z:
            yield hi - lo, x[lo:hi], array_of([w[i][lo:hi] for i in range(S.width)])
            continue
        leaf = leaf or B.call(BL.constant(0)).refs[0]
        zeros, length = broadcast(*leaf, 16 * z), hi - lo + z
        yield (length, Coll(Array(length, BF16), concat([x[lo:lo + r].refs, zeros, x[lo + r:hi].refs])),
               Coll(Array(S.width, Array(length, BF16)),
                    concat([p for i in range(S.width) for p in (w[i][lo:lo + r].refs, zeros, w[i][lo + r:hi].refs)])))


def _cast(B, y):
    return B.batch(BG.F2fpBf16, y, axes=(0,))


def _widen(B, y):
    return B.batch(BCAST.Bf16ToF32, y, axes=(0,))


def _split_k(B, S, x, w):
    """The chunks' chains, then the workspace's meeting; returns (y, whether y still takes output's rounding)."""
    workspace = S.routine[2]
    if workspace is None:
        out = None
        for length, xs, ws in _chunks(B, S, x, w):
            p = _chain(B, S.step, xs, ws, length, S.width)
            if out is not None:
                p = _add(B, p, _widen(B, out))
            out = _cast(B, p)
        return out, False
    parts = []
    for length, xs, ws in _chunks(B, S, x, w):
        p = _chain(B, S.step, xs, ws, length, S.width)
        parts.append(_widen(B, _cast(B, p)) if workspace == "bf16" else p)
    acc = parts[0]
    for p in parts[1:]:
        acc = _add(B, acc, p)
    return acc, True


def _ordered_sum(B, n: int, parts):
    out = _zero(B, n)
    for p in parts:
        out = _add(B, out, p)
    return out


def _lanes(B, S, x, w):
    _, lanes, vector, math = S.routine
    chains = []
    for ks in lane_order(S.depth, lanes, vector):
        acc = None
        for k in ks:
            acc = _step(B, math, acc, x[k], w.take(1, k))
        chains.append(acc)
    warp, sums = min(lanes, WARP), []
    for j in range(lanes // warp):
        vals = chains[warp * j:warp * (j + 1)]
        o = warp // 2
        while o:
            vals = [_add(B, vals[i], vals[i + o]) for i in range(o)]
            o //= 2
        sums.append(vals[0])
    return _ordered_sum(B, S.width, sums)


def _cluster_split_k(B, S, x, w):
    _, splits, tile, warps = S.routine
    tiles, blocks = S.depth // tile, tile // 16
    wb = w.reshape(Array(S.width, Array(S.depth // 16, Array(16, BF16))))
    ranks = []
    for z in range(splits):
        parts = []
        for j in range(warps):
            acc = None
            for t in range(z, tiles, splits):
                for ki in range(blocks // warps):
                    k0 = tile * t + 16 * (j + warps * ki)
                    acc = _step(B, S.step, acc, x[k0:k0 + 16], wb.take(1, k0 // 16))
            parts.append(acc)
        ranks.append(_ordered_sum(B, S.width, parts))
    return _ordered_sum(B, S.width, ranks)


def _accumulate(B, S, x, w):
    """The routine's words before output's rounding: (y, whether y still takes it)."""
    kind = _kind(S.routine)
    if kind == "split_k":
        return _split_k(B, S, x, w)
    if kind == "lanes":
        return _lanes(B, S, x, w), True
    if kind == "cluster_split_k":
        return _cluster_split_k(B, S, x, w), True
    return _chain(B, S.step, x, w, S.depth, S.width), True


def _body(B, S, x, weight, bias=None):
    """Per row `MatmulRow_v1` where step has no shared cut or k is not whole steps; else the routine over every row at once,
    then output's rounding and the bias's bf16 add. With batch, each member's f32 words, then the rounding and the add over
    all members."""
    extra = [bias] if S.bias else []
    if not _shared(S) and _kind(S.routine) == "tiled":
        if S.batch is not None:
            one = bind(Matmul, depth=S.depth, width=S.width, batch=None, step=S.step, routine=S.routine, output=S.output,
                       bias=S.bias)
            return B.batch(one, x, weight, *extra, axes=(0,) * (2 + len(extra)))
        row = bind(MatmulRow, depth=S.depth, step=S.step, output=S.output, bias=S.bias)
        return B.batch(row, x, weight, *extra, axes=(None, 0, 0)[:2 + len(extra)])
    if S.batch is not None:
        rounds = not (_kind(S.routine) == "split_k" and S.routine[2] != "f32")
        inner = "f32" if rounds else S.output
        one = bind(Matmul, depth=S.depth, width=S.width, batch=None, step=S.step, routine=S.routine, output=inner, bias=False)
        flat = B.batch(one, x, weight, axes=(0, 0)).reshape(Array(S.batch * S.width, F32 if inner == "f32" else BF16))
        if rounds and S.output == "bf16":
            flat = _cast(B, flat)
        if S.bias:
            flat = B.batch(EW.Bf16Add, flat, bias.reshape(Array(S.batch * S.width, BF16)), axes=(0, 0))
        return flat.reshape(Array(S.batch, Array(S.width, F32 if S.output == "f32" else BF16)))
    y, rounds = _accumulate(B, S, x, weight)
    if rounds and S.output == "bf16":
        y = _cast(B, y)
    return B.batch(EW.Bf16Add, y, bias, axes=(0, 0)) if S.bias else y


Matmul = CompositeDefinition("Matmul", 1, ("depth", "width", "batch", "step", "routine", "output", "bias"), _signature, _body,
                             doc=_body.__doc__, conformance="exact-model-tested", refuse=_refuse)


# --- the launch rule -------------------------------------------------------------------------------------------------------

def launch_statics(route: Mapping[str, Any], *, depth: int, width: int, step: Any = None, output: str = "bf16",
                   bias: bool = False, batch: int | None = None) -> dict[str, Any]:
    """`Matmul_v1`'s statics for one launch: ``route`` is the kernel the library launched and its parameters, as the route
    tables and the cuteDSL dispatch name them: {"kernel": "nosplit"}, {"kernel": "splitk", "SPLIT_K", "partial": "f32" |
    "bf16"[, "align", "tile_k"]}, {"kernel": "serialk", "SPLIT_K"[, "align", "tile_k"]}, {"kernel": "gemv", "LANES"},
    {"kernel": "dotprod" | "skinny", "BS", "VEC"[, "FMA"]} or {"kernel": "ll_splitk", "SPLIT_K", "TILE_K", "WARPS"}."""
    kind = route["kernel"]
    statics = {"depth": depth, "width": width, "batch": batch, "step": step, "output": output, "bias": bias}
    if kind == "nosplit":
        routine: Any = "tiled"
    elif kind in ("splitk", "serialk"):
        workspace = None if kind == "serialk" else route.get("partial", "f32")
        routine = ("split_k", int(route["SPLIT_K"]), workspace)
        if "align" in route:
            routine += (int(route["align"]), int(route["tile_k"]))
    elif kind == "gemv":
        routine, statics["step"] = ("lanes", int(route["LANES"]), 1, "fma"), None
    elif kind in ("dotprod", "skinny"):
        lanes, vector = int(route["BS"]), int(route["VEC"])
        if kind == "skinny" and depth % (lanes * vector):
            raise ValueError(f"launch_statics: the skinny GEMM has no tail loop (depth={depth}, BS={lanes}, VEC={vector})")
        routine, statics["step"] = ("lanes", lanes, vector, "fma" if route.get("FMA", 1) else "mul_add"), None
    elif kind == "ll_splitk":
        routine = ("cluster_split_k", int(route["SPLIT_K"]), int(route["TILE_K"]), int(route["WARPS"]))
    else:
        raise ValueError(f"launch_statics: no routine for kernel {kind!r}")
    statics["routine"] = routine
    why = _refuse(statics)
    if why:
        raise ValueError(f"launch_statics: {why}")
    return statics


# --- a linear cut at its ends ------------------------------------------------------------------------------------------------

def _input_refuse(b: dict) -> str | None:
    width, rows = b.get("width"), b.get("rows")
    if isinstance(width, int) and isinstance(rows, int) and (rows <= 0 or width % rows):
        return f"width={width}, rows={rows}: x is rows of width/rows words"
    return None


def _output_refuse(b: dict) -> str | None:
    width, row_width = b.get("width"), b.get("row_width")
    if isinstance(width, int) and isinstance(row_width, int) and (row_width <= 0 or width % row_width):
        return f"width={width}, row_width={row_width}: out is handed on in rows of row_width"
    return None


def _input(B, S, x):
    """x's bf16 words, read as its rows in order, each widened to f32 exactly."""
    return B.batch(boolean_version(P.Bf16ToF32), Coll(Array(S.width, BF16), x.refs), axes=(0,))


def _output(B, S, out):
    """Each committed f32 word's high half, its bf16 encoding (a wire), in rows of row_width in order."""
    h = B.batch(boolean_version(U32Hi16), out, axes=(0,))
    return tuple_of(*(h[r * S.row_width:(r + 1) * S.row_width] for r in range(S.width // S.row_width)))


CreditedLinearInput = CompositeDefinition(
    "CreditedLinearInput", 1, ("width", "rows"),
    lambda S: ((("x", Array(S.rows, Array(S.width // S.rows, BF16))),), Array(S.width, F32)), _input,
    doc="The f32 input row of a linear whose product PoUW credits: " + _input.__doc__,
    conformance="protocol-defined", refuse=_input_refuse)
CreditedLinearOutput = CompositeDefinition(
    "CreditedLinearOutput", 1, ("width", "row_width"),
    lambda S: ((("out", Array(S.width, F32)),), Tuple(*[Array(S.row_width, BF16)] * (S.width // S.row_width))),
    _output, doc="A credited linear's out as its call commits it: " + _output.__doc__, conformance="protocol-defined",
    refuse=_output_refuse)

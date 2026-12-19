"""The routed experts' matmul on one (token, slot) pair: ``out = x @ weight[expert]^T``, the expert's rows gathered from the
stack by the pair's expert id (or given), in bf16 or in e4m3 with block scales.

    ExpertMatmul_v1{experts, depth, width, format, routine, routed_weight, step, group_size, depth_tile, scale_order,
                    quantization}
        format "bf16":  (x: depth bf16, [expert: i32], [routed_weight: f32], weight: [experts x] width x depth bf16)
                        -> width bf16
        format "e4m3":  (x: depth e4m3, x_scale: depth/group_size f32, [expert], [routed_weight],
                         weight: [experts x] width x depth e4m3,
                         weight_scale: [experts x] cdiv(width, group_size) x depth/group_size f32) -> width bf16
        quantization "e4m3": -> (width e4m3, width/group_size f32), each group_size output columns quantised by their absmax

``depth`` and ``width`` are the matmul's inner and output lengths. ``experts`` None: ``weight`` is the one expert's rows and there is
no ``expert`` port; else the stack of that many experts, its rows read by the multiplexer tree over the id's bits (an id
outside the stack selects NaN words). ``routed_weight`` multiplies the f32 accumulator by the pair's weight before the one
bf16 conversion. ``routine`` is the kernel:

* "triton", `fused_moe_kernel`: bf16, an ascending chain of ``step`` k16 steps from +0, then RN to bf16; e4m3, per K tile of
  ``depth_tile`` a fresh chain of depth_tile/32 ``step`` k32 steps, promoted as ``acc = FFMA(FMUL(d, x_scale), weight_scale, acc)``
  (the two scales in the other order under ``scale_order`` "weight_first"); ``scale_order`` "activation_first" is the order above.
* "trtllm", the trtllm-gen block-scaled batched GEMM (e4m3, group_size 128): per 128-wide K block four k32 steps at unit
  scales from +0, promoted as ``acc = FFMA(FMUL.FTZ(weight_scale, x_scale), d, acc)``; then the saturating bf16 conversion,
  or under quantization the GEMM's own e4m3 epilogue. ``step``, ``depth_tile`` and ``scale_order`` are None: the routine fixes
  them.

Each output word is one `ExpertMatmulElement_v1` (with experts, its row gathered by `ExpertMatmulRow_v1`, then the element
at experts None); under quantization each group's `ExpertMatmulElementF32_v1` words go through `ExpertMatmulGroupE4m3_v1`.
`ExpertMatmulTile_v1` is a Triton e4m3 element cut along K, for a partition that cuts there. `launch` binds the statics of
a launch.
"""
from __future__ import annotations

from functools import cache

from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import attention as AT
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import mufu as MU
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.refs import Coll, Explicit, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

__all__ = ["ExpertMatmul", "ExpertMatmulElementF32", "ExpertMatmulTileE4m3", "ExpertMatmulElement", "ExpertMatmulTile",
           "ExpertMatmulGroupE4m3", "ExpertMatmulRow", "F32ToBf16Satfinite", "launch"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
E4M3 = Array(8, BL.BIT)
I32 = Array(32, BL.BIT)
WORDS = {"bf16": BF16, "e4m3": E4M3, "f32": F32}

ROUTINES = {"triton": ("bf16", "e4m3"), "trtllm": ("e4m3",)}
#: the trtllm-gen GEMM's scale block and K block
SCALE_ORDERS = ("activation_first", "weight_first")
TRTLLM_BLOCK = 128

F32_INF, F32_SIGN_MASK = 0x7F800000, 0xFFFFFFFF
BF16_SAT_LO, BF16_MAX, BF16_NEG_MAX = 0x7F7F8000, 0x7F7F, 0xFF7F
UE8M0_ONE = 0x7F
GEMM_AMAX0, F32_448 = 0x03E00001, 0x43E00000


class _Consts:
    """A body's constant bits, each called once, and words written with them."""

    def __init__(self, B):
        self.B, self.refs = B, {}

    def word(self, value: int, width: int) -> Coll:
        for b in {(value >> i) & 1 for i in range(width)} - set(self.refs):
            self.refs[b] = self.B.call(BL.constant(b)).refs[0]
        return Coll(Array(width, BL.BIT), Explicit(tuple(self.refs[(value >> i) & 1] for i in range(width))))


def _blocks(n: int, g: int) -> int:
    return -(-n // g)


def _gathers():
    from op_circuits.registry import boolean_fp8_moe, boolean_gather

    return {"bf16": boolean_gather.gather_bf16, "e4m3": boolean_fp8_moe.gather_e4m3, "f32": boolean_gather.gather_f32}


def _columns(stack: Coll, E: int, K: int, word) -> Coll:
    """``cols[k][e] = stack[e][k]`` of a row-major [E][K] stack of words: no gates."""
    L = word.leaves
    return Coll(Array(K, Array(E, word)), concat([strided_view(stack, L * k, L, L * K, 1, L * E) for k in range(K)]))


def _expert_rows(stack: Coll, E: int, N: int, K: int, word, n0: int = 0, n1: int | None = None) -> Coll:
    """Rows n0..n1 of every expert of a row-major [E][N][K] stack, as [n][e][k]: no gates."""
    L, n1 = word.leaves, N if n1 is None else n1
    return Coll(Array(n1 - n0, Array(E, Array(K, word))),
                concat([strided_view(stack, L * n * K, L * K, L * N * K, 1, L * E * K) for n in range(n0, n1)]))


# --- the gather of one expert's row -------------------------------------------------------------------------------------------

def _row_signature(S):
    if S.format not in WORDS:
        raise ValueError(f"ExpertMatmulRow: no format {S.format!r} (formats: {sorted(WORDS)})")
    w = WORDS[S.format]
    return (("expert", I32), ("stack", Array(S.experts, Array(S.depth, w)))), Array(S.depth, w)


def _row(B, S, expert, stack):
    """``row[k] = stack[expert][k]``: one gather over the experts' words per k."""
    return B.batch(_gathers()[S.format](S.experts), expert, _columns(stack, S.experts, S.depth, WORDS[S.format]), axes=(None, 0))


ExpertMatmulRow = CompositeDefinition("ExpertMatmulRow", 1, ("experts", "depth", "format"), _row_signature, _row, doc=_row.__doc__,
                                 conformance="exact-model-tested")


# --- the statics ----------------------------------------------------------------------------------------------------------------

def _check(S, coordinate: bool = False) -> None:
    """Refuse (ValueError) statics no routine takes."""
    if S.routine not in ROUTINES or S.format not in ROUTINES[S.routine]:
        raise ValueError(f"ExpertMatmul: no {S.format!r} routine {S.routine!r} (routines: {ROUTINES})")
    if S.experts is not None and not (isinstance(S.experts, int) and S.experts >= 1):
        raise ValueError(f"ExpertMatmul: experts is a number of experts or None, not {S.experts!r}")
    quantization = None if coordinate else S.quantization
    if S.routine == "trtllm":
        if (S.step, S.depth_tile, S.scale_order, S.routed_weight) != (None, None, None, False) or S.group_size != TRTLLM_BLOCK:
            raise ValueError(f"ExpertMatmul: the trtllm routine fixes step, depth_tile and scale_order (None), group_size = {TRTLLM_BLOCK} and weighs no output")
        if not (S.depth > 0 and S.depth % TRTLLM_BLOCK == 0) or (not coordinate and S.width % TRTLLM_BLOCK):
            raise ValueError(f"ExpertMatmul: the trtllm routine needs depth and width multiples of {TRTLLM_BLOCK} (depth={S.depth}, width={S.width})")
        if quantization not in (None, "e4m3"):
            raise ValueError(f"ExpertMatmul: no quantization {quantization!r} (None or 'e4m3')")
        return
    if quantization is not None:
        raise ValueError("ExpertMatmul: only the trtllm routine quantises its output")
    if not isinstance(S.routed_weight, bool):
        raise ValueError(f"ExpertMatmul: routed_weight is a boolean, not {S.routed_weight!r}")
    if S.format == "bf16":
        if (S.group_size, S.depth_tile, S.scale_order) != (None, None, None) or S.depth % 16:
            raise ValueError(f"ExpertMatmul: bf16 takes no group_size, depth_tile or scale_order and depth a multiple of 16 (depth={S.depth})")
        return
    if not (S.scale_order in SCALE_ORDERS and S.depth_tile and S.depth_tile % 32 == 0 and S.group_size and S.group_size % S.depth_tile == 0 and S.depth % S.group_size == 0):
        raise ValueError(f"ExpertMatmul: e4m3 needs depth_tile % 32 == 0, group_size % depth_tile == 0, depth % group_size == 0 and scale_order one of SCALE_ORDERS "
                         f"(depth={S.depth}, group_size={S.group_size}, depth_tile={S.depth_tile}, scale_order={S.scale_order!r})")


def _routed(S) -> tuple:
    return (("routed_weight", F32),) if S.routed_weight else ()


def _expert(S) -> tuple:
    return () if S.experts is None else (("expert", I32),)


def _stacked(S, t):
    return t if S.experts is None else Array(S.experts, t)


# --- one output word ------------------------------------------------------------------------------------------------------------

ELEMENT_STATICS = ("experts", "depth", "format", "routine", "routed_weight", "step", "group_size", "depth_tile", "scale_order")


def _coordinate_signature(S):
    _check(S, coordinate=True)
    w = WORDS[S.format]
    if S.format == "bf16":
        return (("x", Array(S.depth, BF16)),) + _expert(S) + _routed(S) + (("row", _stacked(S, Array(S.depth, BF16))),), BF16
    scale = ("x_scale", Array(S.depth // S.group_size, F32))
    if S.routine == "trtllm" and S.experts is None:
        return (("row", Array(S.depth, w)), ("row_scale", Array(S.depth // S.group_size, F32)), ("x", Array(S.depth, w)), scale), BF16
    row_scale = ("row_scale", Array(S.depth // S.group_size, F32) if S.routine == "triton" else Array(S.experts, Array(S.depth // S.group_size, F32)))
    return (("x", Array(S.depth, w)), scale) + _expert(S) + _routed(S) + (("row", _stacked(S, Array(S.depth, w))), row_scale), BF16


def _triton_accumulator(B, S, x, x_scale, row, row_scale, acc=None):
    """Per K tile t ascending: d = depth_tile/32 steps from +0, then ``acc = FFMA(FMUL(d, a), b, acc)`` from +0 (or from ``acc``),
    (a, b) = (x_scale, row_scale)[kb], swapped under scale_order "weight_first", kb = t depth_tile / group_size."""
    zero = _Consts(B).word(0, 32)
    acc = zero if acc is None else acc
    for k in range(S.depth // S.depth_tile):
        d = zero
        for st in range(S.depth_tile // 32):
            lo = k * S.depth_tile + 32 * st
            d = B.call(S.step, d, x[lo:lo + 32], row[lo:lo + 32])
        kb = k * S.depth_tile // S.group_size
        first, second = (row_scale[kb], x_scale[kb]) if S.scale_order == "weight_first" else (x_scale[kb], row_scale[kb])
        acc = B.call(SC.F32Fma, B.call(SC.F32Mul, d, first), second, acc)
    return acc


def _coordinate(B, S, *ports):
    """One output word: with experts, the expert's row gathered (`ExpertMatmulRow_v1`) and then the element at experts None; at experts None the
    routine's accumulator of x against the row, times the routed weight, converted to bf16."""
    if S.experts is not None:
        fixed = bind(ExpertMatmulElement, **{k: getattr(S, k) for k in ELEMENT_STATICS} | {"experts": None})
        if S.format == "bf16":
            x, expert, *routed, stack = ports
            return B.call(fixed, x, *routed, B.call(bind(ExpertMatmulRow, experts=S.experts, depth=S.depth, format="bf16"), expert, stack))
        if S.routine == "trtllm":
            x, x_scale, expert, stack, stack_scale = ports
            row = B.call(bind(ExpertMatmulRow, experts=S.experts, depth=S.depth, format="e4m3"), expert, stack)
            row_scale = B.call(bind(ExpertMatmulRow, experts=S.experts, depth=S.depth // S.group_size, format="f32"), expert, stack_scale)
            return B.call(fixed, row, row_scale, x, x_scale)
        x, x_scale, expert, *routed, stack, row_scale = ports
        return B.call(fixed, x, x_scale, *routed, B.call(bind(ExpertMatmulRow, experts=S.experts, depth=S.depth, format="e4m3"), expert, stack), row_scale)
    if S.format == "bf16":
        x, *routed, row = ports
        if not routed:
            return B.call(bind(BG.GemmCoordinate, K=S.depth, DOT=S.step), x, row)
        acc = B.call(bind(BG.DotBf16, K=S.depth, DOT=S.step), x, row)
        return B.call(BG.F2fpBf16, B.call(SC.F32Mul, acc, routed[0]))
    if S.routine == "trtllm":
        row, row_scale, x, x_scale = ports
        return B.call(F32ToBf16Satfinite, B.call(bind(ExpertMatmulElementF32, depth=S.depth), row, row_scale, x, x_scale))
    x, x_scale, *routed, row, row_scale = ports
    acc = _triton_accumulator(B, S, x, x_scale, row, row_scale)
    return B.call(BG.F2fpBf16, B.call(SC.F32Mul, acc, routed[0]) if routed else acc)


ExpertMatmulElement = CompositeDefinition("ExpertMatmulElement", 1, ELEMENT_STATICS, _coordinate_signature, _coordinate,
                                        doc=_coordinate.__doc__, conformance="exact-model-tested")


# --- the trtllm routine's pieces ------------------------------------------------------------------------------------------------

def _promotion_signature(S):
    G = TRTLLM_BLOCK
    return (("acc", F32), ("row", Array(G, E4M3)), ("row_scale", F32), ("x", Array(G, E4M3)), ("x_scale", F32)), F32


def _promotion(B, S, acc, row, row_scale, x, x_scale):
    """One 128-wide K block: four chained k32 steps at unit scales from +0, then ``FFMA(FMUL.FTZ(row_scale, x_scale), d, acc)``,
    the FFMA RN without FTZ."""
    c = _Consts(B)
    one = c.word(UE8M0_ONE, 8)
    d = c.word(0, 32)
    for st in range(TRTLLM_BLOCK // 32):
        d = B.call(BG.E4m3Mxf8Dot32, d, row[32 * st:32 * st + 32], x[32 * st:32 * st + 32], one, one)
    return B.call(EW.F32FmaV4, B.call(AT.F32MulFtzV4, row_scale, x_scale), d, acc)


ExpertMatmulTileE4m3 = CompositeDefinition("ExpertMatmulTileE4m3", 1, (), _promotion_signature, _promotion, doc=_promotion.__doc__,
                                            conformance="exact-model-tested")


def _accumulator_signature(S):
    if not (S.depth > 0 and S.depth % TRTLLM_BLOCK == 0):
        raise ValueError(f"ExpertMatmulElementF32: K is a multiple of {TRTLLM_BLOCK} (depth={S.depth})")
    kb = S.depth // TRTLLM_BLOCK
    return (("row", Array(S.depth, E4M3)), ("row_scale", Array(kb, F32)), ("x", Array(S.depth, E4M3)), ("x_scale", Array(kb, F32))), F32


def _accumulator(B, S, row, row_scale, x, x_scale):
    """The trtllm routine's f32 accumulator: `ExpertMatmulTileE4m3_v1` over the k/128 blocks in order from +0."""
    acc = _Consts(B).word(0, 32)
    for kb in range(S.depth // TRTLLM_BLOCK):
        sl = slice(kb * TRTLLM_BLOCK, (kb + 1) * TRTLLM_BLOCK)
        acc = B.call(ExpertMatmulTileE4m3, acc, row[sl], row_scale[kb], x[sl], x_scale[kb])
    return acc


ExpertMatmulElementF32 = CompositeDefinition("ExpertMatmulElementF32", 1, ("depth",), _accumulator_signature, _accumulator,
                                              doc=_accumulator.__doc__, conformance="exact-model-tested")


def _quantize_signature(S):
    return (("acc", Array(TRTLLM_BLOCK, F32)),), Tuple(Array(TRTLLM_BLOCK, E4M3), F32)


def _quantize(B, S, acc):
    """The trtllm routine's e4m3 epilogue on 128 columns: amax = the fmaxf fold of |acc| from 0x03E00001,
    m = FMUL.FTZ(rcp(amax), 448), q = e4m3_sat(FMUL(acc, m)) RN without FTZ; the scale is rcp(m)."""
    c = _Consts(B)
    amax = c.word(GEMM_AMAX0, 32)
    for col in range(TRTLLM_BLOCK):
        amax = B.call(SC.F32Fmaxf, amax, B.call(SC.F32Fabs, acc[col]))
    m = B.call(AT.F32MulFtzV4, B.call(MU.MufuRcpFtz, amax), c.word(F32_448, 32))
    q = [B.call(SC.F32ToE4m3Sat, B.call(EW.F32MulV4, acc[col], m)) for col in range(TRTLLM_BLOCK)]
    return tuple_of(Coll(Array(TRTLLM_BLOCK, E4M3), concat([v.refs for v in q])), B.call(MU.MufuRcpFtz, m))


ExpertMatmulGroupE4m3 = CompositeDefinition("ExpertMatmulGroupE4m3", 1, (), _quantize_signature, _quantize, doc=_quantize.__doc__,
                                           conformance="exact-model-tested")


def _satfinite(B, S, x):
    """``F2FP.SATFINITE.BF16.F32``: RN to bf16, except that a word whose result is +-inf (|x| from 0x7F7F8000 to +inf) is
    +-0x7F7F, the largest finite bf16."""
    c = _Consts(B)
    ax = B.call(SC.F32Fabs, x)
    sat = B.call(SC.BitAnd, B.call(SC.I32Le, c.word(BF16_SAT_LO, 32), ax), B.call(SC.I32Le, ax, c.word(F32_INF, 32)))
    big = B.call(SC.SelectBf16, B.call(SC.I32Le, x, c.word(F32_SIGN_MASK, 32)), c.word(BF16_NEG_MAX, 16), c.word(BF16_MAX, 16))
    return B.call(SC.SelectBf16, sat, big, B.call(BG.F2fpBf16, x))


F32ToBf16Satfinite = CompositeDefinition("F32ToBf16Satfinite", 1, (), lambda S: ((("x", F32),), BF16), _satfinite,
                                         doc=_satfinite.__doc__, conformance="exact-model-tested")


# --- a Triton e4m3 coordinate cut along K ---------------------------------------------------------------------------------------

def _chunk_signature(S):
    if not (isinstance(S.first, bool) and isinstance(S.last, bool)):
        raise ValueError(f"ExpertMatmulTile: first and last are booleans, not {S.first!r} and {S.last!r}")
    _check(_triton_e4m3(S), coordinate=True)
    acc = () if S.first else (("acc", F32),)
    return ((("x", Array(S.depth, E4M3)), ("x_scale", Array(S.depth // S.group_size, F32)), ("expert", I32)) + acc
            + (("stack", Array(S.experts, Array(S.depth, E4M3))), ("stack_scale", Array(S.experts, Array(S.depth // S.group_size, F32))))), BF16 if S.last else F32


def _triton_e4m3(S):
    from types import SimpleNamespace

    return SimpleNamespace(experts=S.experts, depth=S.depth, width=1, format="e4m3", routine="triton", routed_weight=False, step=S.step, group_size=S.group_size, depth_tile=S.depth_tile,
                           scale_order=S.scale_order, quantization=None)


def _chunk(B, S, x, x_scale, expert, *rest):
    """depth consecutive weights of a longer Triton e4m3 element of expert ``expert``: its depth/depth_tile tiles continuing
    ``acc`` (+0 when first), then the bf16 conversion when last, else the f32 accumulator, the next chunk's ``acc``."""
    stack, stack_scale = rest[-2:]
    row = B.call(bind(ExpertMatmulRow, experts=S.experts, depth=S.depth, format="e4m3"), expert, stack)
    row_scale = B.call(bind(ExpertMatmulRow, experts=S.experts, depth=S.depth // S.group_size, format="f32"), expert, stack_scale)
    acc = _triton_accumulator(B, S, x, x_scale, row, row_scale, None if S.first else rest[0])
    return B.call(BG.F2fpBf16, acc) if S.last else acc


ExpertMatmulTile = CompositeDefinition("ExpertMatmulTile", 1, ("experts", "depth", "group_size", "depth_tile", "scale_order", "step", "first", "last"),
                                             _chunk_signature, _chunk, doc=_chunk.__doc__, conformance="exact-model-tested")


# --- the operation --------------------------------------------------------------------------------------------------------------

STATICS = ("experts", "depth", "width", "format", "routine", "routed_weight", "step", "group_size", "depth_tile", "scale_order", "quantization")


def _signature(S):
    _check(S)
    w = WORDS[S.format]
    weight = ("weight", _stacked(S, Array(S.width, Array(S.depth, w))))
    if S.format == "bf16":
        ins = (("x", Array(S.depth, BF16)),) + _expert(S) + _routed(S) + (weight,)
    else:
        scales = ("weight_scale", _stacked(S, Array(_blocks(S.width, S.group_size), Array(S.depth // S.group_size, F32))))
        lead = (("x", Array(S.depth, w)), ("x_scale", Array(S.depth // S.group_size, F32)))
        ins = lead + _expert(S) + _routed(S) + (weight, scales)
    if S.quantization is None:
        return ins, Array(S.width, BF16)
    return ins, Tuple(Array(S.width, E4M3), Array(S.width // S.group_size, F32))


def _body(B, S, x, *ports):
    """out[j] = `ExpertMatmulElement_v1`; with experts, each weight block's scales of the expert gathered once and read by its columns
    (trtllm: the expert's rows and scales gathered whole, then the matmul at experts None); under quantization, each group's
    `ExpertMatmulElementF32_v1` words through `ExpertMatmulGroupE4m3_v1`."""
    coordinate = bind(ExpertMatmulElement, **{k: getattr(S, k) for k in ELEMENT_STATICS})
    if S.format == "bf16":
        *lead, weight = ports
        if S.experts is None:
            return B.batch(coordinate, x, *lead, weight, axes=(None,) * (1 + len(lead)) + (0,))
        return B.batch(coordinate, x, *lead, _expert_rows(weight, S.experts, S.width, S.depth, BF16), axes=(None,) * (1 + len(lead)) + (0,))
    x_scale, *lead, weight, weight_scale = ports
    NB, KG = _blocks(S.width, S.group_size), S.depth // S.group_size
    if S.routine == "trtllm" and S.experts is not None:
        expert = lead[0]
        rows = [B.call(bind(ExpertMatmulRow, experts=S.experts, depth=S.depth, format="e4m3"), expert, Coll(Array(S.experts, Array(S.depth, E4M3)), r.refs))
                for r in _per_row(weight, S.experts, S.width, S.depth, E4M3)]
        scales = [B.call(bind(ExpertMatmulRow, experts=S.experts, depth=KG, format="f32"), expert, Coll(Array(S.experts, Array(KG, F32)), r.refs))
                  for r in _per_row(weight_scale, S.experts, NB, KG, F32)]
        fixed = bind(ExpertMatmul, **{k: getattr(S, k) for k in STATICS} | {"experts": None})
        return B.call(fixed, x, x_scale, Coll(Array(S.width, Array(S.depth, E4M3)), concat([r.refs for r in rows])),
                      Coll(Array(NB, Array(KG, F32)), concat([r.refs for r in scales])))
    if S.routine == "trtllm":
        G = TRTLLM_BLOCK
        if S.quantization is None:
            parts = [B.batch(coordinate, weight[nb * G:(nb + 1) * G], weight_scale[nb], x, x_scale, axes=(0, None, None, None))
                     for nb in range(NB)]
            return Coll(Array(S.width, BF16), concat([p.refs for p in parts]))
        acc = bind(ExpertMatmulElementF32, depth=S.depth)
        groups = [B.call(ExpertMatmulGroupE4m3, B.batch(acc, weight[nb * G:(nb + 1) * G], weight_scale[nb], x, x_scale,
                                                       axes=(0, None, None, None))) for nb in range(NB)]
        return tuple_of(Coll(Array(S.width, E4M3), concat([g[0].refs for g in groups])),
                        Coll(Array(NB, F32), concat([g[1].refs for g in groups])))
    lead_axes = (None,) * (2 + len(lead))
    parts = []
    for nb in range(NB):
        n0, n1 = nb * S.group_size, min((nb + 1) * S.group_size, S.width)
        if S.experts is None:
            parts.append(B.batch(coordinate, x, x_scale, *lead, weight[n0:n1], weight_scale[nb], axes=lead_axes + (0, None)))
            continue
        L = F32.leaves
        scale = B.call(bind(ExpertMatmulRow, experts=S.experts, depth=KG, format="f32"), lead[0],
                       Coll(Array(S.experts, Array(KG, F32)), strided_view(weight_scale, L * nb * KG, L * KG, L * NB * KG, 1, L * S.experts * KG)))
        parts.append(B.batch(coordinate, x, x_scale, *lead, _expert_rows(weight, S.experts, S.width, S.depth, E4M3, n0, n1), scale,
                             axes=lead_axes + (0, None)))
    return Coll(Array(S.width, BF16), concat([p.refs for p in parts]))


def _per_row(stack: Coll, E: int, N: int, K: int, word) -> list[Coll]:
    """Row n of every expert of a row-major [E][N][K] stack, for each n: no gates."""
    L = word.leaves
    return [Coll(Array(E, Array(K, word)), strided_view(stack, L * n * K, L * K, L * N * K, 1, L * E * K)) for n in range(N)]


ExpertMatmul = CompositeDefinition("ExpertMatmul", 1, STATICS, _signature, _body, doc=_body.__doc__, conformance="exact-model-tested")


# --- the launch rule ------------------------------------------------------------------------------------------------------------

@cache
def _dots() -> dict[str, object]:
    return {"qgmma": BG.HopperE4m3QgmmaDot32, "mmav2": BG.HopperE4m3MmaV2Dot32, "qmma": BG.BlackwellE4m3QmmaDot32}


def triton_e4m3_dot(major: int, bm: int, bn: int, warps: int, swap: bool):
    """The e4m3 k32 step Triton lowers a block-FP8 `fused_moe_kernel` tile's `tl.dot` to on a device of compute capability
    ``major``.x: on 9, wgmma when the warps are a multiple of 4 and the dot's M (BLOCK_SIZE_N under SWAP_AB) a multiple of 64
    and N of 16, else MMAv2 on operands widened to f16; on 10 (no SWAP_AB), tcgen05 when the warps are 4 or 8, BLOCK_SIZE_M a
    multiple of 64 and BLOCK_SIZE_N of 16, else MMAv2."""
    d = _dots()
    if major == 9:
        m, n = (bn, bm) if swap else (bm, bn)
        return d["qgmma"] if warps % 4 == 0 and m % 64 == 0 and n % 16 == 0 else d["mmav2"]
    if major == 10 and not swap:
        return d["qmma"] if warps in (4, 8) and bm % 64 == 0 and bn % 16 == 0 else d["mmav2"]
    raise ValueError(f"no fused_moe_kernel e4m3 step rule for cc {major}.x with SWAP_AB={swap}")


def launch(*, routine: str, capability: tuple[int, int], experts: int | None, depth: int, width: int,
           block: int | None = None,
           routed_weight: bool = False, tile: tuple[int, int, int, int] | None = None, step=None,
           quantization: str | None = None) -> dict:
    """`ExpertMatmul_v1`'s statics for one launch. ``routine`` "triton" is a `fused_moe_kernel` launch: ``tile`` its
    (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, warps), ``block`` the weights' scale block (None: bf16 weights, whose k16 step
    ``step`` is the target's), ``routed_weight`` its MUL_ROUTED_WEIGHT. "trtllm" is a GEMM of the trtllm-gen block-scaled MoE,
    ``quantization`` "e4m3" for the first (its e4m3 epilogue) and None for the second."""
    S = dict(experts=experts, depth=depth, width=width, routed_weight=routed_weight, depth_tile=None, scale_order=None,
             quantization=quantization)
    if routine == "trtllm":
        return S | dict(format="e4m3", routine="trtllm", step=None, group_size=TRTLLM_BLOCK)
    if routine != "triton":
        raise ValueError(f"no launch rule for routine {routine!r}")
    if block is None:
        if step is None:
            raise ValueError("a bf16 fused_moe_kernel launch binds the target's k16 step: step is required")
        return S | dict(format="bf16", routine="triton", step=step, group_size=None)
    bm, bn, bk, warps = tile
    swap = capability == (9, 0) and bm < 64 and bn >= 64
    return S | dict(format="e4m3", routine="triton", step=triton_e4m3_dot(capability[0], bm, bn, warps, swap), group_size=block,
                    depth_tile=min(bk, block), scale_order="weight_first" if swap else "activation_first")

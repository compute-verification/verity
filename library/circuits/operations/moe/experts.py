"""The routed experts' GEMM on one (token, slot) pair: ``y = x @ W[e]^T``, the expert's rows gathered from the stack by the
pair's expert id (or given), in bf16 or in e4m3 with block scales.

    Experts_v1{E, K, N, FORMAT, ROUTINE, ROUTED_WEIGHT, DOT, G, KB, SWAP, QUANTIZATION}
        FORMAT "bf16":  (x: K bf16, [expert: i32], [routed_weight: f32], weight: [E x] N x K bf16) -> N bf16
        FORMAT "e4m3":  (x: K e4m3, x_scale: K/G f32, [expert], [routed_weight], weight: [E x] N x K e4m3,
                         weight_scale: [E x] cdiv(N, G) x K/G f32) -> N bf16
        QUANTIZATION "e4m3": -> (N e4m3, N/G f32), each G output columns quantised by their absmax

``E`` None: ``weight`` is the one expert's rows and there is no ``expert`` port; else the stack of E experts, its rows read by
the multiplexer tree over the id's bits (an id outside [0, E) selects NaN words). ``ROUTED_WEIGHT`` multiplies the f32
accumulator by the pair's weight before the one bf16 conversion. ``ROUTINE`` is the kernel:

* "triton", `fused_moe_kernel`: bf16, an ascending chain of ``DOT`` k16 steps from +0, then RN to bf16; e4m3, per K tile of
  ``KB`` a fresh chain of KB/32 ``DOT`` k32 steps, promoted as ``acc = FFMA(FMUL(d, x_scale), weight_scale, acc)`` (the two
  scales in the other order under ``SWAP``), G the scale block.
* "trtllm", the trtllm-gen block-scaled batched GEMM (e4m3, G = 128): per 128-wide K block four k32 steps at unit scales from
  +0, promoted as ``acc = FFMA(FMUL.FTZ(weight_scale, x_scale), d, acc)``; then the saturating bf16 conversion, or under
  QUANTIZATION the GEMM's own e4m3 epilogue. ``DOT``, ``KB`` and ``SWAP`` are None: the routine fixes them.

Each output word is one `ExpertsCoordinate_v1` (with E, its rows gathered by `ExpertsRow_v1`, then the coordinate at E None);
under QUANTIZATION each G columns' `ExpertsBlockAccumulator_v1` words go through `ExpertsQuantizeGroup_v1`.
`ExpertsCoordinateChunk_v1` is a Triton e4m3 coordinate cut along K, for a partition that cuts there. `launch` binds the
statics of a launch.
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

__all__ = ["Experts", "ExpertsBlockAccumulator", "ExpertsBlockPromotion", "ExpertsCoordinate", "ExpertsCoordinateChunk",
           "ExpertsQuantizeGroup", "ExpertsRow", "F32ToBf16Satfinite", "launch"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
E4M3 = Array(8, BL.BIT)
I32 = Array(32, BL.BIT)
WORDS = {"bf16": BF16, "e4m3": E4M3, "f32": F32}

ROUTINES = {"triton": ("bf16", "e4m3"), "trtllm": ("e4m3",)}
#: the trtllm-gen GEMM's scale block and K block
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
    if S.FORMAT not in WORDS:
        raise ValueError(f"ExpertsRow: no format {S.FORMAT!r} (formats: {sorted(WORDS)})")
    w = WORDS[S.FORMAT]
    return (("expert", I32), ("stack", Array(S.E, Array(S.K, w)))), Array(S.K, w)


def _row(B, S, expert, stack):
    """``row[k] = stack[expert][k]``: one gather over the E experts' words per k."""
    return B.batch(_gathers()[S.FORMAT](S.E), expert, _columns(stack, S.E, S.K, WORDS[S.FORMAT]), axes=(None, 0))


ExpertsRow = CompositeDefinition("ExpertsRow", 1, ("E", "K", "FORMAT"), _row_signature, _row, doc=_row.__doc__,
                                 conformance="exact-model-tested")


# --- the statics ----------------------------------------------------------------------------------------------------------------

def _check(S, coordinate: bool = False) -> None:
    """Refuse (ValueError) statics no routine takes."""
    if S.ROUTINE not in ROUTINES or S.FORMAT not in ROUTINES[S.ROUTINE]:
        raise ValueError(f"Experts: no {S.FORMAT!r} routine {S.ROUTINE!r} (routines: {ROUTINES})")
    if S.E is not None and not (isinstance(S.E, int) and S.E >= 1):
        raise ValueError(f"Experts: E is a number of experts or None, not {S.E!r}")
    quantization = None if coordinate else S.QUANTIZATION
    if S.ROUTINE == "trtllm":
        if (S.DOT, S.KB, S.SWAP, S.ROUTED_WEIGHT) != (None, None, None, False) or S.G != TRTLLM_BLOCK:
            raise ValueError(f"Experts: the trtllm routine fixes DOT, KB and SWAP (None), G = {TRTLLM_BLOCK} and weighs no output")
        if not (S.K > 0 and S.K % TRTLLM_BLOCK == 0) or (not coordinate and S.N % TRTLLM_BLOCK):
            raise ValueError(f"Experts: the trtllm routine needs K and N multiples of {TRTLLM_BLOCK} (K={S.K}, N={S.N})")
        if quantization not in (None, "e4m3"):
            raise ValueError(f"Experts: no quantization {quantization!r} (None or 'e4m3')")
        return
    if quantization is not None:
        raise ValueError("Experts: only the trtllm routine quantises its output")
    if not isinstance(S.ROUTED_WEIGHT, bool):
        raise ValueError(f"Experts: ROUTED_WEIGHT is a boolean, not {S.ROUTED_WEIGHT!r}")
    if S.FORMAT == "bf16":
        if (S.G, S.KB, S.SWAP) != (None, None, None) or S.K % 16:
            raise ValueError(f"Experts: bf16 takes no G, KB or SWAP and K a multiple of 16 (K={S.K})")
        return
    if not (isinstance(S.SWAP, bool) and S.KB and S.KB % 32 == 0 and S.G and S.G % S.KB == 0 and S.K % S.G == 0):
        raise ValueError(f"Experts: e4m3 needs KB % 32 == 0, G % KB == 0, K % G == 0 and SWAP a boolean "
                         f"(K={S.K}, G={S.G}, KB={S.KB}, SWAP={S.SWAP!r})")


def _routed(S) -> tuple:
    return (("routed_weight", F32),) if S.ROUTED_WEIGHT else ()


def _expert(S) -> tuple:
    return () if S.E is None else (("expert", I32),)


def _stacked(S, t):
    return t if S.E is None else Array(S.E, t)


# --- one output word ------------------------------------------------------------------------------------------------------------

COORDINATE_STATICS = ("E", "K", "FORMAT", "ROUTINE", "ROUTED_WEIGHT", "DOT", "G", "KB", "SWAP")


def _coordinate_signature(S):
    _check(S, coordinate=True)
    w = WORDS[S.FORMAT]
    if S.FORMAT == "bf16":
        return (("x", Array(S.K, BF16)),) + _expert(S) + _routed(S) + (("row", _stacked(S, Array(S.K, BF16))),), BF16
    scale = ("x_scale", Array(S.K // S.G, F32))
    if S.ROUTINE == "trtllm" and S.E is None:
        return (("row", Array(S.K, w)), ("row_scale", Array(S.K // S.G, F32)), ("x", Array(S.K, w)), scale), BF16
    row_scale = ("row_scale", Array(S.K // S.G, F32) if S.ROUTINE == "triton" else Array(S.E, Array(S.K // S.G, F32)))
    return (("x", Array(S.K, w)), scale) + _expert(S) + _routed(S) + (("row", _stacked(S, Array(S.K, w))), row_scale), BF16


def _triton_accumulator(B, S, x, x_scale, row, row_scale, acc=None):
    """Per K tile k ascending: d = KB/32 DOT steps from +0, then ``acc = FFMA(FMUL(d, a), b, acc)`` from +0 (or from ``acc``),
    (a, b) = (x_scale, row_scale)[kb], swapped under SWAP, kb = k KB / G."""
    zero = _Consts(B).word(0, 32)
    acc = zero if acc is None else acc
    for k in range(S.K // S.KB):
        d = zero
        for st in range(S.KB // 32):
            lo = k * S.KB + 32 * st
            d = B.call(S.DOT, d, x[lo:lo + 32], row[lo:lo + 32])
        kb = k * S.KB // S.G
        first, second = (row_scale[kb], x_scale[kb]) if S.SWAP else (x_scale[kb], row_scale[kb])
        acc = B.call(SC.F32Fma, B.call(SC.F32Mul, d, first), second, acc)
    return acc


def _coordinate(B, S, *ports):
    """One output word: with E, the expert's row gathered (`ExpertsRow_v1`) and then the coordinate at E None; at E None the
    routine's accumulator of x against the row, times the routed weight, converted to bf16."""
    if S.E is not None:
        fixed = bind(ExpertsCoordinate, **{k: getattr(S, k) for k in COORDINATE_STATICS} | {"E": None})
        if S.FORMAT == "bf16":
            x, expert, *routed, stack = ports
            return B.call(fixed, x, *routed, B.call(bind(ExpertsRow, E=S.E, K=S.K, FORMAT="bf16"), expert, stack))
        if S.ROUTINE == "trtllm":
            x, x_scale, expert, stack, stack_scale = ports
            row = B.call(bind(ExpertsRow, E=S.E, K=S.K, FORMAT="e4m3"), expert, stack)
            row_scale = B.call(bind(ExpertsRow, E=S.E, K=S.K // S.G, FORMAT="f32"), expert, stack_scale)
            return B.call(fixed, row, row_scale, x, x_scale)
        x, x_scale, expert, *routed, stack, row_scale = ports
        return B.call(fixed, x, x_scale, *routed, B.call(bind(ExpertsRow, E=S.E, K=S.K, FORMAT="e4m3"), expert, stack), row_scale)
    if S.FORMAT == "bf16":
        x, *routed, row = ports
        if not routed:
            return B.call(bind(BG.GemmCoordinate, K=S.K, DOT=S.DOT), x, row)
        acc = B.call(bind(BG.DotBf16, K=S.K, DOT=S.DOT), x, row)
        return B.call(BG.F2fpBf16, B.call(SC.F32Mul, acc, routed[0]))
    if S.ROUTINE == "trtllm":
        row, row_scale, x, x_scale = ports
        return B.call(F32ToBf16Satfinite, B.call(bind(ExpertsBlockAccumulator, K=S.K), row, row_scale, x, x_scale))
    x, x_scale, *routed, row, row_scale = ports
    acc = _triton_accumulator(B, S, x, x_scale, row, row_scale)
    return B.call(BG.F2fpBf16, B.call(SC.F32Mul, acc, routed[0]) if routed else acc)


ExpertsCoordinate = CompositeDefinition("ExpertsCoordinate", 1, COORDINATE_STATICS, _coordinate_signature, _coordinate,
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


ExpertsBlockPromotion = CompositeDefinition("ExpertsBlockPromotion", 1, (), _promotion_signature, _promotion, doc=_promotion.__doc__,
                                            conformance="exact-model-tested")


def _accumulator_signature(S):
    if not (S.K > 0 and S.K % TRTLLM_BLOCK == 0):
        raise ValueError(f"ExpertsBlockAccumulator: K is a multiple of {TRTLLM_BLOCK} (K={S.K})")
    kb = S.K // TRTLLM_BLOCK
    return (("row", Array(S.K, E4M3)), ("row_scale", Array(kb, F32)), ("x", Array(S.K, E4M3)), ("x_scale", Array(kb, F32))), F32


def _accumulator(B, S, row, row_scale, x, x_scale):
    """The trtllm routine's f32 accumulator: `ExpertsBlockPromotion_v1` over the K/128 blocks in order from +0."""
    acc = _Consts(B).word(0, 32)
    for kb in range(S.K // TRTLLM_BLOCK):
        sl = slice(kb * TRTLLM_BLOCK, (kb + 1) * TRTLLM_BLOCK)
        acc = B.call(ExpertsBlockPromotion, acc, row[sl], row_scale[kb], x[sl], x_scale[kb])
    return acc


ExpertsBlockAccumulator = CompositeDefinition("ExpertsBlockAccumulator", 1, ("K",), _accumulator_signature, _accumulator,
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


ExpertsQuantizeGroup = CompositeDefinition("ExpertsQuantizeGroup", 1, (), _quantize_signature, _quantize, doc=_quantize.__doc__,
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
    if not (isinstance(S.FIRST, bool) and isinstance(S.LAST, bool)):
        raise ValueError(f"ExpertsCoordinateChunk: FIRST and LAST are booleans, not {S.FIRST!r} and {S.LAST!r}")
    _check(_triton_e4m3(S), coordinate=True)
    acc = () if S.FIRST else (("acc", F32),)
    return ((("x", Array(S.K, E4M3)), ("x_scale", Array(S.K // S.G, F32)), ("expert", I32)) + acc
            + (("stack", Array(S.E, Array(S.K, E4M3))), ("stack_scale", Array(S.E, Array(S.K // S.G, F32))))), BF16 if S.LAST else F32


def _triton_e4m3(S):
    from types import SimpleNamespace

    return SimpleNamespace(E=S.E, K=S.K, N=1, FORMAT="e4m3", ROUTINE="triton", ROUTED_WEIGHT=False, DOT=S.DOT, G=S.G, KB=S.KB,
                           SWAP=S.SWAP, QUANTIZATION=None)


def _chunk(B, S, x, x_scale, expert, *rest):
    """K consecutive weights of a longer Triton e4m3 coordinate of expert ``expert``: its K/KB tiles continuing ``acc`` (+0 when
    FIRST), then the bf16 conversion when LAST, else the f32 accumulator, the next chunk's ``acc``."""
    stack, stack_scale = rest[-2:]
    row = B.call(bind(ExpertsRow, E=S.E, K=S.K, FORMAT="e4m3"), expert, stack)
    row_scale = B.call(bind(ExpertsRow, E=S.E, K=S.K // S.G, FORMAT="f32"), expert, stack_scale)
    acc = _triton_accumulator(B, S, x, x_scale, row, row_scale, None if S.FIRST else rest[0])
    return B.call(BG.F2fpBf16, acc) if S.LAST else acc


ExpertsCoordinateChunk = CompositeDefinition("ExpertsCoordinateChunk", 1, ("E", "K", "G", "KB", "SWAP", "DOT", "FIRST", "LAST"),
                                             _chunk_signature, _chunk, doc=_chunk.__doc__, conformance="exact-model-tested")


# --- the operation --------------------------------------------------------------------------------------------------------------

STATICS = ("E", "K", "N", "FORMAT", "ROUTINE", "ROUTED_WEIGHT", "DOT", "G", "KB", "SWAP", "QUANTIZATION")


def _signature(S):
    _check(S)
    w = WORDS[S.FORMAT]
    weight = ("weight", _stacked(S, Array(S.N, Array(S.K, w))))
    if S.FORMAT == "bf16":
        ins = (("x", Array(S.K, BF16)),) + _expert(S) + _routed(S) + (weight,)
    else:
        scales = ("weight_scale", _stacked(S, Array(_blocks(S.N, S.G), Array(S.K // S.G, F32))))
        lead = (("x", Array(S.K, w)), ("x_scale", Array(S.K // S.G, F32)))
        ins = lead + _expert(S) + _routed(S) + (weight, scales)
    if S.QUANTIZATION is None:
        return ins, Array(S.N, BF16)
    return ins, Tuple(Array(S.N, E4M3), Array(S.N // S.G, F32))


def _body(B, S, x, *ports):
    """y[n] = `ExpertsCoordinate_v1`; with E, each weight block's scales of the expert gathered once and read by its columns
    (trtllm: the expert's rows and scales gathered whole, then the GEMM at E None); under QUANTIZATION, each G columns'
    `ExpertsBlockAccumulator_v1` words through `ExpertsQuantizeGroup_v1`."""
    coordinate = bind(ExpertsCoordinate, **{k: getattr(S, k) for k in COORDINATE_STATICS})
    if S.FORMAT == "bf16":
        *lead, weight = ports
        if S.E is None:
            return B.batch(coordinate, x, *lead, weight, axes=(None,) * (1 + len(lead)) + (0,))
        return B.batch(coordinate, x, *lead, _expert_rows(weight, S.E, S.N, S.K, BF16), axes=(None,) * (1 + len(lead)) + (0,))
    x_scale, *lead, weight, weight_scale = ports
    NB, KG = _blocks(S.N, S.G), S.K // S.G
    if S.ROUTINE == "trtllm" and S.E is not None:
        expert = lead[0]
        rows = [B.call(bind(ExpertsRow, E=S.E, K=S.K, FORMAT="e4m3"), expert, Coll(Array(S.E, Array(S.K, E4M3)), r.refs))
                for r in _per_row(weight, S.E, S.N, S.K, E4M3)]
        scales = [B.call(bind(ExpertsRow, E=S.E, K=KG, FORMAT="f32"), expert, Coll(Array(S.E, Array(KG, F32)), r.refs))
                  for r in _per_row(weight_scale, S.E, NB, KG, F32)]
        fixed = bind(Experts, **{k: getattr(S, k) for k in STATICS} | {"E": None})
        return B.call(fixed, x, x_scale, Coll(Array(S.N, Array(S.K, E4M3)), concat([r.refs for r in rows])),
                      Coll(Array(NB, Array(KG, F32)), concat([r.refs for r in scales])))
    if S.ROUTINE == "trtllm":
        G = TRTLLM_BLOCK
        if S.QUANTIZATION is None:
            parts = [B.batch(coordinate, weight[nb * G:(nb + 1) * G], weight_scale[nb], x, x_scale, axes=(0, None, None, None))
                     for nb in range(NB)]
            return Coll(Array(S.N, BF16), concat([p.refs for p in parts]))
        acc = bind(ExpertsBlockAccumulator, K=S.K)
        groups = [B.call(ExpertsQuantizeGroup, B.batch(acc, weight[nb * G:(nb + 1) * G], weight_scale[nb], x, x_scale,
                                                       axes=(0, None, None, None))) for nb in range(NB)]
        return tuple_of(Coll(Array(S.N, E4M3), concat([g[0].refs for g in groups])),
                        Coll(Array(NB, F32), concat([g[1].refs for g in groups])))
    lead_axes = (None,) * (2 + len(lead))
    parts = []
    for nb in range(NB):
        n0, n1 = nb * S.G, min((nb + 1) * S.G, S.N)
        if S.E is None:
            parts.append(B.batch(coordinate, x, x_scale, *lead, weight[n0:n1], weight_scale[nb], axes=lead_axes + (0, None)))
            continue
        L = F32.leaves
        scale = B.call(bind(ExpertsRow, E=S.E, K=KG, FORMAT="f32"), lead[0],
                       Coll(Array(S.E, Array(KG, F32)), strided_view(weight_scale, L * nb * KG, L * KG, L * NB * KG, 1, L * S.E * KG)))
        parts.append(B.batch(coordinate, x, x_scale, *lead, _expert_rows(weight, S.E, S.N, S.K, E4M3, n0, n1), scale,
                             axes=lead_axes + (0, None)))
    return Coll(Array(S.N, BF16), concat([p.refs for p in parts]))


def _per_row(stack: Coll, E: int, N: int, K: int, word) -> list[Coll]:
    """Row n of every expert of a row-major [E][N][K] stack, for each n: no gates."""
    L = word.leaves
    return [Coll(Array(E, Array(K, word)), strided_view(stack, L * n * K, L * K, L * N * K, 1, L * E * K)) for n in range(N)]


Experts = CompositeDefinition("Experts", 1, STATICS, _signature, _body, doc=_body.__doc__, conformance="exact-model-tested")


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


def launch(*, routine: str, capability: tuple[int, int], experts: int | None, k: int, n: int, block: int | None = None,
           routed_weight: bool = False, tile: tuple[int, int, int, int] | None = None, dot=None,
           quantization: str | None = None) -> dict:
    """`Experts_v1`'s statics for one launch. ``routine`` "triton" is a `fused_moe_kernel` launch: ``tile`` its
    (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, warps), ``block`` the weights' scale block (None: bf16 weights, whose k16 step
    ``dot`` is the target's), ``routed_weight`` its MUL_ROUTED_WEIGHT. "trtllm" is a GEMM of the trtllm-gen block-scaled MoE,
    ``quantization`` "e4m3" for the first (its e4m3 epilogue) and None for the second."""
    S = dict(E=experts, K=k, N=n, ROUTED_WEIGHT=routed_weight, KB=None, SWAP=None, QUANTIZATION=quantization)
    if routine == "trtllm":
        return S | dict(FORMAT="e4m3", ROUTINE="trtllm", DOT=None, G=TRTLLM_BLOCK)
    if routine != "triton":
        raise ValueError(f"no launch rule for routine {routine!r}")
    if block is None:
        if dot is None:
            raise ValueError("a bf16 fused_moe_kernel launch binds the target's k16 step: dot is required")
        return S | dict(FORMAT="bf16", ROUTINE="triton", DOT=dot, G=None)
    bm, bn, bk, warps = tile
    swap = capability == (9, 0) and bm < 64 and bn >= 64
    return S | dict(FORMAT="e4m3", ROUTINE="triton", DOT=triton_e4m3_dot(capability[0], bm, bn, warps, swap), G=block,
                    KB=min(bk, block), SWAP=swap)

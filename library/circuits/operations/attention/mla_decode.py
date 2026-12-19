"""Multi-head latent attention decode over a sparse FP8 cache: one decode token's heads over its cache rows, in splits.

    MlaDecode_v1{routine, heads, splits, window, nope_size, rope_size, group_size, tile, instruction}
        (q: heads x (nope_size + rope_size) bf16, nope: N x nope_size e4m3, scales: N x nope_size/group_size e8m0,
         rope: N x rope_size bf16, index: N i32, window_length: i32, [extra_length: i32], sink: heads f32, scale: f32)
        -> heads x (nope_size + rope_size) bf16

N = splits[-1] tile rows: the token's ``window`` window rows, then its extra rows. ``splits`` = (0, b1, ..., NB) bounds each
split's tiles. ``scale`` is the kernel's ``softmax_scale * log2 e`` word. Each row is staged once (`MlaDecodeRow_v1`, its
validity `MlaDecodeRowValid_v1`), then head h is `MlaDecodeHead_v1`: one split writing bf16 with the sink folded in, or every
split's f32 partial and lse (`MlaDecodeSplit_v1` over `MlaDecodeTile_v1`) merged by `MlaDecodeCombine_v1`.

``routine`` is the kernel: "flashmla", FlashMLA's Hopper sparse FP8 decode (non-fast-math libm: exp2f, log2f, __fdividef).
Each Definition but the validity is one traced circuit. `launch` binds the statics."""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, and_reduce, sub
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.refs import Coll, array_of, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

__all__ = ["INSTRUCTIONS", "ROUTINES", "MlaDecode", "MlaDecodeCombine", "MlaDecodeHead", "MlaDecodeRow", "MlaDecodeRowValid",
           "MlaDecodeSplit", "MlaDecodeTile", "launch"]

BIT = BL.BIT
BF16 = Array(16, BIT)
F32 = I32 = Array(32, BIT)
E8 = Array(8, BIT)

INSTRUCTIONS = {"hopper_wgmma": BG.HopperBF16WgmmaDot16}
ROUTINES = ("flashmla",)

M32 = 0xFFFFFFFF
#: the running max at a split's start (-1e30)
F_MAX_INIT = 0xF149F2CA
F_NINF, F_PINF, F_ONE = 0xFF800000, 0x7F800000, 0x3F800000
#: CUDART_L2E_F
L2E = 0x3FB8AA3B


def _ops(B):
    """The steps (`flashmla.Ops` over bits), the libm pieces and the f32 operations being the math operations' Definitions."""
    from op_circuits.registry import boolean_flashmla as BF

    return BF.bit_ops(B)


def _flat(name: str, statics: tuple, signature, body) -> CompositeDefinition:
    """``body`` traced as one circuit per binding."""
    from op_circuits.registry.boolean_dsa import replayed

    inner = CompositeDefinition(name, 1, statics, signature, body, doc=body.__doc__ or "", register=False)
    return EW.specialized(name, 1, statics, replayed(inner, statics, signature), signature, doc=body.__doc__ or "")


def _lane(c: int) -> int:
    return (c % 8) // 2


def _staged(D: int):
    """A staged row: its D bf16 elements and its validity bit."""
    return Tuple(Array(D, BF16), BIT)


# --- a cache row --------------------------------------------------------------------------------------------------------------------

def _row_valid(C, idx, n, pos):
    """idx != -1 and pos < len (signed)."""
    flip = lambda x: list(x[:31]) + [NOT(x[31])]  # noqa: E731
    return [C.AND(NOT(and_reduce(C, idx)), sub(C, flip(pos), flip(n), 32)[1])]


MlaDecodeRowValid = definition("MlaDecodeRowValid", 1, _row_valid, (("index", I32), ("length", I32), ("position", I32)), BIT,
                               doc="A row is valid iff its index is not -1 and its position is below its segment's length.")


def _row_signature(S):
    if S.nope_size < 1 or S.rope_size < 0 or S.group_size < 1 or S.nope_size % S.group_size:
        raise ValueError(f"MlaDecodeRow: group_size {S.group_size} divides nope_size {S.nope_size}, rope_size {S.rope_size} >= 0")
    return ((("nope", Array(S.nope_size, E8)), ("scales", Array(S.nope_size // S.group_size, E8)), ("rope", Array(S.rope_size, BF16)),
             ("valid", BIT)), Array(S.nope_size + S.rope_size, BF16))


def _row(B, S, nope, scales, rope, valid):
    """NoPE element d is bf16(e4m3 nope[d]) * bf16(e8m0 scales[d / group_size]), then the RoPE elements; +0 when invalid."""
    o = _ops(B)
    z = o.half(0)
    sc = [o.e8m0(scales[j]) for j in range(S.nope_size // S.group_size)]
    x = [o.bsel(valid, o.bmul(o.cvt(o.e4m3(nope[d])), sc[d // S.group_size]), z) for d in range(S.nope_size)]
    return array_of(x + [o.bsel(valid, rope[d], z) for d in range(S.rope_size)])


MlaDecodeRow = _flat("MlaDecodeRow", ("nope_size", "rope_size", "group_size"), _row_signature, _row)


# --- a tile, a split --------------------------------------------------------------------------------------------------------------

def _tile_signature(S):
    if S.head_size % 16 or S.tile % 16 or S.tile < 16 or S.instruction not in INSTRUCTIONS:
        raise ValueError(f"MlaDecodeTile: head_size {S.head_size} and tile {S.tile} are multiples of 16, instruction in "
                         f"{sorted(INSTRUCTIONS)}")
    D = S.head_size
    state = () if S.first else (("negative_max", F32), ("l_prev", Array(4, F32)), ("o_prev", Array(D, F32)))
    return ((("q", Array(D, BF16)), ("k", Array(S.tile, _staged(D)))) + state + (("scale", F32),),
            Tuple(F32, Array(4, F32), Array(D, F32)))


def _tile(B, S, q, k, *rest):
    """s[c] = valid ? dot(q, k[c]) : -inf; m' = fmaxf(max(s) * scale, m); r = exp2f(m - m'); P = exp2f(s * scale - m');
    l = l r + lane sums of P; o = o r + bf16(P) V. The state carries -m; a split's first tile starts from m = -1e30, l = o = 0."""
    *state, scale = rest
    o, D, BN = _ops(B), S.head_size, S.tile
    DOT = INSTRUCTIONS[S.instruction]
    dot = bind(BG.DotBf16, K=D, DOT=DOT)
    RS = D * 16 + 1
    ninf = o.word(F_NINF)
    s = [o.sel(k[c][1], B.call(dot, q, k[c][0]), ninf) for c in range(BN)]
    bmax = ninf
    for c in range(BN):
        bmax = o.fmax(bmax, s[c])
    m_old = o.word(F_MAX_INIT) if S.first else o.neg(state[0])
    nm = o.neg(o.fmax(o.mul(bmax, scale), m_old))
    r = None if S.first else o.exp2(o.add(m_old, nm))
    p = [o.exp2(o.fma(s[c], scale, nm)) for c in range(BN)]
    lanes = []
    for t in range(4):
        cols = [c for c in range(BN) if _lane(c) == t]
        acc = p[cols[0]]
        for c in cols[1:]:
            acc = o.add(acc, p[c])
        lanes.append(acc if S.first else o.fma(state[1][t], r, acc))
    pb = [o.cvt(x) for x in p]
    out = [o.word(0)] * D if S.first else list(B.batch(o._defs["mul"], state[2], r, axes=(0, None)))
    for k0 in range(0, BN, 16):
        prow = Coll(Array(16, BF16), concat([pb[k0 + j].refs for j in range(16)]))
        vt = Coll(Array(D, Array(16, BF16)), concat([strided_view(k, k0 * RS + d * 16, 16, RS, 1, 256) for d in range(D)]))
        out = list(B.batch(DOT, array_of(out), prow, vt, axes=(0, None, 0)))
    return tuple_of(nm, array_of(lanes), array_of(out))


MlaDecodeTile = _flat("MlaDecodeTile", ("head_size", "tile", "first", "instruction"), _tile_signature, _tile)


def _split_signature(S):
    if S.tiles < 1:
        raise ValueError(f"MlaDecodeSplit: {S.tiles} tiles")
    args = (("q", Array(S.head_size, BF16)), ("k", Array(S.tiles * S.tile, _staged(S.head_size))))
    if S.partial:
        return args + (("scale", F32),), Tuple(Array(S.head_size, F32), F32)
    return args + (("sink", F32), ("scale", F32)), Array(S.head_size, BF16)


def _split(B, S, q, k, *rest):
    """The split's tiles in order, then L = (l0 + l1) + (l2 + l3): bf16(o / (L + exp2f(sink log2 e - m))), or (partial) o / L in
    f32 and lse = log2f(L) + m; L = 0 gives 0 (and lse -inf)."""
    *sink, scale = rest
    o, BN = _ops(B), S.tile
    nm = l = acc = None
    for b in range(S.tiles):
        tile = bind(MlaDecodeTile, head_size=S.head_size, tile=BN, first=b == 0, instruction=S.instruction)
        kb = k[b * BN:(b + 1) * BN]
        res = B.call(tile, q, kb, scale) if b == 0 else B.call(tile, q, kb, nm, l, acc, scale)
        nm, l, acc = res[0], res[1], res[2]
    total = o.add(o.add(l[0], l[1]), o.add(l[2], l[3]))
    empty = o.eq(total, o.word(0))
    mul = o._defs["mul"]
    if not S.partial:
        den = o.add(total, o.exp2(o.add(o.mul(sink[0], o.word(L2E)), nm)))
        weight = o.sel(empty, o.word(0), o.rcp1(den))
        return B.batch(o._defs["cvt"], B.batch(mul, acc, weight, axes=(0, None)), axes=(0,))
    weight = o.sel(empty, o.word(0), o.rcp1(total))
    lse = o.sel(empty, o.word(F_NINF), o.add(o.log2(total), o.neg(nm)))
    return tuple_of(B.batch(mul, acc, weight, axes=(0, None)), lse)


MlaDecodeSplit = _flat("MlaDecodeSplit", ("tiles", "head_size", "tile", "partial", "instruction"), _split_signature, _split)


# --- the combine, a head ------------------------------------------------------------------------------------------------------------

def _combine_signature(S):
    if S.splits < 2:
        raise ValueError(f"MlaDecodeCombine: {S.splits} splits (one split writes its own output)")
    return ((("lse", Array(S.splits, F32)), ("partial", Array(S.splits, Array(S.head_size, F32))), ("sink", F32)),
            Array(S.head_size, BF16))


def _halving(vals: list, op):
    while len(vals) > 1:
        h = len(vals) // 2
        vals = [op(vals[t], vals[t + h]) for t in range(h)]
    return vals[0]


def _combine(B, S, lse, partial, sink):
    """g = log2 of the splits' sum of exp2f(lse - max) (32 lanes, then a halving tree) + max, the sink folded in; out =
    bf16(fma chain over the splits of exp2f(lse[s] - g) partial[s])."""
    o, NS = _ops(B), S.splits
    mx = o.word(F_NINF)
    for s in range(NS):
        mx = o.fmax(mx, lse[s])
    mx = o.guard(mx)
    nmx = o.neg(mx)
    e = [o.exp2(o.add(lse[s], nmx)) for s in range(NS)]
    lanes = []
    for ln in range(32):
        acc = None
        for s in range(ln, NS, 32):
            acc = e[s] if acc is None else o.add(acc, e[s])
        lanes.append(acc)
    total = _halving(lanes, lambda a, b: a if b is None else b if a is None else o.add(a, b))
    g = o.sel(o.eq(total, o.word(0)), o.word(F_PINF), o.add(o.log2(total), mx))
    sl2e = o.word(L2E)
    g_sink = o.add(g, o.log2(o.add(o.word(F_ONE), o.exp2(o.fma(sink, sl2e, o.neg(g))))))
    g_none = o.sel(o.eq(sink, o.word(F_NINF)), o.word(F_PINF), o.mul(sink, sl2e))
    ng = o.neg(o.sel(o.eq(g, o.word(F_PINF)), g_none, g_sink))
    res = o.word(0)
    for s in range(NS):
        w = o.exp2(o.add(lse[s], ng))
        res = B.batch(o._defs["fma"], w, partial[s], res, axes=(None, 0, None if s == 0 else 0))
    return B.batch(o._defs["cvt"], res, axes=(0,))


MlaDecodeCombine = _flat("MlaDecodeCombine", ("splits", "head_size"), _combine_signature, _combine)


def _check_splits(splits) -> int:
    sp = tuple(splits)
    if len(sp) < 2 or sp[0] != 0 or any(b <= a for a, b in zip(sp, sp[1:])):
        raise ValueError(f"MlaDecode: splits {sp} are (0, ..., NB), strictly increasing")
    return sp[-1]


def _head_signature(S):
    N = _check_splits(S.splits) * S.tile
    return ((("q", Array(S.head_size, BF16)), ("k", Array(N, _staged(S.head_size))), ("sink", F32), ("scale", F32)),
            Array(S.head_size, BF16))


def _head(B, S, q, k, sink, scale):
    """One split writing bf16, or each split's partial and lse and the combine."""
    sp, BN, D = tuple(S.splits), S.tile, S.head_size

    def split(n, partial):
        return bind(MlaDecodeSplit, tiles=n, head_size=D, tile=BN, partial=partial, instruction=S.instruction)
    if len(sp) == 2:
        return B.call(split(sp[1], False), q, k, sink, scale)
    parts = [B.call(split(b - a, True), q, k[a * BN:b * BN], scale) for a, b in zip(sp, sp[1:])]
    partial = Coll(Array(len(parts), Array(D, F32)), concat([p[0].refs for p in parts]))
    return B.call(bind(MlaDecodeCombine, splits=len(parts), head_size=D), array_of([p[1] for p in parts]), partial, sink)


MlaDecodeHead = _flat("MlaDecodeHead", ("splits", "head_size", "tile", "instruction"), _head_signature, _head)


# --- the operation ----------------------------------------------------------------------------------------------------------------

def _signature(S):
    if S.routine not in ROUTINES:
        raise ValueError(f"MlaDecode: no routine {S.routine!r} ({ROUTINES})")
    N, D = _check_splits(S.splits) * S.tile, S.nope_size + S.rope_size
    if S.window % S.tile or not S.tile <= S.window <= N:
        raise ValueError(f"MlaDecode: window {S.window} is a multiple of tile {S.tile} in [tile, {N}]")
    lengths = (("window_length", I32),) + ((("extra_length", I32),) if N > S.window else ())
    return ((("q", Array(S.heads, Array(D, BF16))), ("nope", Array(N, Array(S.nope_size, E8))),
             ("scales", Array(N, Array(S.nope_size // S.group_size, E8))), ("rope", Array(N, Array(S.rope_size, BF16))),
             ("index", Array(N, I32))) + lengths + (("sink", Array(S.heads, F32)), ("scale", F32)), Array(S.heads, Array(D, BF16)))


def _body(B, S, q, nope, scales, rope, index, *rest):
    """Each row's validity (window rows against window_length, extra rows against extra_length from position 0) and staging
    once, then `MlaDecodeHead_v1` per head."""
    *lengths, sink, scale = rest
    o, NW = _ops(B), S.window
    N = _check_splits(S.splits) * S.tile
    valid = [B.call(MlaDecodeRowValid, index[r], lengths[0], o.word(r)) if r < NW else
             B.call(MlaDecodeRowValid, index[r], lengths[1], o.word(r - NW)) for r in range(N)]
    row = bind(MlaDecodeRow, nope_size=S.nope_size, rope_size=S.rope_size, group_size=S.group_size)
    rows = B.batch(row, nope, scales, rope, Coll(Array(N, BIT), concat([v.refs for v in valid])), axes=(0, 0, 0, 0))
    staged = Coll(Array(N, _staged(S.nope_size + S.rope_size)), concat([x for r in range(N) for x in (rows[r].refs, valid[r].refs)]))
    head = bind(MlaDecodeHead, splits=tuple(S.splits), head_size=S.nope_size + S.rope_size, tile=S.tile, instruction=S.instruction)
    return B.batch(head, q, staged, sink, scale, axes=(0, None, 0, None))


MlaDecode = _flat("MlaDecode", ("routine", "heads", "splits", "window", "nope_size", "rope_size", "group_size", "tile",
                                "instruction"), _signature, _body)


# --- the launch rule ---------------------------------------------------------------------------------------------------------------

def launch(heads: int, splits, window: int, nope_size: int = 448, rope_size: int = 64, group_size: int = 64,
           tile: int = 64) -> dict:
    """The statics of one decode token on FlashMLA's sm90 sparse FP8 decode: its padded window rows and its split boundaries
    (``splits``, the scheduler's for the token's tiles) as the launch gives them."""
    _check_splits(splits)
    return dict(routine="flashmla", heads=heads, splits=tuple(splits), window=window, nope_size=nope_size, rope_size=rope_size,
                group_size=group_size, tile=tile, instruction="hopper_wgmma")

"""The token embedding's backward, the table's gradient (its forward is `embedding.TokenEmbedding_v1` on each token):
``embedding_dense_backward`` on CUDA (``padding_idx`` -1, no ``scale_grad_by_freq``).

    TokenEmbeddingBackward_v1{tokens, rows, width, format, routine}
        (token: tokens x 32 bits, gradient: tokens x width words) -> rows x width words

Row v is the sum of the gradient rows of the tokens whose id is v, in the kernel's order; a row no token has is +0, and a token
outside [0, rows) adds nothing. ``format`` is the gradient's word, "bf16" (Boolean, every rounding to bf16 F2FP's) or "f32"
(words, every add `F32Add_v2`); every NaN of an f32 add is 0x7FFFFFFF and nothing is flushed. ``routine`` is torch's kernel:
"feature_kernel" (``embedding_backward_feature_kernel``, at most 3072 tokens: in each chunk of 32 consecutive positions an id's
tokens are summed in f32 from the first one's gradient in position order, then ``grad_weight += scalar_t(sum)``) or
"partial_sums" (above 3072: the ids stable-sorted, partials of 10 of an id's tokens summed from +0 in position order, then the
partials from +0, stored as ``scalar_t``). The reference is `embedding_backward_reference`.

The circuit sorts the tokens' rows once by (id, position) (`sort_network`, each comparator a Swap, an id outside [0, rows) as
rows, so it lands in no row), scans the sorted ids once for each token's flags (Flags: seg, its id's first; start, a partial's
or a chunk's first; mark, its id's last when the id is below rows; and its shift), sums each feature's column of the sorted rows
in the kernel's order (Sum, whose out at an id's last token is the row's word), and routes each marked token's row to row id
(Route: down by the unmarked tokens before it, lowest bit first, then up by its id less the marked tokens before it, highest bit
first, under which no two rows meet; a row nothing reaches is +0). Each inner Call has a bf16 form on bits and an f32 form on
words (the F32 suffix), whose sort key is one word, id · 2^position_width + position.
"""
from __future__ import annotations

from typing import Any

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import (
    NOT,
    ONE,
    OR,
    add,
    and_reduce,
    const_bits,
    mux,
    or_reduce,
    sub,
)
from verity.circuits.defs import CompositeDefinition, bind, composite
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.scalar import gt_u
from verity.circuits.ops.fp32 import F32AddV2
from verity.circuits.ops.prims import const
from verity.circuits.ops.scalar import (
    BitAnd,
    BitNot,
    BitOr,
    I32Add,
    I32Eq,
    I32Le,
    SelectF32,
    SelectI32,
)
from verity.circuits.refs import (
    Affine,
    Coll,
    Explicit,
    Strided,
    array_of,
    broadcast,
    concat,
    strided_view,
    tuple_of,
)
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple, Value

from operations.attention.eager import transposes
from operations.math.int import BitwiseAnd, IntegerSubtract, UnsignedGreaterOrEqual
from operations.math.words import word

__all__ = ["ROUTINES", "TokenEmbeddingBackward", "launch", "sort_network"]

BIT = BL.BIT
F32 = Array(32, BIT)
BF16 = Array(16, BIT)
U32 = Array(32, BIT)
FLAGS = Array(2, BIT)
#: a token's one-bit flag as its own element, so an array of them is not one wide word
P1 = Array(1, BIT)
WORD, WBIT = Value(32), Value(1)
SEGMENT = Tuple(FLAGS, WBIT, WORD)
SEGMENT_CARRY = Tuple(WORD, WORD, WORD, WORD)
M32 = 0xFFFFFFFF
#: NROWS_PER_THREAD: the tokens of one partial sum
PARTIAL = 10
#: the most tokens the feature kernel takes, and the tokens of one of its chunks
FEATURE_MAX, CHUNK = 3072, 32
_CHUNK_BITS = CHUNK.bit_length() - 1
#: the tokens of one Flags or Sum Call, a proof block
RUN = 8192
LIMIT = 1 << 24
#: the most bits an f32 sort key may have: an `I32Le_v1` operand that is nonnegative compares as unsigned
KEY_BITS = 31
ROUTINES = ("feature_kernel", "partial_sums")
FORMATS = ("bf16", "f32")
_NAN = fp.F32_NAN_PTX
U32And, I32Sub = word(BitwiseAnd, width=32), word(IntegerSubtract, width=32)
U32Ge = word(UnsignedGreaterOrEqual, width=32)


def position_width(tokens: int) -> int:
    """The bits of a position among ``tokens``, at least 1."""
    return max(1, (tokens - 1).bit_length())


def id_width(rows: int) -> int:
    """The bits of a sort key's id: an id below ``rows``, or ``rows`` itself for every id outside [0, rows)."""
    return rows.bit_length()


def sort_network(n: int) -> list[list[tuple[int, int]]]:
    """Batcher's odd-even merge sort on n items as its stages of disjoint comparators (a, b), a < b, each putting the lesser key
    at a: the network on the next power of two without the comparators that reach an index of n or more."""
    N = 1 << (n - 1).bit_length() if n > 1 else 1
    stages, p = [], 1
    while p < N:
        k = p
        while k:
            s = [(i + j, i + j + k) for j in range(k % p, N - k, 2 * k) for i in range(min(k, N - j - k))
                 if (i + j) // (2 * p) == (i + j + k) // (2 * p) and i + j + k < n]
            if s:
                stages.append(s)
            k //= 2
        p *= 2
    return stages


# --- statics ---------------------------------------------------------------------------------------------------------------


def _out_of(k: str, v: Any, allowed) -> str | None:
    if isinstance(allowed, tuple) and isinstance(allowed[0], int):
        lo, hi = allowed
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            return f"{k} = {v!r} is outside {lo}..{hi}"
        return None
    return None if v in allowed else f"{k} = {v!r} is not one of {allowed}"


_RANGES: dict[str, Any] = {"tokens": (1, LIMIT), "rows": (1, LIMIT), "width": (1, LIMIT), "position_width": (1, 24),
                           "key_width": (1, 64), "shift_width": (1, 64), "routine": ROUTINES, "format": FORMATS}


def _key_refusal(np_: Any, rows: Any) -> str | None:
    if isinstance(np_, int) and isinstance(rows, int) and np_ + id_width(rows) > KEY_BITS:
        return (f"{np_} position bits and rows = {rows} make f32-form sort keys of {np_ + id_width(rows)} bits, past the "
                f"{KEY_BITS} a signed I32Le_v1 compares as unsigned")
    return None


def _refuse(*keys: str, words: bool = False):
    def refuse(b: dict) -> str | None:
        for k in keys:
            if b.get(k) is not None and (r := _out_of(k, b[k], _RANGES[k])):
                return r
        if b.get("bit") is not None and isinstance(b.get("shift_width"), int):
            if r := _out_of("bit", b["bit"], (0, b["shift_width"] - 1)):
                return r
        if words or b.get("format") == "f32":
            np_ = b.get("position_width")
            if np_ is None and isinstance(b.get("tokens"), int):
                np_ = position_width(b["tokens"])
            return _key_refusal(np_, b.get("rows"))
        return None
    return refuse


def _check(S: Any, *keys: str, words: bool = False) -> Any:
    if r := _refuse(*keys, words=words)({k: getattr(S, k) for k in (*keys, "bit") if hasattr(S, k)}):
        raise ValueError(r)
    return S


def _feature(S: Any) -> int:
    return int(S.routine == "feature_kernel")


# --- wiring helpers --------------------------------------------------------------------------------------------------------


def _gather(parts: list) -> Coll:
    """Colls of one type as an Array, each run of equal-length Affine slices of one value at a constant step one Strided."""
    out, i = [], 0
    while i < len(parts):
        r, j, step = parts[i].refs, i + 1, 0
        if isinstance(r, Affine) and j < len(parts):
            def at(q, k: int) -> bool:
                return isinstance(q, Affine) and (q.space, q.idx, q.count) == (r.space, r.idx, r.count) and q.base == r.base + k
            q = parts[j].refs
            step = q.base - r.base if isinstance(q, Affine) and at(q, q.base - r.base) else 0
            while step > 0 and j < len(parts) and at(parts[j].refs, (j - i) * step):
                j += 1
        n = j - i
        out.append(r if n == 1 else Affine(r.space, r.idx, r.base, r.count * n) if step == r.count
                   else Strided(r.space, r.idx, r.base, r.count, step, 1, r.count * n))
        i = j
    return Coll(Array(len(parts), parts[0].type), concat(out))


def _fields(parts: list[Coll], n: int, off: int, width: int, t) -> Coll:
    """Field (off, width) of each member of the Affine Arrays ``parts`` (their members' total ``n``) as one Array of type t."""
    refs = []
    for c in parts:
        m, L = c.type.n, c.type.elem.leaves
        refs.append(strided_view(c, off, width, L, 1, width * m))
    return Coll(Array(n, t), concat(refs))


def _zeros(B, t) -> Coll:
    z = B.call(BL.constant(0))
    return Coll(t, concat([z.refs] * t.leaves))


def _bits(B):
    return B.call(BL.constant(0)).refs[0], B.call(BL.constant(1)).refs[0]


def _c(B, v: int, w: int = 32) -> Coll:
    return B.call(const(w, v & M32))


# --- the bf16 form, on bits --------------------------------------------------------------------------------------------------


def _add(C, a, b):
    return fp.f32_add(C, a, b, nan_word=_NAN)


def _bf16(C, x):
    return fp.f32_to_bf16(C, x, W.BF16_NAN_F2FP)


def _eq(C, a, b):
    return and_reduce(C, [NOT(x ^ y) for x, y in zip(a, b)])


def plus_zero_bf16(C, g):
    """+0 + f32(g) for a bf16 word g, as an FADD makes it, in 39 ANDs: a NaN is 0x7FFFFFFF, -0 is +0, and every other word is
    itself widened."""
    e, m = or_reduce(C, g[7:15]), or_reduce(C, g[:7])
    nan = C.AND(and_reduce(C, g[7:15]), m)
    rest = OR(C, e, m)
    sign = C.AND(g[15], C.AND(rest, NOT(nan)))
    return [nan] * 16 + [OR(C, b, nan) for b in g[:15]] + [sign]


def _key(S: Any):
    NV = id_width(S.rows)
    return lambda C, t: mux(C, gt_u(C, const_bits(S.rows, 32), t), t[:NV], const_bits(S.rows, NV))


TokenEmbeddingBackwardKey = specialized(
    "TokenEmbeddingBackwardKey", 1, ("rows",), _key,
    lambda S: ((("token", U32),), Array(id_width(_check(S, "rows").rows), BIT)),
    doc="a token's id as the sort reads it: the token when below rows, else rows", refuse=_refuse("rows"))


def _swap(S: Any):
    def build(C, a, b, *w):
        x, y = w[:S.width], w[S.width:]
        s = gt_u(C, a, b)
        d = [[C.AND(s, u ^ v) for u, v in zip(p, q)] for p, q in [(a, b), *zip(x, y)]]
        lo = [[u ^ e for u, e in zip(p, f)] for p, f in zip([a, *x], d)]
        hi = [[v ^ e for v, e in zip(q, f)] for q, f in zip([b, *y], d)]
        return [lo[0], hi[0], *lo[1:], *hi[1:]]
    return build


def _swap_signature(S: Any):
    _check(S, "key_width", "width")
    k, r = Array(S.key_width, BIT), Array(S.width, BF16)
    return (("a", k), ("b", k), ("x", r), ("y", r)), Tuple(k, k, r, r)


TokenEmbeddingBackwardSwap = specialized(
    "TokenEmbeddingBackwardSwap", 1, ("key_width", "width"), _swap, _swap_signature,
    doc="one comparator of the sort: keys a and b with rows x and y, swapped when a > b (unsigned)",
    refuse=_refuse("key_width", "width"))


def _sort(B, S, token, gradient):
    M, H, NP = S.tokens, S.width, position_width(S.tokens)
    KB = NP + id_width(S.rows)
    ids = B.batch(bind(TokenEmbeddingBackwardKey, rows=S.rows), token, axes=(0,))
    bit = _bits(B)
    keys = [Coll(Array(KB, BIT), concat([Explicit(tuple(bit[(k >> i) & 1] for i in range(NP))), ids[k].refs])) for k in range(M)]
    rows = [gradient[k] for k in range(M)]
    swap = bind(TokenEmbeddingBackwardSwap, key_width=KB, width=H)
    for stage in sort_network(M):
        o = B.batch(swap, *(_gather([c[p[e]] for p in stage]) for c, e in ((keys, 0), (keys, 1), (rows, 0), (rows, 1))),
                    axes=(0,) * 4)
        for m, (a, b) in enumerate(stage):
            y = o[m]
            keys[a], keys[b], rows[a], rows[b] = y[0], y[1], y[2], y[3]
    return tuple_of(_gather(keys), _gather(rows))


def _sort_signature(S: Any):
    _check(S, "tokens", "rows", "width")
    M, H = S.tokens, S.width
    return ((("token", Array(M, U32)), ("gradient", Array(M, Array(H, BF16)))),
            Tuple(Array(M, Array(position_width(M) + id_width(S.rows), BIT)), Array(M, Array(H, BF16))))


TokenEmbeddingBackwardSort = CompositeDefinition(
    "TokenEmbeddingBackwardSort", 1, ("tokens", "rows", "width"), _sort_signature, _sort,
    doc="the tokens' gradient rows sorted by (id, position), each with its key, the position's bits then the id's: a Swap on "
        "each comparator of sort_network(tokens), a batch a stage", refuse=_refuse("tokens", "rows", "width"))


def _flags_types(rows: int, NP: int, feature: int):
    NV = id_width(rows)
    carry = Tuple(BIT, Array(NV, BIT), Array(NP if feature else 4, BIT), Array(NP, BIT), Array(NV, BIT))
    return carry, Tuple(FLAGS, P1, Array(NP + NV, BIT))


def _flags_element(S: Any):
    NV, NP, feature = id_width(S.rows), S.position_width, _feature(S)

    def build(C, started, prev, st, z, r, pos, i, nx, end):
        same = C.AND(started[0], _eq(C, i, prev))
        if feature:
            start, st = OR(C, NOT(same), or_reduce(C, [a ^ b for a, b in zip(pos[_CHUNK_BITS:], st[_CHUNK_BITS:])])), pos
        else:
            c = [C.AND(same, b) for b in st]
            start = and_reduce(C, [NOT(b) for b in c])
            nine = and_reduce(C, [c[0], NOT(c[1]), NOT(c[2]), c[3]])
            st = [b ^ C.AND(nine, b) for b in add(C, c, const_bits(1, 4), width=4)]
        mark = C.AND(OR(C, end[0], NOT(_eq(C, i, nx))), NOT(_eq(C, i, const_bits(S.rows, NV))))
        return [[ONE], i, st, add(C, z, [NOT(mark)], width=NP), add(C, r, [mark], width=NV), [NOT(same), start], [mark],
                z + sub(C, i, r, NV)[0]]
    return build


_FLAGS = ("rows", "position_width", "routine")


def _flags_element_signature(S: Any):
    _check(S, *_FLAGS)
    carry, out = _flags_types(S.rows, S.position_width, _feature(S))
    NV = id_width(S.rows)
    return ((("carry", carry), ("position", Array(S.position_width, BIT)), ("id", Array(NV, BIT)), ("next", Array(NV, BIT)),
             ("end", P1)), Tuple(carry, out))


TokenEmbeddingBackwardFlagsElement = specialized(
    "TokenEmbeddingBackwardFlagsElement", 1, _FLAGS, _flags_element, _flags_element_signature,
    doc="one sorted token's flags from its position, its id, the next token's id and end (the last token): seg, start, mark "
        "and its shift (the unmarked tokens before it, then its id less the marked tokens before it); the carry holds whether a "
        "token came before, its id, the count mod 10 (partial_sums) or position (feature_kernel), and the two counts",
    refuse=_refuse(*_FLAGS))


def _flags_signature(S: Any):
    _check(S, "tokens")
    (p, carry), *xs = _flags_element_signature(S)[0]
    out = _flags_types(S.rows, S.position_width, _feature(S))[1]
    return ((p, carry),) + tuple((n, Array(S.tokens, t)) for n, t in xs), Tuple(carry, Array(S.tokens, out))


TokenEmbeddingBackwardFlags = CompositeDefinition(
    "TokenEmbeddingBackwardFlags", 1, ("tokens", *_FLAGS), _flags_signature,
    lambda B, S, carry, *xs: B.scan(
        bind(TokenEmbeddingBackwardFlagsElement, rows=S.rows, position_width=S.position_width, routine=S.routine), carry, xs=xs),
    doc="consecutive sorted tokens' flags: FlagsElement's scan from carry", refuse=_refuse("tokens", *_FLAGS))


def _sum_carry(feature: int):
    return Tuple(BF16, F32, BF16) if feature else Tuple(F32, F32)


def _sum_element(S: Any):
    feature = _feature(S)

    def build(C, *w):
        (seg, start), g = w[-2], w[-1]
        gf, keep = fp.bf16_to_f32(g), NOT(seg)
        if feature:
            acc, s, o = w[:3]
            acc = [C.AND(keep, b) for b in mux(C, start, o, acc)]
            s = mux(C, start, gf, _add(C, s, gf))
            o = _bf16(C, _add(C, fp.bf16_to_f32(acc), fp.bf16_to_f32(_bf16(C, s))))
            return [acc, s, o, o]
        tot, p = w[:2]
        r = _add(C, mux(C, start, tot, p), mux(C, start, p, gf))
        tot = [C.AND(keep, b) for b in mux(C, start, r, tot)]
        p = mux(C, start, plus_zero_bf16(C, g), r)
        return [tot, p, _bf16(C, _add(C, tot, p))]
    return build


def _sum_element_signature(S: Any):
    carry = _sum_carry(_feature(_check(S, "routine")))
    return (("carry", carry), ("flags", FLAGS), ("gradient", BF16)), Tuple(carry, BF16)


TokenEmbeddingBackwardSumElement = specialized(
    "TokenEmbeddingBackwardSumElement", 1, ("routine",), _sum_element, _sum_element_signature,
    doc="one sorted token of one feature, its flags (seg, start) and gradient g. partial_sums: at start the total += p and "
        "p = +0 + g, else p += g, the total +0 at seg, out bf16(total + p). feature_kernel: at start the chunk sum s = g and "
        "acc = the last out (+0 at seg), else s += g, out bf16(acc + bf16(s)). At its id's last token out is the row's word",
    refuse=_refuse("routine"))


def _sum_signature(S: Any):
    N, carry = _check(S, "tokens", "routine").tokens, _sum_carry(_feature(S))
    return (("carry", carry), ("flags", Array(N, FLAGS)), ("gradient", Array(N, BF16))), Tuple(carry, Array(N, BF16))


TokenEmbeddingBackwardSum = CompositeDefinition(
    "TokenEmbeddingBackwardSum", 1, ("tokens", "routine"), _sum_signature,
    lambda B, S, carry, f, g: B.scan(bind(TokenEmbeddingBackwardSumElement, routine=S.routine), carry, xs=(f, g)),
    doc="consecutive sorted tokens of one feature: SumElement's scan from carry, each token's out",
    refuse=_refuse("tokens", "routine"))


def _move(S: Any):
    def build(C, pa, sa, *w):
        H = S.width
        xa, pb, sb, xb = w[:H], w[H], w[H + 1], w[H + 2:]
        go = C.AND(pb[0], sb[S.bit])
        return [[OR(C, go, C.AND(pa[0], NOT(sa[S.bit])))], mux(C, go, sb, sa), *(mux(C, go, u, v) for u, v in zip(xb, xa))]
    return build


def _move_signature(S: Any):
    _check(S, "shift_width", "width")
    s, r = Array(S.shift_width, BIT), Array(S.width, BF16)
    return (("pa", P1), ("sa", s), ("xa", r), ("pb", P1), ("sb", s), ("xb", r)), Tuple(P1, s, r)


TokenEmbeddingBackwardMove = specialized(
    "TokenEmbeddingBackwardMove", 1, ("shift_width", "width", "bit"), _move, _move_signature,
    doc="one place of a routing stage: item a there and item b, each (present p, shift s, row x); b when b is present and "
        "moves (s's bit), else a, present when it stays", refuse=_refuse("shift_width", "width"))
TokenEmbeddingBackwardSlot = specialized(
    "TokenEmbeddingBackwardSlot", 1, ("width",), lambda S: lambda C, p, *x: [[C.AND(p[0], b) for b in w] for w in x],
    lambda S: ((("present", P1), ("x", Array(_check(S, "width").width, BF16))), Array(S.width, BF16)),
    doc="a row's words: x when an item is present, else +0", refuse=_refuse("width"))


def _route(B, S, p, s, x):
    M, V, H, NP, NV = S.tokens, S.rows, S.width, position_width(S.tokens), id_width(S.rows)
    zero = B.call(BL.constant(0)).refs[0]

    def absent(ns: int):
        return tuple(Coll(t, broadcast(*zero, t.leaves)) for t in (P1, Array(ns, BIT), Array(H, BF16)))

    def stage(items, src, ns: int, j: int) -> list:
        o = B.batch(bind(TokenEmbeddingBackwardMove, shift_width=ns, width=H, bit=j),
                    *(_gather([it[f] for it in items]) for f in range(3)), *(_gather([it[f] for it in src]) for f in range(3)),
                    axes=(0,) * 6)
        return [tuple(o[m]) for m in range(len(items))]

    items, gone = [(p[k], s[k], x[k]) for k in range(M)], absent(NP + NV)
    for j in range(NP):
        items = stage(items, [items[k + (1 << j)] if k + (1 << j) < M else gone for k in range(M)], NP + NV, j)
    n, gone = min(M, V), absent(NV)
    items = [(a, Coll(Array(NV, BIT), b.refs.slice(NP, NP + NV)), c) for a, b, c in items[:n]] + [gone] * (V - n)
    held = [k < n for k in range(V)]
    for j in reversed(range(NV)):
        d = 1 << j
        live = [k for k in range(V) if held[k] or (k >= d and held[k - d])]
        out = stage([items[k] for k in live], [items[k - d] if k >= d and held[k - d] else gone for k in live], NV, j)
        held = [False] * V
        for k, it in zip(live, out):
            items[k], held[k] = it, True
    live = [k for k in range(V) if held[k]]
    rows = B.batch(bind(TokenEmbeddingBackwardSlot, width=H), _gather([items[k][0] for k in live]),
                   _gather([items[k][2] for k in live]), axes=(0, 0))
    at = dict(zip(live, range(len(live))))
    return _gather([rows[at[k]] if k in at else gone[2] for k in range(V)])


def _route_signature(S: Any):
    _check(S, "tokens", "rows", "width")
    M, V, H = S.tokens, S.rows, S.width
    return ((("present", Array(M, P1)), ("shift", Array(M, Array(position_width(M) + id_width(V), BIT))),
             ("x", Array(M, Array(H, BF16)))), Array(V, Array(H, BF16)))


TokenEmbeddingBackwardRoute = CompositeDefinition(
    "TokenEmbeddingBackwardRoute", 1, ("tokens", "rows", "width"), _route_signature, _route,
    doc="the present items, each with its row x, moved down by their shift's low position_width(tokens) bits (lowest first) "
        "and up by its id_width(rows) high bits (highest first) to rows places, a Move a stage, then Slot: +0 where no item "
        "lands", refuse=_refuse("tokens", "rows", "width"))


def _gradient_bf16(B, S, t, g):
    M, V, H, F = S.tokens, S.rows, S.width, _feature(S)
    NP, NV = position_width(M), id_width(V)
    KB, runs = NP + NV, [(a, min(RUN, M - a)) for a in range(0, M, RUN)]
    srt = B.call(bind(TokenEmbeddingBackwardSort, tokens=M, rows=V, width=H), t, g)
    keys, rows = srt[0], srt[1]
    bit = _bits(B)
    ids = Coll(Array(M, Array(NV, BIT)), strided_view(keys, NP, NV, KB, 1, NV * M))
    xs = (Coll(Array(M, Array(NP, BIT)), strided_view(keys, 0, NP, KB, 1, NP * M)), ids,
          Coll(ids.type, concat([strided_view(keys, KB + NP, NV, KB, 1, NV * (M - 1)), ids[M - 1].refs]) if M > 1 else ids.refs),
          Coll(Array(M, P1), concat([broadcast(*bit[0], M - 1), Explicit((bit[1],))]) if M > 1 else Explicit((bit[1],))))
    carry, segs = _zeros(B, _flags_types(V, NP, F)[0]), []
    for a, n in runs:
        o = B.call(bind(TokenEmbeddingBackwardFlags, tokens=n, rows=V, position_width=NP, routine=S.routine), carry,
                   *(c[a:a + n] for c in xs))
        carry = o[0]
        segs.append(o[1])
    cols = transposes(B, rows, M, H, (0,), H)[0]
    cw = _sum_carry(F).leaves
    carry, outs = _zeros(B, Array(H, _sum_carry(F))), []
    for k, (a, n) in enumerate(runs):
        f = _fields([segs[k]], n, 0, 2, FLAGS)
        g_run = cols if len(runs) == 1 else Coll(Array(H, Array(n, BF16)), concat([cols[h][a:a + n].refs for h in range(H)]))
        o = B.batch(bind(TokenEmbeddingBackwardSum, tokens=n, routine=S.routine), carry, f, g_run, axes=(0, None, 0))
        carry = _fields([o], H, 0, cw, _sum_carry(F))
        outs.append(transposes(B, o, H, n, (cw // BF16.leaves,), (cw + n * BF16.leaves) // BF16.leaves)[0])
    out = outs[0] if len(outs) == 1 else Coll(Array(M, Array(H, BF16)), concat([c.refs for c in outs]))
    return B.call(bind(TokenEmbeddingBackwardRoute, tokens=M, rows=V, width=H), _fields(segs, M, 2, 1, P1),
                  _fields(segs, M, 3, KB, Array(KB, BIT)), out)


# --- the f32 form, on words --------------------------------------------------------------------------------------------------


def _row(S: Any):
    return Array(_check(S, "width").width, WORD)


@composite("TokenEmbeddingBackwardSwapF32", 1, ["width"],
           lambda S: ((("a", WORD), ("b", WORD), ("x", _row(S)), ("y", _row(S))), Tuple(WORD, WORD, _row(S), _row(S))),
           refuse=_refuse("width"))
def TokenEmbeddingBackwardSwapF32(B, S, a, b, x, y):
    """One comparator of the sort: keys a and b with rows x and y, swapped when a > b (signed)."""
    s = B.call(BitNot, B.call(I32Le, a, b))
    return tuple_of(B.call(SelectI32, s, b, a), B.call(SelectI32, s, a, b), B.batch(SelectF32, s, y, x, axes=(None, 0, 0)),
                    B.batch(SelectF32, s, x, y, axes=(None, 0, 0)))


def _iota(B, n: int) -> Coll:
    """The words 0 .. n - 1: each `I32Add_v1` batch adds the count so far to the words before it."""
    parts, have = [_c(B, 0).refs], 1
    while have < n:
        m = min(have, n - have)
        parts.append(B.batch(I32Add, Coll(Array(m, WORD), concat(parts).slice(0, m)), _c(B, have), axes=(0, None)).refs)
        have += m
    return Coll(Array(n, WORD), concat(parts))


def _words_check(S: Any) -> Any:
    return _check(S, "tokens", "rows", "width", words=True)


@composite("TokenEmbeddingBackwardSortF32", 1, ["tokens", "rows", "width"],
           lambda S: ((("token", Array(_words_check(S).tokens, WORD)), ("gradient", Array(S.tokens, _row(S)))),
                      Tuple(Array(S.tokens, WORD), Array(S.tokens, _row(S)))),
           refuse=_refuse("tokens", "rows", "width", words=True))
def TokenEmbeddingBackwardSortF32(B, S, token, gradient):
    """The tokens' gradient rows sorted by (id, position), each with its key id · 2^position_width + position, an id at or
    above rows (unsigned) as rows: SwapF32 on each comparator of sort_network(tokens), a batch a stage."""
    v = _c(B, S.rows)
    k = B.batch(SelectI32, B.batch(U32Ge, token, v, axes=(0, None)), v, token, axes=(0, None, 0))
    for _ in range(position_width(S.tokens)):
        k = B.batch(I32Add, k, k, axes=(0, 0))
    k = B.batch(I32Add, k, _iota(B, S.tokens), axes=(0, 0))
    keys, rows = [k[i] for i in range(S.tokens)], [gradient[i] for i in range(S.tokens)]
    swap = bind(TokenEmbeddingBackwardSwapF32, width=S.width)
    for stage in sort_network(S.tokens):
        o = B.batch(swap, *(_gather([c[p[e]] for p in stage]) for c, e in ((keys, 0), (keys, 1), (rows, 0), (rows, 1))),
                    axes=(0,) * 4)
        for m, (a, b) in enumerate(stage):
            y = o[m]
            keys[a], keys[b], rows[a], rows[b] = y[0], y[1], y[2], y[3]
    return tuple_of(_gather(keys), _gather(rows))


def _flags_element_f32_signature(S: Any):
    _check(S, *_FLAGS, words=True)
    return (("carry", SEGMENT_CARRY), ("key", WORD), ("next", WORD)), Tuple(SEGMENT_CARRY, SEGMENT)


@composite("TokenEmbeddingBackwardFlagsElementF32", 1, list(_FLAGS), _flags_element_f32_signature,
           refuse=_refuse(*_FLAGS, words=True))
def TokenEmbeddingBackwardFlagsElementF32(B, S, carry, k, nx):
    """One sorted token from its key and the next token's key (0xFFFFFFFF after the last): its flags (seg, start), mark and
    shift z + (e << position_width). The carry: the token before's id bits (0xFFFFFFFF before the first), the count mod 10 or
    chunk, z and the marked count << position_width."""
    prev, st, z, r = (carry[i] for i in range(4))
    lo = (1 << S.position_width) - 1
    idk = B.call(U32And, k, _c(B, ~lo))
    same = B.call(I32Eq, idk, prev)
    if _feature(S):
        chunk = B.call(U32And, k, _c(B, lo & -CHUNK))
        start = B.call(BitOr, B.call(BitNot, same), B.call(BitNot, B.call(I32Eq, chunk, st)))
        st = chunk
    else:
        n = B.call(SelectI32, same, st, _c(B, 0))
        start = B.call(I32Eq, n, _c(B, 0))
        st = B.call(SelectI32, B.call(I32Eq, n, _c(B, PARTIAL - 1)), _c(B, 0), B.call(I32Add, n, _c(B, 1)))
    last = B.call(BitNot, B.call(I32Eq, idk, B.call(U32And, nx, _c(B, ~lo))))
    mark = B.call(BitAnd, last, B.call(BitNot, B.call(I32Eq, idk, _c(B, S.rows << S.position_width))))
    shift = B.call(I32Add, z, B.call(I32Sub, idk, r))
    z = B.call(I32Add, z, B.call(SelectI32, mark, _c(B, 0), _c(B, 1)))
    r = B.call(I32Add, r, B.call(SelectI32, mark, _c(B, 1 << S.position_width), _c(B, 0)))
    return tuple_of(tuple_of(idk, st, z, r), tuple_of(array_of([B.call(BitNot, same), start]), mark, shift))


def _word_carry(feature: int):
    return Tuple(WORD, WORD, WORD) if feature else Tuple(WORD, WORD)


@composite("TokenEmbeddingBackwardSumElementF32", 1, ["routine"],
           lambda S: ((("carry", _word_carry(_feature(_check(S, "routine")))), ("flags", FLAGS), ("gradient", WORD)),
                      Tuple(_word_carry(_feature(S)), WORD)),
           refuse=_refuse("routine"))
def TokenEmbeddingBackwardSumElementF32(B, S, carry, f, g):
    """SumElement on f32 words: partial_sums out total + p, feature_kernel out acc + s."""
    seg, start, zero = f[0], f[1], _c(B, 0)
    if _feature(S):
        acc, s, o = carry[0], carry[1], carry[2]
        acc = B.call(SelectF32, seg, zero, B.call(SelectF32, start, o, acc))
        s = B.call(SelectF32, start, g, B.call(F32AddV2, s, g))
        o = B.call(F32AddV2, acc, s)
        return tuple_of(tuple_of(acc, s, o), o)
    tot, p = carry[0], carry[1]
    r = B.call(F32AddV2, B.call(SelectF32, start, tot, p), B.call(SelectF32, start, p, g))
    tot = B.call(SelectF32, seg, zero, B.call(SelectF32, start, r, tot))
    p = B.call(SelectF32, start, B.call(F32AddV2, zero, g), r)
    return tuple_of(tuple_of(tot, p), B.call(F32AddV2, tot, p))


@composite("TokenEmbeddingBackwardSumF32", 1, ["tokens", "routine"],
           lambda S: ((("carry", _word_carry(_feature(_check(S, "tokens", "routine")))), ("flags", Array(S.tokens, FLAGS)),
                       ("gradient", Array(S.tokens, WORD))), Tuple(_word_carry(_feature(S)), Array(S.tokens, WORD))),
           refuse=_refuse("tokens", "routine"))
def TokenEmbeddingBackwardSumF32(B, S, carry, f, g):
    """Consecutive sorted tokens of one feature: SumElementF32's scan from carry, each token's out."""
    return B.scan(bind(TokenEmbeddingBackwardSumElementF32, routine=S.routine), carry, xs=(f, g))


@composite("TokenEmbeddingBackwardMoveF32", 1, ["width"],
           lambda S: ((("bit", WORD), ("pa", WBIT), ("sa", WORD), ("xa", _row(S)), ("pb", WBIT), ("sb", WORD), ("xb", _row(S))),
                      Tuple(WBIT, WORD, _row(S))),
           refuse=_refuse("width"))
def TokenEmbeddingBackwardMoveF32(B, S, m, pa, sa, xa, pb, sb, xb):
    """One place of a routing stage: b when b is present and moves (s & bit is not 0), else a, present when it stays."""
    zero = _c(B, 0)

    def moves(s):
        return B.call(BitNot, B.call(I32Eq, B.call(U32And, s, m), zero))
    go = B.call(BitAnd, pb, moves(sb))
    p = B.call(BitOr, go, B.call(BitAnd, pa, B.call(BitNot, moves(sa))))
    return tuple_of(p, B.call(SelectI32, go, sb, sa), B.batch(SelectF32, go, xb, xa, axes=(None, 0, 0)))


@composite("TokenEmbeddingBackwardSlotF32", 1, ["width"], lambda S: ((("present", WBIT), ("x", _row(S))), _row(S)),
           refuse=_refuse("width"))
def TokenEmbeddingBackwardSlotF32(B, S, p, x):
    """A row's words: x when an item is present, else +0, each word ANDed with p's mask."""
    return B.batch(U32And, B.call(SelectI32, p, _c(B, M32), _c(B, 0)), x, axes=(None, 0))


@composite("TokenEmbeddingBackwardRouteF32", 1, ["tokens", "rows", "width"],
           lambda S: ((("present", Array(_words_check(S).tokens, WBIT)), ("shift", Array(S.tokens, WORD)),
                       ("x", Array(S.tokens, _row(S)))), Array(S.rows, _row(S))),
           refuse=_refuse("tokens", "rows", "width", words=True))
def TokenEmbeddingBackwardRouteF32(B, S, p, s, x):
    """Route on words: the present items moved down by the shift's low position_width(tokens) bits and up by the bits above,
    MoveF32 a stage, then SlotF32."""
    M, V, H, NP = S.tokens, S.rows, S.width, position_width(S.tokens)
    zero = _c(B, 0)
    # absent is computed: a 1-bit constant's Boolean version is the bare primitive, which the bits compiler doesn't price
    gone = (B.call(I32Eq, zero, _c(B, 1)), zero, Coll(Array(H, WORD), broadcast(*zero.refs[0], H)))
    move = bind(TokenEmbeddingBackwardMoveF32, width=H)

    def stage(items, src, j: int) -> list:
        o = B.batch(move, _c(B, 1 << j), *(_gather([it[f] for it in items]) for f in range(3)),
                    *(_gather([it[f] for it in src]) for f in range(3)), axes=(None,) + (0,) * 6)
        return [tuple(o[m][f] for f in range(3)) for m in range(len(items))]

    items = [(p[k], s[k], x[k]) for k in range(M)]
    for j in range(NP):
        items = stage(items, [items[k + (1 << j)] if k + (1 << j) < M else gone for k in range(M)], j)
    n = min(M, V)
    items, held = items[:n] + [gone] * (V - n), [k < n for k in range(V)]
    for j in reversed(range(id_width(V))):
        d = 1 << j
        live = [k for k in range(V) if held[k] or (k >= d and held[k - d])]
        out = stage([items[k] for k in live], [items[k - d] if k >= d and held[k - d] else gone for k in live], NP + j)
        held = [False] * V
        for k, it in zip(live, out):
            items[k], held[k] = it, True
    live = [k for k in range(V) if held[k]]
    rows = B.batch(bind(TokenEmbeddingBackwardSlotF32, width=H), _gather([items[k][0] for k in live]),
                   _gather([items[k][2] for k in live]), axes=(0, 0))
    at = dict(zip(live, range(len(live))))
    return _gather([rows[at[k]] if k in at else gone[2] for k in range(V)])


def _gradient_f32(B, S, t, g):
    M, V, H, NP, F = S.tokens, S.rows, S.width, position_width(S.tokens), _feature(S)
    srt = B.call(bind(TokenEmbeddingBackwardSortF32, tokens=M, rows=V, width=H), t, g)
    keys, rows = srt[0], srt[1]
    zero, none = _c(B, 0), _c(B, M32)
    nx = Coll(keys.type, concat([keys.refs.slice(1, M), none.refs]))
    seg = B.scan(bind(TokenEmbeddingBackwardFlagsElementF32, rows=V, position_width=NP, routine=S.routine),
                 tuple_of(none, zero, zero, zero), xs=(keys, nx))[1]
    cw, r = _word_carry(F).leaves, rows.refs
    o = B.batch(bind(TokenEmbeddingBackwardSumF32, tokens=M, routine=S.routine),
                Coll(Array(H, _word_carry(F)), broadcast(*zero.refs[0], H * cw)), _fields([seg], M, 0, 2, FLAGS),
                Coll(Array(H, Array(M, WORD)), Strided(r.space, r.idx, r.base, M, 1, H, H * M)), axes=(0, None, 0)).refs
    out = Coll(Array(M, Array(H, WORD)), Strided(o.space, o.idx, o.base + cw, H, 1, cw + M, H * M))
    return B.call(bind(TokenEmbeddingBackwardRouteF32, tokens=M, rows=V, width=H), _fields([seg], M, 2, 1, WBIT),
                  _fields([seg], M, 3, 1, WORD), out)


# --- the operation ---------------------------------------------------------------------------------------------------------

_STATICS = ("tokens", "rows", "width", "format", "routine")


def _signature(S: Any):
    _check(S, *_STATICS)
    M, V, H = S.tokens, S.rows, S.width
    if S.format == "bf16":
        return (("token", Array(M, U32)), ("gradient", Array(M, Array(H, BF16)))), Array(V, Array(H, BF16))
    return (("token", Array(M, WORD)), ("gradient", Array(M, Array(H, WORD)))), Array(V, Array(H, WORD))


TokenEmbeddingBackward = CompositeDefinition(
    "TokenEmbeddingBackward", 1, _STATICS, _signature,
    lambda B, S, t, g: (_gradient_bf16 if S.format == "bf16" else _gradient_f32)(B, S, t, g),
    doc="the table's gradient over the tokens: Sort, Flags over the sorted ids, Sum on each feature's column of the sorted "
        "rows in the routine's order, then Route of each id's last token's out to row id (the F32 Calls on f32 words)",
    refuse=_refuse(*_STATICS))


def launch(operation: str, gradient_shape: tuple[int, ...], token_count: int, rows: int, dtype: str, padding_idx: int = -1,
           scale_grad_by_freq: bool = False, capability: tuple[int, int] | None = None) -> tuple[str, dict] | None:
    """The Definition and statics the tracer binds for a traced ``operation``: "aten.embedding" (the forward, `TokenEmbedding_v1`
    on each token over ``rows`` x ``gradient_shape[-1]``, here the table's shape) or "aten.embedding_dense_backward" (the
    gradient of ``rows`` rows from ``token_count`` ids and a gradient of ``gradient_shape``, its words ``dtype`` "bf16" or
    "float32"). None where no Definition here computes it: torch's CPU backward (no ``capability``), a ``padding_idx`` or
    ``scale_grad_by_freq``, another dtype."""
    width = gradient_shape[-1]
    if operation == "aten.embedding":
        return "TokenEmbedding_v1", {"rows": rows, "width": width, "start": None}
    if operation != "aten.embedding_dense_backward" or capability is None or padding_idx != -1 or scale_grad_by_freq:
        return None
    fmt = {"bfloat16": "bf16", "bf16": "bf16", "float32": "f32", "f32": "f32"}.get(dtype)
    if fmt is None:
        return None
    routine = "feature_kernel" if token_count <= FEATURE_MAX else "partial_sums"
    return "TokenEmbeddingBackward_v1", {"tokens": token_count, "rows": rows, "width": width, "format": fmt, "routine": routine}

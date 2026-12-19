"""The top-k set of a row of f32 scores: key(x) descending, then index ascending, key(x) the word's bits inverted when its sign
is set and its sign set otherwise (`topk_reference.key`).

    TopK_v1{keys, k, output, counted}
        output "mask":      (x: keys f32[, x_length: u32 when counted]) -> keys bits   bit j: j is in the set (of the first
                                                                                   x_length keys)
        output "row":       (x: keys f32) -> k u32                                  the set's indices, ascending
        output "short_row": (length: i32) -> k u32                                  a row of at most k keys (keys = k): slot i
                                                                                   is i when i < length, else -1
        output "check":     (x: keys f32, order: k u32) -> bit                      order is the "row" output

"mask" is an exact radix select with no advice: the keys' 32 bits from the top, a `TopKRadixPass_v1` each, then the index
part of the order at once (`TopKRadixTies_v1`). Before the pass over bit i, eq_j says key_j agrees with the threshold's key
above bit i, gt_j that it is greater there, and r is how many members the keys still level with it must supply. The pass:
a_j = eq_j AND e_j, cnt = popcount(a), p = (cnt >= r) is the threshold's bit, r <- p ? r : r - cnt, gt_j <- gt_j OR
(a_j AND NOT p), eq_j <- eq_j AND (e_j = p). Then m_j = gt_j OR (eq_j AND #{i < j : eq_i} < r). ``counted`` starts eq at
j < x_length (`TopKRowValid_v1`), so no key from there on is counted.

"row" is the mask, the butterfly's settings for it (`gather.GatherSettings_v1`) and the butterfly over the indices
(`gather.GatherRows_v1`). "check" decodes each slot to one bit a key (`TopKOneHot_v1`), XORs the decodings per key into the
members, and holds their count to k and the last member to precede the first non-member (`TopKVerdict_v1`), and the slots
to ascend (`TopKAscending_v1`): the count is k exactly when the slots are in range and distinct.

Past `WHOLE_MAX` keys a counted mask is more than one Flock block, and its threshold reads every key, so serving stages it
as units (`mask_units`): the same radix select taken `DIGIT` bits of the keys at a time over blocks of `BLOCK` keys (a last
block shorter than k joins the one before). Before round i the threshold's key is known above its digit i (the prefix) and
r is how many members the keys level with it must supply. Round i is a `TopKDigitCount_v1` per block (of its keys below
x_length level with the prefix, how many have each value of digit i) and one `TopKDigitPick_v1` over the blocks' counts:
with T(v) the level keys at digit v or above, the digit is the largest v with T(v) >= r, else 0, and r drops by
T(digit + 1). The last pick returns the threshold's key and, per block, how many of its keys equal to that key the set
takes: r less those of the blocks before it, at least 0. Then a `TopKMaskBlock_v1` per block: its keys below x_length above
the threshold's key and the first r_b of those equal to it, the block's part of the mask. A unit's ports are whole u16
words: a mask's bits fill words of 16, and a prefix or an r is padded to a multiple of 16 bits, zeros when written and
never read.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cache
from types import SimpleNamespace
from typing import Any

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ONE, OR, ZERO, add, and_reduce, compress_columns, const_bits, mux, or_reduce, sub
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.refs import Coll, broadcast, concat, strided_view
from verity.circuits.types import Array, Tuple

from operations.replay import own_gates
from operations.select import gather as G
from operations.select import topk_reference as R
from operations.select.gather import prefix_counts

__all__ = ["BLOCK", "WHOLE_MAX", "TopK", "TopKAscending", "TopKDigitCount", "TopKDigitPick", "TopKKey", "TopKMaskBlock",
           "TopKOneHot", "TopKRadixPass", "TopKRadixTies", "TopKRadixTiesLevels", "TopKRowValid", "TopKRowValidLevels",
           "TopKShortRow", "TopKVerdict", "Unit", "launch", "mask_cut", "mask_units"]

BIT = BL.BIT
F32 = I32 = Array(32, BIT)


def _rb(S) -> int:
    return S.k.bit_length()


def _index_bits(N: int) -> int:
    return max(1, (N - 1).bit_length())


def key(s: list) -> list:
    """`topk_reference.key` on bits: bits 0..30 XORed with the sign, the sign inverted (no AND)."""
    return [x ^ s[31] for x in s[:31]] + [NOT(s[31])]


TopKKey = definition("TopKKey", 1, lambda C, s: key(list(s)), (("x", F32),), I32, doc="A score's key (no AND).")


# --- the radix select -----------------------------------------------------------------------------------------------------------

def _radix_pass(S):
    RB = _rb(S)

    def build(C, eq, gt, r, e):
        a = [C.AND(x, y) for x, y in zip(eq, e)]
        cnt = compress_columns(C, [a])
        p = NOT(sub(C, cnt, list(r), max(len(cnt), RB))[1])
        left = mux(C, p, list(r), sub(C, list(r), cnt, RB)[0])
        pe, pa = [C.AND(p, x) for x in eq], [C.AND(p, x) for x in a]
        return [[q ^ x ^ y for q, x, y in zip(eq, a, pe)], [g ^ x ^ y for g, x, y in zip(gt, a, pa)], left]
    return build


TopKRadixPass = EW.specialized(
    "TopKRadixPass", 1, ["keys", "k"], _radix_pass,
    lambda S: ((("eq", Array(S.keys, BIT)), ("gt", Array(S.keys, BIT)), ("r", Array(_rb(S), BIT)), ("e", Array(S.keys, BIT))),
               Tuple(Array(S.keys, BIT), Array(S.keys, BIT), Array(_rb(S), BIT))),
    doc="One bit of the radix select: (eq, gt, r) after the pass over the keys' bit e.")


def _radix_ties(S):
    w, RB = _index_bits(S.keys), _rb(S)

    def build(C, eq, gt, r):
        c = prefix_counts(C, list(eq), w)
        return [[g ^ C.AND(q, sub(C, cj, list(r), max(w, RB))[1]) for g, q, cj in zip(gt, eq, c)]]
    return build


TopKRadixTies = EW.specialized(
    "TopKRadixTies", 1, ["keys", "k"], _radix_ties,
    lambda S: ((("eq", Array(S.keys, BIT)), ("gt", Array(S.keys, BIT)), ("r", Array(_rb(S), BIT))), Array(S.keys, BIT)),
    doc="The mask from the passes: gt_j OR (eq_j AND #{i < j : eq_i} < r).")


def _row_valid(S):
    L = (S.keys - 1).bit_length()

    def build(C, n):
        g = or_reduce(C, n[L:])
        level = [(NOT(g), g)]
        for i in reversed(range(L)):
            nxt = []
            for e, x in level:
                t = C.AND(e, n[i])
                nxt += [(e ^ t, x ^ t), (t, x)]
            level = nxt[:-(-S.keys >> i)]
        return [[x for _, x in level]]
    return build


TopKRowValid = EW.specialized(
    "TopKRowValid", 1, ["keys"], _row_valid, lambda S: ((("length", I32),), Array(S.keys, BIT)),
    doc="Bit j is length > j (u32): a trie over its low ceil(log2 N) bits, each node (n's bits so far are its prefix, or exceed it).")


def _rep(c: Coll, n: int):
    return broadcast(c.refs.space, c.refs.idx, c.refs.base, n)


def _mask(B, S, scores, n=None):
    N, RB = S.keys, _rb(S)
    keys = B.batch(TopKKey, scores, axes=(0,))
    one, zero = B.call(BL.constant(1)), B.call(BL.constant(0))
    eq = Coll(Array(N, BIT), _rep(one, N)) if n is None else B.call(bind(TopKRowValid, keys=N), n)
    gt = Coll(Array(N, BIT), _rep(zero, N))
    r = Coll(Array(RB, BIT), concat([(one if S.k >> i & 1 else zero).refs for i in range(RB)]))
    step = bind(TopKRadixPass, keys=N, k=S.k)
    for i in reversed(range(32)):
        out = B.call(step, eq, gt, r, Coll(Array(N, BIT), strided_view(keys, i, 1, 32, 1, N)))
        eq, gt, r = out[0], out[1], out[2]
    return B.call(bind(TopKRadixTies, keys=N, k=S.k), eq, gt, r)


def _constant_words(B, values, width: int = 32):
    zero, one = B.call(BL.constant(0)), B.call(BL.constant(1))
    return concat([(one if v >> i & 1 else zero).refs for v in values for i in range(width)])


def _row(B, S, scores):
    mask = B.call(bind(TopK, keys=S.keys, k=S.k, output="mask", counted=False), scores)
    sw = B.call(bind(G.GatherSettings, size=S.keys, k=S.k), mask)
    idx = Coll(Array(S.keys, Array(1, I32)), _constant_words(B, range(S.keys)))
    return Coll(Array(S.k, I32), B.call(bind(G.GatherRows, rows=S.keys, size=S.keys, k=S.k, width=1, word_bits=32, network="butterfly"), sw, idx).refs)


# --- the short row --------------------------------------------------------------------------------------------------------------

def _short_row(S):
    def build(C, n):
        flip = list(n[:31]) + [NOT(n[31])]
        out = []
        for i in range(S.k):
            le = NOT(sub(C, const_bits(i ^ (1 << 31), 32), flip, 32)[1])
            out.append([ONE if b else le for b in ((i >> j) & 1 for j in range(32))])
        return out
    return build


TopKShortRow = EW.specialized("TopKShortRow", 1, ["k"], _short_row, lambda S: ((("length", I32),), Array(S.k, I32)),
                              doc="Slot i is i's bits, each ORed with length <= i (signed): -1 from the length on.")


# --- the check ------------------------------------------------------------------------------------------------------------------

def decode(C, bits: list, n: int, enable) -> list:
    """``enable`` AND (``bits`` == j) for j < n, LSB first: the low half's decoding times the high half's."""
    if not bits:
        return [enable]
    if len(bits) == 1:
        return [C.AND(enable, NOT(bits[0])), C.AND(enable, bits[0])][:n]
    h = len(bits) // 2
    lo = decode(C, bits[:h], min(n, 1 << h), ONE)
    hi = decode(C, bits[h:], -(-n // (1 << h)), enable)
    return [C.AND(hi[j >> h], lo[j & ((1 << h) - 1)]) for j in range(n)]


def _one_hot(S):
    b = _index_bits(S.keys)
    return lambda C, idx: decode(C, list(idx[:b]), S.keys, NOT(or_reduce(C, list(idx[b:]))))


TopKOneHot = EW.specialized("TopKOneHot", 1, ["keys"], _one_hot, lambda S: ((("idx", I32),), Array(S.keys, BIT)),
                            doc="Bit j is idx == j (u32).")


def popcount(C, bits: list) -> list:
    nums = [[x] for x in bits]
    while len(nums) > 1:
        nxt = [add(C, nums[i], nums[i + 1], width=max(len(nums[i]), len(nums[i + 1])), carry_out=True)
               for i in range(0, len(nums) - 1, 2)]
        nums = nxt + nums[len(nums) - len(nums) % 2:]
    return nums[0]


def _equals(C, x: list, value: int):
    if value >> len(x):
        return ZERO
    return and_reduce(C, [b if (value >> i) & 1 else NOT(b) for i, b in enumerate(x)])


def _tournament(C, recs: list, take_right) -> tuple:
    """The record (valid, key, index) a tree picks among ``recs`` in index order: the right wins when it is valid and the left
    is not, or ``take_right(left key, right key)``."""
    while len(recs) > 1:
        nxt = []
        for i in range(0, len(recs) - 1, 2):
            (lv, lk, li), (rv, rk, ri) = recs[i], recs[i + 1]
            s = C.AND(rv, OR(C, NOT(lv), take_right(C, lk, rk)))
            nxt.append((OR(C, lv, rv), mux(C, s, rk, lk), mux(C, s, ri, li)))
        recs = nxt + recs[len(recs) - len(recs) % 2:]
    return recs[0]


def _verdict(S):
    b = _index_bits(S.keys)

    def build(C, members, *scores):
        keys = [key(list(s)) for s in scores]
        idx = [const_bits(j, b) for j in range(S.keys)]
        last = _tournament(C, [(m, k, i) for m, k, i in zip(members, keys, idx)], lambda C, lk, rk: NOT(sub(C, lk, rk, 32)[1]))
        first = _tournament(C, [(NOT(m), k, i) for m, k, i in zip(members, keys, idx)], lambda C, lk, rk: sub(C, lk, rk, 32)[1])
        precedes = sub(C, [NOT(x) for x in first[2]] + first[1], [NOT(x) for x in last[2]] + last[1], b + 32)[1]
        ordered = C.AND(last[0], OR(C, NOT(first[0]), precedes))
        return [C.AND(_equals(C, popcount(C, list(members)), S.k), ordered)]
    return build


TopKVerdict = EW.specialized(
    "TopKVerdict", 1, ["keys", "k"], _verdict, lambda S: ((("members", Array(S.keys, BIT)), ("x", Array(S.keys, F32))), BIT),
    doc="K members, and the last member under the tie rule precedes the first non-member.")

TopKAscending = EW.specialized(
    "TopKAscending", 1, ["k"], lambda S: (lambda C, *order: [and_reduce(C, [sub(C, a, b, 32)[1] for a, b in zip(order, order[1:])])]),
    lambda S: ((("order", Array(S.k, I32)),), BIT), doc="Each slot below the next (u32).")


def _check(B, S, scores, order):
    hits = B.batch(bind(TopKOneHot, keys=S.keys), order, axes=(0,))
    members = hits[0] if S.k == 1 else B.batch(BL.xor_gate(S.k), hits, axes=(1,))
    ok = B.call(bind(TopKVerdict, keys=S.keys, k=S.k), Coll(Array(S.keys, BIT), members.refs), scores)
    asc = B.call(bind(TopKAscending, k=S.k), order)
    return B.call(BL.AND, Coll(Array(2, BIT), concat([ok.refs, asc.refs])))


# --- TopK -----------------------------------------------------------------------------------------------------------------------

def _refuse(b: dict) -> str | None:
    N, K, out, counted = b.get("keys"), b.get("k"), b.get("output"), b.get("counted")
    if out is not None and out not in R.OUTS:
        return f"OUT is one of {R.OUTS} (output={out!r})"
    if counted and out not in (None, "mask"):
        return f"only the mask counts a row's keys (output={out!r})"
    if isinstance(N, int) and isinstance(K, int):
        if not 1 <= K <= N < 1 << 31:
            return f"a row of N keys selects 1 <= K <= N (keys={N}, k={K})"
        if out == "short_row" and N != K:
            return f"a short row has at most K keys: N = K (keys={N}, k={K})"
        if out == "row" and N < 2:
            return f"a row of N >= 2 keys (keys={N})"
    return None


def _signature(S):
    scores = ("x", Array(S.keys, F32))
    if S.output == "mask":
        return ((scores, ("x_length", I32)) if S.counted else (scores,)), Array(S.keys, BIT)
    if S.output == "row":
        return (scores,), Array(S.k, I32)
    if S.output == "short_row":
        return (("length", I32),), Array(S.k, I32)
    return (scores, ("order", Array(S.k, I32))), BIT


def _body(B, S, *ports):
    if S.output == "mask":
        return _mask(B, S, *ports)
    if S.output == "row":
        return _row(B, S, *ports)
    if S.output == "short_row":
        return B.call(bind(TopKShortRow, k=S.k), *ports)
    return _check(B, S, *ports)


TopK = CompositeDefinition("TopK", 1, ("keys", "k", "output", "counted"), _signature, _body, refuse=_refuse,
                           doc="The top-k set of a row's scores, as ``output`` says.")


# --- the counted mask past WHOLE_MAX keys ---------------------------------------------------------------------------------------

#: keys a block: the most, a power of two, at which a block's count, its mask and a pick each fit Flock's block
BLOCK = 16384
#: the most keys at which a counted mask fits Flock's block whole
WHOLE_MAX = 40960
DIGIT, ROUNDS = 8, 4
BINS = 1 << DIGIT


def _wide(bits: int) -> int:
    return -(-bits // 16) * 16


def _words(n: int) -> Array:
    return Array(-(-n // 16), Array(16, BIT))


def _counts(n: int, width: int) -> Array:
    return Array(n, Array(width, BIT))


def _low(c: Coll, bits: int) -> Coll:
    return Coll(Array(bits, BIT), c.refs.slice(0, bits))


def _padded(zero: Coll, refs, bits: int) -> list:
    return [refs, _rep(zero, _wide(bits) - bits)] if _wide(bits) > bits else [refs]


def _step(name: str, statics: list, build, signature, doc: str):
    """A traced step with a builder of its own gates, so Flock's lowering runs it once an activation."""
    d = EW.specialized(name, 1, statics, build, signature, doc=doc)
    d.build = own_gates(d)  # type: ignore[attr-defined]
    return d


def _offset(C, S, n) -> list:
    d, borrow = sub(C, list(n), const_bits(S.start, 32), 32)
    return [C.AND(NOT(borrow), x) for x in d]


TopKRowValidFrom = EW.specialized(
    "TopKRowValidFrom", 1, ["keys", "start"],
    lambda S: (lambda C, n: _row_valid(SimpleNamespace(keys=S.keys))(C, _offset(C, S, n))),
    lambda S: ((("length", I32),), Array(S.keys, BIT)),
    doc="Bit j is length > start + j (u32): `TopKRowValid_v1`'s trie over length - start, 0 when length < start.")

TopKRowValidOffset = _step("TopKRowValidOffset", ["start"], lambda S: (lambda C, n: [_offset(C, S, n)]),
                           lambda S: ((("length", I32),), I32), "length - start where length >= start, else 0 (u32).")


def _valid_root(S):
    def build(C, n):
        g = or_reduce(C, n[S.index_bits:])
        return [[NOT(g), g]]
    return build


def _valid_step(S):
    def build(C, node, b):
        t = C.AND(node[0], b[0])
        return [[node[0] ^ t, node[1] ^ t], [t, node[1]]]
    return build


def _nodes(n: int) -> Array:
    return Array(n, Array(2, BIT))


TopKRowValidRoot = _step("TopKRowValidRoot", ["index_bits"], _valid_root, lambda S: ((("length", I32),), Array(2, BIT)),
                         "The root of `TopKRowValid_v1`'s trie over the length's low index_bits bits: (length < 2^index_bits, "
                         "length >= 2^index_bits).")
TopKRowValidStep = _step("TopKRowValidStep", [], _valid_step, lambda S: ((("node", Array(2, BIT)), ("b", BIT)), _nodes(2)),
                         "A node (E, G) of the trie and the length's next bit b to its children, t = E AND b: (E XOR t, G XOR t) "
                         "and (t, G).")
TopKRowValidLast = _step("TopKRowValidLast", [], lambda S: (lambda C, node, b: [[node[1] ^ C.AND(node[0], b[0]), node[1]]]),
                         lambda S: ((("node", Array(2, BIT)), ("b", BIT)), Array(2, BIT)),
                         "A node (E, G) over the length's last bit b to its two keys' bits: (G XOR (E AND b), G).")


def _valid_levels(B, S, n):
    N, L = S.keys, (S.keys - 1).bit_length()
    level = B.call(bind(TopKRowValidRoot, index_bits=L), n)
    if L == 0:
        return Coll(Array(1, BIT), level.refs.slice(1, 2))
    for i in reversed(range(L)):
        t = -(-N >> i + 1)
        level = B.batch(TopKRowValidStep if i else TopKRowValidLast, Coll(_nodes(t), level.refs.slice(0, 2 * t)),
                        Coll(BIT, n.refs.slice(i, i + 1)), axes=(0, None))
    return Coll(Array(N, BIT), level.refs.slice(0, N))


TopKRowValidLevels = CompositeDefinition(
    "TopKRowValidLevels", 1, ("keys",), lambda S: ((("length", I32),), Array(S.keys, BIT)), _valid_levels,
    doc="`TopKRowValid_v1`'s bits, its trie as Calls: a batch a level, one AND a node.")

TopKCountSum = _step("TopKCountSum", ["width"], lambda S: (lambda C, a, b: [add(C, list(a), list(b), width=S.width + 1)]),
                     lambda S: ((("a", Array(S.width, BIT)), ("b", Array(S.width, BIT))), Array(S.width + 1, BIT)),
                     "The sum of two counts of width bits, in width + 1: two halves' counts to the whole's.")
#: a sum's bits are committed where a lowering runs the builder, so a row reading a count reads the sum's own columns and
#: not the ANDs of the subtree under it; a commit is no gate
TopKCountSum.build = (lambda build: lambda C, S, a, b: [C.commit(list(w)) for w in build(C, S, a, b)])(TopKCountSum.build)
TopKCountSplit = _step(
    "TopKCountSplit", ["width", "left_width"], lambda S: (lambda C, p, u: [list(p), add(C, list(p), list(u), width=S.width)]),
    lambda S: ((("p", Array(S.width, BIT)), ("u", Array(S.left_width, BIT))), _counts(2, S.width)),
    "p counts what comes before a node and u what its left half holds: (p, p + u mod 2^width), what comes before each half.")


def _tie(S):
    RB = _rb(S)
    return lambda C, g, q, *cr: [[g[0] ^ C.AND(q[0], sub(C, [x for c in cr[:-1] for x in c], list(cr[-1]), max(S.width, RB))[1])]]


TopKRadixTie = _step(
    "TopKRadixTie", ["width", "k"], _tie,
    lambda S: ((("gt", BIT), ("eq", BIT), *((("c", Array(S.width, BIT)),) if S.width else ()), ("r", Array(_rb(S), BIT))), BIT),
    "One key of `TopKRadixTies_v1`'s mask, gt OR (eq AND c < r), c the equal keys before it; at width 0 the row's first key, "
    "with none before it and no c.")


def _counts_before(B, N: int, bits: Coll) -> dict[int, Coll]:
    """`gather.prefix_counts`' tree over N bits as Calls: the count before each key but the first, key 2^(h-1) .. 2^h - 1's
    under h, in h bits. Going up, a level's nodes are summed in pairs (`TopKCountSum_v1`), level k's nodes counting 2^k keys
    in k + 1 bits. Going down, a node hands the count before it to its left half and that plus its left half's own to its
    right (`TopKCountSplit_v1`); a level's first node has nothing before it and its second the first's count, by reference.
    The count before node t of level k is below t 2^k, so nodes 2^(h-1) .. 2^h - 1 carry it in k + h bits, a batch for
    each h."""
    depth = (N - 1).bit_length()
    up = [Coll(_counts(N, 1), bits.refs)]
    for k in range(1, depth):
        t, low = N >> k, up[-1]
        up.append(B.batch(bind(TopKCountSum, width=k),
                          *(Coll(_counts(t, k), strided_view(low, k * i, k, 2 * k, 1, t * k)) for i in (0, 1)), axes=(0, 0)))
    before: dict[int, Coll] = {}
    for k in reversed(range(depth)):
        n, u, above = -(-N >> k), k + 1, before
        before = {1: Coll(_counts(1, u), up[k].refs.slice(0, u))}
        for h in range(2, (n - 1).bit_length() + 1):
            lo, w = 1 << h - 1, k + h
            here = min(2 * lo, n) - lo
            parts, pairs = [], here // 2
            if pairs:
                parts.append(B.batch(bind(TopKCountSplit, width=w, left_width=u),
                                     Coll(_counts(pairs, w), above[h - 1].refs.slice(0, w * pairs)),
                                     Coll(_counts(pairs, u), strided_view(up[k], lo * u, u, 2 * u, 1, pairs * u)),
                                     axes=(0, 0)).refs)
            if here % 2:
                parts.append(above[h - 1].refs.slice(w * pairs, w * (pairs + 1)))
            before[h] = Coll(_counts(here, w), concat(parts))
    return before


def _ties_levels(B, S, eq, gt, r):
    before = _counts_before(B, S.keys, eq)

    def keys(lo: int, n: int) -> list[Coll]:
        return [Coll(Array(n, BIT), x.refs.slice(lo, lo + n)) for x in (gt, eq)]

    return Coll(Array(S.keys, BIT), concat([
        B.batch(bind(TopKRadixTie, width=0, k=S.k), *keys(0, 1), r, axes=(0, 0, None)).refs,
        *(B.batch(bind(TopKRadixTie, width=h, k=S.k), *keys(1 << h - 1, len(c)), c, r, axes=(0, 0, 0, None)).refs
          for h, c in sorted(before.items()))]))


TopKRadixTiesLevels = CompositeDefinition(
    "TopKRadixTiesLevels", 1, ("keys", "k"),
    lambda S: ((("eq", Array(S.keys, BIT)), ("gt", Array(S.keys, BIT)), ("r", Array(_rb(S), BIT))), Array(S.keys, BIT)),
    _ties_levels,
    doc="`TopKRadixTies_v1`'s mask, its prefix count as Calls (a few batches a level of the tree) and a `TopKRadixTie_v1` a "
        "key. It sums no node past the row's end, so the two differ in ANDs.")


def _digit_one_hot(S):
    lo = 32 - DIGIT * (S.round + 1)

    def build(C, s, valid, prefix=()):
        k = key(list(s))
        level = and_reduce(C, [NOT(a ^ b) for a, b in zip(k[lo + DIGIT:], prefix)])
        return [decode(C, k[lo:lo + DIGIT], BINS, C.AND(valid[0], level) if S.round else valid[0])]
    return build


TopKDigitOneHot = EW.specialized(
    "TopKDigitOneHot", 1, ["round"], _digit_one_hot,
    lambda S: ((("x", F32), ("valid", BIT), *((("prefix", Array(DIGIT * S.round, BIT)),) if S.round else ())), Array(BINS, BIT)),
    doc="Bit v: the key is valid, its bits above digit ``round`` are the prefix, and the digit is v.")

TopKPopCount = EW.specialized(
    "TopKPopCount", 1, ["keys"], lambda S: (lambda C, x: [(compress_columns(C, [list(x)]) + [ZERO] * 32)[:32]]),
    lambda S: ((("x", Array(S.keys, BIT)),), I32), doc="How many of the bits are set (u32): a carry-save tree.")


def _digit_count_signature(S):
    prefix = (("prefix", Array(_wide(DIGIT * S.round), BIT)),) if S.round else ()
    return (("x", Array(S.keys, F32)), ("x_length", I32), *prefix), Array(BINS, I32)


def _digit_count(B, S, scores, n, *prefix):
    valid = B.call(bind(TopKRowValidFrom, keys=S.keys, start=S.start) if S.start else bind(TopKRowValid, keys=S.keys), n)
    prefix = tuple(_low(p, DIGIT * S.round) for p in prefix)
    hot = B.batch(bind(TopKDigitOneHot, round=S.round), scores, valid, *prefix, axes=(0, 0, *(None for _ in prefix)))
    columns = Coll(Array(BINS, Array(S.keys, BIT)), strided_view(hot, 0, S.keys, 1, BINS, BINS * S.keys))
    return B.batch(bind(TopKPopCount, keys=S.keys), columns, axes=(0,))


TopKDigitCount = CompositeDefinition(
    "TopKDigitCount", 1, ("keys", "start", "round"), _digit_count_signature, _digit_count,
    doc="Keys start .. start + keys - 1 of a row: for each v < 256, how many of them below x_length are level with the prefix "
        "and have digit ``round`` v.")


def _r(S) -> tuple:
    return (("r", Array(_rb(S), BIT)),) if S.read else ()


def _digit_bits(S):
    def build(C, sel):
        digit = [ZERO] * DIGIT
        for v in range(BINS):
            digit = [d ^ sel[v] if v >> i & 1 else d for i, d in enumerate(digit)]
        return [digit]
    return build


def _digit_share(S):
    def build(C, left, before):
        d, borrow = sub(C, list(left), list(before), 32)
        return [[C.AND(NOT(borrow), x) for x in d[:_rb(S)]]]
    return build


TopKCountAdd = _step("TopKCountAdd", [], lambda S: (lambda C, a, b: [add(C, list(a), list(b), width=32)]),
                     lambda S: ((("a", I32), ("b", I32)), I32), "The sum of two counts (u32).")
TopKDigitGe = _step(
    "TopKDigitGe", ["k", "read"],
    lambda S: (lambda C, t, *r: [[NOT(sub(C, list(t), list(r[0]) if S.read else const_bits(S.k, _rb(S)), 32)[1])]]),
    lambda S: ((("t", I32), *_r(S)), BIT), "t >= r, t the level keys at a digit or above; r is a port when ``read``, else k.")
TopKDigitEdge = _step("TopKDigitEdge", [], lambda S: (lambda C, a, b: [[C.AND(a[0], NOT(b[0]))]]),
                      lambda S: ((("a", BIT), ("b", BIT)), BIT), "a AND NOT b: the digit is v when T(v) >= r and T(v + 1) < r.")
TopKDigitTake = _step("TopKDigitTake", ["width"], lambda S: (lambda C, s, x: [[C.AND(s[0], b) for b in x]]),
                      lambda S: ((("s", BIT), ("x", Array(S.width, BIT))), Array(S.width, BIT)), "x where s, else 0.")
TopKDigitBits = _step("TopKDigitBits", [], _digit_bits, lambda S: ((("sel", Array(BINS, BIT)),), Array(DIGIT, BIT)),
                      "The digit of its one-hot bits (no AND).")
TopKDigitLeft = _step(
    "TopKDigitLeft", ["k", "read"],
    lambda S: (lambda C, above, *r: [sub(C, list(r[0]) if S.read else const_bits(S.k, _rb(S)), list(above), _rb(S))[0]]),
    lambda S: ((("above", Array(_rb(S), BIT)), *_r(S)), Array(_rb(S), BIT)),
    "r less the level keys above the digit, mod 2^(k's bit length); r as `TopKDigitGe_v1` takes it.")
TopKDigitShare = _step("TopKDigitShare", ["k"], _digit_share,
                       lambda S: ((("left", Array(_rb(S), BIT)), ("before", I32)), Array(_rb(S), BIT)),
                       "The keys equal to the threshold's key a block supplies: left less those of the blocks before it, at least 0.")


def _digit_pick_signature(S):
    RB, width = _wide(_rb(S)), _wide(DIGIT * (S.round + 1))
    params = (*((f"counts_{b}", Array(BINS, I32)) for b in range(S.blocks)),
              *((("prefix", Array(_wide(DIGIT * S.round), BIT)), ("r", Array(RB, BIT))) if S.round else ()))
    if S.round < ROUNDS - 1:
        return params, Tuple(Array(width, BIT), Array(RB, BIT))
    return params, Tuple(I32, *[Array(RB, BIT)] * S.blocks)


def _digit_pick(B, S, *ports):
    RB, M, read = _rb(S), S.blocks, S.round > 0
    counts = ports[:M]
    prefix, rs = ([_low(ports[M], DIGIT * S.round).refs], (_low(ports[M + 1], RB),)) if read else ([], ())
    zero, n = B.call(BL.constant(0)), BINS - 1
    h = Coll(_counts(n, 32), counts[0].refs.slice(32, 32 * BINS))
    for c in counts[1:]:
        h = B.batch(TopKCountAdd, h, Coll(_counts(n, 32), c.refs.slice(32, 32 * BINS)), axes=(0, 0))
    above = [Coll(I32, h.refs.slice(32 * (n - 1), 32 * n))]
    for j in reversed(range(n - 1)):
        above.insert(0, B.call(TopKCountAdd, above[0], Coll(I32, h.refs.slice(32 * j, 32 * (j + 1)))))
    ge = B.batch(bind(TopKDigitGe, k=S.k, read=read), Coll(_counts(n, 32), concat([t.refs for t in above])), *rs,
                 axes=(0, *(None for _ in rs)))

    def bits(lo: int, hi: int) -> Coll:
        return Coll(Array(hi - lo, BIT), ge.refs.slice(lo, hi))

    sel = Coll(Array(BINS, BIT), concat([B.call(BL.NOT, Coll(BIT, ge.refs.slice(0, 1))).refs,
                                         B.batch(TopKDigitEdge, bits(0, n - 1), bits(1, n), axes=(0, 0)).refs,
                                         ge.refs.slice(n - 1, n)]))

    def pick(rows: Coll, k: int, w: int) -> Coll:
        refs = B.batch(bind(TopKDigitTake, width=w), Coll(Array(k, BIT), sel.refs.slice(0, k)), rows, axes=(0, 0)).refs
        while k > 1:
            half = k // 2
            pair = Coll(Array(2, Array(half * w, BIT)), refs.slice(0, 2 * half * w))
            refs = concat([B.batch(BL.XOR, pair, axes=(1,)).refs, refs.slice(2 * half * w, k * w)])
            k -= half
        return Coll(Array(w, BIT), refs)

    digit = B.call(TopKDigitBits, sel)
    left = B.call(bind(TopKDigitLeft, k=S.k, read=read),
                  pick(Coll(_counts(n, RB), concat([t.refs.slice(0, RB) for t in above])), n, RB), *rs)
    out = [*_padded(zero, concat([digit.refs, *prefix]), DIGIT * (S.round + 1)), *_padded(zero, left.refs, RB)]
    if S.round == ROUNDS - 1:
        before = None
        for b in range(1, M):
            mine = pick(counts[b - 1], BINS, 32)
            before = mine if before is None else B.call(TopKCountAdd, before, mine)
            out += _padded(zero, B.call(bind(TopKDigitShare, k=S.k), left, before).refs, RB)
    return Coll(_digit_pick_signature(S)[1], concat(out))


def _refuse_digit_pick(b: dict) -> str | None:
    blocks, i = b.get("blocks"), b.get("round")
    if (isinstance(i, int) and not 0 <= i < ROUNDS) or (isinstance(blocks, int) and blocks < 1):
        return f"0 <= round < {ROUNDS} and blocks >= 1 (blocks={blocks}, round={i})"
    return None


TopKDigitPick = CompositeDefinition(
    "TopKDigitPick", 1, ("blocks", "round", "k"), _digit_pick_signature, _digit_pick, refuse=_refuse_digit_pick,
    doc="Round ``round``'s digit from the blocks' counts, T(v) the level keys at digit v or above: the largest v with "
        "T(v) >= r, else 0. Returns (the prefix with the digit below it, r - T(digit + 1)); at the last round (the "
        "threshold's key, each block's share of that r). The blocks' counts of each digit are summed, then T(v) from digit "
        "255 down; digit 0's sum, T(0) and T(digit + 1) above r's bits are never read and are not computed.")


def _key_compare(C, s, valid, theta):
    over = add(C, list(theta), [NOT(x) for x in key(list(s))], width=32, carry_out=True)
    eq = and_reduce(C, over[:32])
    return [[C.AND(valid[0], eq), C.AND(valid[0], NOT(over[32] ^ eq))]]


TopKKeyCompare = EW.specialized(
    "TopKKeyCompare", 1, [], lambda S: _key_compare, lambda S: ((("x", F32), ("valid", BIT), ("key", I32)), Array(2, BIT)),
    doc="(valid AND the score's key == key, valid AND it is greater), both off key + NOT the score's key with no carry in: "
        "its low word is all ones exactly when they are equal, and it carries exactly when key is greater.")


def _mask_block(B, S, scores, n, theta, r):
    if S.start:
        n = B.call(bind(TopKRowValidOffset, start=S.start), n)
    valid = B.call(bind(TopKRowValidLevels, keys=S.keys), n)
    compared = B.batch(TopKKeyCompare, scores, valid, theta, axes=(0, 0, None))
    eq, gt = (Coll(Array(S.keys, BIT), strided_view(compared, i, 1, 2, 1, S.keys)) for i in (0, 1))
    mask = B.call(bind(TopKRadixTiesLevels, keys=S.keys, k=S.k), eq, gt, _low(r, _rb(S)))
    pad = _wide(S.keys) - S.keys
    return Coll(_words(S.keys), concat([mask.refs, _rep(B.call(BL.constant(0)), pad)]) if pad else mask.refs)


TopKMaskBlock = CompositeDefinition(
    "TopKMaskBlock", 1, ("keys", "start", "k"),
    lambda S: ((("x", Array(S.keys, F32)), ("x_length", I32), ("key", I32), ("r", Array(_wide(_rb(S)), BIT))), _words(S.keys)),
    _mask_block,
    doc="Keys start .. start + keys - 1 of a row: those below x_length above the threshold's key, and the first r of those "
        "equal to it, in u16 words.")


@dataclass(frozen=True)
class Unit:
    """A unit of a cut: ``keys`` the scores it reads ((0, 0): none; a unit that reads scores reads x_length too), ``wires``
    each other parameter's (parameter, writer's name, writer's output index), which reads that output whole."""
    name: tuple
    definition: Any
    keys: tuple[int, int]
    wires: tuple[tuple[str, tuple, int], ...] = ()


@cache
def mask_units(keys: int, k: int, block: int = BLOCK) -> tuple[Unit, ...]:
    """The units that compute `TopK_v1{keys, k, "mask", True}`, each written before its readers: 5 a block and 4. The mask
    is the mask units' outputs in block order."""
    if block < k:
        raise ValueError(f"a block of {block} keys holds k = {k}")
    starts = list(range(0, keys, block))
    if len(starts) > 1 and keys - starts[-1] < k:
        starts.pop()
    blocks = list(zip(starts, [*starts[1:], keys]))
    out: list[Unit] = []
    for i in range(ROUNDS):
        last = ("pick", i - 1)
        for b, (lo, hi) in enumerate(blocks):
            out.append(Unit(("count", i, b), bind(TopKDigitCount, keys=hi - lo, start=lo, round=i), (lo, hi),
                            (("prefix", last, 0),) if i else ()))
        counts = tuple((f"counts_{b}", ("count", i, b), 0) for b in range(len(blocks)))
        out.append(Unit(("pick", i), bind(TopKDigitPick, blocks=len(blocks), round=i, k=k), (0, 0),
                        counts + ((("prefix", last, 0), ("r", last, 1)) if i else ())))
    last = ("pick", ROUNDS - 1)
    for b, (lo, hi) in enumerate(blocks):
        out.append(Unit(("mask", b), bind(TopKMaskBlock, keys=hi - lo, start=lo, k=k), (lo, hi),
                        (("key", last, 0), ("r", last, 1 + b))))
    return tuple(out)


def mask_cut(t) -> list | None:
    """The units a counted mask past `WHOLE_MAX` keys is cut into (`mask_units`), each Definition bound and how many of it;
    None for any other binding, which is one unit."""
    S = t.bindings
    if S["output"] != "mask" or not S["counted"] or int(S["keys"]) <= WHOLE_MAX:
        return None
    return list(Counter(u.definition for u in mask_units(int(S["keys"]), int(S["k"]))).items())


#: serving stages a long counted mask as its cut, which circuit-check holds to the block in the Call's place
CUTS = {"TopK_v1": mask_cut}


# --- the launch rule ------------------------------------------------------------------------------------------------------------

def launch(keys: int, topk: int) -> tuple[dict, ...]:
    """The `TopK_v1` statics a row of ``keys`` keys selects ``topk`` with: a short row up to ``topk`` keys; past it, its
    ascending indices over its keys and its mask at its size class (its keys rounded up to a multiple of ``topk``), counted
    when the class is larger, which `gather.launch` routes the row's history by."""
    if keys <= topk:
        return (dict(keys=topk, k=topk, output="short_row", counted=False),)
    size = -(-keys // topk) * topk
    return dict(keys=keys, k=topk, output="row", counted=False), dict(keys=size, k=topk, output="mask", counted=keys < size)

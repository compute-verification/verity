"""The top-K set of a row of N f32 scores: key(s) descending, then index ascending, key(s) the word's bits inverted when its sign
is set and its sign set otherwise (`topk_reference.key`).

    TopK_v1{N, K, OUT, COUNTED}
        OUT "mask":      (scores: N f32[, n: u32 when COUNTED]) -> N bits   bit j: j is in the set (of the first n keys)
        OUT "row":       (scores: N f32) -> K u32                            the set's indices, ascending
        OUT "short_row": (length: i32) -> K u32                              a row of at most K keys (N = K): slot i is i when
                                                                             i < length, else -1
        OUT "check":     (scores: N f32, order: K u32) -> bit                 order is the "row" output

"mask" is an exact radix select with no advice: the keys' 32 bits from the top, a `TopKRadixPass_v1` each, then the index
part of the order at once (`TopKRadixTies_v1`). Before the pass over bit i, eq_j says key_j agrees with the threshold's key
above bit i, gt_j that it is greater there, and r is how many members the keys still level with it must supply. The pass:
a_j = eq_j AND e_j, cnt = popcount(a), p = (cnt >= r) is the threshold's bit, r <- p ? r : r - cnt, gt_j <- gt_j OR
(a_j AND NOT p), eq_j <- eq_j AND (e_j = p). Then m_j = gt_j OR (eq_j AND #{i < j : eq_i} < r). COUNTED starts eq at
j < n (`TopKRowValid_v1`), so no key from n on is counted.

"row" is the mask, the butterfly's settings for it (`gather.GatherSettings_v1`) and the butterfly over the indices
(`gather.GatherRows_v1`). "check" decodes each slot to N bits (`TopKOneHot_v1`), XORs the decodings per key into the
members, and holds their count to K and the last member to precede the first non-member (`TopKVerdict_v1`), and the slots
to ascend (`TopKAscending_v1`): the count is K exactly when the slots are in range and distinct.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ONE, OR, ZERO, add, and_reduce, compress_columns, const_bits, mux, or_reduce, sub
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.refs import Coll, broadcast, concat, strided_view
from verity.circuits.types import Array, Tuple

from operations.select import gather as G
from operations.select import topk_reference as R
from operations.select.gather import prefix_counts

__all__ = ["TopK", "TopKAscending", "TopKKey", "TopKOneHot", "TopKRadixPass", "TopKRadixTies", "TopKRowValid", "TopKShortRow",
           "TopKVerdict", "launch"]

BIT = BL.BIT
F32 = I32 = Array(32, BIT)


def _rb(S) -> int:
    return S.K.bit_length()


def _index_bits(N: int) -> int:
    return max(1, (N - 1).bit_length())


def key(s: list) -> list:
    """`topk_reference.key` on bits: bits 0..30 XORed with the sign, the sign inverted (no AND)."""
    return [x ^ s[31] for x in s[:31]] + [NOT(s[31])]


TopKKey = definition("TopKKey", 1, lambda C, s: key(list(s)), (("s", F32),), I32, doc="A score's key (no AND).")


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
    "TopKRadixPass", 1, ["N", "K"], _radix_pass,
    lambda S: ((("eq", Array(S.N, BIT)), ("gt", Array(S.N, BIT)), ("r", Array(_rb(S), BIT)), ("e", Array(S.N, BIT))),
               Tuple(Array(S.N, BIT), Array(S.N, BIT), Array(_rb(S), BIT))),
    doc="One bit of the radix select: (eq, gt, r) after the pass over the keys' bit e.")


def _radix_ties(S):
    w, RB = _index_bits(S.N), _rb(S)

    def build(C, eq, gt, r):
        c = prefix_counts(C, list(eq), w)
        return [[g ^ C.AND(q, sub(C, cj, list(r), max(w, RB))[1]) for g, q, cj in zip(gt, eq, c)]]
    return build


TopKRadixTies = EW.specialized(
    "TopKRadixTies", 1, ["N", "K"], _radix_ties,
    lambda S: ((("eq", Array(S.N, BIT)), ("gt", Array(S.N, BIT)), ("r", Array(_rb(S), BIT))), Array(S.N, BIT)),
    doc="The mask from the passes: gt_j OR (eq_j AND #{i < j : eq_i} < r).")


def _row_valid(S):
    L = (S.N - 1).bit_length()

    def build(C, n):
        g = or_reduce(C, n[L:])
        level = [(NOT(g), g)]
        for i in reversed(range(L)):
            nxt = []
            for e, x in level:
                t = C.AND(e, n[i])
                nxt += [(e ^ t, x ^ t), (t, x)]
            level = nxt[:-(-S.N >> i)]
        return [[x for _, x in level]]
    return build


TopKRowValid = EW.specialized(
    "TopKRowValid", 1, ["N"], _row_valid, lambda S: ((("n", I32),), Array(S.N, BIT)),
    doc="Bit j is n > j (u32): a trie over n's low ceil(log2 N) bits, each node (n's bits so far are its prefix, or exceed it).")


def _rep(c: Coll, n: int):
    return broadcast(c.refs.space, c.refs.idx, c.refs.base, n)


def _mask(B, S, scores, n=None):
    N, RB = S.N, _rb(S)
    keys = B.batch(TopKKey, scores, axes=(0,))
    one, zero = B.call(BL.constant(1)), B.call(BL.constant(0))
    eq = Coll(Array(N, BIT), _rep(one, N)) if n is None else B.call(bind(TopKRowValid, N=N), n)
    gt = Coll(Array(N, BIT), _rep(zero, N))
    r = Coll(Array(RB, BIT), concat([(one if S.K >> i & 1 else zero).refs for i in range(RB)]))
    step = bind(TopKRadixPass, N=N, K=S.K)
    for i in reversed(range(32)):
        out = B.call(step, eq, gt, r, Coll(Array(N, BIT), strided_view(keys, i, 1, 32, 1, N)))
        eq, gt, r = out[0], out[1], out[2]
    return B.call(bind(TopKRadixTies, N=N, K=S.K), eq, gt, r)


def _constant_words(B, values, width: int = 32):
    zero, one = B.call(BL.constant(0)), B.call(BL.constant(1))
    return concat([(one if v >> i & 1 else zero).refs for v in values for i in range(width)])


def _row(B, S, scores):
    mask = B.call(bind(TopK, N=S.N, K=S.K, OUT="mask", COUNTED=False), scores)
    sw = B.call(bind(G.GatherSettings, N=S.N, K=S.K), mask)
    idx = Coll(Array(S.N, Array(1, I32)), _constant_words(B, range(S.N)))
    return Coll(Array(S.K, I32), B.call(bind(G.GatherRows, T=S.N, N=S.N, K=S.K, W=1, E=32, NETWORK="butterfly"), sw, idx).refs)


# --- the short row --------------------------------------------------------------------------------------------------------------

def _short_row(S):
    def build(C, n):
        flip = list(n[:31]) + [NOT(n[31])]
        out = []
        for i in range(S.K):
            le = NOT(sub(C, const_bits(i ^ (1 << 31), 32), flip, 32)[1])
            out.append([ONE if b else le for b in ((i >> j) & 1 for j in range(32))])
        return out
    return build


TopKShortRow = EW.specialized("TopKShortRow", 1, ["K"], _short_row, lambda S: ((("length", I32),), Array(S.K, I32)),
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
    b = _index_bits(S.N)
    return lambda C, idx: decode(C, list(idx[:b]), S.N, NOT(or_reduce(C, list(idx[b:]))))


TopKOneHot = EW.specialized("TopKOneHot", 1, ["N"], _one_hot, lambda S: ((("idx", I32),), Array(S.N, BIT)),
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
    b = _index_bits(S.N)

    def build(C, members, *scores):
        keys = [key(list(s)) for s in scores]
        idx = [const_bits(j, b) for j in range(S.N)]
        last = _tournament(C, [(m, k, i) for m, k, i in zip(members, keys, idx)], lambda C, lk, rk: NOT(sub(C, lk, rk, 32)[1]))
        first = _tournament(C, [(NOT(m), k, i) for m, k, i in zip(members, keys, idx)], lambda C, lk, rk: sub(C, lk, rk, 32)[1])
        precedes = sub(C, [NOT(x) for x in first[2]] + first[1], [NOT(x) for x in last[2]] + last[1], b + 32)[1]
        ordered = C.AND(last[0], OR(C, NOT(first[0]), precedes))
        return [C.AND(_equals(C, popcount(C, list(members)), S.K), ordered)]
    return build


TopKVerdict = EW.specialized(
    "TopKVerdict", 1, ["N", "K"], _verdict, lambda S: ((("members", Array(S.N, BIT)), ("scores", Array(S.N, F32))), BIT),
    doc="K members, and the last member under the tie rule precedes the first non-member.")

TopKAscending = EW.specialized(
    "TopKAscending", 1, ["K"], lambda S: (lambda C, *order: [and_reduce(C, [sub(C, a, b, 32)[1] for a, b in zip(order, order[1:])])]),
    lambda S: ((("order", Array(S.K, I32)),), BIT), doc="Each slot below the next (u32).")


def _check(B, S, scores, order):
    hits = B.batch(bind(TopKOneHot, N=S.N), order, axes=(0,))
    members = hits[0] if S.K == 1 else B.batch(BL.xor_gate(S.K), hits, axes=(1,))
    ok = B.call(bind(TopKVerdict, N=S.N, K=S.K), Coll(Array(S.N, BIT), members.refs), scores)
    asc = B.call(bind(TopKAscending, K=S.K), order)
    return B.call(BL.AND, Coll(Array(2, BIT), concat([ok.refs, asc.refs])))


# --- TopK -----------------------------------------------------------------------------------------------------------------------

def _refuse(b: dict) -> str | None:
    N, K, out, counted = b.get("N"), b.get("K"), b.get("OUT"), b.get("COUNTED")
    if out is not None and out not in R.OUTS:
        return f"OUT is one of {R.OUTS} (OUT={out!r})"
    if counted and out not in (None, "mask"):
        return f"only the mask counts a row's keys (OUT={out!r})"
    if isinstance(N, int) and isinstance(K, int):
        if not 1 <= K <= N < 1 << 31:
            return f"a row of N keys selects 1 <= K <= N (N={N}, K={K})"
        if out == "short_row" and N != K:
            return f"a short row has at most K keys: N = K (N={N}, K={K})"
        if out == "row" and N < 2:
            return f"a row of N >= 2 keys (N={N})"
    return None


def _signature(S):
    scores = ("scores", Array(S.N, F32))
    if S.OUT == "mask":
        return ((scores, ("n", I32)) if S.COUNTED else (scores,)), Array(S.N, BIT)
    if S.OUT == "row":
        return (scores,), Array(S.K, I32)
    if S.OUT == "short_row":
        return (("length", I32),), Array(S.K, I32)
    return (scores, ("order", Array(S.K, I32))), BIT


def _body(B, S, *ports):
    if S.OUT == "mask":
        return _mask(B, S, *ports)
    if S.OUT == "row":
        return _row(B, S, *ports)
    if S.OUT == "short_row":
        return B.call(bind(TopKShortRow, K=S.K), *ports)
    return _check(B, S, *ports)


TopK = CompositeDefinition("TopK", 1, ("N", "K", "OUT", "COUNTED"), _signature, _body, refuse=_refuse,
                           doc="The top-K set of a row's scores, as OUT says.")


# --- the launch rule ------------------------------------------------------------------------------------------------------------

def launch(keys: int, topk: int) -> tuple[dict, ...]:
    """The `TopK_v1` statics a row of ``keys`` keys selects ``topk`` with: a short row up to ``topk`` keys; past it, its
    ascending indices over its keys and its mask at its size class (its keys rounded up to a multiple of ``topk``), counted
    when the class is larger, which `gather.launch` routes the row's history by."""
    if keys <= topk:
        return (dict(N=topk, K=topk, OUT="short_row", COUNTED=False),)
    size = -(-keys // topk) * topk
    return dict(N=keys, K=topk, OUT="row", COUNTED=False), dict(N=size, K=topk, OUT="mask", COUNTED=keys < size)

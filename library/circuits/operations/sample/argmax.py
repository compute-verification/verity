"""Greedy token selection: the index of the largest logit of a row, the first on ties, +0 and -0 equal.

    ArgmaxIndex_v1{V, FORMAT, NAN, REDUCTION}    (logits: V FORMAT words) -> token: i32

``FORMAT`` is bf16 or f32. ``NAN`` is "never": a NaN is never taken unless it is logits[0], which then is the token (the
strict-greater scan from logits[0], vLLM's greedy select); or "first": the first NaN when the row holds one (ATen's argmax,
`GreaterOrNan`). ``REDUCTION`` is "tree": groups of `GROUP` candidates, each a balanced tree of merges, level after level
(`ArgmaxTreeLeaf_v1` over words, `ArgmaxTreeMerge_v1` above, the root group FINAL); or "scan": `ArgmaxScanStep_v1` over
logits[1:] from (logits[0], 0), NAN "never" only. A candidate is (top, key, index): ``key`` an unsigned key whose order is the
values' (`scalar.bf16_key`, `scalar.f32_key`), ``top`` above it, the merge taking the right candidate iff it is strictly
greater, so the left wins ties. Under "never" ``top`` is the not-NaN bit, and logits[0] a NaN is the top key; under "first"
``top`` is the NaN bit and a NaN's key 0. The reference is `argmax_reference`.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ONE, OR, ZERO, add
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.scalar import bf16_key, f32_key, gt_u, select
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.prims import const
from verity.circuits.refs import Coll, concat
from verity.circuits.types import Array, Tuple

__all__ = ["ArgmaxIndex", "ArgmaxScanStep", "ArgmaxTreeLeaf", "ArgmaxTreeMerge", "FORMATS", "GROUP", "NANS", "REDUCTIONS", "launch",
           "levels"]

BIT = BL.BIT
I32 = Array(32, BIT)
#: each format's word and its key function
FORMATS = {"bf16": (Array(16, BIT), bf16_key), "f32": (Array(32, BIT), f32_key)}
NANS = ("never", "first")
REDUCTIONS = ("tree", "scan")
#: the index bits of a group, and its members
GROUP_BITS = 6
GROUP = 1 << GROUP_BITS


def _format(S):
    if S.FORMAT not in FORMATS:
        raise ValueError(f"ArgmaxIndex: FORMAT is one of {tuple(FORMATS)}, not {S.FORMAT!r}")
    return FORMATS[S.FORMAT]


def _builder(d, make):
    """``d`` lowered by its builder, ``make(S)(C, *elements)``, with an AND memo of its own (`ir_lower._boolean_activation`)."""
    d.build = lambda C, S, *e: make(S)(C, *e)  # type: ignore[attr-defined]
    return d


# --- the tree ----------------------------------------------------------------------------------------------------------------

def _best(C, cands):
    """The best of ``cands`` ((key, index) bit lists) padded to `GROUP` with constant-zero keys: a balanced tree of merges, the
    right one taken iff its key is strictly greater, the merge's bit above its index."""
    kw, iw = len(cands[0][0]), len(cands[0][1])
    level = list(cands) + [([ZERO] * kw, [ZERO] * iw)] * (GROUP - len(cands))
    while len(level) > 1:
        nxt = []
        for (ka, ia), (kb, ib) in zip(level[0::2], level[1::2]):
            gt = gt_u(C, kb, ka)
            nxt.append((select(C, gt, kb, ka), select(C, gt, ib, ia) + [gt]))
        level = nxt
    return level[0]


def _out(key, idx, final: bool):
    if final:
        return idx + [ZERO] * (32 - len(idx))
    kw = len(key) - 1
    return [[key[kw]], key[:kw], idx]


def _leaf(S):
    _word, key_of = _format(S)

    def build(C, *xs):
        cands = []
        for j, x in enumerate(xs):
            nan, key = key_of(C, x)
            if S.NAN == "first":
                cands.append(([C.AND(NOT(nan), k) for k in key] + [nan], []))
            elif S.FIRST and j == 0:
                cands.append(([OR(C, k, nan) for k in key] + [ONE], []))
            else:
                cands.append((key + [NOT(nan)], []))
        return _out(*_best(C, cands), S.FINAL)
    return build


def _merge(S):
    def build(C, *elements):
        cands = [(key + top, idx) for top, key, idx in zip(elements[0::3], elements[1::3], elements[2::3])]
        return _out(*_best(C, cands), S.FINAL)
    return build


def _group(S) -> None:
    if not 1 <= S.G <= GROUP or not isinstance(S.FINAL, bool):
        raise ValueError(f"ArgmaxIndex: a group has 1..{GROUP} members and FINAL a bool, not G={S.G!r}, FINAL={S.FINAL!r}")


def _cand(S, index_bits: int) -> Tuple:
    word, _ = _format(S)
    return Tuple(BIT, Array(word.n, BIT), Array(index_bits, BIT))


def _leaf_sig(S):
    _group(S)
    if S.NAN not in NANS or not isinstance(S.FIRST, bool) or (S.FIRST and S.NAN == "first"):
        raise ValueError(f"ArgmaxIndex: NAN in {NANS} and FIRST a bool, FIRST only under 'never', not {S.NAN!r}, {S.FIRST!r}")
    word, _ = _format(S)
    return (("logits", Array(S.G, word)),), (I32 if S.FINAL else _cand(S, GROUP_BITS))


def _merge_sig(S):
    _group(S)
    if not isinstance(S.LEVEL, int) or not 1 <= S.LEVEL <= 5:
        raise ValueError(f"ArgmaxIndex: a merge's LEVEL is 1..5 (its candidates' index an i32), not {S.LEVEL!r}")
    return (("candidates", Array(S.G, _cand(S, GROUP_BITS * S.LEVEL))),), \
        (I32 if S.FINAL else _cand(S, GROUP_BITS * (S.LEVEL + 1)))


ArgmaxTreeLeaf = _builder(specialized(
    "ArgmaxTreeLeaf", 1, ("G", "FORMAT", "NAN", "FIRST", "FINAL"), _leaf, _leaf_sig,
    doc="The best of G words as a candidate (FIRST: the row's first group, its logits[0] a NaN the top key), or FINAL its "
        "index as an i32"), _leaf)
ArgmaxTreeMerge = _builder(specialized(
    "ArgmaxTreeMerge", 1, ("G", "LEVEL", "FORMAT", "FINAL"), _merge, _merge_sig,
    doc="The best of G candidates of LEVEL (the right one iff its key is strictly greater), its index the inner index with "
        "the group's 6-bit position above, or FINAL that index as an i32"), _merge)


def levels(V: int) -> list[int]:
    """The candidate counts of the tree over V words: V, then ceil(previous / `GROUP`) down to 1 (V itself when V = 1)."""
    n = [V]
    while n[-1] > 1 or len(n) == 1:
        n.append(-(-n[-1] // GROUP))
    return n


def _tree(B, S, logits):
    n = levels(S.V)
    c = logits
    for L in range(len(n) - 1):
        final = L == len(n) - 2

        def member(g: int, first: bool):
            if L == 0:
                return bind(ArgmaxTreeLeaf, G=g, FORMAT=S.FORMAT, NAN=S.NAN, FIRST=first and S.NAN == "never", FINAL=final)
            return bind(ArgmaxTreeMerge, G=g, LEVEL=L, FORMAT=S.FORMAT, FINAL=final)

        T = c.type.elem
        full, rem = divmod(n[L], GROUP)
        outs, at = [], 0
        if full and S.NAN == "never":
            outs.append(B.call(member(GROUP, True), c[0:GROUP]))
            at = GROUP
        if full * GROUP > at:
            k = full - at // GROUP
            outs.append(B.batch(member(GROUP, False), Coll(Array(k, Array(GROUP, T)), c[at:full * GROUP].refs), axes=(0,)))
        if rem:
            outs.append(B.call(member(rem, not full), c[full * GROUP:n[L]]))
        c = Coll(I32 if final else Array(n[L + 1], _cand(S, GROUP_BITS * (L + 1))), concat([o.refs for o in outs]))
    return c


# --- the scan ----------------------------------------------------------------------------------------------------------------

def _step(S):
    _word, key_of = _format(S)

    def build(C, best, best_i, i, x):
        """Take (x, i) iff x > best (a NaN on either side false), then i += 1; y the new best index."""
        nx, kx = key_of(C, x)
        nb, kb = key_of(C, best)
        gt = C.AND(NOT(OR(C, nx, nb)), gt_u(C, kx, kb))
        ni = select(C, gt, i, best_i)
        return [select(C, gt, x, best), ni, add(C, i, [ONE], width=32), ni]
    return build


def _step_sig(S):
    word, _ = _format(S)
    carry = Tuple(word, I32, I32)
    return (("carry", carry), ("logits", word)), Tuple(carry, I32)


ArgmaxScanStep = _builder(specialized(
    "ArgmaxScanStep", 1, ("FORMAT",), _step, _step_sig,
    doc="One step of the strict-greater scan over (best, its index, i): take (x, i) iff x > best (the first index wins ties, "
        "a NaN is never taken), then i += 1"), _step)


def _scan(B, S, logits):
    init = Coll(Tuple(_format(S)[0], I32, I32),
                concat([logits[0].refs, B.call(boolean_version(const(32, 0))).refs, B.call(boolean_version(const(32, 1))).refs]))
    return B.scan(bind(ArgmaxScanStep, FORMAT=S.FORMAT), init, xs=(logits[1:S.V],))[0][1]


# --- the operation -----------------------------------------------------------------------------------------------------------

def _signature(S):
    word, _ = _format(S)
    if S.NAN not in NANS or S.REDUCTION not in REDUCTIONS or (S.REDUCTION, S.NAN) == ("scan", "first"):
        raise ValueError(f"ArgmaxIndex: NAN in {NANS}, REDUCTION in {REDUCTIONS} (the scan's NAN 'never'), not {S.NAN!r}, "
                         f"{S.REDUCTION!r}")
    if not isinstance(S.V, int) or not 1 <= S.V <= 1 << 30:
        raise ValueError(f"ArgmaxIndex: V is a row's logits, 1..2^30 (its index an i32 of at most five levels), not {S.V!r}")
    if S.REDUCTION == "scan" and S.V < 2:
        raise ValueError("ArgmaxIndex: the scan reads logits[1:], V >= 2")
    return (("logits", Array(S.V, word)),), I32


def _body(B, S, logits):
    """The tree's levels, each group one Call, the full groups (after the first under 'never') one batch; or the scan."""
    return _tree(B, S, logits) if S.REDUCTION == "tree" else _scan(B, S, logits)


ArgmaxIndex = CompositeDefinition("ArgmaxIndex", 1, ("V", "FORMAT", "NAN", "REDUCTION"), _signature, _body, doc=_body.__doc__,
                             conformance="exact-model-tested")


# --- the launch rule ---------------------------------------------------------------------------------------------------------

def launch(op: str, V: int, dtype: str) -> dict:
    """`ArgmaxIndex_v1`'s statics from a launch: ``op`` "aten.argmax" (torch's argmax, a NaN first) or "greedy_sample" (the
    sampler's greedy select, its strict-greater scan from logits[0]), over a row of V ``dtype`` ("bfloat16", "float32")."""
    fmt = {"bfloat16": "bf16", "float32": "f32"}.get(dtype)
    if fmt is None:
        raise ValueError(f"ArgmaxIndex: no circuit for {dtype!r} logits")
    if op == "aten.argmax":
        return {"V": V, "FORMAT": fmt, "NAN": "first", "REDUCTION": "tree"}
    if op == "greedy_sample":
        return {"V": V, "FORMAT": fmt, "NAN": "never", "REDUCTION": "scan" if V > 1 else "tree"}
    raise ValueError(f"ArgmaxIndex: no launch {op!r} (aten.argmax, greedy_sample)")

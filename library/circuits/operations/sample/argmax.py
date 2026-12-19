"""Greedy token selection: the index of the largest logit of a row, the first on ties, +0 and -0 equal.

    ArgmaxIndex_v1{width, format, nan, reduction}    (logits: width format words) -> i32
    ArgmaxIndexStep_v1   (carry: (best, its index, i): (f32, i32, i32), x: f32) -> (carry, i32)

``format`` is bf16 or f32. ``nan`` is "skipped": a NaN is never taken unless it is logits[0], which then is the token (the
strict-greater scan from logits[0], vLLM's greedy select); or "selected": the first NaN when the row holds one (ATen's argmax,
`GreaterOrNan`). ``reduction`` is "tree": groups of `GROUP`, each `ArgmaxIndexGroup_v1` (a balanced tree of merges), level after
level, the root group final; or "scan": `ArgmaxIndexElement_v1` over logits[1:] from (logits[0], 0), nan "skipped" only. A
candidate is (top, key, index): ``key`` an unsigned key whose order is the values' (`scalar.bf16_key`, `scalar.f32_key`),
``top`` above it, a merge taking the right candidate iff it is strictly greater, so the left wins ties. Under "skipped"
``top`` is the not-NaN bit, and logits[0] a NaN is the top key; under "selected" ``top`` is the NaN bit and a NaN's key 0.
`ArgmaxIndexStep_v1` is the f32 scan's element as Calls (`GreaterThanF32_v1`, the selects, the i32 add), the shape the router's
scans take. The reference is `argmax_reference`.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ONE, OR, ZERO, add
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.scalar import bf16_key, f32_key, gt_u, select
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.prims import const
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.refs import Coll, concat, tuple_of
from verity.circuits.types import Array, Tuple

__all__ = ["ArgmaxIndex", "ArgmaxIndexElement", "ArgmaxIndexGroup", "ArgmaxIndexStep", "FORMATS", "GROUP", "NANS", "REDUCTIONS", "launch", "levels"]

BIT = BL.BIT
I32 = Array(32, BIT)
#: each format's word and its key function
FORMATS = {"bf16": (Array(16, BIT), bf16_key), "f32": (Array(32, BIT), f32_key)}
NANS = ("skipped", "selected")
REDUCTIONS = ("tree", "scan")
#: the index bits of a group, and its members
GROUP_BITS = 6
GROUP = 1 << GROUP_BITS


def _format(S):
    if S.format not in FORMATS:
        raise ValueError(f"ArgmaxIndex: format is one of {tuple(FORMATS)}, not {S.format!r}")
    return FORMATS[S.format]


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


def _group(S):
    """Level 0: words to candidates, keyed by ``nan``; above: candidates merged."""
    _word, key_of = _format(S)

    def words(C, *xs):
        cands = []
        for j, x in enumerate(xs):
            nan, key = key_of(C, x)
            if S.nan == "selected":
                cands.append(([C.AND(NOT(nan), k) for k in key] + [nan], []))
            elif S.first and j == 0:
                cands.append(([OR(C, k, nan) for k in key] + [ONE], []))
            else:
                cands.append((key + [NOT(nan)], []))
        return _out(*_best(C, cands), S.final)

    def candidates(C, *elements):
        cands = [(key + top, idx) for top, key, idx in zip(elements[0::3], elements[1::3], elements[2::3])]
        return _out(*_best(C, cands), S.final)

    return words if S.level == 0 else candidates


def _candidate(S, index_bits: int) -> Tuple:
    word, _ = _format(S)
    return Tuple(BIT, Array(word.n, BIT), Array(index_bits, BIT))


def _group_sig(S):
    word, _ = _format(S)
    if not 1 <= S.size <= GROUP or not isinstance(S.final, bool) or not isinstance(S.first, bool):
        raise ValueError(f"ArgmaxIndexGroup: size 1..{GROUP}, first and final bools, not {S.size!r}, {S.first!r}, {S.final!r}")
    if not isinstance(S.level, int) or not 0 <= S.level <= 4:
        raise ValueError(f"ArgmaxIndexGroup: level is 0..4 (the index an i32 of at most five levels), not {S.level!r}")
    if S.level == 0 and (S.nan not in NANS or (S.first and S.nan == "selected")):
        raise ValueError(f"ArgmaxIndexGroup: a level-0 group's nan is one of {NANS}, first only under 'skipped', not "
                         f"{S.nan!r}, first={S.first!r}")
    if S.level > 0 and (S.nan is not None or S.first):
        raise ValueError("ArgmaxIndexGroup: a merge above level 0 takes nan None and first False")
    ret = I32 if S.final else _candidate(S, GROUP_BITS * (S.level + 1))
    if S.level == 0:
        return (("logits", Array(S.size, word)),), ret
    return (("candidates", Array(S.size, _candidate(S, GROUP_BITS * S.level))),), ret


ArgmaxIndexGroup = _builder(specialized(
    "ArgmaxIndexGroup", 1, ("size", "level", "format", "nan", "first", "final"), _group, _group_sig,
    doc="The best of a group of words (level 0; first: the row's first group, its logits[0] a NaN the top key) or of "
        "candidates (above: the right one iff its key is strictly greater, the inner index with the group's 6-bit position "
        "above), as a candidate or, final, its index as an i32"), _group)


def levels(width: int) -> list[int]:
    """The candidate counts of the tree over ``width`` words: width, then ceil(previous / `GROUP`) down to 1."""
    n = [width]
    while n[-1] > 1 or len(n) == 1:
        n.append(-(-n[-1] // GROUP))
    return n


def _tree(B, S, logits):
    n = levels(S.width)
    c = logits
    for L in range(len(n) - 1):
        final = L == len(n) - 2

        def member(size: int, first: bool):
            return bind(ArgmaxIndexGroup, size=size, level=L, format=S.format, nan=S.nan if L == 0 else None,
                        first=first and L == 0 and S.nan == "skipped", final=final)

        T = c.type.elem
        full, rem = divmod(n[L], GROUP)
        outs, at = [], 0
        if full and S.nan == "skipped":
            outs.append(B.call(member(GROUP, True), c[0:GROUP]))
            at = GROUP
        if full * GROUP > at:
            k = full - at // GROUP
            outs.append(B.batch(member(GROUP, False), Coll(Array(k, Array(GROUP, T)), c[at:full * GROUP].refs), axes=(0,)))
        if rem:
            outs.append(B.call(member(rem, not full), c[full * GROUP:n[L]]))
        c = Coll(I32 if final else Array(n[L + 1], _candidate(S, GROUP_BITS * (L + 1))), concat([o.refs for o in outs]))
    return c


# --- the scan ----------------------------------------------------------------------------------------------------------------

def _element(S):
    _word, key_of = _format(S)

    def build(C, best, best_i, i, x):
        """Take (x, i) iff x > best (a NaN on either side false), then i += 1; y the new best index."""
        nx, kx = key_of(C, x)
        nb, kb = key_of(C, best)
        gt = C.AND(NOT(OR(C, nx, nb)), gt_u(C, kx, kb))
        ni = select(C, gt, i, best_i)
        return [select(C, gt, x, best), ni, add(C, i, [ONE], width=32), ni]
    return build


def _element_sig(S):
    word, _ = _format(S)
    carry = Tuple(word, I32, I32)
    return (("carry", carry), ("logits", word)), Tuple(carry, I32)


ArgmaxIndexElement = _builder(specialized(
    "ArgmaxIndexElement", 1, ("format",), _element, _element_sig,
    doc="One element of the strict-greater scan over (best, its index, i): take (x, i) iff x > best (the first index wins "
        "ties, a NaN is never taken), then i += 1"), _element)


def _step(B, S, carry, x):
    """Take (x, i) iff x > best (`GreaterThanF32_v1`: a NaN never taken, +0 == -0), then i += 1; y the new best index."""
    from operations.math.float import GreaterThanF32

    best, best_i, i = carry[0], carry[1], carry[2]
    gt = B.call(bind(GreaterThanF32), x, best)
    nb = B.call(SC.SelectF32, gt, x, best)
    ni = B.call(SC.SelectI32, gt, i, best_i)
    return tuple_of(tuple_of(nb, ni, B.call(EW.I32Add, i, B.call(boolean_version(const(32, 1))))), ni)


ArgmaxIndexStep = CompositeDefinition(
    "ArgmaxIndexStep", 1, (), lambda S: ((("carry", Tuple(I32, I32, I32)), ("x", I32)), Tuple(Tuple(I32, I32, I32), I32)), _step,
    doc=_step.__doc__, conformance="exact-model-tested")


def _scan(B, S, logits):
    init = Coll(Tuple(_format(S)[0], I32, I32),
                concat([logits[0].refs, B.call(boolean_version(const(32, 0))).refs, B.call(boolean_version(const(32, 1))).refs]))
    return B.scan(bind(ArgmaxIndexElement, format=S.format), init, xs=(logits[1:S.width],))[0][1]


# --- the operation -----------------------------------------------------------------------------------------------------------

def _signature(S):
    word, _ = _format(S)
    if S.nan not in NANS or S.reduction not in REDUCTIONS or (S.reduction, S.nan) == ("scan", "selected"):
        raise ValueError(f"ArgmaxIndex: nan in {NANS}, reduction in {REDUCTIONS} (the scan's nan 'skipped'), not {S.nan!r}, "
                         f"{S.reduction!r}")
    if not isinstance(S.width, int) or not 1 <= S.width <= 1 << 30:
        raise ValueError(f"ArgmaxIndex: width is a row's logits, 1..2^30 (its index an i32), not {S.width!r}")
    if S.reduction == "scan" and S.width < 2:
        raise ValueError("ArgmaxIndex: the scan reads logits[1:], width >= 2")
    return (("logits", Array(S.width, word)),), I32


def _body(B, S, logits):
    """The tree's levels, each group one Call, the full groups (after the first under 'skipped') one batch; or the scan."""
    return _tree(B, S, logits) if S.reduction == "tree" else _scan(B, S, logits)


ArgmaxIndex = CompositeDefinition("ArgmaxIndex", 1, ("width", "format", "nan", "reduction"), _signature, _body,
                                  doc=_body.__doc__, conformance="exact-model-tested")


# --- the launch rule ---------------------------------------------------------------------------------------------------------

def launch(op: str, width: int, dtype: str) -> dict:
    """`ArgmaxIndex_v1`'s statics from a launch: ``op`` "aten.argmax" (torch's argmax, a NaN first) or "greedy_sample" (the
    sampler's greedy select, its strict-greater scan from logits[0]), over a row of ``width`` ``dtype`` ("bfloat16",
    "float32")."""
    fmt = {"bfloat16": "bf16", "float32": "f32"}.get(dtype)
    if fmt is None:
        raise ValueError(f"ArgmaxIndex: no circuit for {dtype!r} logits")
    if op == "aten.argmax":
        return {"width": width, "format": fmt, "nan": "selected", "reduction": "tree"}
    if op == "greedy_sample":
        return {"width": width, "format": fmt, "nan": "skipped", "reduction": "scan" if width > 1 else "tree"}
    raise ValueError(f"ArgmaxIndex: no launch {op!r} (aten.argmax, greedy_sample)")

"""vLLM V1's rejection sampler without draft probabilities (`v1/sample/rejection_sampler.py` at d9105ea80, NO_DRAFT_PROBS, f32 q):

    RecoveredScoreLeaf_v1{G}           (p: Array<G, F32>, inv_q: Array<G, F32>, d: I32, base: I32) -> Array<G, F32>
    RecoveredToken_v1{V}               (p: Array<V, F32>, inv_q: Array<V, F32>, d: I32) -> I32   sample_recovered_tokens_kernel
    F32PickLeaf_v1{G}                  (x: Array<G, F32>, d: I32, base: I32) -> F32
    XorWords_v1{N}                     (x: Array<N, F32>) -> F32
    F32AtIndex_v1{V}                   (x: Array<V, F32>, d: I32) -> F32                 x[d]
    RejectionRandomLoop_v1{K}          (p: Array<K, F32>, u: Array<K, F64>, d: Array<K, I32>, recovered: Array<K, I32>,
                                        bonus: I32) -> Array<K + 1, I32>
    RejectionRandomSample_v1{K,V}      (x: Array<K, Array<V, F32>>, u, d, recovered, bonus) -> Array<K + 1, I32>
                                                                                          rejection_random_sample_kernel

A draft's recovered token is the index of the largest ``p inv_q`` (mul.rn.f32) with p +0 at the draft's own token: the kernel
keeps each tile of 8192's first maximum and a later tile's only when larger, the first maximum of the row when it holds no
NaN; `RecoveredToken` is `F32ArgmaxNanFirst` of the scores, so a row with a NaN, where the kernel's reduction order decides,
need not agree. A draft is taken while ``target_prob / 1 >= u`` (the f32 promoted to f64, any NaN false; ``x / 1`` is x);
the drafts' target probabilities are read at the draft (`F32AtIndex`, a one-hot of d over each group of 64). The types and
the argmax are `torch_sampler`'s; the same functions on words are `torch_sampler_words`'.
"""
from __future__ import annotations

from typing import Any

from verity.circuits.boolean.forms import (
    NOT,
    OR,
    ZERO,
    add,
    and_reduce,
    const_bits,
    mux,
    or_reduce,
    sub,
)
from verity.circuits.boolean.forms import ONE as ONE_BIT
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.scalar import gt_u
from verity.circuits.refs import Coll, concat
from verity.circuits.silicon import fp
from verity.circuits.types import Array

from .torch_sampler import (
    _ARGMAX_RANGES,
    _NAN,
    F32,
    F64,
    I32,
    F32ArgmaxNanFirst,
    G,
    _argmax_row,
    _const_words,
    _inside,
    _refuse,
    _statics,
    argmax_cut,
)

__all__ = ["F32AtIndex", "F32PickLeaf", "RecoveredScoreLeaf", "RecoveredToken", "RejectionRandomLoop", "RejectionRandomSample",
           "XorWords", "rejection_cut"]


_REJECTION = "read from vLLM d9105ea80's v1/sample/rejection_sampler.py (sample_recovered_tokens_kernel, rejection_random_sample_kernel)"
_REJECTION_CONF = (f"model-untested: {_REJECTION}; its tests hold it to torch_sampler_twins.recovered_tokens and accept_random, "
                   "and comparing those twins with the Triton kernels' outputs is the check that would establish the model")
#: the index bits one group of G = 64 decodes
_GROUP_BITS = (G - 1).bit_length()


def _match(C, g: int, d, base) -> list:
    """For i < g, whether d == base + i, as i32 words: d - base has no bit at or above the group's and its low bits are i."""
    t, _ = sub(C, list(d), list(base), 32)
    lo = t[:_GROUP_BITS]
    inside = NOT(or_reduce(C, t[_GROUP_BITS:]))
    return [C.AND(inside, and_reduce(C, [b if (i >> j) & 1 else NOT(b) for j, b in enumerate(lo)])) for i in range(g)]


def _group_sig(S, *rows: str, ret: Any = None) -> tuple:
    if not 1 <= S.G <= G:
        raise ValueError(f"a group has 1..{G} members, not G={S.G}")
    return tuple((r, Array(S.G, F32)) for r in rows) + (("d", I32), ("base", I32)), (Array(S.G, F32) if ret is None else ret)


def _score_leaf(S):
    def build(C, *xs):
        p, iq, (d, base) = xs[:S.G], xs[S.G:2 * S.G], xs[2 * S.G:]
        return [fp.f32_mul(C, [C.AND(NOT(m), b) for b in pi], qi, nan_word=_NAN)
                for m, pi, qi in zip(_match(C, S.G, d, base), p, iq)]
    return build


def _pick_leaf(S):
    def build(C, *xs):
        x, (d, base) = xs[:S.G], xs[S.G:]
        out = [ZERO] * 32
        for m, xi in zip(_match(C, S.G, d, base), x):
            out = [o ^ C.AND(m, b) for o, b in zip(out, xi)]
        return out
    return build


def _xor_words(S):
    def build(C, *xs):
        out = [ZERO] * 32
        for x in xs:
            out = [o ^ b for o, b in zip(out, x)]
        return out
    return build


def _f64_of_f32(C, x):
    """The float64 word of an f32 word, exactly: a finite one through `fp.round_fp` (a subnormal normalized), ±inf and NaN with
    the exponent all ones and the mantissa moved up."""
    m, e, s = list(x[:23]), list(x[23:31]), x[31]
    e_any, special = or_reduce(C, e), and_reduce(C, e)
    e_eff = [e[0] ^ NOT(e_any)] + e[1:]
    finite = fp.round_fp(C, s, add(C, e_eff, const_bits(896, 12), width=12), 0, m + [e_any], s, 11, 52, underflow=False)
    return mux(C, special, [ZERO] * 29 + m + [ONE_BIT] * 11 + [s], finite)


def _f64_key(C, x):
    """`scalar.f32_key` of a float64 word: (nan, a 64-bit key whose unsigned order is the values' order, +0 and -0 one key)."""
    m, e, s = x[:52], x[52:63], x[63]
    e_any, m_any = or_reduce(C, e), or_reduce(C, m)
    nan = C.AND(and_reduce(C, e), m_any)
    neg = C.AND(s, OR(C, e_any, m_any))
    return nan, [b ^ neg for b in x[:63]] + [NOT(neg)]


def _accept(S):
    def build(C, *xs):
        K = S.K
        p, u, d, rec, bonus = xs[:K], xs[K:2 * K], xs[2 * K:3 * K], xs[3 * K:4 * K], xs[4 * K]
        rejected, out = ZERO, []
        for j in range(K):
            nan_p, kp = _f64_key(C, _f64_of_f32(C, p[j]))
            nan_u, ku = _f64_key(C, u[j])
            taken = C.AND(C.AND(NOT(d[j][31]), NOT(OR(C, nan_p, nan_u))), NOT(gt_u(C, ku, kp)))
            live = NOT(rejected)
            out.append(mux(C, live, mux(C, taken, d[j], rec[j]), const_bits(0xFFFFFFFF, 32)))
            rejected = OR(C, rejected, C.AND(live, NOT(taken)))
        return out + [mux(C, rejected, const_bits(0xFFFFFFFF, 32), bonus)]
    return build


def _accept_sig(S):
    K = _statics(S, "K").K
    return (("p", Array(K, F32)), ("u", Array(K, F64)), ("d", Array(K, I32)), ("recovered", Array(K, I32)), ("bonus", I32)), \
        Array(K + 1, I32)


RecoveredScoreLeaf = specialized(
    "RecoveredScoreLeaf", 1, ("G",), _score_leaf, lambda S: _group_sig(S, "p", "inv_q"),
    doc="one group of sample_recovered_tokens_kernel's scores: RN(p_i inv_q_i) (mul.rn.f32, every NaN 0x7FFFFFFF), p_i +0 where "
        "base + i is the draft d", conformance=_inside("RecoveredToken_v1", _REJECTION))
F32PickLeaf = specialized(
    "F32PickLeaf", 1, ("G",), _pick_leaf, lambda S: _group_sig(S, "x", ret=F32),
    doc="x_i where base + i == d, else +0 (the xor of the members a one-hot of d keeps)", conformance=_inside("F32AtIndex_v1", _REJECTION))
XorWords = specialized(
    "XorWords", 1, ("N",), _xor_words, lambda S: ((("x", Array(_statics(S, "N").N, F32)),), F32),
    doc="the xor of N 32-bit words (no AND)", refuse=_refuse("N"), conformance=_inside("F32AtIndex_v1", _REJECTION))
RejectionRandomLoop = specialized(
    "RejectionRandomLoop", 1, ("K",), _accept, _accept_sig, refuse=_refuse("K"),
    doc="rejection_random_sample_kernel's loop for one request of K drafts, NO_DRAFT_PROBS: draft j is taken while every "
        "earlier one was, d_j >= 0 and float64(p_j) >= u_j (no NaN); the first one not taken gives recovered_j and ends the "
        "row; with none rejected slot K holds the bonus; every other slot -1", conformance=_REJECTION_CONF)


def _groups(V: int) -> list[tuple[int, int]]:
    """(members, groups) of a row of V in groups of G: the full ones, then the remainder."""
    full, rem = divmod(V, G)
    return [(G, full)] * bool(full) + [(rem, 1)] * bool(rem)


def _grouped(B, leaf, V: int, rows: list[Coll], d: Coll) -> list[Coll]:
    outs, at = [], 0
    for g, k in _groups(V):
        bases = _const_words(B, range(at, at + k * g, g))
        if k > 1:
            outs.append(B.batch(bind(leaf, G=g), *(Coll(Array(k, Array(g, F32)), r[at:at + k * g].refs) for r in rows), d, bases,
                                axes=(0,) * len(rows) + (None, 0)))
        else:
            outs.append(B.call(bind(leaf, G=g), *(r[at:at + g] for r in rows), d, bases[0]))
        at += k * g
    return outs


def _recovered(B, S, p, iq, d):
    V = _statics(S, "V", ranges=_ARGMAX_RANGES).V
    scores = _grouped(B, RecoveredScoreLeaf, V, [p, iq], d)
    return B.call(bind(F32ArgmaxNanFirst, V=V), Coll(Array(V, F32), concat([s.refs for s in scores])))


def _at_index(B, S, x, d):
    V = _statics(S, "V", ranges=_ARGMAX_RANGES).V
    picks = _grouped(B, F32PickLeaf, V, [x], d)
    if len(picks) == 1 and _groups(V)[0][1] == 1:
        return picks[0]
    n = sum(k for _, k in _groups(V))
    return B.call(bind(XorWords, N=n), Coll(Array(n, F32), concat([q.refs for q in picks])))


def _random(B, S, x, u, d, rec, bonus):
    _statics(S, "K")
    p = B.batch(bind(F32AtIndex, V=S.V), x, d, axes=(0, 0))
    return B.call(bind(RejectionRandomLoop, K=S.K), p, u, d, rec, bonus)


RecoveredToken = CompositeDefinition(
    "RecoveredToken", 1, ("V",), lambda S: ((("p", _argmax_row(S)), ("inv_q", _argmax_row(S)), ("d", I32)), I32), _recovered,
    doc="sample_recovered_tokens_kernel for one draft, NO_DRAFT_PROBS: the index of the maximum of p inv_q over a row of V, p "
        "+0 at the draft d (RecoveredScoreLeaf_v1 in groups of 64), as F32ArgmaxNanFirst_v1{V}. On a row with no NaN that is "
        "the kernel's answer (the first maximum within each tile of 8192 and the first tile holding it); on a row with a NaN "
        "the kernel's tl.max decides by its own reduction order, which this need not match",
    refuse=_refuse("V", ranges=_ARGMAX_RANGES), conformance=_REJECTION_CONF)
F32AtIndex = CompositeDefinition(
    "F32AtIndex", 1, ("V",), lambda S: ((("x", _argmax_row(S)), ("d", I32)), F32), _at_index,
    doc="x[d] of an f32 row of V, +0 for d outside 0..V-1: F32PickLeaf_v1 in groups of 64, then XorWords_v1 over the groups",
    refuse=_refuse("V", ranges=_ARGMAX_RANGES), conformance=_inside("RejectionRandomSample_v1", _REJECTION))
RejectionRandomSample = CompositeDefinition(
    "RejectionRandomSample", 1, ("K", "V"),
    lambda S: ((("x", Array(_statics(S, "K").K, _argmax_row(S))), ("u", Array(S.K, F64)), ("d", Array(S.K, I32)),
                ("recovered", Array(S.K, I32)), ("bonus", I32)), Array(S.K + 1, I32)), _random,
    doc="rejection_random_sample_kernel for one sampled request of K drafts, NO_DRAFT_PROBS, against its K target rows x of V: "
        "p_j = x_j[d_j] (F32AtIndex_v1; a draft at or past V reads past its row in the kernel, outside this), then "
        "RejectionRandomLoop_v1{K}", refuse=_refuse("K", "V", ranges=_ARGMAX_RANGES), conformance=_REJECTION_CONF)


def _pick_units(V: int) -> list[tuple[Any, int]]:
    units = [(bind(F32PickLeaf, G=g), k) for g, k in _groups(V)]
    n = sum(k for _, k in _groups(V))
    return units + [(bind(XorWords, N=n), 1)] * (n > 1)


def rejection_cut(t: Any) -> list[tuple[Any, int]]:
    """The calls of a `RecoveredToken_v1`, `F32AtIndex_v1` or `RejectionRandomSample_v1` binding's body, each Definition bound with
    how many."""
    V = int(t.bindings["V"])
    if t.base_id == "RecoveredToken_v1":
        return [(bind(RecoveredScoreLeaf, G=g), k) for g, k in _groups(V)] + argmax_cut(bind(F32ArgmaxNanFirst, V=V))
    if t.base_id == "F32AtIndex_v1":
        return _pick_units(V)
    K = int(t.bindings["K"])
    return [(d, n * K) for d, n in _pick_units(V)] + [(bind(RejectionRandomLoop, K=K), 1)]


#: the rows' units, by family: circuit-check holds each to the Flock block in the Call's place
CUTS = {"RecoveredToken_v1": rejection_cut, "F32AtIndex_v1": rejection_cut, "RejectionRandomSample_v1": rejection_cut}

"""Speculative decoding's verification of one request's drafts against the target model, and the recovered token.

    SpeculativeAccept_v1{draft_count, mode, width}      K = draft_count, V = width
        mode "greedy", width None:     (drafts: K i32, target: K+1 i32) -> (verdicts: K i32, accepted: i32, tokens: K+1 i32)
        mode "greedy", width:          (drafts: K i32, target: K+1 rows of V bf16 logits) -> the same
        mode "rejection", width None:  (target: K f32, uniforms: K f64, drafts: K i32, recovered: K i32, bonus: i32) -> K+1 i32
        mode "rejection", width:       (target: K rows of V f32, uniforms, drafts, recovered, bonus) -> the same
    SpeculativeRecoveredToken_v1{width}   (target: V f32, inverse_noise: V f32, draft: i32) -> i32
    SpeculativeTargetProbability_v1{width}   (target: V f32, draft: i32) -> f32       target[draft], +0 outside 0..V-1

Greedy (temperature 0): draft p is accepted iff every earlier one was and it equals the target token at p (with width, each
row's `ArgmaxIndex_v1{width, bf16, skipped, tree}`); ``tokens[j]`` is the target's token at the live slots j <= accepted and -1
at the others, the bonus at ``tokens[accepted]``. Rejection (vLLM's rejection sampler without draft probabilities): draft j is
taken while every earlier one was, ``drafts[j] >= 0`` and ``f64(target[j]) >= uniforms[j]`` (any NaN false), with width the
target probability read at the draft (`SpeculativeTargetProbability_v1`: a one-hot of the draft over each group of 64,
`SpeculativeTargetProbabilityGroup_v1`, the groups' words xored, `SpeculativeTargetProbabilityXor_v1`); the first one not taken gives ``recovered[j]`` and ends the row;
with none rejected slot K holds the bonus; every other slot -1 (`SpeculativeAcceptRow_v1`). The recovered token is the first
index of the largest ``target * inverse_noise`` (mul.rn.f32), target +0 at the draft's own token, a NaN first:
`SpeculativeRecoveredTokenGroup_v1` over each group of 64, then `ArgmaxIndex_v1{width, f32, selected, tree}`. The reference is
`speculative_reference`.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, OR, ZERO, add, and_reduce, const_bits, mux, or_reduce, sub
from verity.circuits.boolean.forms import ONE as ONE_BIT
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import scalar as SC
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.scalar import gt_u
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.prims import const
from verity.circuits.refs import Coll, Explicit, array_of, concat, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from operations.sample.argmax import GROUP, ArgmaxIndex

__all__ = ["MODES", "SpeculativeAccept", "SpeculativeAcceptRow", "SpeculativeRecoveredToken", "SpeculativeRecoveredTokenGroup",
           "SpeculativeTargetProbability", "SpeculativeTargetProbabilityGroup", "SpeculativeTargetProbabilityXor", "launch"]

BIT = BL.BIT
I32 = Array(32, BIT)
F32 = Array(32, BIT)
F64 = Array(64, BIT)
BF16 = Array(16, BIT)
MODES = ("greedy", "rejection")
#: mul.rn.f32's NaN word
F32_NAN = fp.F32_NAN_PTX
GROUP_BITS = (GROUP - 1).bit_length()


def _check(S) -> None:
    if not isinstance(S.draft_count, int) or not 1 <= S.draft_count <= 1 << 29:
        raise ValueError(f"SpeculativeAccept: draft_count is a request's drafts, 1..2^29, not {S.draft_count!r}")
    if S.mode not in MODES:
        raise ValueError(f"SpeculativeAccept: mode is one of {MODES}, not {S.mode!r}")
    if S.width is not None and (not isinstance(S.width, int) or not 1 <= S.width <= 1 << 30):
        raise ValueError(f"SpeculativeAccept: width is None (the target given per draft) or a row's logits, 1..2^30, not {S.width!r}")


# --- greedy ------------------------------------------------------------------------------------------------------------------

def _greedy(B, S, drafts, target):
    """σ of the greedy accept: each Call the Boolean Definition of its word primitive."""
    eq, sel, iadd = (boolean_version(f) for f in (SC.I32Eq, SC.SelectI32, SC.I32Add))
    one, zero, minus_one = (B.call(boolean_version(const(32, w))) for w in (1, 0, 0xFFFFFFFF))
    verdicts, prev = [], one
    for p in range(S.draft_count):
        prev = B.call(sel, B.call(eq, drafts[p], target[p]), prev, zero)
        verdicts.append(prev)
    accepted = verdicts[0]
    for p in range(1, S.draft_count):
        accepted = B.call(iadd, accepted, verdicts[p])
    tokens = [B.call(sel, B.call(eq, one, one), target[0], minus_one)]
    for j in range(1, S.draft_count + 1):
        tokens.append(B.call(sel, B.call(eq, verdicts[j - 1], one), target[j], minus_one))
    return tuple_of(array_of(verdicts), accepted, array_of(tokens))


# --- rejection ---------------------------------------------------------------------------------------------------------------

def _f64_of_f32(C, x):
    """The float64 word of an f32 word, exactly: a finite one through `fp.round_fp` (a subnormal normalized), +-inf and NaN with
    the exponent all ones and the mantissa moved up."""
    m, e, s = list(x[:23]), list(x[23:31]), x[31]
    e_any, special = or_reduce(C, e), and_reduce(C, e)
    e_eff = [e[0] ^ NOT(e_any)] + e[1:]
    finite = fp.round_fp(C, s, add(C, e_eff, const_bits(896, 12), width=12), 0, m + [e_any], s, 11, 52, underflow=False)
    return mux(C, special, [ZERO] * 29 + m + [ONE_BIT] * 11 + [s], finite)


def _f64_key(C, x):
    """(nan, a 64-bit key whose unsigned order is the float64 values' order, +0 and -0 one key)."""
    m, e, s = x[:52], x[52:63], x[63]
    e_any, m_any = or_reduce(C, e), or_reduce(C, m)
    nan = C.AND(and_reduce(C, e), m_any)
    neg = C.AND(s, OR(C, e_any, m_any))
    return nan, [b ^ neg for b in x[:63]] + [NOT(neg)]


def _loop(S):
    def build(C, *xs):
        K = S.draft_count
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


def _loop_sig(S):
    if not isinstance(S.draft_count, int) or not 1 <= S.draft_count <= 1 << 29:
        raise ValueError(f"SpeculativeAcceptRow: draft_count is a request's drafts, 1..2^29, not {S.draft_count!r}")
    return ((("target", Array(S.draft_count, F32)), ("uniforms", Array(S.draft_count, F64)), ("drafts", Array(S.draft_count, I32)),
             ("recovered", Array(S.draft_count, I32)), ("bonus", I32)), Array(S.draft_count + 1, I32))


SpeculativeAcceptRow = specialized(
    "SpeculativeAcceptRow", 1, ("draft_count",), _loop, _loop_sig,
    doc="The rejection sampler's row over a request's drafts, given each draft's target probability: taken while every earlier one was, "
        "the draft >= 0 and f64(target) >= uniform (no NaN); the first not taken gives its recovered token; else the bonus")


def _rejection(B, S, target, uniforms, drafts, recovered, bonus):
    if S.width is not None:
        target = B.batch(bind(SpeculativeTargetProbability, width=S.width), target, drafts, axes=(0, 0))
    return B.call(bind(SpeculativeAcceptRow, draft_count=S.draft_count), target, uniforms, drafts, recovered, bonus)


# --- the accept --------------------------------------------------------------------------------------------------------------

def _signature(S):
    _check(S)
    K, V = S.draft_count, S.width
    if S.mode == "greedy":
        target = Array(K + 1, I32) if V is None else Array(K + 1, Array(V, BF16))
        return (("drafts", Array(K, I32)), ("target", target)), Tuple(Array(K, I32), I32, Array(K + 1, I32))
    target = Array(K, F32) if V is None else Array(K, Array(V, F32))
    return ((("target", target), ("uniforms", Array(K, F64)), ("drafts", Array(K, I32)), ("recovered", Array(K, I32)),
             ("bonus", I32)), Array(K + 1, I32))


def _body(B, S, *args):
    """Greedy: with width, each target row's `ArgmaxIndex_v1`, then the prefix of agreements; rejection: with width, each
    draft's target probability by `SpeculativeTargetProbability_v1`, then `SpeculativeAcceptRow_v1`."""
    if S.mode == "rejection":
        return _rejection(B, S, *args)
    drafts, target = args
    if S.width is not None:
        select = bind(ArgmaxIndex, width=S.width, format="bf16", nan="skipped", reduction="tree")
        target = array_of([B.call(select, target[j]) for j in range(S.draft_count + 1)])
    return _greedy(B, S, drafts, target)


SpeculativeAccept = CompositeDefinition("SpeculativeAccept", 1, ("draft_count", "mode", "width"), _signature, _body, doc=_body.__doc__,
                                        conformance="exact-model-tested")


# --- a row's groups ----------------------------------------------------------------------------------------------------------

def _match(C, g: int, d, base) -> list:
    """For i < g, whether d == base + i: d - base has no bit at or above the group's and its low bits are i."""
    t, _ = sub(C, list(d), list(base), 32)
    lo = t[:GROUP_BITS]
    inside = NOT(or_reduce(C, t[GROUP_BITS:]))
    return [C.AND(inside, and_reduce(C, [b if (i >> j) & 1 else NOT(b) for j, b in enumerate(lo)])) for i in range(g)]


def _group_signature(name: str, *rows: str, ret=None):
    def signature(S):
        if not isinstance(S.size, int) or not 1 <= S.size <= GROUP:
            raise ValueError(f"{name}: a group has 1..{GROUP} members, not size={S.size!r}")
        return (tuple((r, Array(S.size, F32)) for r in rows) + (("draft", I32), ("base", I32)),
                Array(S.size, F32) if ret is None else ret)
    return signature


def _row_signature(name: str, *rows: str, ret):
    def signature(S):
        if not isinstance(S.width, int) or not 1 <= S.width <= 1 << 30:
            raise ValueError(f"{name}: width is a row's logits, 1..2^30, not {S.width!r}")
        return tuple((r, Array(S.width, F32)) for r in rows) + (("draft", I32),), ret
    return signature


def _groups(V: int) -> list[tuple[int, int]]:
    """(members, groups) of a row of V words in groups of `GROUP`: the full ones, then the remainder."""
    full, rem = divmod(V, GROUP)
    return [(GROUP, full)] * bool(full) + [(rem, 1)] * bool(rem)


def _words(B, values) -> Coll:
    """The i32 words ``values`` as constant bits."""
    bits = [(v >> j) & 1 for v in values for j in range(32)]
    bit = {b: B.call(BL.constant(b)).refs[0] for b in set(bits)}
    return Coll(Array(len(bits) // 32, I32), Explicit(tuple(bit[b] for b in bits)))


def _grouped(B, group, width: int, rows: list[Coll], draft: Coll) -> list[Coll]:
    """``group`` over each group of the rows' ``width`` words, with the draft and the group's base: the full groups one batch."""
    outs, at = [], 0
    for g, k in _groups(width):
        bases = _words(B, range(at, at + k * g, g))
        if k > 1:
            outs.append(B.batch(bind(group, size=g), *(Coll(Array(k, Array(g, F32)), r[at:at + k * g].refs) for r in rows), draft,
                                bases, axes=(0,) * len(rows) + (None, 0)))
        else:
            outs.append(B.call(bind(group, size=g), *(r[at:at + g] for r in rows), draft, bases[0]))
        at += k * g
    return outs


# --- the target probability at the draft ---------------------------------------------------------------------------------------

def _pick(S):
    def build(C, *xs):
        x, (d, base) = xs[:S.size], xs[S.size:]
        out = [ZERO] * 32
        for m, xi in zip(_match(C, S.size, d, base), x):
            out = [o ^ C.AND(m, b) for o, b in zip(out, xi)]
        return out
    return build


def _xor(S):
    def build(C, *xs):
        out = [ZERO] * 32
        for x in xs:
            out = [o ^ b for o, b in zip(out, x)]
        return out
    return build


def _xor_signature(S):
    if not isinstance(S.groups, int) or S.groups < 1:
        raise ValueError(f"SpeculativeTargetProbabilityXor: groups is a positive int, not {S.groups!r}")
    return (("words", Array(S.groups, F32)),), F32


SpeculativeTargetProbabilityGroup = specialized(
    "SpeculativeTargetProbabilityGroup", 1, ("size",), _pick, _group_signature("SpeculativeTargetProbabilityGroup", "target", ret=F32),
    doc="target_i where base + i is the draft, else +0: the xor of the members a one-hot of the draft keeps")
SpeculativeTargetProbabilityXor = specialized(
    "SpeculativeTargetProbabilityXor", 1, ("groups",), _xor, _xor_signature, doc="The xor of the groups' 32-bit words")


def _probability(B, S, target, draft):
    """`SpeculativeTargetProbabilityGroup_v1` over each group of 64, then `SpeculativeTargetProbabilityXor_v1` over the groups."""
    picks = _grouped(B, SpeculativeTargetProbabilityGroup, S.width, [target], draft)
    n = sum(k for _, k in _groups(S.width))
    if n == 1:
        return picks[0]
    return B.call(bind(SpeculativeTargetProbabilityXor, groups=n), Coll(Array(n, F32), concat([q.refs for q in picks])))


SpeculativeTargetProbability = CompositeDefinition(
    "SpeculativeTargetProbability", 1, ("width",), _row_signature("SpeculativeTargetProbability", "target", ret=F32), _probability,
    doc=_probability.__doc__, conformance="exact-model-tested")


# --- the recovered token -----------------------------------------------------------------------------------------------------

def _score(S):
    def build(C, *xs):
        p, iq, (d, base) = xs[:S.size], xs[S.size:2 * S.size], xs[2 * S.size:]
        return [fp.f32_mul(C, [C.AND(NOT(m), b) for b in pi], qi, nan_word=F32_NAN)
                for m, pi, qi in zip(_match(C, S.size, d, base), p, iq)]
    return build


SpeculativeRecoveredTokenGroup = specialized(
    "SpeculativeRecoveredTokenGroup", 1, ("size",), _score,
    _group_signature("SpeculativeRecoveredTokenGroup", "target", "inverse_noise"),
    doc="One group of the recovered token's scores: RN(target_i inverse_noise_i) (mul.rn.f32, every NaN 0x7FFFFFFF), target_i "
        "+0 where base + i is the draft")


def _recovered(B, S, target, inverse_noise, draft):
    """`SpeculativeRecoveredTokenGroup_v1` over each group (the full ones one batch), then `ArgmaxIndex_v1{width, f32, selected, tree}`."""
    scores = _grouped(B, SpeculativeRecoveredTokenGroup, S.width, [target, inverse_noise], draft)
    return B.call(bind(ArgmaxIndex, width=S.width, format="f32", nan="selected", reduction="tree"),
                  Coll(Array(S.width, F32), concat([o.refs for o in scores])))


SpeculativeRecoveredToken = CompositeDefinition(
    "SpeculativeRecoveredToken", 1, ("width",),
    _row_signature("SpeculativeRecoveredToken", "target", "inverse_noise", ret=I32), _recovered, doc=_recovered.__doc__,
    conformance="exact-model-tested")


# --- the launch rule ---------------------------------------------------------------------------------------------------------

def launch(drafts: int, all_greedy: bool, vocab: int | None = None) -> dict:
    """`SpeculativeAccept_v1`'s statics from a verify launch: ``drafts`` per request, greedy when every request in the batch is
    (temperature 0), else the rejection sampler; ``vocab`` the target rows' width when the accept reads whole rows."""
    return {"draft_count": drafts, "mode": "greedy" if all_greedy else "rejection", "width": vocab}

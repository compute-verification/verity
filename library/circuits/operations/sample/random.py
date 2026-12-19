"""Philox4x32-10 random numbers as a CUDA generator's distribution kernels and Triton's ``tl.randint`` draw them.

    Philox_v1{count, distribution, multiprocessors, threads_per_multiprocessor}  (seed: u64, offset: u64) -> count values
    PhiloxOffset_v1{count, distribution, multiprocessors, threads_per_multiprocessor}  (offset: u64) -> u64
    PhiloxStreamKey_v1  (seed: u64, position: u64) -> u32        ``tl.randint(seed, position)``, word 0
    PhiloxLane_v1{distribution}  (key: u32, lane: u32) -> f32     ``tl.rand(key, lane)``'s distribution

``distribution`` is ``uniform`` (``torch.rand`` / ``uniform_`` on f32, [0, 1)), ``uniform_double`` (``uniform_`` on f64),
``exponential`` (``exponential_`` at lambda 1) or, Triton's lane only, ``gumbel`` (``-logf(-log1pf(-u))`` of ``tl.rand``,
floored at 2^-31). ``multiprocessors`` and ``threads_per_multiprocessor`` are the device's: torch's
``distribution_nullary_kernel`` runs T = 256 min(multiprocessors (threads_per_multiprocessor div 256), ceil(count / 256))
threads (`launch`), thread idx's call k of curand4 is Philox at counter (offset / 4 + k, idx, 0) under key (seed lo, seed hi),
and its component c is element idx + (unroll k + c) T, unroll 4 for f32 and 2 for f64 (two words a double). The generator's
offset moves on by 4 ceil(count / (unroll T)) (`PhiloxOffset_v1`); its two low bits are not read.

A row is `PhiloxKeys_v1` (the ten round keys), `PhiloxCounters_v1{calls}`, `PhiloxRounds_v1{words}` a thread and call (the
first ``words`` words of the block) and `PhiloxElement_v1{distribution}` an element. Triton's stream key is its rounds 0-4
and 5-9 one Call each (`PhiloxStreamKeyHead_v1`, `PhiloxStreamKeyTail_v1`): a product by a round constant is linear in its
operand, so one trace of ten rounds holds every bit's growing form. `random_reference` is the function."""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ONE, ZERO, add, and_reduce, const_bits, multiply, mux
from verity.circuits.boolean.trace import part
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.scalar import gt_u, select
from verity.circuits.ops.boolean.softmax import f32_mul_ftz
from verity.circuits.refs import Coll, Explicit, concat, strided_view
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from operations.sample import random_reference as R

__all__ = ["DISTRIBUTIONS", "Philox", "PhiloxCounters", "PhiloxElement", "PhiloxKeys", "PhiloxLane", "PhiloxOffset",
           "PhiloxRounds", "PhiloxStreamKey", "PhiloxStreamKeyHead", "PhiloxStreamKeyTail", "launch", "philox_round", "statics"]

BIT = BL.BIT
U32 = F32 = Array(32, BIT)
U64 = F64 = Array(64, BIT)
ROUNDS = 10
KEYS = Array(2 * ROUNDS, U32)
Z32 = [ZERO] * 32
_L = U32.leaves
_NAN = fp.F32_NAN_PTX
#: each distribution: (the routine that draws it, the elements a call of curand4 gives, its value's type)
DISTRIBUTIONS = {"uniform": ("curand", 4, F32), "uniform_double": ("curand", 2, F64), "exponential": ("curand", 4, F32),
                 "uniform_nonzero": ("curand", 4, F32), "gumbel": ("triton", 1, F32)}
_CURAND = ("model-untested: read from torch v2.15.0's Distributions.cu, DistributionTemplates.h and curand's "
           "curand_kernel.h; held word for word to `random_reference`")


def _c(value: int, width: int = 32):
    return const_bits(value & ((1 << width) - 1), width)


def _xor(a, b):
    return [x ^ y for x, y in zip(a, b)]


def _times(C, x, k: int):
    return multiply(C, list(x), _c(k))


def philox_round(C, c, k0, k1, pa=None, pb=None):
    """One round on the counter words ``c``; ``pa`` = ``c[0] * ROUND_A`` and ``pb`` = ``c[2] * ROUND_B`` where the caller has
    them. Each word it returns is committed, so the next round's adders read it as a column, not a growing form."""
    pb = _times(C, c[2], R.ROUND_B) if pb is None else pb
    pa = _times(C, c[0], R.ROUND_A) if pa is None else pa
    return [C.commit(w) for w in (_xor(_xor(pb[32:64], c[1]), k0), pb[:32], _xor(_xor(pa[32:64], c[3]), k1), pa[:32])]


def round_keys(C, seed):
    """(seed lo + r KEY_A, seed hi + r KEY_B), r = 0..9."""
    lo, hi = list(seed[:32]), list(seed[32:])
    return [(lo, hi)] + [(add(C, lo, _c(r * R.KEY_A), width=32), add(C, hi, _c(r * R.KEY_B), width=32)) for r in range(1, ROUNDS)]


# --- the elements ------------------------------------------------------------------------------------------------------------

def _uniform_nonzero(C, w):
    # cvt.rn.f32.u32 times 2^-32 is one rounding of w at exponent 126; the FMA's product is exact
    fw = fp.round_f32(C, ZERO, const_bits(126, 9), 0, list(w), ZERO, underflow=False)
    return fp.f32_add(C, fw, const_bits(R.TWO_POW_M33, 32), nan_word=_NAN)


def _uniform(C, w):
    u = _uniform_nonzero(C, w)
    one = and_reduce(C, [b if (R.F32_ONE >> j) & 1 else NOT(b) for j, b in enumerate(u)])
    return [C.AND(NOT(one), b) for b in u]


def _exponential(C, w):
    from op_circuits.registry.boolean_sparse_mla_split import mufu_lg2

    u = _uniform_nonzero(C, w)
    near_one = gt_u(C, u[:31], const_bits(R.ONE_MINUS_HALF_EPS - 1, 31))
    log = fp.f32_mul(C, mufu_lg2(C, u), const_bits(R.LN2, 32), nan_word=_NAN)
    return mux(C, near_one, const_bits(R.HALF_EPS, 32), fp.f32_neg(log))


def _uniform_double(C, low, high):
    # z = low ^ (high << 21) has 53 bits, and 2z + 1 over 2^54 is the exact sum: one rounding to a double
    z = [a ^ b for a, b in zip(list(low) + [ZERO] * 21, [ZERO] * 21 + list(high))]
    u = fp.round_fp(C, ZERO, const_bits(1022, 12), 0, [ONE] + z, ZERO, 11, 52, underflow=False)
    one = and_reduce(C, [b if (R.F64_ONE >> j) & 1 else NOT(b) for j, b in enumerate(u)])
    return [C.AND(NOT(one), b) for b in u]


def tl_rand(C, w):
    """``tl.rand`` from the Philox word ``w``: ``~x`` for a negative i32, its f32 (RN), times 2^-31' (FTZ), at least 2^-31'."""
    xi = [b ^ w[31] for b in w[:31]]
    f = fp.round_f32(C, ZERO, _c(157, 9), 0, xi, ZERO, underflow=False)
    u = f32_mul_ftz(C, f, _c(R.TL_RAND_SCALE))
    return select(C, gt_u(C, _c(R.TL_RAND_MIN, 31), u[:31]), _c(R.TL_RAND_MIN), u)


def gumbel(C, u):
    """``-logf(-log1pf(-u))``, libdevice's FTZ logs, every NaN result 0x7FFFFFFF."""
    from op_circuits.registry.gumbel_boolean import nv_log1pf, nv_logf

    return fp.f32_neg(nv_logf(C, fp.f32_neg(nv_log1pf(C, fp.f32_neg(u)))))


_ELEMENTS = {"uniform": _uniform, "uniform_nonzero": _uniform_nonzero, "exponential": _exponential,
             "uniform_double": _uniform_double, "gumbel": lambda C, w: gumbel(C, tl_rand(C, w))}


def _element_signature(S):
    if S.distribution not in _ELEMENTS:
        raise ValueError(f"PhiloxElement: no distribution {S.distribution!r} (distributions: {sorted(_ELEMENTS)})")
    if S.distribution == "uniform_double":
        return (("low", U32), ("high", U32)), F64
    return (("word", U32),), F32


PhiloxElement = part("PhiloxElement", ("distribution",), _element_signature, lambda C, S, *w: _ELEMENTS[S.distribution](C, *w),
                     "One element from its Philox word (two for a double): uniform (RN(w 2^-32 + 2^-33), +0 at 1), "
                     "uniform_nonzero (the same in (0, 1]), exponential (2^-24 from 1 - 2^-24, else -RN(lg2.approx(u) LN2)), "
                     "uniform_double (RN((low ^ high << 21) 2^-53 + 2^-54), +0 at 1) or gumbel (of tl.rand).",
                     conformance=_CURAND)


# --- curand's rows -----------------------------------------------------------------------------------------------------------

def launch(count: int, multiprocessors: int, threads_per_multiprocessor: int, unroll: int = 4) -> tuple[int, int]:
    """``calc_execution_policy``: (T, the offset's step), T = 256 min(multiprocessors (threads_per_multiprocessor div 256),
    ceil(count / 256)) threads and the step 4 ceil(count / (unroll T))."""
    T = 256 * min(multiprocessors * (threads_per_multiprocessor // 256), -(-count // 256))
    return T, 4 * -(-count // (unroll * T))


def calls(count: int, multiprocessors: int, threads_per_multiprocessor: int, unroll: int = 4) -> list[list[tuple[int, int]]]:
    """For each call k of curand4 that writes an element, its threads by how many of their components they write, in thread
    order: [(threads, components), ...]."""
    T, step = launch(count, multiprocessors, threads_per_multiprocessor, unroll)
    out = []
    for k in range(step // 4):
        left = count - unroll * k * T
        edges = [min(T, max(0, left - c * T)) for c in range(unroll)] + [0]
        out.append([(edges[w - 1] - edges[w], w) for w in range(unroll, 0, -1) if edges[w - 1] > edges[w]])
    return out


def _keys(C, S, seed):
    return [w for k in round_keys(C, seed) for w in k]


def _counters(S):
    def build(C, offset):
        ctr = list(offset[2:]) + [ZERO, ZERO]
        return [add(C, ctr, const_bits(k, 64), width=64) for k in range(S.calls)]
    return build


def _rounds(S):
    def build(C, ctr, idx, *keys):
        c = [list(ctr[:32]), list(ctr[32:]), list(idx), Z32]
        for r in range(ROUNDS - 1):
            c = philox_round(C, c, keys[2 * r], keys[2 * r + 1])
        # words 2 and 3 of the last round are its product A c0's, which no element reads below three words
        return philox_round(C, c, keys[-2], keys[-1], pa=None if S.words > 2 else [ZERO] * 64)[:S.words]
    return build


def _positive(S, *names):
    for k in names:
        v = getattr(S, k)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{k} is a positive int (got {v!r})")


PhiloxKeys = part("PhiloxKeys", (), lambda S: ((("seed", U64),), KEYS), _keys,
                  "The ten round keys (seed lo + r 0x9E3779B9, seed hi + r 0xBB67AE85) as words 2r, 2r + 1.", conformance=_CURAND)
PhiloxCounters = specialized("PhiloxCounters", 1, ("calls",), _counters,
                             lambda S: (_positive(S, "calls"), ((("offset", U64),), Array(S.calls, U64)))[1],
                             doc="Each thread's counter words 0-1 at its calls k < calls: offset / 4 + k (64 bits).",
                             conformance=_CURAND)
PhiloxRounds = specialized("PhiloxRounds", 1, ("words",), _rounds,
                           lambda S: ((("counter", U64), ("thread", U32), ("keys", KEYS)), Array(S.words, U32)),
                           doc="The first ``words`` words of Philox4x32-10 on the counter (counter lo, counter hi, thread, 0): "
                               "ten rounds of (hi(B c2) ^ c1 ^ k0, B c2, hi(A c0) ^ c3 ^ k1, A c0).", conformance=_CURAND)


def _curand(S):
    if S.distribution not in DISTRIBUTIONS or DISTRIBUTIONS[S.distribution][0] != "curand":
        raise ValueError(f"Philox: no curand distribution {S.distribution!r} (distributions: {DISTRIBUTIONS})")
    _positive(S, "count", "multiprocessors", "threads_per_multiprocessor")
    if S.count >= 1 << 31 or S.threads_per_multiprocessor < 256:
        raise ValueError(f"Philox: count below 2^31 and at least 256 threads a multiprocessor (got {S.count}, "
                         f"{S.threads_per_multiprocessor})")
    return DISTRIBUTIONS[S.distribution]


def _thread_words(B, values) -> Coll:
    bits = [(v >> j) & 1 for v in values for j in range(32)]
    bit = {b: B.call(BL.constant(b)).refs[0] for b in set(bits)}
    return Coll(Array(len(bits) // 32, U32), Explicit(tuple(bit[b] for b in bits)))


def _row(B, S, seed, offset):
    """Each thread's calls that write an element (`PhiloxRounds_v1` at its first words), then `PhiloxElement_v1` on each
    element's words."""
    _routine, unroll, _t = _curand(S)
    groups = calls(S.count, S.multiprocessors, S.threads_per_multiprocessor, unroll)
    keys = B.call(PhiloxKeys, seed)
    ctrs = B.call(bind(PhiloxCounters, calls=len(groups)), offset)
    per = 4 // unroll
    lanes: list[list] = [[] for _ in range(per)]
    for k, call in enumerate(groups):
        outs, t0 = [], 0
        for n, c in call:
            outs.append((B.batch(bind(PhiloxRounds, words=per * c), ctrs[k], _thread_words(B, range(t0, t0 + n)), keys,
                                 axes=(None, 0, None)), n, c))
            t0 += n
        for ii in range(unroll):
            for j in range(per):
                lanes[j] += [strided_view(out, _L * (per * ii + j), _L, _L * per * c, 1, _L * n) for out, n, c in outs if c > ii]
    element = bind(PhiloxElement, distribution=S.distribution)
    words = [Coll(Array(S.count, U32), concat(w)) for w in lanes]
    return B.batch(element, *words, axes=(0,) * per)


_STATICS = ("count", "distribution", "multiprocessors", "threads_per_multiprocessor")

Philox = CompositeDefinition("Philox", 1, _STATICS,
                             lambda S: ((("seed", U64), ("offset", U64)), Array(S.count, _curand(S)[2])), _row,
                             doc=_row.__doc__, conformance=_CURAND)


def _offset(S):
    _routine, unroll, _t = _curand(S)
    step = launch(S.count, S.multiprocessors, S.threads_per_multiprocessor, unroll)[1]
    return lambda C, offset: add(C, list(offset), const_bits(step, 64), width=64)


PhiloxOffset = specialized("PhiloxOffset", 1, _STATICS, _offset, lambda S: (_curand(S), ((("offset", U64),), U64))[1],
                           doc="A CUDA generator's Philox offset after one distribution call: offset + 4 ceil(count / (unroll "
                               "T)).", conformance=_CURAND)


# --- Triton's stream ---------------------------------------------------------------------------------------------------------

C4, K4 = Array(4, U32), Array(4, U32)


def _stream_head(C, S, seed, position):
    keys = round_keys(C, seed)
    c = [list(position[:32]), list(position[32:]), Z32, Z32]
    for k in keys[:5]:
        c = philox_round(C, c, *k)
    return c + [keys[r][0] for r in (5, 6, 7, 9)] + [keys[r][1] for r in (5, 6, 7, 8)]


def _stream_tail(C, S, c0, c1, c2, c3, *k):
    # round 8's low key word reaches only its word 0 and round 9's high one only its word 2, which word 0 does not read
    c = [c0, c1, c2, c3]
    for k0, k1 in zip(k[:3] + (Z32,) + k[3:4], k[4:] + (Z32,)):
        c = philox_round(C, c, k0, k1)
    return c[0]


PhiloxStreamKeyHead = part("PhiloxStreamKeyHead", (), lambda S: ((("seed", U64), ("position", U64)), Tuple(C4, K4, K4)),
                           _stream_head, "Rounds 0-4 on the counter (position lo, position hi, 0, 0): the counter, and the key "
                           "words rounds 5-9's word 0 reads (low: rounds 5, 6, 7, 9; high: rounds 5-8).")
PhiloxStreamKeyTail = part("PhiloxStreamKeyTail", (), lambda S: ((("counter", C4), ("low", K4), ("high", K4)), U32),
                           _stream_tail, "Rounds 5-9 from round 5's counter and the key words word 0 reads: word 0.")


def _stream_key(B, S, seed, position):
    h = B.call(PhiloxStreamKeyHead, seed, position)
    return B.call(PhiloxStreamKeyTail, h[0], h[1], h[2])


PhiloxStreamKey = CompositeDefinition("PhiloxStreamKey", 1, (), lambda S: ((("seed", U64), ("position", U64)), U32), _stream_key,
                                      conformance="exact-model-tested", doc="``tl.randint(seed, position)``: Philox4x32-10 "
                                      "word 0 under key (seed lo, seed hi), rounds 0-4 and 5-9 one Call each.")


def _lane_signature(S):
    if DISTRIBUTIONS.get(S.distribution, ("",))[0] != "triton":
        raise ValueError(f"PhiloxLane: no Triton distribution {S.distribution!r} (distributions: {DISTRIBUTIONS})")
    return (("key", U32), ("lane", U32)), F32


def _lane(B, S, key, lane):
    high = Explicit((B.call(BL.constant(0)).refs[0],) * 32)
    w = B.call(PhiloxStreamKey, Coll(U64, concat([key.refs, high])), Coll(U64, concat([lane.refs, high])))
    return B.call(bind(PhiloxElement, distribution=S.distribution), w)


PhiloxLane = CompositeDefinition("PhiloxLane", 1, ("distribution",), _lane_signature, _lane, conformance="exact-model-tested",
                                 doc="Lane ``lane`` of the stream ``key``: `PhiloxStreamKey_v1` of (key, 0) and (lane, 0), then "
                                     "`PhiloxElement_v1` of its word.")


def statics(count: int, dtype: str, kind: str, multiprocessors: int, threads_per_multiprocessor: int) -> dict:
    """`Philox_v1`'s statics from a launch of torch's ``distribution_nullary_kernel``: ``count`` elements of ``dtype``
    (float32 or float64) drawn by ``kind`` (``uniform`` or ``exponential``) on a device of ``multiprocessors`` with
    ``threads_per_multiprocessor`` each."""
    distribution = {("float32", "uniform"): "uniform", ("float64", "uniform"): "uniform_double",
                    ("float32", "exponential"): "exponential"}[(dtype, kind)]
    return dict(count=count, distribution=distribution, multiprocessors=multiprocessors,
                threads_per_multiprocessor=threads_per_multiprocessor)

"""A token drawn from a row of logits by its noise: the first maximum of the noisy row.

    Sample_v1{width, noise, temperature, nucleus}
        gumbel, none, none:     (logits: width f32, seed: u64, position: u64, temperature: f32) -> i32
        gumbel, divided, none:  (logits: width bf16, seed, position, temperature) -> i32
        gumbel, divided, split: (logits: width bf16, top_p: f32, seed, position, temperature, splits: i32) -> i32
        exponential, none, none: (logits: width f32, noise: width f32) -> i32

``gumbel`` is Triton's Gumbel kernel over already processed f32 logits: the first index of the maximum of ``logits[v] +
g[v]`` (``add.ftz``), g the stream ``tl.randint(seed, position)``'s `random.PhiloxLane_v1` noise, or of the logits where the
temperature is zero (only ``temperature != 0`` is read: +0 and -0 are zero, a NaN is not); a NaN never wins and lane 0 a NaN
gives index 0. ``exponential`` is torch's: ``softmax(logits).div_(noise).argmax()``, ``noise`` the row's
``exponential_()`` values (`random.Philox_v1`), `Softmax_v1` then the argmax operation's ``F32DivArgmax``.

``temperature`` "divided" first runs Triton's ``_temperature_kernel`` (`SampleTemperature_v1{width, greedy}`: x / T by
``div.full.f32``, the widening alone at T 0 or 1; ``greedy`` "given" reads ``temperature == 0`` from a port). ``nucleus``
"split" is Triton's split top-p pipeline at every split count, ``splits`` naming the launched one: its units
(`SampleNucleusHead_v1`, `SampleNucleusExp_v1`, `SampleNucleusProbabilities_v1`, `SampleNucleusStep_v1`) and the row's select
chunks (`SampleNucleusSelect_v1`), each σ of the pipeline's word unit, wired as `topp_stages.plan` lists them.

The Gumbel select is a chain of Calls a partition cuts at any width: `PhiloxStreamKey_v1`, `SampleSetup_v1{offsets}` (every
value its lanes share), `SampleNoise_v1{width}` (lanes in groups of 64, `SampleGroup_v1{lanes}`, each lane one `SampleLane_v1`
of three pieces) and the argmax operation's f32 stages. Lane ``v = lo + 64 hi`` reads its index only through round 0's ``v *
ROUND_A``, added up from constants: ``lo * ROUND_A``, which the groups share, and ``hi * ROUND_A``, which a group's lanes share;
round 2's counter word 2 has six low bits that read only the key and ``lo``, so their part of its product is the setup's.

    Softmax_v1{width}  (logits: width f32) -> width f32

is torch's ``softmax(x, -1, dtype=float32)`` by ``cunn_SoftMaxForward<4>`` (width at least 12,256, a multiple of 4): each of
1024 threads folds ``fmaxf`` from -FLT_MAX over its 4-vectors t, t + 1024, ... then its tail elements (`SoftmaxLane_v1{vectors,
tail, fold}`, a scan of `SoftmaxStep_v1{fold}`), each warp's tree and the 32 warps' (``WarpReduceMax``), then likewise the sum
of ``expf(x - max)``, then ``expf(x - max) / sum`` an element (`SoftmaxElement_v1`). `stochastic_reference` is the function."""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ZERO, add, or_reduce
from verity.circuits.boolean.trace import part
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean.scalar import select
from verity.circuits.ops.boolean.softmax import f32_add_ftz
from verity.circuits.refs import Coll, Explicit, concat, strided_view
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from operations.sample import random as P
from operations.sample.random_reference import KEY_A, KEY_B, ROUND_A, ROUND_B

__all__ = ["GREEDY", "NOISES", "NUCLEI", "TEMPERATURES", "Sample", "SampleNucleusExp", "SampleNucleusHead",
           "SampleNucleusProbabilities", "SampleNucleusSelect", "SampleNucleusStep", "SampleTemperature",
           "SampleTemperatureElement", "SampleGroup", "SampleLane", "SampleLaneHead", "SampleLaneRounds", "SampleLaneTail", "SampleNoise",
           "SampleSetup", "Softmax", "SoftmaxElement", "SoftmaxLane", "SoftmaxStep", "launch"]

BIT = BL.BIT
U32 = F32 = I32 = Array(32, BIT)
U64 = Array(64, BIT)
NOISES = ("gumbel", "exponential")
#: a group's lanes, 2^GROUP_BITS: the argmax tree's group
GROUP_BITS = 6
GROUP = 1 << GROUP_BITS
#: the rounds whose low key word a lane reads: round 0's is the key, read only through round 1's product, and round 8's
#: reaches only its word 0, which round 9's word 0 does not read
LANE_ROUNDS = (1, 2, 3, 4, 5, 6, 7, 9)
KS = Array(len(LANE_ROUNDS), U32)
KA = Array(2, U32)
C4, C3, K2, K5 = Array(4, U32), Array(3, U32), Array(2, U32), Array(5, U32)
LOW_BITS, HIGH_BITS = 32 + GROUP_BITS, 64 - GROUP_BITS
LA, HA = Array(LOW_BITS, BIT), Array(HIGH_BITS, BIT)
#: round 2's product of a lane's six low counter bits
LB = Array(GROUP_BITS + 32, BIT)
Z32 = [ZERO] * 32


def _c(value: int, width: int = 32):
    return P._c(value, width)


# --- the Gumbel select's lanes -------------------------------------------------------------------------------------------------

def lane_keys(C, key):
    """The round keys ``key + r KEY_A`` (r in `LANE_ROUNDS`) and ``key * ROUND_A``, round 1's product."""
    return [add(C, key, _c(r * KEY_A), width=32) for r in LANE_ROUNDS], P._times(C, key, ROUND_A)


def round2_lows(C, ka, n: int):
    """For each offset lo < n, round 2's counter word 2's six low bits (``ka_hi ^ lo ROUND_A ^ KEY_B``) times ROUND_B."""
    out = []
    for lo in range(n):
        c = (lo * ROUND_A) ^ KEY_B
        out.append(P._times(C, [NOT(ka[32 + i]) if c >> i & 1 else ka[32 + i] for i in range(GROUP_BITS)], ROUND_B))
    return out


def lane_rounds(C, c, k0s, first: int, va=None, ka=None, lb=None):
    """Rounds ``first``.. of a lane's Philox (counter (v, 0, 0, 0), key (key, 0)), round r's key (k0s[r - first], r KEY_B):
    round 0's product is ``va``, round 1's ``ka`` and round 2's ``lb + 2^6 (c2[6:] ROUND_B)``."""
    for i, k0 in enumerate(k0s):
        r = first + i
        pb = add(C, list(lb), [ZERO] * GROUP_BITS + P._times(C, c[2][GROUP_BITS:], ROUND_B), width=64) if r == 2 else None
        c = P.philox_round(C, c, k0, _c(r * KEY_B), pa=va if r == 0 else ka if r == 1 else None, pb=pb)
    return c


def _setup(C, S, key, temperature):
    ks, ka = lane_keys(C, key)
    return ks + [ka[:32], ka[32:], [or_reduce(C, temperature[:31])]] + round2_lows(C, ka, S.offsets)


def _setup_signature(S):
    if not 1 <= S.offsets <= GROUP:
        raise ValueError(f"SampleSetup: a group has 1..{GROUP} offsets, not {S.offsets}")
    return (("key", U32), ("temperature", F32)), Tuple(KS, KA, BIT, Array(S.offsets, LB))


def _lane_head(C, S, hi_a, lo_a, lb, k1, k2, ka_lo, ka_hi):
    # round 0's low key word, the key, reaches only round 1's product ka, so zeros stand in for it
    va = add(C, list(lo_a) + [ZERO] * (64 - LOW_BITS), [ZERO] * GROUP_BITS + list(hi_a), width=64)
    return lane_rounds(C, [Z32] * 4, [Z32, k1, k2], 0, va=va, ka=ka_lo + ka_hi, lb=lb)


def _lane_rounds(C, S, c0, c1, c2, c3, *k):
    # word 1 reaches only round 8's word 0, which round 9's word 0 does not read
    c = lane_rounds(C, [c0, c1, c2, c3], k, 3)
    return [c[0], c[2], c[3]]


def _lane_tail(C, S, c0, c2, c3, k9, x, noisy):
    g = P.gumbel(C, P.tl_rand(C, lane_rounds(C, [c0, Z32, c2, c3], [Z32, k9], 8)[0]))
    return select(C, noisy[0], f32_add_ftz(C, x, g), x)


SampleSetup = part("SampleSetup", ("offsets",), _setup_signature, _setup,
                   "The values a row's lanes share: the stream key's round keys a lane reads, its round-1 product, "
                   "temperature != 0, and round 2's low products for the first ``offsets`` offsets in a group.")
SampleLaneHead = part("SampleLaneHead", (), lambda S: ((("hi_a", HA), ("lo_a", LA), ("lb", LB), ("k", K2), ("ka", KA)), C4),
                      _lane_head,
                      "Rounds 0-2 of a lane's Philox (counter (lo + 64 hi, 0, 0, 0), key (key, 0)): the counter.")
SampleLaneRounds = part("SampleLaneRounds", (), lambda S: ((("counter", C4), ("k", K5)), C3), _lane_rounds,
                        "Rounds 3-7 of a lane's Philox, round r's key (k[r - 3], r KEY_B): counter words 0, 2 and 3.")
SampleLaneTail = part("SampleLaneTail", (), lambda S: ((("counter", C3), ("k", U32), ("x", F32), ("noisy", BIT)), F32), _lane_tail,
                      "Rounds 8-9 from round 8's counter words 0, 2, 3 and round 9's low key word, tl.rand and the Gumbel "
                      "noise g, then x + g (add.ftz) when noisy, else x.")
LANE_PORTS = (("x", F32), ("hi_a", HA), ("lo_a", LA), ("lb", LB), ("ks", KS), ("ka", KA), ("noisy", BIT))


def _lane(B, S, x, hi_a, lo_a, lb, ks, ka, noisy):
    c = B.call(SampleLaneRounds, B.call(SampleLaneHead, hi_a, lo_a, lb, ks[0:2], ka), ks[2:7])
    return B.call(SampleLaneTail, c, ks[7], x, noisy)


SampleLane = CompositeDefinition("SampleLane", 1, (), lambda S: (LANE_PORTS, F32), _lane, conformance="exact-model-tested",
                                 doc="One noisy lane: x + g[lo + 64 hi] (add.ftz) when noisy, else x; rounds 0-2, 3-7 and 8-9 "
                                     "with the noise one Call each.")


def _group_signature(S):
    if not 1 <= S.lanes <= GROUP:
        raise ValueError(f"SampleGroup: a group has 1..{GROUP} lanes, not {S.lanes}")
    return ((("x", Array(S.lanes, F32)), ("hi_a", HA), ("lo_a", Array(S.lanes, LA)), ("lb", Array(S.lanes, LB)), ("ks", KS),
             ("ka", KA), ("noisy", BIT)), Array(S.lanes, F32))


SampleGroup = CompositeDefinition(
    "SampleGroup", 1, ("lanes",), _group_signature,
    lambda B, S, *a: B.batch(SampleLane, *a, axes=(0, None, 0, 0, None, None, None)), conformance="exact-model-tested",
    doc="A group's noisy lanes, its number's product hi_a shared, one SampleLane_v1 Call each.")


def _noise_signature(S):
    if S.width < 1:
        raise ValueError(f"SampleNoise: a row has width >= 1, not {S.width}")
    return ((("x", Array(S.width, F32)), ("hi_a", Array(-(-S.width // GROUP), HA)), ("lo_a", Array(GROUP, LA)),
             ("lb", Array(min(S.width, GROUP), LB)), ("ks", KS), ("ka", KA), ("noisy", BIT)), Array(S.width, F32))


def _noise(B, S, x, hi_a, lo_a, lb, ks, ka, noisy):
    full, rem = divmod(S.width, GROUP)
    outs = []
    if full:
        outs.append(B.batch(bind(SampleGroup, lanes=GROUP), Coll(Array(full, Array(GROUP, F32)), x[0:full * GROUP].refs),
                            hi_a[0:full], lo_a, lb, ks, ka, noisy, axes=(0, 0, None, None, None, None, None)))
    if rem:
        outs.append(B.call(bind(SampleGroup, lanes=rem), x[full * GROUP:S.width], hi_a[full], lo_a[0:rem], lb[0:rem], ks, ka, noisy))
    return Coll(Array(S.width, F32), concat([o.refs for o in outs]))


SampleNoise = CompositeDefinition("SampleNoise", 1, ("width",), _noise_signature, _noise, conformance="exact-model-tested",
                                  doc="The noisy row: its lanes in groups of 64, the full groups one batch.")


def lane_products(call, width: int) -> tuple[Coll, Coll]:
    """``hi * ROUND_A mod 2^58`` for each group number hi and ``lo * ROUND_A`` for each offset lo, as constant bits."""
    bit = [call(BL.constant(b)).refs[0] for b in (0, 1)]
    hi = Explicit(tuple(bit[(g * ROUND_A >> j) & 1] for g in range(-(-width // GROUP)) for j in range(HIGH_BITS)))
    lo = Explicit(tuple(bit[(i * ROUND_A >> j) & 1] for i in range(GROUP) for j in range(LOW_BITS)))
    return Coll(Array(-(-width // GROUP), HA), hi), Coll(Array(GROUP, LA), lo)


# --- torch's softmax row ---------------------------------------------------------------------------------------------------------

LOWEST = 0xFF7FFFFF
THREADS, VECTOR = 1024, 4
SPAN = VECTOR * THREADS
SOFTMAX_MIN = 12256
_L = F32.leaves
_TORCH = ("model-untested: read from torch v2.15.0's SoftMax.cu (cunn_SoftMaxForward<4>) and block_reduce.cuh; held word for "
          "word to `stochastic_reference`")


def _add(C, a, b):
    return fp.f32_add(C, a, b, nan_word=fp.F32_NAN_PTX)


def _expf(C, x):
    from op_circuits.registry.torch_attention import nv_expf

    return nv_expf(C, x)


def _step(C, S, acc, x, *mx):
    if S.fold == "max":
        from op_circuits.registry.boolean_moe import _fmaxf

        acc = _fmaxf(C, acc, x)
    else:
        acc = _add(C, acc, _expf(C, _add(C, x, fp.f32_neg(mx[0]))))
    return [acc, acc]


def _step_signature(S):
    if S.fold not in ("max", "sum"):
        raise ValueError(f"SoftmaxStep: fold is max or sum, not {S.fold!r}")
    return ((("acc", F32), ("x", F32)) + ((("max", F32),) if S.fold == "sum" else ())), Tuple(F32, F32)


SoftmaxStep = part("SoftmaxStep", ("fold",), _step_signature, _step,
                   "One element of a thread's fold: fmaxf(acc, x), or acc + expf(x - max) (FADD, libdevice expf, FADD); twice.",
                   conformance=_TORCH)
SoftmaxElement = part("SoftmaxElement", (), lambda S: ((("x", F32), ("max", F32), ("sum", F32)), F32),
                      lambda C, S, x, mx, s: fp.f32_div(C, _expf(C, _add(C, x, fp.f32_neg(mx))), s, nan_word=fp.F32_NAN_PTX),
                      "The epilogue on one element: expf(x - max) / sum (div.rn.f32).", conformance=_TORCH)


def _lane_signature(S):
    if S.fold not in ("max", "sum") or not (1 <= S.vectors and 0 <= S.tail <= VECTOR):
        raise ValueError(f"SoftmaxLane: fold max or sum, vectors >= 1, tail 0..4 (got {S.fold!r}, {S.vectors}, {S.tail})")
    ins = (("x", Array(S.vectors, Array(VECTOR, F32))),) + ((("tail", Array(S.tail, F32)),) if S.tail else ())
    return ins + ((("max", F32),) if S.fold == "sum" else ()), F32


def _softmax_lane(B, S, *w):
    xs = w if S.fold == "max" else w[:-1]
    row = Coll(Array(S.vectors * VECTOR + S.tail, F32), concat([c.refs for c in xs]))
    start = P._thread_words(B, [LOWEST if S.fold == "max" else 0])[0]
    step = bind(SoftmaxStep, fold=S.fold)
    if S.fold == "max":
        return B.scan(step, start, xs=(row,))[0]
    return B.scan(step, start, xs=(row,), shared=(w[-1],))[0]


SoftmaxLane = CompositeDefinition("SoftmaxLane", 1, ("vectors", "tail", "fold"), _lane_signature, _softmax_lane,
                                  doc="One thread's fold over its 4-vectors then its tail elements, in order: a scan of "
                                      "SoftmaxStep_v1 from -FLT_MAX (max) or +0 (sum).", conformance=_TORCH)


def softmax_groups(width: int) -> list[tuple[int, int, int]]:
    """The threads by their tail: (first thread, threads, tail elements each)."""
    last = width % SPAN
    tail, r = -(-last // THREADS), last % THREADS
    return [(0, THREADS, tail)] if r == 0 else [(0, r, tail), (r, THREADS - r, tail - 1)]


def _views(width: int, x: Coll, t0: int, n: int, tail: int) -> list[Coll]:
    vectors = width // SPAN
    vec = Coll(Array(vectors, Array(n, Array(VECTOR, F32))),
               strided_view(x, _L * VECTOR * t0, _L * VECTOR * n, _L * SPAN, 1, _L * VECTOR * n * vectors))
    if not tail:
        return [vec]
    return [vec, Coll(Array(tail, Array(n, F32)), strided_view(x, _L * (vectors * SPAN + t0), _L * n, _L * THREADS, 1, _L * n * tail))]


def _softmax(B, S, x):
    """Each thread's max (`SoftmaxLane_v1`), the warps' trees, each thread's sum, the trees, then `SoftmaxElement_v1`."""
    from op_circuits.registry.torch_loss import WarpReduceMax, WarpReduceSum

    vectors = S.width // SPAN
    groups = [(_views(S.width, x, t0, n, tail), tail) for t0, n, tail in softmax_groups(S.width)]

    def block(tree, lanes):
        v = Coll(Array(32, Array(32, F32)), concat([c.refs for c in lanes]))
        return B.call(tree, B.batch(tree, v, axes=(0,)))

    m = [B.batch(bind(SoftmaxLane, vectors=vectors, tail=t, fold="max"), *v, axes=(1,) * len(v)) for v, t in groups]
    mx = block(WarpReduceMax, m)
    s = [B.batch(bind(SoftmaxLane, vectors=vectors, tail=t, fold="sum"), *v, mx, axes=(1,) * len(v) + (None,)) for v, t in groups]
    return B.batch(SoftmaxElement, x, mx, block(WarpReduceSum, s), axes=(0, None, None))


def _softmax_signature(S):
    if not (SOFTMAX_MIN <= S.width <= 1 << 30 and S.width % VECTOR == 0):
        raise ValueError(f"Softmax: width in [{SOFTMAX_MIN}, 2^30], a multiple of 4, the block kernel's (got {S.width})")
    return (("logits", Array(S.width, F32)),), Array(S.width, F32)


Softmax = CompositeDefinition("Softmax", 1, ("width",), _softmax_signature, _softmax, doc=_softmax.__doc__, conformance=_TORCH)



# --- temperature ---------------------------------------------------------------------------------------------------------------

BF16 = Array(16, BIT)
F32_ONE = 0x3F800000


def _on_bits(word):
    from verity.circuits.ops.boolean.versions import boolean_version

    return boolean_version(word)


def _word32(B, value: int) -> Coll:
    return P._thread_words(B, [value])[0]


def _temperature_element(B, S, x, temperature, reciprocal, skip):
    """``div.full.f32(f32(x), T)`` = f32(x) scaled by ``DivFullScaleA`` times ``DivFullRcp(T)``; f32(x) where ``skip``."""
    from verity.circuits.ops.fp32 import F32Mul
    from verity.circuits.ops.mufu import DivFullScaleA
    from verity.circuits.ops.prims import Bf16ToF32
    from verity.circuits.ops.scalar import SelectF32

    xf = B.call(_on_bits(Bf16ToF32), x)
    q = B.call(_on_bits(F32Mul), B.call(_on_bits(DivFullScaleA), xf, temperature), reciprocal)
    return B.call(_on_bits(SelectF32), skip, xf, q)


SampleTemperatureElement = CompositeDefinition(
    "SampleTemperatureElement", 1, (), lambda S: ((("x", BF16), ("temperature", F32), ("reciprocal", F32), ("skip", BIT)), F32),
    _temperature_element, doc=_temperature_element.__doc__, conformance="exact-model-tested")
#: how ``temperature == 0`` reaches the scale: computed from the temperature, or given as a port the select also reads
GREEDY = ("computed", "given")


def _temperature_signature(S):
    if S.greedy not in GREEDY or S.width < 1:
        raise ValueError(f"SampleTemperature: greedy one of {GREEDY} and width >= 1 (got {S.greedy!r}, {S.width!r})")
    ins = (("logits", Array(S.width, BF16)), ("temperature", F32))
    return ins + ((("greedy", BIT),) if S.greedy == "given" else ()), Array(S.width, F32)


def _temperature(B, S, logits, temperature, greedy=None):
    """Triton's ``_temperature_kernel`` on the f32 widening: x / T by ``div.full.f32``, the widening alone where T is 0 or 1
    (its early return)."""
    from verity.circuits.ops.mufu import DivFullRcp
    from verity.circuits.ops.scalar import BitOr, F32Eq

    reciprocal = B.call(_on_bits(DivFullRcp), temperature)
    if greedy is None:
        greedy = B.call(_on_bits(F32Eq), temperature, _word32(B, 0))
    skip = B.call(_on_bits(BitOr), greedy, B.call(_on_bits(F32Eq), temperature, _word32(B, F32_ONE)))
    return B.batch(SampleTemperatureElement, logits, temperature, reciprocal, skip, axes=(0, None, None, None))


SampleTemperature = CompositeDefinition("SampleTemperature", 1, ("width", "greedy"), _temperature_signature, _temperature,
                                        doc=_temperature.__doc__, conformance="exact-model-tested")


# --- the nucleus: Triton's split top-p pipeline --------------------------------------------------------------------------------

def _nucleus(name: str, statics: tuple[str, ...], old: str, renamed: dict, doc: str) -> CompositeDefinition:
    """A unit of the split top-p pipeline on bits: σ of its word unit (the pipeline's own operations on its lanes, only the
    gates its outputs read), at the old statics ``renamed`` names."""
    from verity.circuits.boolean import bit_type
    from verity.circuits.ops.boolean.versions import lift_body

    def word(S):
        from op_circuits.registry import boolean_topp_stages  # noqa: F401  (registers the word gates' Boolean versions)
        from op_circuits.registry import topp_stages as T

        return bind(getattr(T, old), **{renamed[k]: getattr(S, k) for k in statics})

    def signature(S):
        params, ret = word(S).signature()
        return tuple((n, bit_type(t)) for n, t in params), bit_type(ret)

    return CompositeDefinition(name, 1, statics, signature, lambda B, S, *a: lift_body(word(S))(B, S, *a), doc=doc,
                               conformance="exact-model-tested")


SampleNucleusHead = _nucleus("SampleNucleusHead", ("lanes", "first"), "TopPStatsHead", dict(lanes="N", first="FIRST"),
                             "A stats block of a slice: its max, finite min and any-finite flag folded into the slice's running "
                             "words; first: the slice's first block.")
SampleNucleusExp = _nucleus("SampleNucleusExp", ("lanes", "values_per_thread", "part", "last", "first"), "TopPStatsExp",
                            dict(lanes="N", values_per_thread="SPT", part="AT", last="LAST", first="FIRST"),
                            "Part ``part`` of a stats block: exp(x - m) into the block's 256 thread sums (``values_per_thread`` "
                            "registers each); last: the block's sum folded into the slice's.")
SampleNucleusProbabilities = _nucleus("SampleNucleusProbabilities", ("width", "split_count", "lanes", "head"), "TopPProbs",
                                      dict(width="V", split_count="S", lanes="N", head="HEAD"),
                                      "A step block's probabilities exp(x - M) / Z; head: first the row's stats, round 0's "
                                      "state and pivots.")
SampleNucleusStep = _nucleus("SampleNucleusStep", ("width", "split_count", "lanes", "first", "combine"), "TopPStep",
                             dict(width="V", split_count="S", lanes="N", first="FIRST", combine="COMBINE"),
                             "A round's step kernel on a step block; combine = r: round r's combine over every slice's "
                             "partials, after the last round the mask kernel's row scalars.")
SampleNucleusSelect = _nucleus("SampleNucleusSelect", ("width", "lanes", "first", "last"), "GumbelTopPSelect",
                               dict(width="V", lanes="N", first="FIRST", last="LAST"),
                               "A chunk of the row: every split count's keep bits, those ``splits`` names, the -inf mask, the "
                               "Gumbel noise and the select, carried chunk to chunk; last: the token.")
_UNITS = {"TopPStatsHead": (SampleNucleusHead, dict(N="lanes", FIRST="first")),
          "TopPStatsExp": (SampleNucleusExp, dict(N="lanes", SPT="values_per_thread", AT="part", LAST="last", FIRST="first")),
          "TopPProbs": (SampleNucleusProbabilities, dict(V="width", S="split_count", N="lanes", HEAD="head")),
          "TopPStep": (SampleNucleusStep, dict(V="width", S="split_count", N="lanes", FIRST="first", COMBINE="combine")),
          "GumbelTopPSelect": (SampleNucleusSelect, dict(V="width", N="lanes", FIRST="first", LAST="last"))}


def _nucleus_row(B, S, logits, top_p, seed, position, temperature, splits):
    """The pipeline's units at every split count, then the row's select chunks (`topp_stages.plan`'s order and wiring)."""
    from op_circuits.registry import topp_stages as T

    out: dict = {}
    operands = dict(temp=temperature, seed=seed, pos=position, splits=splits, top_p=top_p)
    result = None
    for u in T.plan(S.width):
        d, names = _UNITS[u.defn.base_id.rsplit("_v", 1)[0]]
        unit = bind(d, **{names[k]: v for k, v in u.defn.bindings.items()})
        wired = {p: (out[k] if i == 0 and not isinstance(out[k], tuple) else out[k][i]) for p, k, i in u.wires}
        args = []
        for p, _t in unit.signature()[0]:
            args.append(logits[u.lanes[0]:u.lanes[1]] if p == "logits" else wired[p] if p in wired else operands[p])
        r = B.call(unit, *args)
        n = len(unit.signature()[1].fields) if hasattr(unit.signature()[1], "fields") else 0
        out[u.key] = tuple(r[j] for j in range(n)) if n else r
        result = r
    return result

# --- the operation ---------------------------------------------------------------------------------------------------------------

#: how the temperature reaches the logits: already applied (f32 logits) or divided here (bf16 logits, `SampleTemperature_v1`)
TEMPERATURES = ("none", "divided")
#: the top-p nucleus: none, or Triton's split pipeline at every split count, ``splits`` naming the launched one
NUCLEI = ("none", "split")


def _signature(S):
    if (S.noise not in NOISES or S.temperature not in TEMPERATURES or S.nucleus not in NUCLEI or S.width < 1
            or (S.noise == "exponential" and (S.temperature, S.nucleus) != ("none", "none"))
            or (S.nucleus == "split" and S.temperature != "divided")):
        raise ValueError(f"Sample: noise {NOISES}, temperature {TEMPERATURES}, nucleus {NUCLEI}; exponential takes processed "
                         f"logits and split divides the temperature (got {S.noise!r}, {S.temperature!r}, {S.nucleus!r})")
    row = ("logits", Array(S.width, BF16 if S.temperature == "divided" else F32))
    if S.noise == "exponential":
        _softmax_signature(S)
        return (row, ("noise", Array(S.width, F32))), I32
    gumbel = (("seed", U64), ("position", U64), ("temperature", F32))
    if S.nucleus == "split":
        return (row, ("top_p", F32), *gumbel, ("splits", I32)), I32
    return (row, *gumbel), I32


def _body(B, S, logits, *rest):
    """gumbel: `SampleTemperature_v1` where divided, then the stream key, `SampleSetup_v1`, `SampleNoise_v1` and the argmax
    stages; under the split nucleus the pipeline's units and select chunks; exponential: `Softmax_v1`, then ``F32DivArgmax``."""
    if S.noise == "exponential":
        from op_circuits.registry.torch_sampler import F32DivArgmax

        return B.call(bind(F32DivArgmax, V=S.width), B.call(bind(Softmax, width=S.width), logits), rest[0])
    if S.nucleus == "split":
        return _nucleus_row(B, S, logits, *rest)
    from op_circuits.registry.sampling_boolean import F32ArgmaxStage, argmax_calls

    seed, position, temperature = rest
    if S.temperature == "divided":
        logits = B.call(bind(SampleTemperature, width=S.width, greedy="computed"), logits, temperature)
    setup = B.call(bind(SampleSetup, offsets=min(S.width, GROUP)), B.call(P.PhiloxStreamKey, seed, position), temperature)
    hi_a, lo_a = lane_products(B.call, S.width)
    y = B.call(bind(SampleNoise, width=S.width), logits, hi_a, lo_a, setup[3], setup[0], setup[1], setup[2])
    return argmax_calls(B.call, y, S.width, F32ArgmaxStage)


Sample = CompositeDefinition("Sample", 1, ("width", "noise", "temperature", "nucleus"), _signature, _body, doc=_body.__doc__,
                             conformance="exact-model-tested")


def launch(width: int, generator: str, temperature_kernel: bool = False, top_p: bool = False) -> dict:
    """`Sample_v1`'s statics for a row of ``width`` logits drawn by ``generator``: Triton's Gumbel kernel (``"triton"``), after
    ``_temperature_kernel`` and the split top-p pipeline where they launch, or torch's ``probs.div_(q).argmax()``
    (``"torch"``)."""
    return dict(width=width, noise={"triton": "gumbel", "torch": "exponential"}[generator],
                temperature="divided" if temperature_kernel or top_p else "none", nucleus="split" if top_p else "none")

"""The top-p nucleus of a row of bf16 logits as vLLM's split top-p pipeline runs it, in units of at most a proof block each.

The pipeline runs at every split count of `SPLIT_COUNTS` and the row keeps the one its ``splits`` operand names, so every split
count's pipeline is cut here, on its own slices and blocks (`Geometry`); `plan` lists a row's units with their wiring. Every
unit reads its own lanes of the logits and scales them by the temperature itself. For each split count:

    SampleNucleusHead_v1{lanes, first}
        a stats block (`STATS_BLOCK` lanes of a slice): its max, its finite lanes' min and whether any is finite, folded into
        the slice's running max, min and flag, with the rescale of the slice's exp sum (carried block to block)
    SampleNucleusExp_v1{lanes, values_per_thread, part, last, first}
        part ``part`` (`STATS_PART` lanes) of a stats block: its lanes' exps added into the block's 256 thread sums in Triton's
        1-D sum order (carried part to part); the last part finishes the block's sum into the slice's exp sum
    SampleNucleusProbabilities_v1{width, split_count, lanes, head}
        a step block's probabilities; head (the row's first block) first reduces every slice's stats into the row's and
        round 0's state and pivots
    SampleNucleusStep_v1{width, split_count, lanes, first, combine}
        a round's step kernel on a step block (each pivot's mass, least probability and count at the least), carried block to
        block within the slice; at combine = r (the row's last block) round r's combine over every slice's partials, and after
        the last round the mask kernel's row scalars

Then the row in chunks of ``lanes`` lanes, `SampleNucleusSelect_v1{width, lanes, first, last}`: every split count's keep bits
(its mask kernel, each lane's slice, warp-half group and tie count from the positions carried chunk to chunk), those ``splits``
names, the -inf mask, the Gumbel noise and the select, whose best and index are carried too.

A unit's stages are `nucleus_keep`'s operations on its lanes in a `BodyEngine`, with only the gates its outputs read
(`nucleus_body.live`), each then the Boolean Definition of its word gate, so the units' composition is the pipeline word for
word.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ONE, OR, ZERO, and_reduce, const_bits, mux, or_reduce, sub
from verity.circuits.boolean.trace import part
from verity.circuits.defs import CompositeDefinition, PrimitiveDefinition, SpecializedDefinition, bind
from verity.circuits.ops.boolean.versions import lift_body
from verity.circuits.ops.fp32 import F32AddFtz
from verity.circuits.ops.prims import Bf16ToF32
from verity.circuits.ops.scalar import BF16, F32, I32
from verity.circuits.refs import Coll, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple, Value

from operations.sample import nucleus_keep as K
from operations.sample import nucleus_words as W
from operations.sample import random as P
from operations.sample import random_reference as PR
from operations.sample.nucleus_body import BodyEngine, live

__all__ = ["SELECT_LANES", "STATS_PART", "Geometry", "SampleNucleusExp", "SampleNucleusHead", "SampleNucleusKeepCount",
           "SampleNucleusProbabilities", "SampleNucleusSelect", "SampleNucleusStep", "Unit", "chunk", "plan"]

I64 = Value(64)
CW = W.CW
F, R = K.F, K.R
NEG_INF, INF, ONE_F = K.NEG_INF, K.INF, K.ONE_F
THREADS = 32 * K.NUM_WARPS
#: the lanes of a stats block one `SampleNucleusExp_v1` unit adds (a stats block is `PARTS` of them)
STATS_PART = 4096
PARTS = K.STATS_BLOCK // STATS_PART
#: the lanes of a `SampleNucleusSelect_v1` chunk, at most (`chunk`): a lane's two logarithms and its probability at every
#: split count are most of its gates
SELECT_LANES = 32
_CONF = "exact-model-tested"


# --- geometry ------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Geometry:
    """A split count's launch over a row: slices of `slice_length` lanes (the last ones shorter or empty), each lane's
    warp-half group `h1` and the step kernel's `h2` (`nucleus_keep.z_group`)."""
    width: int
    split_count: int

    @property
    def slice_length(self) -> int:
        return -(-self.width // self.split_count)

    @property
    def values_per_thread(self) -> int:
        return K.spt_for(self.width, self.split_count)

    @property
    def period(self) -> int:
        """The period of `h1` along a slice, in lanes."""
        return self.values_per_thread * self.split_count

    def bounds(self, s: int) -> tuple[int, int]:
        n = self.slice_length
        return min(s * n, self.width), min(s * n + n, self.width)

    @property
    def slices(self) -> list[int]:
        return [s for s in range(self.split_count) if self.bounds(s)[0] < self.bounds(s)[1]]

    def blocks(self, s: int, block: int) -> list[tuple[int, int]]:
        lo, hi = self.bounds(s)
        return [(i, min(block, hi - i)) for i in range(lo, hi, block)]

    def h1(self, offset) -> np.ndarray:
        return K.z_group((np.asarray(offset) // self.values_per_thread) % 32, self.split_count)

    def h2(self, offset) -> np.ndarray:
        return K.z_group(np.asarray(offset) % 32, self.split_count)


def chunk(width: int) -> int:
    """A select chunk's lanes: at most `SELECT_LANES`, and at most a slice at the split count 32, so a chunk crosses into the
    next slice at most once at every split count (`positions`)."""
    return min(SELECT_LANES, -(-width // 32), width)


# --- the stages, on vectors of words -------------------------------------------------------------------------------------------

def temperature_scale(E, xf, temperature):
    """The widened lanes over the temperature: x / T by ``div.full.f32``, the widening itself when T is 0 or 1."""
    skip = E.op("or", E.op("eq", temperature, 0), E.op("eq", temperature, ONE_F))
    return E.op("sel", skip, xf, E.op("div", xf, temperature, E.op("rcp", temperature)))


def stats_block(E, x, seg):
    """Per stats block (lengths ``seg``): its max, the min of its lanes above -inf, and whether any is."""
    fin = E.op("gt", x, NEG_INF)
    return (K.reduce(E, "nanmax", x, seg), K.reduce(E, "nanmin", E.op("sel", fin, x, INF), seg), K.reduce(E, "or", fin, seg))


def stats_fold(E, bm, bmin, anyb, carry=None):
    """Blocks' stats folded into their slices' running (m, min, any) (``carry``; None: each block starts its slice): the new
    max, the rescale of the slice's exp sum so far, the new min and flag."""
    n = len(bm)
    if carry is None:
        nm = E.op("max", E.const([NEG_INF] * n), bm)
        return nm, E.const([0] * n), E.op("min", E.const([INF] * n), bmin), anyb
    ma, mn, af = carry
    nm = E.op("max", ma, bm)
    rescale = E.op("sel", E.op("eq", ma, NEG_INF), 0, E.op("exp", E.op("sub", ma, nm)))
    return nm, rescale, E.op("min", mn, bmin), E.op("or", af, anyb)


def thread_add(E, v, acc, nb: int, spt: int):
    """nb parts of `STATS_PART` lanes (v, padded) added into their blocks' 256 thread sums (``acc``; None: each part starts its
    block), each thread over its (rep, j) registers in Triton's 1-D sum order."""
    reps = STATS_PART // THREADS // spt
    g = np.arange(nb * STATS_PART).reshape(nb, reps, K.NUM_WARPS, 32, spt)
    for rep in range(reps):
        for j in range(spt):
            col = v[g[:, rep, :, :, j].ravel()]
            acc = col if acc is None else E.op("add", acc, col)
    return acc


def exp_part(E, x, nm, seg, acc, spt: int):
    """Parts (lengths ``seg``) of stats blocks of maxima ``nm``: each lane's exp(x - m) (0 at -inf) into the thread sums."""
    fin = E.op("gt", x, NEG_INF)
    e = E.op("sel", fin, E.op("exp", E.op("sub", x, nm[np.repeat(np.arange(len(seg)), seg)])), 0)
    return thread_add(E, K.pad(E, e, seg, STATS_PART, 0), acc, len(seg), spt)


def exp_end(E, acc, pad: int, spt: int, es, rescale):
    """The blocks' last parts: the ``pad`` parts past their lanes (zeros) added, the thread sums reduced (warp, then cross-warp
    butterflies) and the block's sum folded into its slice's exp sum: fma(es, rescale, sum)."""
    nb = len(acc) // THREADS
    for _ in range(pad):
        acc = thread_add(E, E.const([0] * (nb * STATS_PART)), acc, nb, spt)
    se = K.bfly(E, K.bfly(E, acc, nb * K.NUM_WARPS, 32), nb, K.NUM_WARPS)
    return E.op("fma", es, rescale, se)


def row_head(E, m, es, mn, anyf, S: int):
    """The row's stats over the slices', round 0's state and its pivots."""
    M, Zh, rZ, maxp, minp, early = K.row_stats(E, m, es, mn, anyf, S)
    st = K.initial_state(E, minp, maxp)
    return M, Zh, rZ, early, st, K.ladder(E, st["lo"], st["hi"])


def pick(E, v2, h1):
    """Each lane's word of its warp-half group: ``v2[h1]`` for a known ``h1``, else a select."""
    if isinstance(h1, np.ndarray):
        return v2[h1]
    return E.op({32: "sel", CW: "seli", 1: "selb"}[v2.w], h1, v2[[1]], v2[[0]])


def probabilities(E, x, M, Zh, rZ, h1):
    return E.op("div", E.op("exp", E.op("sub", x, M)), pick(E, Zh, h1), pick(E, rZ, h1))


def step_block(E, pr, piv, h2, seg):
    """Per step block (lengths ``seg``) and pivot, f-major (f * nb + b): the mass above the pivot, the least probability above
    it and the count of lanes near that least (the step kernel's per-block partials)."""
    nb, n = len(seg), len(pr)
    segF = list(seg) * F
    pv = pr[np.tile(np.arange(n), F)]
    above = E.op("gt", pv, piv[(h2[None, :] * F + np.arange(F)[:, None]).ravel()])
    mass = K.tree1d(E, K.pad(E, E.op("gate", above, pv), segF, K.STEP_BLOCK, 0), F * nb, K.STEP_BLOCK, 1)
    tmin = K.reduce(E, "nanmin", E.op("sel", above, pv, INF), segF)
    teq = E.op("and", above, E.op("near", pv, tmin[np.repeat(np.arange(F * nb), segF)]))
    return mass, tmin, K.reduce(E, "iadd", E.op("b2i", teq), segF)


def step_fold(E, part, carry=None):
    """Blocks' partials folded into their slices' (mass, least, count) (``carry``; None: each block starts its slice)."""
    mb, tm, tc = part
    n = len(mb)
    mass, minl, nmin = carry if carry is not None else (E.const([0] * n), E.const([ONE_F] * n), E.const([0] * n, CW))
    is_new, is_same = E.op("gt", minl, tm), E.op("near", tm, minl)
    return (E.op("add", mass, mb), E.op("nanmin", minl, tm),
            E.op("seli", is_new, tc, E.op("iadd", nmin, E.op("gatei", is_same, tc))))


def round_combine(E, pm, pl, pn, st, piv, p, Zh, early, S: int, r: int):
    """Round r's partials (f-major over the S slices) gated by the round's stop, and its combine: the new state and the gated
    partials (the mask kernel reads every round's)."""
    stop = E.op("or", E.op("or", early[[0]], early[[1]]), E.op("or", st["done"][[0]], st["done"][[1]]))
    part = [E.op("sel", stop, 0, pm), E.op("sel", stop, 0, pl), E.op("seli", stop, 0, pn)]
    return K.combine(E, part, st, piv, p, Zh, S, r), part


def mask_head(E, st, parts, Zh, M, p, early, S: int):
    """The mask kernel's row scalars: each half's pivot logit, whether ties are resolved, each half's stop and the ties of the
    slices before each (h-minor, ``pre[2 s + h]``)."""
    stop = E.op("or", E.op("ge", p, ONE_F), E.op("or", early, st["nomask"]))
    P = R * F
    plog = E.op("add", E.op("add", E.op("log", st["pivot"]), E.op("log", Zh)), M)
    tie_h = E.op("ilt", st["numkeep"], st["numdup"])
    ties = E.op("selb", stop[[0]], tie_h[[1]], tie_h[[0]])
    fin_any = K.reduce(E, "or", st["fin"], [P, P])
    foh = E.op("selb", fin_any[np.repeat(np.arange(2), P)], st["fin"], st["best_fin"])
    minl = K.cat([pt[1] for pt in parts])
    nmin = K.cat([pt[2] for pt in parts])
    hh, ss, pp = (a.ravel() for a in np.meshgrid(np.arange(2), np.arange(S), np.arange(P), indexing="ij"))
    g = foh[hh * P + pp]
    minl_sel = K.reduce(E, "xorf", E.op("gate", g, minl[pp * S + ss]), [P] * (2 * S))
    nmin_sel = K.reduce(E, "xori", E.op("gatei", g, nmin[pp * S + ss]), [P] * (2 * S))
    dupc = E.op("gatei", E.op("near", minl_sel, st["dup"][np.repeat(np.arange(2), S)]), nmin_sel)
    pre = [E.const([0, 0], CW)]
    for s in range(1, S):
        pre.append(E.op("iadd", pre[-1], dupc[[s - 1, S + s - 1]]))
    return plog, ties, stop, K.cat(pre)


def tie_lanes(E, pr, h1, dup, stop):
    """The lanes at their half's tie probability whose half goes on."""
    return E.op("and", E.op("eq", pr, pick(E, dup, h1)), E.op("not", pick(E, stop, h1)))


def keep_lanes(E, x, dm, cum, h1, plog, numkeep, stop, ties):
    """The mask kernel's keep bits from each lane's tie bit and its count of ties up to it in the row (``cum``)."""
    kc = E.op("gt", x, pick(E, plog, h1))
    kd = E.op("and", dm, E.op("ile", cum, pick(E, numkeep, h1)))
    kt = E.op("and", kc, E.op("or", E.op("not", dm), kd))
    return E.op("or", E.op("selb", ties, kt, kc), pick(E, stop, h1))


# --- the rows units pass ---------------------------------------------------------------------------------------------------------

#: a round state's words beside the row's M, Z and 1/Z (two halves each) and the round's 16 pivots
STATE_WORDS = ("lo", "hi", "best", "best_mass", "best_minl", "best_nmin", "pivot", "dup", "numdup", "numkeep")
_COUNTS = {"best_nmin", "numdup", "numkeep"}
#: a round state's flags, each a word of 0 or 1: early, done and nomask (two halves each), fin and best_fin (2 R F each)
STATE_FLAGS = 6 + 4 * R * F
STATE = 1 + 2 + 2 + 2 * len(STATE_WORDS) + 2 * F + STATE_FLAGS
PARTIALS = 3 * F
#: a select chunk's carry: the best, its index and the lanes so far, then each split count's position of the lane past the
#: chunk (split count 1: pb and c; else off, pb, ph, sl, c)
CARRY = 3 + 2 + 5 * (len(K.SPLIT_COUNTS) - 1)


def scalars_width(S: int) -> int:
    """The words of S's row scalars for the select: M, Z, 1/Z, pivot logit, dup, numkeep (two halves each), pre[2 S], and the
    flags stop (two halves) and ties."""
    return 14 + 2 * S


def _w(v, w: int):
    return K.Vec(w, v.k, v.kv, v.d, v.r)


def flag_words(E, bits):
    """Bits as words of 0 or 1: a served row's elements are whole words, so no unit's port is bits."""
    return _w(E.op("b2i", bits), 32)


def word_flags(E, words):
    return E.op("weq", words, 1)


def pack_state(E, M, Zh, rZ, st, piv, early):
    flags = K.cat([early, st["done"], st["nomask"], st["fin"], st["best_fin"]])
    words = K.cat([_w(v, 32) for v in (M, Zh, rZ, *(st[k] for k in STATE_WORDS), piv)] + [flag_words(E, flags)])
    assert len(words) == STATE
    return words


def unpack_state(E, rw, flags: bool = False):
    """(M, Zh, rZ, st, piv, early) from a round state's words; with ``flags``, st's flags and early too (else early is None)."""
    M, Zh, rZ = rw[[0]], rw[[1, 2]], rw[[3, 4]]
    st, o = {}, 5
    for k in STATE_WORDS:
        st[k] = _w(rw[[o, o + 1]], CW if k in _COUNTS else 32)
        o += 2
    piv, early = rw[np.arange(o, o + 2 * F)], None
    if flags:
        fb = word_flags(E, rw[np.arange(o + 2 * F, STATE)])
        early, st["done"], st["nomask"] = fb[[0, 1]], fb[[2, 3]], fb[[4, 5]]
        st["fin"], st["best_fin"] = fb[np.arange(6, 6 + 2 * R * F)], fb[np.arange(6 + 2 * R * F, 6 + 4 * R * F)]
    return M, Zh, rZ, st, piv, early


def pack_scalars(E, M, Zh, rZ, plog, st, pre, stop, ties):
    return K.cat([_w(v, 32) for v in (M, Zh, rZ, plog, st["dup"], st["numkeep"], pre)] + [flag_words(E, K.cat([stop, ties]))])


def unpack_scalars(E, sw, S: int):
    """(M, Zh, rZ, plog, dup, numkeep, pre, stop, ties) from S's row scalars."""
    fb = word_flags(E, sw[np.arange(11 + 2 * S, 14 + 2 * S)])
    return (sw[[0]], sw[[1, 2]], sw[[3, 4]], sw[[5, 6]], sw[[7, 8]], _w(sw[[9, 10]], CW), _w(sw[np.arange(11, 11 + 2 * S)], CW),
            fb[[0, 1]], fb[[2]])


def pack_partials(ca):
    return K.cat([_w(v, 32) for v in ca])


def unpack_partials(cw):
    return cw[np.arange(F)], cw[np.arange(F, 2 * F)], _w(cw[np.arange(2 * F, 3 * F)], CW)


# --- unit bodies ---------------------------------------------------------------------------------------------------------------

def _x(B, E, logits, temperature):
    return temperature_scale(E, E.param(B.batch(Bf16ToF32, logits, axes=(0,)), 32), E.param(temperature, 32))


def _result(E, *vs):
    outs = [E.result(v, v.w if v.w == 1 else 32) for v in vs]
    return outs[0] if len(outs) == 1 else tuple_of(*outs)


def _head_signature(S):
    ps = [("logits", Array(S.lanes, BF16)), ("temperature", F32)]
    if not S.first:
        ps.append(("stats", Array(4, F32)))
    return tuple(ps), Array(4, F32)


def _head(B, S, logits, temperature, stats=None):
    E = BodyEngine(B)
    x = _x(B, E, logits, temperature)
    bm, bmin, anyb = stats_block(E, x, [S.lanes])
    carry = None
    if not S.first:
        w = E.param(stats, 32)
        carry = (w[[0]], w[[2]], word_flags(E, w[[3]]))
    nm, rescale, mn, af = stats_fold(E, bm, bmin, anyb, carry)
    return _result(E, K.cat([nm, rescale, mn, flag_words(E, af)]))


def _exp_signature(S):
    ps = [("logits", Array(S.lanes, BF16)), ("temperature", F32), ("stats", Array(4, F32))]
    if S.part:
        ps.append(("sums", Array(THREADS, F32)))
    if S.last and not S.first:
        ps.append(("exp_sum", Array(1, F32)))
    return tuple(ps), Array(1 if S.last else THREADS, F32)


def _exp(B, S, logits, temperature, stats, *rest):
    E = BodyEngine(B)
    rest = list(rest)
    x = _x(B, E, logits, temperature)
    w = E.param(stats, 32)
    acc = E.param(rest.pop(0), 32) if S.part else None
    acc = exp_part(E, x, w[[0]], [S.lanes], acc, S.values_per_thread)
    if not S.last:
        return _result(E, acc)
    es, rescale = (E.const([0]), E.const([0])) if S.first else (E.param(rest.pop(0), 32), w[[1]])
    return _result(E, exp_end(E, acc, PARTS - 1 - S.part, S.values_per_thread, es, rescale))


def _probabilities_signature(S):
    ps = [("logits", Array(S.lanes, BF16)), ("temperature", F32)]
    if not S.head:
        return tuple(ps + [("state", Array(STATE, F32))]), Array(S.lanes, F32)
    for s in Geometry(S.width, S.split_count).slices:
        ps += [(f"stats{s}", Array(4, F32)), (f"exp_sum{s}", Array(1, F32))]
    return tuple(ps), Tuple(Array(S.lanes, F32), Array(STATE, F32))


def slice_stats(E, geo: Geometry, stats: dict):
    """The slices' (m, es, min) and the row's any-finite flag from the nonempty slices' ``stats[s]`` = (m, es, min, any), an
    empty slice's the stats kernel's initial constants."""
    m, es, mn = [], [], []
    for s in range(geo.split_count):
        if s in stats:
            m.append(stats[s][0]), es.append(stats[s][1]), mn.append(stats[s][2])
        else:
            m.append(E.const([NEG_INF])), es.append(E.const([0])), mn.append(E.const([INF]))
    anys = K.cat([stats[s][3] for s in geo.slices])
    return K.cat(m), K.cat(es), K.cat(mn), K.reduce(E, "or", anys, [len(anys)])


def _probabilities(B, S, logits, temperature, *rest):
    E = BodyEngine(B)
    geo = Geometry(S.width, S.split_count)
    x = _x(B, E, logits, temperature)
    h1 = geo.h1(np.arange(S.lanes))
    if not S.head:
        M, Zh, rZ, *_ = unpack_state(E, E.param(rest[0], 32))
        return _result(E, probabilities(E, x, M, Zh, rZ, h1))
    stats = {}
    for i, s in enumerate(geo.slices):
        w = E.param(rest[2 * i], 32)
        stats[s] = (w[[0]], E.param(rest[2 * i + 1], 32), w[[2]], word_flags(E, w[[3]]))
    M, Zh, rZ, early, st, piv = row_head(E, *slice_stats(E, geo, stats), S.split_count)
    return _result(E, probabilities(E, x, M, Zh, rZ, h1), pack_state(E, M, Zh, rZ, st, piv, early))


def _step_signature(S):
    geo = Geometry(S.width, S.split_count)
    ps = [("probabilities", Array(S.lanes, F32)), ("state", Array(STATE, F32))]
    if not S.first:
        ps.append(("partials", Array(PARTIALS, F32)))
    if S.combine < 0:
        return tuple(ps), Array(PARTIALS, F32)
    ps += [(f"partials{s}", Array(PARTIALS, F32)) for s in geo.slices[:-1]] + [("top_p", F32)]
    if S.combine < R - 1:
        return tuple(ps), Tuple(Array(2 * F * S.split_count, F32), Array(STATE, F32))
    ps += [(f"round{r}", Array(2 * F * S.split_count, F32)) for r in range(R - 1)]
    return tuple(ps), Array(scalars_width(S.split_count), F32)


def gather_partials(E, geo: Geometry, partials: dict):
    """(mass, least, count) f-major over the slices from the nonempty slices' ``partials[s]``, an empty slice's the initial
    ones."""
    out = []
    for i, init in enumerate((0, ONE_F, 0)):
        per = [partials[s][i] if s in partials else E.const([init] * F, CW if i == 2 else 32) for s in range(geo.split_count)]
        out.append(K.cat(per)[(np.arange(geo.split_count)[None, :] * F + np.arange(F)[:, None]).ravel()])
    return out


def _step(B, S, pr, state, *rest):
    E = BodyEngine(B)
    geo = Geometry(S.width, S.split_count)
    n = S.split_count
    rest = list(rest)
    M, Zh, rZ, st, piv, early = unpack_state(E, E.param(state, 32), S.combine >= 0)
    carry = None if S.first else unpack_partials(E.param(rest.pop(0), 32))
    ca = step_fold(E, step_block(E, E.param(pr, 32), piv, geo.h2(np.arange(S.lanes)), [S.lanes]), carry)
    if S.combine < 0:
        return _result(E, pack_partials(ca))
    partials = {s: unpack_partials(E.param(rest.pop(0), 32)) for s in geo.slices[:-1]}
    partials[geo.slices[-1]] = ca
    p = E.param(rest.pop(0), 32)
    pm, pl, pn = gather_partials(E, geo, partials)
    st, part = round_combine(E, pm, pl, pn, st, piv, p, Zh, early, n, S.combine)
    if S.combine < R - 1:
        return _result(E, K.cat([part[1], _w(part[2], 32)]), pack_state(E, M, Zh, rZ, st, K.ladder(E, st["lo"], st["hi"]), early))
    parts = []
    for _ in range(R - 1):
        ph = E.param(rest.pop(0), 32)
        parts.append((None, ph[np.arange(F * n)], _w(ph[np.arange(F * n, 2 * F * n)], CW)))
    parts.append(part)
    plog, ties, stop, pre = mask_head(E, st, parts, Zh, M, p, early, n)
    return _result(E, pack_scalars(E, M, Zh, rZ, plog, st, pre, stop, ties))


def _select_signature(S):
    ps = [("logits", Array(S.lanes, BF16)), ("temperature", F32), ("seed", I64), ("position", I64), ("splits", I32)]
    ps += [(f"scalars{s}", Array(scalars_width(s), F32)) for s in K.SPLIT_COUNTS]
    if not S.first:
        ps.append(("carry", Array(CARRY, F32)))
    return tuple(ps), I32 if S.last else Array(CARRY, F32)


def _wrap_bits(E, geo: Geometry, n: int, off0):
    """For lanes 0 .. n of a chunk whose lane 0 is at offset ``off0`` of its slice: whether the lane is past the slice's end."""
    return E.op("ile", E.const([geo.slice_length - j for j in range(n + 1)], CW), off0)


def _neg(E, v: int):
    """-v as an i32 constant (a count word's constants are 20 bits, an i32 add's operand all 32)."""
    return E.const([-v % (1 << 32)], 32)


def _mod_from(E, base, d, P: int):
    """(base + d) mod P for base < P and d < P, as a count word, and the bits t >= P / 2, t >= P, t >= 3 P / 2 of t = base + d."""
    t = E.op("iadd", base, d)
    ge = [E.op("ile", E.const([c], CW), t) for c in (P // 2, P, 3 * P // 2)]
    return E.op("seli", ge[1], E.op("iadd", t, _neg(E, P)), t), ge


def positions(E, geo: Geometry, n: int, pos0):
    """Each lane j in 0 .. n - 1 of a chunk, and the lane past it, at ``geo``'s split count, from the chunk's first lane's
    position ``pos0`` = (off, pb, ph, sl): its offset in its slice (off), in its mask block (pb), in its `h1` period (ph), and
    its slice. A chunk crosses into the next slice at most once (`chunk`), so lane j is past the slice's end iff off + j >= L,
    and from there its offsets are j + off - L; the period and the block wrap by the static offsets of j (and of j - L) modulo
    them. Returns (h1 bits, reset bits, wrapped bits) for the n lanes and the position of lane n."""
    off, pb, ph, sl = pos0
    j = np.arange(n + 1)
    if geo.split_count == 1:
        pbn, _ = _mod_from(E, pb, E.const(j % K.MASK_BLOCK, CW), K.MASK_BLOCK)
        reset = E.op("weq", pbn, 0)
        return E.const([0] * n, 1), reset[np.arange(n)], E.const([0] * n, 1), (off, pbn[[n]], ph, sl)
    L, P = geo.slice_length, geo.period
    wr = _wrap_bits(E, geo, n, off)
    cB, cP = -L % K.MASK_BLOCK, -L % P
    dB = E.op("seli", wr, E.const((j + cB) % K.MASK_BLOCK, CW), E.const(j % K.MASK_BLOCK, CW))
    dP = E.op("seli", wr, E.const((j + cP) % P, CW), E.const(j % P, CW))
    pbn, _ = _mod_from(E, pb, dB, K.MASK_BLOCK)
    phn, geP = _mod_from(E, ph, dP, P)
    reset = E.op("weq", pbn, 0)
    h1 = E.op("xor", E.op("xor", geP[0], geP[1]), geP[2])
    offn = E.op("seli", wr[[n]], E.op("iadd", off, _neg(E, L - n)), E.op("iadd", off, E.const([n], CW)))
    sln = E.op("seli", wr[[n]], E.op("iadd", sl, E.const([1], CW)), sl)
    lanes = np.arange(n)
    return h1[lanes], reset[lanes], wr[lanes], (offn, pbn[[n]], phn[[n]], sln)


def segment_scan(E, d, reset, c0):
    """Inclusive prefix sums of the counts ``d`` restarting at each set ``reset``, from the count ``c0`` before lane 0."""
    v, f = K.cat([c0, d]), K.cat([E.const([1], 1), reset])
    n, dd = len(v), 1
    while dd < n:
        i = np.arange(dd, n)
        v, f = K.put(v, i, E.op("seli", f[i], v[i], E.op("iadd", v[i], v[i - dd]))), K.put(f, i, E.op("or", f[i], f[i - dd]))
        dd *= 2
    return v[np.arange(1, n)]


def slice_ties(E, geo: Geometry, pre, sl, wrapped, h1):
    """Each lane's ties of the slices before its own (``pre[2 s + h1]``), its slice ``sl`` or, past the wrap, sl + 1."""
    S = geo.split_count
    oh = E.op("weq", K.cat([sl] * S), E.const(list(range(S)), CW))
    nxt = np.minimum(np.arange(S) + 1, S - 1)
    cur = [K.reduce(E, "xori", E.op("gatei", oh, pre[2 * np.arange(S) + h]), [S]) for h in range(2)]
    after = [K.reduce(E, "xori", E.op("gatei", oh, pre[2 * nxt + h]), [S]) for h in range(2)]
    ph = [E.op("seli", wrapped, after[h], cur[h]) for h in range(2)]
    return E.op("seli", h1, ph[1], ph[0])


def _carry_split(cw):
    """(best, its index, the lanes so far) and each split count's (off, pb, ph, sl, c) from a select carry's words (split count
    1: pb and c)."""
    head, o, per = (cw[[0]], _w(cw[[1]], CW), _w(cw[[2]], CW)), 3, {}
    for S in K.SPLIT_COUNTS:
        if S == 1:
            per[S] = (None, _w(cw[[o]], CW), None, None, _w(cw[[o + 1]], CW))
            o += 2
        else:
            per[S] = tuple(_w(cw[[o + k]], CW) for k in range(5))
            o += 5
    return head, per


def masked_lanes(E, width: int, lanes: int, x, splits, scalars, carry):
    """A chunk's lanes ``x`` after top-p, -inf outside the kept set: every split count's keep bits from its row scalars and
    each lane's positions, those ``splits`` names. Returns (the masked lanes, the carry's (best, its index, the lanes so far),
    each split count's position past the chunk, the zero count word); ``carry`` is None on a row's first chunk."""
    scal = {s: unpack_scalars(E, scalars[i], s) for i, s in enumerate(K.SPLIT_COUNTS)}
    zero = E.const([0], CW)
    if carry is None:
        head, per = (None, zero, zero), {s: (zero, zero, zero, zero, zero) for s in K.SPLIT_COUNTS}
    else:
        head, per = _carry_split(carry)
    keep, out_pos = E.const([0] * lanes, 1), {}
    for s in K.SPLIT_COUNTS:
        geo = Geometry(width, s)
        off, pb, ph, sl, c0 = per[s]
        h1, reset, wrapped, nxt = positions(E, geo, lanes, (off, pb, ph, sl))
        M, Zh, rZ, plog, dup, numkeep, pre, stop, ties = scal[s]
        pr = probabilities(E, x, M, Zh, rZ, h1)
        dm = tie_lanes(E, pr, h1, dup, stop)
        c = segment_scan(E, E.op("b2i", dm), reset, c0)
        lp = E.const([0] * lanes, CW) if s == 1 else slice_ties(E, geo, pre, sl, wrapped, h1)
        keep_s = keep_lanes(E, x, dm, E.op("iadd", c, lp), h1, plog, numkeep, stop, ties)
        keep = E.op("xor", keep, E.op("and", keep_s, E.op("weq", splits, s)))
        out_pos[s] = (*nxt, c[[lanes - 1]])
    return E.op("sel", keep, x, NEG_INF), head, out_pos, zero


StreamKey = PrimitiveDefinition("StreamKey", 1, (("seed", I64), ("position", I64)), Value(32), PR.stream_key,
                                conformance=_CONF, register=False)
NoiseLane = PrimitiveDefinition("NoiseLane", 1, (("key", Value(32)), ("lane", I32)), F32, PR.lane, conformance=_CONF,
                                register=False)


def _select(B, S, logits, temperature, seed, position, splits, *rest):
    E = BodyEngine(B)
    n = S.lanes
    x = _x(B, E, logits, temperature)
    tv, sp = E.param(temperature, 32), E.param(splits, 32)
    scalars = [E.param(rest[i], 32) for i in range(len(K.SPLIT_COUNTS))]
    carry = None if S.first else E.param(rest[len(K.SPLIT_COUNTS)], 32)
    masked, head, out_pos, zero = masked_lanes(E, S.width, n, x, sp, scalars, carry)
    idx = E.op("iadd", head[2], E.const(list(range(n)), CW))
    key = B.call(StreamKey, seed, position)
    g = B.batch(NoiseLane, key, E.result(idx, CW), axes=(None, 0))
    noisy = E.op("not", E.op("eq", tv, 0))
    y = E.op("sel", noisy, E.param(B.batch(F32AddFtz, E.result(masked, 32), g, axes=(0, 0)), 32), masked)
    if S.first:
        best, bi, start = y[[0]], zero, 1
    else:
        best, bi, start = head[0], head[1], 0
    for j in range(start, n):
        gt = E.op("gt", y[[j]], best)
        bi = E.op("seli", gt, idx[[j]], bi)
        if S.last and j == n - 1:
            break
        best = E.op("sel", gt, y[[j]], best)
    if S.last:
        return Coll(I32, E.result(_w(bi, 32), 32).refs)
    words = [best, bi, E.op("iadd", head[2], E.const([n], CW))]
    for s in K.SPLIT_COUNTS:
        offn, pbn, phn, sln, cn = out_pos[s]
        words += [pbn, cn] if s == 1 else [offn, pbn, phn, sln, cn]
    return _result(E, K.cat([_w(v, 32) for v in words]))


# --- the Definitions -------------------------------------------------------------------------------------------------------------

U32 = Array(32, BL.BIT)


def _keep_count(C, S, numdup, q):
    s, e, m = q[31], list(q[23:31]), list(q[:23])
    finite = C.AND(NOT(s), NOT(and_reduce(C, e)))
    below_one = sub(C, e, const_bits(127, 8), 8)[1]
    past_u32 = NOT(sub(C, e, const_bits(127 + 32, 8), 8)[1])
    whole = fp.shl(C, m + [ONE] + [ZERO] * 32, sub(C, e, const_bits(127, 8), 8)[0][:5])[23:55]
    qi = [C.AND(finite, OR(C, past_u32, C.AND(NOT(below_one), b))) for b in whole]
    keep = mux(C, sub(C, qi, numdup, 32)[1], sub(C, numdup, qi, 32)[0], const_bits(1, 32))
    some = or_reduce(C, numdup)
    return [C.AND(some, b) for b in keep]


SampleNucleusKeepCount = part("SampleNucleusKeepCount", (), lambda S: ((("numdup", U32), ("q", U32)), U32), _keep_count,
                              W.keep_count.__doc__)
#: the Boolean Definition of each word gate that is this area's own
_ON_BITS = ((W.KeepCount, bind(SampleNucleusKeepCount)), (StreamKey, bind(P.PhiloxStreamKey)),
            (NoiseLane, bind(P.PhiloxLane, distribution="gumbel")))


def _on_bits(gate):
    return next((boolean for word, boolean in _ON_BITS if word is gate), None)


def _unit(name: str, statics: tuple[str, ...], signature, operations, doc: str) -> CompositeDefinition:
    """The unit ``operations`` builds in a `BodyEngine`, on bits: the word gates its outputs read (`live`), each the Boolean
    Definition of its word gate."""
    def at(d, S):
        return bind(d, **{k: getattr(S, k) for k in statics})

    whole = CompositeDefinition(f"{name}Operations", 1, statics, signature, operations, doc=doc, conformance=_CONF, register=False)
    words = CompositeDefinition(f"{name}Words", 1, statics, signature, lambda B, S, *a: live(B, at(whole, S), a), doc=doc,
                                conformance=_CONF, register=False)

    def bits(S):
        params, ret = signature(S)
        return tuple((n, BL.bit_type(t)) for n, t in params), BL.bit_type(ret)

    return CompositeDefinition(name, 1, statics, bits, lambda B, S, *a: lift_body(at(words, S), _on_bits)(B, S, *a), doc=doc,
                               conformance=_CONF)


SampleNucleusHead = _unit("SampleNucleusHead", ("lanes", "first"), _head_signature, _head,
                          "A stats block of a slice: its max, finite min and any-finite flag folded into the slice's running "
                          "words; first: the slice's first block.")
SampleNucleusExp = _unit("SampleNucleusExp", ("lanes", "values_per_thread", "part", "last", "first"), _exp_signature, _exp,
                         "Part ``part`` of a stats block: exp(x - m) into the block's 256 thread sums (``values_per_thread`` "
                         "registers each); last: the block's sum folded into the slice's (first: the slice's first block).")
SampleNucleusProbabilities = _unit("SampleNucleusProbabilities", ("width", "split_count", "lanes", "head"),
                                   _probabilities_signature, _probabilities,
                                   "A step block's probabilities exp(x - M) / Z; head: first the row's stats, round 0's state "
                                   "and pivots.")
SampleNucleusStep = _unit("SampleNucleusStep", ("width", "split_count", "lanes", "first", "combine"), _step_signature, _step,
                          "A round's step kernel on a step block; combine = r: round r's combine over every slice's partials, "
                          "after the last round the mask kernel's row scalars.")
SampleNucleusSelect = _unit("SampleNucleusSelect", ("width", "lanes", "first", "last"), _select_signature, _select,
                            "A chunk of the row: every split count's keep bits, those ``splits`` names, the -inf mask, the "
                            "Gumbel noise and the select, carried chunk to chunk; last: the token.")


# --- the plan ------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Unit:
    """One unit of a row: ``key`` names it, ``definition`` is its Definition, ``lanes`` the logits it reads, ``wires`` each
    wired port's (port, writer key, writer's output index); its other ports are the row's operands."""
    key: tuple
    definition: SpecializedDefinition
    lanes: tuple[int, int]
    wires: tuple[tuple[str, tuple, int], ...] = field(default=())


@cache
def plan(width: int) -> tuple[Unit, ...]:
    """The units of a row of ``width`` logits in an order that writes each before its readers."""
    out: list[Unit] = []
    for S in K.SPLIT_COUNTS:
        out += _pipeline(Geometry(width, S))
    n = chunk(width)
    starts = list(range(0, width, n))
    for k, lo in enumerate(starts):
        hi = min(lo + n, width)
        w = [(f"scalars{S}", _scalars_unit(width, S), 0) for S in K.SPLIT_COUNTS]
        if k:
            w.append(("carry", ("select", k - 1), 0))
        select = bind(SampleNucleusSelect, width=width, lanes=hi - lo, first=k == 0, last=k == len(starts) - 1)
        out.append(Unit(("select", k), select, (lo, hi), tuple(w)))
    return tuple(out)


def _pipeline(geo: Geometry) -> list[Unit]:
    S, out, last_head, last_exp = geo.split_count, [], {}, {}
    for s in geo.slices:
        for t, (lo, n) in enumerate(geo.blocks(s, K.STATS_BLOCK)):
            hk = ("head", S, s, t)
            out.append(Unit(hk, bind(SampleNucleusHead, lanes=n, first=t == 0), (lo, lo + n),
                            () if t == 0 else (("stats", ("head", S, s, t - 1), 0),)))
            parts = -(-n // STATS_PART)
            for a in range(parts):
                plo, pn = lo + a * STATS_PART, min(STATS_PART, n - a * STATS_PART)
                last = a == parts - 1
                w = [("stats", hk, 0)]
                if a:
                    w.append(("sums", ("exp", S, s, t, a - 1), 0))
                if last and t:
                    w.append(("exp_sum", ("exp", S, s, t - 1, last_exp[(s, t - 1)]), 0))
                exp = bind(SampleNucleusExp, lanes=pn, values_per_thread=geo.values_per_thread, part=a, last=last,
                           first=last and t == 0)
                out.append(Unit(("exp", S, s, t, a), exp, (plo, plo + pn), tuple(w)))
            last_head[s], last_exp[(s, t)] = t, parts - 1
    steps = [(s, t, lo, n) for s in geo.slices for t, (lo, n) in enumerate(geo.blocks(s, K.STEP_BLOCK))]
    for b, (s, t, lo, n) in enumerate(steps):
        if b == 0:
            w = []
            for s2 in geo.slices:
                t2 = last_head[s2]
                w += [(f"stats{s2}", ("head", S, s2, t2), 0), (f"exp_sum{s2}", ("exp", S, s2, t2, last_exp[(s2, t2)]), 0)]
        else:
            w = [("state", ("probabilities", S, 0), 1)]
        probs = bind(SampleNucleusProbabilities, width=geo.width, split_count=S, lanes=n, head=b == 0)
        out.append(Unit(("probabilities", S, b), probs, (lo, lo + n), tuple(w)))
    last_step = {s: max(b for b, st in enumerate(steps) if st[0] == s) for s in geo.slices}
    for r in range(R):
        state = ("probabilities", S, 0) if r == 0 else ("step", S, r - 1, len(steps) - 1)
        for b, (s, t, lo, n) in enumerate(steps):
            combine = r if b == len(steps) - 1 else -1
            w = [("probabilities", ("probabilities", S, b), 0), ("state", state, 1)]
            if t:
                w.append(("partials", ("step", S, r, b - 1), 0))
            if combine >= 0:
                w += [(f"partials{s2}", ("step", S, r, last_step[s2]), 0) for s2 in geo.slices[:-1]]
                if r == R - 1:
                    w += [(f"round{r2}", ("step", S, r2, len(steps) - 1), 0) for r2 in range(R - 1)]
            step = bind(SampleNucleusStep, width=geo.width, split_count=S, lanes=n, first=t == 0, combine=combine)
            out.append(Unit(("step", S, r, b), step, (lo, lo + n), tuple(w)))
    return out


def _scalars_unit(width: int, S: int) -> tuple:
    """The key of the unit that writes S's row scalars: the last round's combining step."""
    geo = Geometry(width, S)
    return ("step", S, R - 1, sum(len(geo.blocks(s, K.STEP_BLOCK)) for s in geo.slices) - 1)

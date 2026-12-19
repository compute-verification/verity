"""The all-reduce of WORLD ranks' bf16 vectors (optionally fused with the residual add and RMS norm after it) and the all-gather.

    AllReduce_v1{WORLD, N, REDUCTION, ORDER, FTZ, SHOT, FUSED}
        FUSED None:                    (parts: WORLD x N bf16) -> N bf16
        FUSED "residual":              (parts, res: N bf16) -> r
        FUSED ("residual", ROW, AT):   (parts, res: ROW bf16) -> r, the chunk AT of N elements of a residual row read whole
        FUSED ("rmsnorm", CLUSTER, EPS, FMA): (parts, res, w: N bf16) -> (y, r)
    AllReduceElement_v1{WORLD, REDUCTION, TREE, FTZ, SHOT}   (col: WORLD bf16) -> bf16
    AllGather_v1{WORLD, N, TAIL}       (parts: WORLD x N bf16[, tail: TAIL rows]) -> WORLD * N (+ tail) bf16, no gate

``REDUCTION`` is what each add does: ``bf16`` rounds every sum to bf16 (NCCL's ``__hadd2``; FlashInfer's trtllm kernel without
fp32 accumulation), ``f32`` adds in f32 and rounds once (vLLM's custom kernel, the NVSwitch's multimem reduction, trtllm with
fp32 accumulation), ``lamport`` is FlashInfer's MNNVL sum (payloads with -0 written as +0, an f32 sum from +0 in rank order,
SHOT 2 adding it to +0 once more). ``FTZ``: every add flushes subnormals (FADD.FTZ). ``SHOT``: FlashInfer's one-shot (1) or
two-shot (2) kernel, None for the others; under ``bf16`` and ``f32`` the one-shot writes each rank's -0 as +0. ``ORDER``: runs
``((count, tree), ...)`` covering N, each element of a run reduced by its tree of adds over the ranks (an int a rank, a pair one
add of its two subtrees, left operand first). `launch` binds them from a GPU launch.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import OR, or_reduce
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean.softmax import ftz as flush
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.refs import Coll, array_of, coll_concat, concat, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

__all__ = ["AllGather", "AllReduce", "AllReduceElement", "REDUCTIONS", "launch"]

BF16 = Array(16, BL.BIT)
REDUCTIONS = ("bf16", "f32", "lamport")
WARP = 32


# --- one element ----------------------------------------------------------------------------------------------------------

def leaves(t) -> list[int]:
    return [t] if isinstance(t, int) else leaves(t[0]) + leaves(t[1])


def tree(t, world: int):
    """``t`` as a tree of adds over ranks 0..WORLD-1, each once."""
    def check(x):
        if isinstance(x, bool) or not isinstance(x, (int, tuple, list)) or (not isinstance(x, int) and len(x) != 2):
            raise ValueError(f"TREE {t!r}: a node is a rank or a pair of nodes, not {x!r}")
        return x if isinstance(x, int) else (check(x[0]), check(x[1]))

    c = check(t)
    if sorted(leaves(c)) != list(range(world)):
        raise ValueError(f"TREE {t!r}: its leaves are the ranks 0..{world - 1}, each once")
    return c


def chain(order) -> tuple:
    """The tree adding ``order``'s ranks one at a time onto the first: ``((o0, o1), o2) ...``."""
    t = order[0]
    for r in order[1:]:
        t = (t, r)
    return t


def nested(order) -> tuple:
    """The tree adding the last of ``order`` first, each rank before it added on the left: ``(o0, (o1, (... o_last)))``."""
    t = order[-1]
    for r in reversed(order[:-1]):
        t = (r, t)
    return t


def _exponent(C, x):
    return or_reduce(C, x[7:15])


def _flushed(C, x):
    """A bf16 payload widened as FADD.FTZ reads it: a subnormal flushed to its signed zero."""
    e = _exponent(C, x)
    return fp.bf16_to_f32([C.AND(e, m) for m in x[:7]] + list(x[7:16]))


def _sanitized(C, x):
    """A payload as FADD.FTZ reads it after -0 is written as +0: a subnormal flushed to its signed zero, 0x8000 as 0x0000."""
    e = _exponent(C, x)
    sign = C.AND(x[15], OR(C, e, or_reduce(C, x[:7])))
    return fp.bf16_to_f32([C.AND(e, m) for m in x[:7]] + list(x[7:15]) + [sign])


def _plus_zero(C, x):
    """``+0 + x`` under FTZ on a bf16 payload widened: the mantissa flushed when the exponent is 0, the sign kept only when it
    is not."""
    e = _exponent(C, x)
    return fp.bf16_to_f32([C.AND(e, m) for m in x[:7]] + list(x[7:15]) + [C.AND(x[15], e)])


def _lamport(C, S, col):
    acc = _plus_zero(C, col[0])
    for x in col[1:]:
        acc = flush(C, fp.f32_add(C, acc, _sanitized(C, x), nan_word=W.F32_NAN_PTX))
    if S.SHOT == 2:
        acc = list(acc[:31]) + [C.AND(acc[31], or_reduce(C, acc[23:31]))]
    return fp.f32_to_bf16(C, acc, W.BF16_NAN_F2FP)


def _tree_sum(C, S, col):
    """The adds of TREE; a leaf as an add reads it (FTZ: flushed; SHOT 1: -0 as +0 too), each sum rounded to bf16 under
    ``bf16`` (F2FP's NaN), once at the end under ``f32``."""
    def leaf(x):
        return _sanitized(C, x) if S.SHOT == 1 else _flushed(C, x) if S.FTZ else fp.bf16_to_f32(x)

    def add(a, b):
        s = fp.f32_add(C, a, b, nan_word=W.F32_NAN_PTX) if S.FTZ or S.REDUCTION == "f32" else fp.f32_add(C, a, b)
        return flush(C, s) if S.FTZ else s

    def value(t):
        if isinstance(t, int):
            return leaf(col[t])
        s = add(value(t[0]), value(t[1]))
        return fp.bf16_to_f32(fp.f32_to_bf16(C, s, W.BF16_NAN_F2FP)) if S.REDUCTION == "bf16" and t is not S.TREE else s

    if S.REDUCTION == "bf16" and not S.FTZ and S.SHOT is None:
        def plain(t):
            return list(col[t]) if isinstance(t, int) else EW.bf16_add_f2fp(C, plain(t[0]), plain(t[1]))
        return plain(S.TREE)
    return fp.f32_to_bf16(C, value(S.TREE), W.BF16_NAN_F2FP)


def _check(S, world: int) -> None:
    if S.REDUCTION not in REDUCTIONS:
        raise ValueError(f"REDUCTION={S.REDUCTION!r}: one of {REDUCTIONS}")
    if S.SHOT not in (None, 1, 2):
        raise ValueError(f"SHOT={S.SHOT!r}: FlashInfer's one-shot (1) or two-shot (2) kernel, or None")
    if S.REDUCTION == "lamport" and (S.SHOT is None or not S.FTZ):
        raise ValueError("REDUCTION='lamport' is FlashInfer's MNNVL kernel: FTZ adds at SHOT 1 or 2")
    if S.SHOT == 1 and not S.FTZ:
        raise ValueError("SHOT=1 writes -0 as +0 before FTZ adds: FTZ")


def _element_signature(S):
    world = int(S.WORLD)
    if world < 2:
        raise ValueError(f"WORLD={world}: an all-reduce needs at least two ranks")
    _check(S, world)
    t = tree(S.TREE, world)
    if S.REDUCTION == "lamport" and t != chain(tuple(range(world))):
        raise ValueError(f"TREE {S.TREE!r}: FlashInfer's MNNVL sum adds the ranks in order, {chain(tuple(range(world)))}")
    return (("col", Array(world, BF16)),), BF16


def _element(S):
    S = SimpleNamespace(WORLD=int(S.WORLD), REDUCTION=S.REDUCTION, TREE=tree(S.TREE, int(S.WORLD)), FTZ=bool(S.FTZ), SHOT=S.SHOT)

    def build(C, *col):
        return _lamport(C, S, col) if S.REDUCTION == "lamport" else _tree_sum(C, S, col)
    return build


AllReduceElement = EW.specialized(
    "AllReduceElement", 1, ["WORLD", "REDUCTION", "TREE", "FTZ", "SHOT"], _element, _element_signature,
    doc="One element of the all-reduce: the bf16 words of WORLD ranks reduced by TREE's adds under REDUCTION, FTZ and SHOT.")


# --- the fused residual add and RMS norm ----------------------------------------------------------------------------------------

def _word():
    """The word primitives the fused tail is written in; each Call is of its Boolean version."""
    from op_circuits.registry import prims as P

    return P


def _call(B, fn, *args):
    return B.call(boolean_version(fn), *args)


def _batch(B, fn, *args, axes):
    return B.batch(boolean_version(fn), *args, axes=axes)


def _const(B, value: int):
    from verity.circuits.ops.prims import const

    return _call(B, const(32, value))


def _zero(B):
    from verity.circuits.ops.prims import ZERO32

    return _call(B, ZERO32)


def _geometry(N: int, cluster: int) -> tuple[int, int]:
    """(BLOCK, warps per CTA) of N elements over CLUSTER CTAs of 8-element threads, every warp full."""
    if cluster not in (1, 2, 4, 8):
        raise ValueError(f"CLUSTER={cluster}: a cluster of 1, 2, 4 or 8 CTAs")
    if N % (8 * cluster):
        raise ValueError(f"N={N}: the CTAs of a {cluster}-CTA cluster each hold whole 8-element threads")
    block = N // (8 * cluster)
    if block % WARP or block > 1024:
        raise ValueError(f"N={N}, CLUSTER={cluster}: {block} threads per CTA; whole warps, at most 1024")
    return block, block // WARP


def _eps_bits(eps: float) -> int:
    u = int(np.float32(eps).view(np.uint32))
    if u >> 31 or not (0 < (u >> 23) & 0xFF < 0xFF):
        raise ValueError(f"EPS={eps!r}: a positive normal f32")
    return u


def _butterfly(B, add, vals: list):
    """Lane 0 of the xor butterfly ``v += shfl_xor(v, m)``, m = 16, 8, 4, 2, 1."""
    v = list(vals)
    m = WARP // 2
    while m:
        v = [_call(B, add, v[j], v[j + m]) for j in range(m)]
        m //= 2
    return v[0]


def _scale(B, N: int, cluster: int, eps: float, fma: bool, fma_square: bool, zero, r, rf):
    """``rsqrt(sum * rcp(N) + EPS)`` of the sum of r's squares in `blockReduceSum`'s geometry over CLUSTER CTAs, each square
    ``f32(bf16(r * r))`` added or (``fma_square``) an FFMA of r's f32 words; FMA: the scale's multiply and add one FFMA."""
    P = _word()
    _block, warps = _geometry(N, cluster)
    if fma_square:
        rf = _batch(B, P.Bf16ToF32, r, axes=(0,)) if rf is None else rf
        step = lambda acc, j: _call(B, P.F32FmaFtzV2, rf[j], rf[j], acc)  # noqa: E731
    else:
        sq = _batch(B, P.Bf16ToF32, _batch(B, P.Bf16MulBf16, r, r, axes=(0, 0)), axes=(0,))
        step = lambda acc, j: _call(B, P.F32AddFtzV2, acc, sq[j])  # noqa: E731
    sums = []
    for b in range(cluster):
        warp_sums = []
        for k in range(warps):
            lanes = []
            for lane in range(WARP):
                j0 = b * (N // cluster) + 8 * (k * WARP + lane)
                acc = zero
                for i in range(8):
                    acc = step(acc, j0 + i)
                lanes.append(acc)
            warp_sums.append(_butterfly(B, P.F32AddFtzV2, lanes))
        sums.append(_butterfly(B, P.F32AddFtzV2, warp_sums + [zero] * (WARP - warps)))
    total = sums[0]
    if cluster > 1:
        total = zero
        for s in sums:
            total = _call(B, P.F32AddFtzV2, total, s)
    rcp = _call(B, P.MufuRcpFtz, _const(B, int(np.float32(N).view(np.uint32))))
    e = _const(B, _eps_bits(eps))
    arg = _call(B, P.F32FmaFtzV2, total, rcp, e) if fma else _call(B, P.F32AddFtzV2, _call(B, P.F32MulFtzV2, total, rcp), e)
    return _call(B, P.RsqrtApprox, arg)


def _apply(B, order: int, zero, rf, w, rs):
    """The normed row, g = 0 + f32(w): ``(rf * rs) * g`` in order 1, ``(g * rf) * rs`` in order 2."""
    P = _word()
    g = _batch(B, P.F32AddFtzV2, zero, _batch(B, P.Bf16ToF32, w, axes=(0,)), axes=(None, 0))
    if order == 1:
        y = _batch(B, P.F32MulFtzV2, _batch(B, P.F32MulFtzV2, rf, rs, axes=(0, None)), g, axes=(0, 0))
    else:
        y = _batch(B, P.F32MulFtzV2, _batch(B, P.F32MulFtzV2, g, rf, axes=(0, 0)), rs, axes=(0, None))
    return _batch(B, P.F2fpBf16, y, axes=(0,))


def _residual(B, S, a, res):
    """r = a + res: ``__hadd`` after the MNNVL sum, FADD.FTZ rounded once after trtllm's."""
    P = _word()
    if S.REDUCTION == "lamport":
        return _batch(B, P.Bf16AddF2fp, a, res, axes=(0, 0))
    total = _batch(B, P.F32AddFtzV2, _batch(B, P.Bf16ToF32, a, axes=(0,)), _batch(B, P.Bf16ToF32, res, axes=(0,)), axes=(0, 0))
    return _batch(B, P.F2fpBf16, total, axes=(0,))


# --- the operation ----------------------------------------------------------------------------------------------------------

def _order(S) -> tuple[tuple[int, object], ...]:
    world = int(S.WORLD)
    runs = tuple((int(n), tree(t, world)) for n, t in S.ORDER)
    if any(n < 1 for n, _ in runs) or sum(n for n, _ in runs) != int(S.N):
        raise ValueError(f"ORDER {S.ORDER!r}: runs of at least one element covering the N={S.N} elements")
    return runs


def _fused(S) -> tuple:
    f = S.FUSED
    if f is None or f == "residual":
        return (f,)
    if isinstance(f, tuple) and f and f[0] == "residual" and len(f) == 3:
        row, at = int(f[1]), int(f[2])
        if not (row % int(S.N) == 0 and 0 <= at < row // int(S.N)):
            raise ValueError(f"FUSED {f!r}: chunk AT of the ROW // N whole chunks of N={S.N}")
        return ("residual", row, at)
    if isinstance(f, tuple) and f and f[0] == "rmsnorm" and len(f) == 4:
        _geometry(int(S.N), int(f[1]))
        _eps_bits(f[2])
        return ("rmsnorm", int(f[1]), f[2], bool(f[3]))
    raise ValueError(f"FUSED={f!r}: None, 'residual', ('residual', ROW, AT) or ('rmsnorm', CLUSTER, EPS, FMA)")


def _signature(S):
    world, N = int(S.WORLD), int(S.N)
    _check(S, world)
    _order(S)
    fused = _fused(S)
    parts = ("parts", Array(world, Array(N, BF16)))
    if fused[0] is None:
        return (parts,), Array(N, BF16)
    if S.SHOT is None:
        raise ValueError(f"FUSED={S.FUSED!r}: only FlashInfer's kernels (SHOT 1 or 2) fuse the residual add")
    if fused[0] == "residual":
        return (parts, ("res", Array(fused[1] if len(fused) == 3 else N, BF16))), Array(N, BF16)
    if S.REDUCTION == "bf16":
        raise ValueError("FUSED rmsnorm: trtllm's fused kernel accumulates in f32 (REDUCTION='f32')")
    return (parts, ("res", Array(N, BF16)), ("w", Array(N, BF16))), Tuple(Array(N, BF16), Array(N, BF16))


def _sum(B, S, parts):
    """Each run of ORDER one `AllReduceElement_v1` per element."""
    world, N = int(S.WORLD), int(S.N)
    runs, outs, lo = _order(S), [], 0
    for n, t in runs:
        element = bind(AllReduceElement, WORLD=world, REDUCTION=S.REDUCTION, TREE=t, FTZ=bool(S.FTZ), SHOT=S.SHOT)
        cols = parts if len(runs) == 1 else array_of([parts[r][lo:lo + n] for r in range(world)])
        outs.append(B.batch(element, cols, axes=(1,)))
        lo += n
    return outs[0] if len(outs) == 1 else coll_concat(Array(N, BF16), outs)


def _body(B, S, parts, res=None, w=None):
    """The sum of ORDER's elements; fused, r = sum + res, and under rmsnorm the normed row of r."""
    fused = _fused(S)
    if fused[0] is None:
        return _sum(B, S, parts)
    plain = dict(WORLD=S.WORLD, N=S.N, REDUCTION=S.REDUCTION, ORDER=S.ORDER, FTZ=S.FTZ, SHOT=S.SHOT)
    if fused[0] == "residual" and len(fused) == 3:
        N, at = int(S.N), fused[2]
        return B.call(bind(AllReduce, **plain, FUSED="residual"), parts, res[at * N:(at + 1) * N])
    zero = _zero(B) if fused[0] == "rmsnorm" else None
    a = B.call(bind(AllReduce, **plain, FUSED=None), parts)
    r = _residual(B, S, a, res)
    if fused[0] == "residual":
        return r
    _, cluster, eps, fma = fused
    P = _word()
    lamport = S.REDUCTION == "lamport"
    rf = _batch(B, P.Bf16ToF32, r, axes=(0,))
    rs = _scale(B, int(S.N), cluster, eps, fma, S.SHOT == 2 if lamport else True, zero, r, None if lamport else rf)
    return tuple_of(_apply(B, S.SHOT if lamport else 1, zero, rf, w, rs), r)


AllReduce = CompositeDefinition("AllReduce", 1, ("WORLD", "N", "REDUCTION", "ORDER", "FTZ", "SHOT", "FUSED"), _signature, _body,
                                doc=_body.__doc__, conformance="exact-model-tested")


def _gather_signature(S):
    world, N = int(S.WORLD), int(S.N)
    if world < 2:
        raise ValueError(f"WORLD={world}: an all-gather needs at least two ranks")
    parts = ("parts", Array(world, Array(N, BF16)))
    if S.TAIL is None:
        return (parts,), Array(world * N, BF16)
    rows, width = (int(x) for x in S.TAIL)
    return (parts, ("tail", Array(rows, Array(width, BF16)))), Array(world * N + rows * width, BF16)


def _gather(B, S, parts, tail=None):
    """The ranks' rows in rank order as one row, then TAIL's rows: a copy, no gate."""
    t = _gather_signature(S)[1]
    return Coll(t, parts.refs if tail is None else concat([parts.refs, tail.refs]))


AllGather = CompositeDefinition("AllGather", 1, ("WORLD", "N", "TAIL"), _gather_signature, _gather, doc=_gather.__doc__,
                                conformance="exact-model-tested", register=False)


# --- the launch rule ----------------------------------------------------------------------------------------------------------

#: FlashInfer MNNVL's one-shot kernel up to this many bytes of M * N * WORLD
MNNVL_ONE_SHOT_BYTES = 64 * 1024 * 8 * 2
#: vLLM's fused trtllm call is one-shot up to M * N * 2 bytes (cc 10.3, 8 ranks)
TRTLLM_FUSED_ONE_SHOT_BYTES = 2 * 1024 * 1024
#: FlashInfer's standalone trtllm all-reduce is one-shot up to M * N * 2 bytes * WORLD * 2 (8 ranks)
TRTLLM_ONE_SHOT_BYTES = 42 * 1024 * 1024
#: one ``multimem.ld_reduce`` reduces one 16-byte vector; an owner's slice is whole vectors
MULTIMEM_BYTES = 16
#: NCCL 2.29.7 SIMPLE: a ring chunk of NCCL_BUFFSIZE / NCCL_STEPS * ALLREDUCE_CHUNKSTEPS bytes, a cell of 16 KiB of data
NCCL_RING_CHUNK_BYTES = (1 << 22) // 8 * 4
NCCL_CELL_BYTES = 16 * 1024
KERNELS = ("nccl_tree", "nccl_ring", "custom", "multimem", "mnnvl", "trtllm")


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def canonical(t):
    """A multimem tree with each add's operands ordered by their least rank (the switch's IEEE adds commute)."""
    if isinstance(t, int):
        return t
    a, b = canonical(t[0]), canonical(t[1])
    return (a, b) if min(leaves(a)) < min(leaves(b)) else (b, a)


def custom_stage(world: int, nbytes: int) -> int:
    """vLLM's custom all-reduce kernel (1- or 2-stage) for `nbytes` over a fully connected `world`."""
    if world == 2:
        return 1
    return 1 if (world <= 4 and nbytes < 512 * 1024) or (world <= 8 and nbytes < 256 * 1024) else 2


def _custom_runs(world: int, size: int, stage: int) -> list[tuple[int, int, object]]:
    """The 2-stage kernel's rank r owns packs r * part .. (r + 1) * part of the size / 8 packs, the last rank to the end, and
    sums each from its owner: owner, owner + 1, ... mod WORLD; the 1-stage kernel sums every element from rank 0."""
    if size % 8:
        raise ValueError(f"{size} elements: vLLM's custom all-reduce takes whole 16-byte packs")
    order = lambda s: chain(tuple((s + i) % world for i in range(world)))  # noqa: E731
    if stage == 1:
        return [(0, size, order(0))]
    part = size // 8 // world
    runs = [(8 * r * part, 8 * (r + 1) * part, order(r)) for r in range(world - 1) if part]
    return runs + [(8 * (world - 1) * part, size, order(world - 1))]


def _multimem_runs(world: int, size: int, trees) -> list[tuple[int, int, object]]:
    """torch's ``multimem_all_reduce_``: rank r reduces ``round_up(size, 16 * WORLD) / WORLD`` elements by its tree."""
    v = MULTIMEM_BYTES // 2
    if size % v:
        raise ValueError(f"{size} elements: torch's multimem all-reduce takes whole {v}-element vectors")
    if len(trees) != world:
        raise ValueError(f"trees: one per owner rank, {world}")
    per = _cdiv(size, MULTIMEM_BYTES * world) * MULTIMEM_BYTES
    return [(r * per, min((r + 1) * per, size), canonical(tree(trees[r], world))) for r in range(world) if r * per < size]


def _ring_parts(size: int, channels: int) -> list[tuple[int, int]]:
    """[(offset, count)] of each channel's part (NCCL 2.29.7 `scheduleCollTasksToPlan`)."""
    elt = 2
    per_ch = _cdiv(max(32 << 10, size * elt * 2) // channels, 16) * 16
    epc = NCCL_CELL_BYTES // elt
    cells = _cdiv(size * elt, NCCL_CELL_BYTES)
    cpc = min(cells, _cdiv(per_ch, 2 * NCCL_CELL_BYTES))
    lo = cells if channels == 1 else cpc
    mid, hi = (cells - lo) // cpc, (cells - lo) % cpc
    if channels < (1 if lo else 0) + mid + (1 if hi else 0):
        mid = channels - 2
        cpc = (cells - lo) // (mid + 1)
        hi = cpc + (cells - lo) % (mid + 1)
    if hi == 0 and mid != 0:
        hi, mid = cpc, mid - 1
    counts = [lo * epc] + [cpc * epc] * mid + ([hi * epc] if hi else [])
    counts[-1] -= cells * epc - size
    out, at = [], 0
    for n in counts:
        out.append((at, n))
        at += n
    return out


def _ring_runs(world: int, size: int, ring, channels: int) -> list[tuple[int, int, object]]:
    """In each channel's part, loops of WORLD chunks, chunk c finished by ring position c: the chain ring[c + 1], ..., ring[c]
    adding in turn (`all_reduce.h` `runRing`), each hop ``__hadd2``."""
    if sorted(ring) != list(range(world)):
        raise ValueError(f"ring {ring!r}: the ranks 0..{world - 1}, each once")
    full, vec = NCCL_RING_CHUNK_BYTES // 2, 8
    runs = []
    for off, n in _ring_parts(size, channels):
        e = 0
        while e < n:
            rem = n - e
            cc = full if rem >= world * full else _cdiv(_cdiv(rem, world), vec) * vec
            for c in range(world):
                a, b = off + e + c * cc, off + e + min((c + 1) * cc, rem)
                if b > a:
                    runs.append((a, b, nested(tuple(ring[(c - i) % world] for i in range(world)))))
            e += world * full
    return runs


def _window(runs, lo: int, hi: int) -> tuple[tuple[int, object], ...]:
    """The runs [(a, b, tree)] cut to elements lo..hi, as ORDER, equal neighbours merged."""
    out: list[list] = []
    for a, b, t in runs:
        a, b = max(a, lo), min(b, hi)
        if b <= a:
            continue
        if out and out[-1][1] == t:
            out[-1][0] += b - a
        else:
            out.append([b - a, t])
    return tuple((n, t) for n, t in out)


def launch(kernel: str, world: int, tokens: int, hidden: int, *, first: int = 0, rows: int | None = None, node: dict | None = None,
           fused: str | None = None, eps: float | None = None, sm_count: int | None = None) -> dict:
    """`AllReduce_v1`'s statics for the call over rows first..first + rows of a launch of `tokens` rows of `hidden` bf16 over
    `world` ranks on `kernel` (`KERNELS`). `node` holds what the node decides: ``chain`` (NCCL's tree, root first), ``ring`` and
    ``channels`` (NCCL's ring), ``trees`` (one multimem tree per owner) and ``ftz``, ``stage`` (vLLM's custom kernel, else by
    size), ``fma`` and, for trtllm's fused kernel, ``cluster``. ``fused`` ("residual" or "rmsnorm") is one row of FlashInfer's
    fused kernel: the norm reads ``eps`` and MNNVL's cluster ``sm_count``."""
    node = dict(node or {})
    rows = tokens - first if rows is None else rows
    if world < 2 or not 0 <= first < first + rows <= tokens:
        raise ValueError(f"world {world}, rows {first}..{first + rows} of {tokens}: at least two ranks, rows of the launch")
    if fused is not None and (kernel not in ("mnnvl", "trtllm") or rows != 1):
        raise ValueError(f"fused={fused!r}: one row of FlashInfer's fused kernel (mnnvl or trtllm)")
    size, lo, hi = tokens * hidden, first * hidden, (first + rows) * hidden
    statics = dict(WORLD=world, N=rows * hidden, FTZ=False, SHOT=None, FUSED=None)
    if kernel == "nccl_tree":
        runs = [(0, size, nested(tuple(node["chain"])))]
        statics.update(REDUCTION="bf16")
    elif kernel == "nccl_ring":
        runs = _ring_runs(world, size, tuple(node["ring"]), int(node["channels"]))
        statics.update(REDUCTION="bf16")
    elif kernel == "custom":
        runs = _custom_runs(world, size, int(node.get("stage") or custom_stage(world, size * 2)))
        statics.update(REDUCTION="f32")
    elif kernel == "multimem":
        runs = _multimem_runs(world, size, tuple(node["trees"]))
        statics.update(REDUCTION="f32", FTZ=bool(node["ftz"]))
    elif kernel == "mnnvl":
        runs = [(0, size, chain(tuple(range(world))))]
        statics.update(REDUCTION="lamport", FTZ=True, SHOT=1 if tokens * hidden * world * 2 <= MNNVL_ONE_SHOT_BYTES else 2)
    elif kernel == "trtllm":
        if world != 8:
            raise ValueError(f"world {world}: trtllm's one-shot sizes are stated at 8 ranks")
        one = tokens * hidden * 2 <= TRTLLM_FUSED_ONE_SHOT_BYTES if fused else tokens * hidden * 2 * world * 2 <= TRTLLM_ONE_SHOT_BYTES
        runs = [(0, size, chain(tuple(range(world))))]
        statics.update(REDUCTION="f32" if fused else "bf16", FTZ=True, SHOT=1 if one else 2)
    else:
        raise ValueError(f"kernel {kernel!r}: one of {KERNELS}")
    statics["ORDER"] = _window(runs, lo, hi)
    if fused == "rmsnorm":
        cluster = int(node["cluster"]) if kernel == "trtllm" else mnnvl_cluster(tokens, hidden, sm_count)
        statics["FUSED"] = ("rmsnorm", cluster, eps, bool(node["fma"]))
    elif fused is not None:
        statics["FUSED"] = fused
    return statics


def mnnvl_cluster(M: int, N: int, sm_count: int) -> int:
    """CLUSTER of FlashInfer's `adjustGridConfig(M, N, 8, useCluster=true)`, one load per thread, on `sm_count` SMs."""
    threads = _cdiv(N, 8)
    cluster = 8
    while threads % cluster and cluster > 1:
        cluster //= 2
    most, block = cluster, _cdiv(threads, cluster)
    while block < 128 and cluster >= 2:
        block, cluster = block * 2, cluster // 2
    while M * cluster > sm_count and cluster > 1 and block <= 512:
        block, cluster = block * 2, cluster // 2
    while cluster < most:
        cand = cluster * 2
        if _cdiv(threads, cand) < 64 or M * cand > sm_count:
            break
        cluster, block = cand, _cdiv(threads, cand)
    if block > 1024:
        raise ValueError(f"N={N}: past one load per thread")
    return cluster

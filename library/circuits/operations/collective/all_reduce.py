"""The all-reduce of world ranks' bf16 vectors (optionally fused with the residual add and RMS norm after it) and the all-gather.

    AllReduce_v1{world, width, reduction, order, flush_subnormals, shot, fusion}
        fusion None:                   (x: world x width bf16) -> width bf16
        fusion "residual":             (x, residual: width bf16) -> r
        fusion ("residual", row, at):  (x, residual: row bf16) -> r, the chunk at of width elements of a residual row read whole
        fusion ("rms_norm", cluster, eps, fma): (x, residual, weight: width bf16) -> (out, r)
    AllReduceElement_v1{world, reduction, tree, flush_subnormals, shot}   (x: world bf16) -> bf16
    AllGather_v1{world, width, tail}   (x: world x width bf16[, tail: tail rows]) -> world * width (+ tail) bf16, no gate

``reduction`` is what each add does: ``bf16`` rounds every sum to bf16 (NCCL's ``__hadd2``; FlashInfer's trtllm kernel without
fp32 accumulation), ``f32`` adds in f32 and rounds once (vLLM's custom kernel, the NVSwitch's multimem reduction, trtllm with
fp32 accumulation), ``lamport`` is FlashInfer's MNNVL sum (payloads with -0 written as +0, an f32 sum from +0 in rank order,
two_shot adding it to +0 once more). ``flush_subnormals``: every add flushes subnormals (FADD.FTZ). ``shot``: FlashInfer's
``one_shot`` or ``two_shot`` kernel, None for the others; under ``bf16`` and ``f32`` the one-shot writes each rank's -0 as +0.
``order``: runs ``((count, tree), ...)`` covering width, each element of a run reduced by its tree of adds over the ranks (an
int a rank, a pair one add of its two subtrees, left operand first). `launch` binds them from a GPU launch.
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

__all__ = ["AllGather", "AllReduce", "AllReduceElement", "REDUCTIONS", "ROUTINES", "SHOTS", "launch"]

BF16 = Array(16, BL.BIT)
REDUCTIONS = ("bf16", "f32", "lamport")
SHOTS = {"one_shot": 1, "two_shot": 2}
WARP = 32


# --- one element ----------------------------------------------------------------------------------------------------------

def leaves(t) -> list[int]:
    return [t] if isinstance(t, int) else leaves(t[0]) + leaves(t[1])


def tree(t, world: int):
    """``t`` as a tree of adds over ranks 0..world-1, each once."""
    def check(x):
        if isinstance(x, bool) or not isinstance(x, (int, tuple, list)) or (not isinstance(x, int) and len(x) != 2):
            raise ValueError(f"tree {t!r}: a node is a rank or a pair of nodes, not {x!r}")
        return x if isinstance(x, int) else (check(x[0]), check(x[1]))

    c = check(t)
    if sorted(leaves(c)) != list(range(world)):
        raise ValueError(f"tree {t!r}: its leaves are the ranks 0..{world - 1}, each once")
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
    if S.shot == 2:
        acc = list(acc[:31]) + [C.AND(acc[31], or_reduce(C, acc[23:31]))]
    return fp.f32_to_bf16(C, acc, W.BF16_NAN_F2FP)


def _tree_sum(C, S, col):
    """The adds of tree; a leaf as an add reads it (flushed under FTZ; one-shot: -0 as +0 too), each sum rounded to bf16 under
    ``bf16`` (F2FP's NaN), once at the end under ``f32``."""
    def leaf(x):
        return _sanitized(C, x) if S.shot == 1 else _flushed(C, x) if S.flush_subnormals else fp.bf16_to_f32(x)

    def add(a, b):
        s = fp.f32_add(C, a, b, nan_word=W.F32_NAN_PTX) if S.flush_subnormals or S.reduction == "f32" else fp.f32_add(C, a, b)
        return flush(C, s) if S.flush_subnormals else s

    def value(t):
        if isinstance(t, int):
            return leaf(col[t])
        s = add(value(t[0]), value(t[1]))
        return fp.bf16_to_f32(fp.f32_to_bf16(C, s, W.BF16_NAN_F2FP)) if S.reduction == "bf16" and t is not S.tree else s

    if S.reduction == "bf16" and not S.flush_subnormals and S.shot is None:
        def plain(t):
            return list(col[t]) if isinstance(t, int) else EW.bf16_add_f2fp(C, plain(t[0]), plain(t[1]))
        return plain(S.tree)
    return fp.f32_to_bf16(C, value(S.tree), W.BF16_NAN_F2FP)


def _shot(shot) -> int | None:
    if shot is not None and shot not in SHOTS:
        raise ValueError(f"shot={shot!r}: FlashInfer's {' or '.join(SHOTS)} kernel, or None")
    return None if shot is None else SHOTS[shot]


def _check(S, world: int) -> None:
    if S.reduction not in REDUCTIONS:
        raise ValueError(f"reduction={S.reduction!r}: one of {REDUCTIONS}")
    shot = _shot(S.shot)
    if S.reduction == "lamport" and (shot is None or not S.flush_subnormals):
        raise ValueError("reduction='lamport' is FlashInfer's MNNVL kernel: FTZ adds, one_shot or two_shot")
    if shot == 1 and not S.flush_subnormals:
        raise ValueError("shot='one_shot' writes -0 as +0 before FTZ adds: flush_subnormals")


def _element_signature(S):
    world = int(S.world)
    if world < 2:
        raise ValueError(f"world={world}: an all-reduce needs at least two ranks")
    _check(S, world)
    t = tree(S.tree, world)
    if S.reduction == "lamport" and t != chain(tuple(range(world))):
        raise ValueError(f"tree {S.tree!r}: FlashInfer's MNNVL sum adds the ranks in order, {chain(tuple(range(world)))}")
    return (("x", Array(world, BF16)),), BF16


def _element(S):
    S = SimpleNamespace(reduction=S.reduction, tree=tree(S.tree, int(S.world)), flush_subnormals=bool(S.flush_subnormals), shot=_shot(S.shot))

    def build(C, *col):
        return _lamport(C, S, col) if S.reduction == "lamport" else _tree_sum(C, S, col)
    return build


AllReduceElement = EW.specialized(
    "AllReduceElement", 1, ["world", "reduction", "tree", "flush_subnormals", "shot"], _element, _element_signature,
    doc="One element of the all-reduce: the bf16 words of world ranks reduced by tree's adds under reduction.")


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


def _residual(B, S, a, residual):
    """r = a + residual: ``__hadd`` after the MNNVL sum, FADD.FTZ rounded once after trtllm's."""
    P = _word()
    if S.reduction == "lamport":
        return _batch(B, P.Bf16AddF2fp, a, residual, axes=(0, 0))
    total = _batch(B, P.F32AddFtzV2, _batch(B, P.Bf16ToF32, a, axes=(0,)), _batch(B, P.Bf16ToF32, residual, axes=(0,)), axes=(0, 0))
    return _batch(B, P.F2fpBf16, total, axes=(0,))


# --- the operation ----------------------------------------------------------------------------------------------------------

def _order(S) -> tuple[tuple[int, object], ...]:
    world = int(S.world)
    runs = tuple((int(n), tree(t, world)) for n, t in S.order)
    if any(n < 1 for n, _ in runs) or sum(n for n, _ in runs) != int(S.width):
        raise ValueError(f"order {S.order!r}: runs of at least one element covering the width={S.width} elements")
    return runs


def _fused(S) -> tuple:
    f = S.fusion
    if f is None or f == "residual":
        return (f,)
    if isinstance(f, tuple) and f and f[0] == "residual" and len(f) == 3:
        row, at = int(f[1]), int(f[2])
        if not (row % int(S.width) == 0 and 0 <= at < row // int(S.width)):
            raise ValueError(f"fusion {f!r}: chunk at of the row // width whole chunks of width={S.width}")
        return ("residual", row, at)
    if isinstance(f, tuple) and f and f[0] == "rms_norm" and len(f) == 4:
        _geometry(int(S.width), int(f[1]))
        _eps_bits(f[2])
        return ("rms_norm", int(f[1]), f[2], bool(f[3]))
    raise ValueError(f"fusion={f!r}: None, 'residual', ('residual', row, at) or ('rms_norm', cluster, eps, fma)")


def _signature(S):
    world, N = int(S.world), int(S.width)
    _check(S, world)
    _order(S)
    fused = _fused(S)
    x = ("x", Array(world, Array(N, BF16)))
    if fused[0] is None:
        return (x,), Array(N, BF16)
    if S.shot is None:
        raise ValueError(f"fusion={S.fusion!r}: only FlashInfer's kernels (a shot) fuse the residual add")
    if fused[0] == "residual":
        return (x, ("residual", Array(fused[1] if len(fused) == 3 else N, BF16))), Array(N, BF16)
    if S.reduction == "bf16":
        raise ValueError("fusion rms_norm: trtllm's fused kernel accumulates in f32 (reduction='f32')")
    return (x, ("residual", Array(N, BF16)), ("weight", Array(N, BF16))), Tuple(Array(N, BF16), Array(N, BF16))


def _sum(B, S, x):
    """Each run of order one `AllReduceElement_v1` per element."""
    world, N = int(S.world), int(S.width)
    runs, outs, lo = _order(S), [], 0
    for n, t in runs:
        element = bind(AllReduceElement, world=world, reduction=S.reduction, tree=t, flush_subnormals=bool(S.flush_subnormals), shot=S.shot)
        cols = x if len(runs) == 1 else array_of([x[r][lo:lo + n] for r in range(world)])
        outs.append(B.batch(element, cols, axes=(1,)))
        lo += n
    return outs[0] if len(outs) == 1 else coll_concat(Array(N, BF16), outs)


def _body(B, S, x, residual=None, weight=None):
    """The sum of order's elements; fused, r = sum + residual, and under rms_norm the normed row of r."""
    fused = _fused(S)
    if fused[0] is None:
        return _sum(B, S, x)
    plain = dict(world=S.world, width=S.width, reduction=S.reduction, order=S.order, flush_subnormals=S.flush_subnormals, shot=S.shot)
    if fused[0] == "residual" and len(fused) == 3:
        N, at = int(S.width), fused[2]
        return B.call(bind(AllReduce, **plain, fusion="residual"), x, residual[at * N:(at + 1) * N])
    zero = _zero(B) if fused[0] == "rms_norm" else None
    a = B.call(bind(AllReduce, **plain, fusion=None), x)
    r = _residual(B, S, a, residual)
    if fused[0] == "residual":
        return r
    _, cluster, eps, fma = fused
    P = _word()
    lamport = S.reduction == "lamport"
    rf = _batch(B, P.Bf16ToF32, r, axes=(0,))
    rs = _scale(B, int(S.width), cluster, eps, fma, _shot(S.shot) == 2 if lamport else True, zero, r, None if lamport else rf)
    return tuple_of(_apply(B, _shot(S.shot) if lamport else 1, zero, rf, weight, rs), r)


AllReduce = CompositeDefinition("AllReduce", 1, ("world", "width", "reduction", "order", "flush_subnormals", "shot", "fusion"), _signature, _body,
                                doc=_body.__doc__, conformance="exact-model-tested")


def _gather_signature(S):
    world, N = int(S.world), int(S.width)
    if world < 2:
        raise ValueError(f"world={world}: an all-gather needs at least two ranks")
    x = ("x", Array(world, Array(N, BF16)))
    if S.tail is None:
        return (x,), Array(world * N, BF16)
    rows, width = (int(v) for v in S.tail)
    return (x, ("tail", Array(rows, Array(width, BF16)))), Array(world * N + rows * width, BF16)


def _gather(B, S, x, tail=None):
    """The ranks' rows in rank order as one row, then the tail's rows: a copy, no gate."""
    t = _gather_signature(S)[1]
    return Coll(t, x.refs if tail is None else concat([x.refs, tail.refs]))


AllGather = CompositeDefinition("AllGather", 1, ("world", "width", "tail"), _gather_signature, _gather, doc=_gather.__doc__,
                                conformance="exact-model-tested", register=False)


# --- the launch rule ----------------------------------------------------------------------------------------------------------

#: FlashInfer MNNVL's one-shot kernel up to this many bytes of M * N * world
MNNVL_ONE_SHOT_BYTES = 64 * 1024 * 8 * 2
#: vLLM's fused trtllm call is one-shot up to M * N * 2 bytes (cc 10.3, 8 ranks)
TRTLLM_FUSED_ONE_SHOT_BYTES = 2 * 1024 * 1024
#: FlashInfer's standalone trtllm all-reduce is one-shot up to M * N * 2 bytes * world * 2 (8 ranks)
TRTLLM_ONE_SHOT_BYTES = 42 * 1024 * 1024
#: one ``multimem.ld_reduce`` reduces one 16-byte vector; an owner's slice is whole vectors
MULTIMEM_BYTES = 16
#: NCCL 2.29.7 SIMPLE: a ring chunk of NCCL_BUFFSIZE / NCCL_STEPS * ALLREDUCE_CHUNKSTEPS bytes, a cell of 16 KiB of data
NCCL_RING_CHUNK_BYTES = (1 << 22) // 8 * 4
NCCL_CELL_BYTES = 16 * 1024
ROUTINES = ("nccl_tree", "nccl_ring", "custom", "multimem", "mnnvl", "trtllm")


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
    sums each from its owner: owner, owner + 1, ... mod world; the 1-stage kernel sums every element from rank 0."""
    if size % 8:
        raise ValueError(f"{size} elements: vLLM's custom all-reduce takes whole 16-byte packs")
    order = lambda s: chain(tuple((s + i) % world for i in range(world)))  # noqa: E731
    if stage == 1:
        return [(0, size, order(0))]
    part = size // 8 // world
    runs = [(8 * r * part, 8 * (r + 1) * part, order(r)) for r in range(world - 1) if part]
    return runs + [(8 * (world - 1) * part, size, order(world - 1))]


def _multimem_runs(world: int, size: int, trees) -> list[tuple[int, int, object]]:
    """torch's ``multimem_all_reduce_``: rank r reduces ``round_up(size, 16 * world) / world`` elements by its tree."""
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
    """In each channel's part, loops of world chunks, chunk c finished by ring position c: the chain ring[c + 1], ..., ring[c]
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
    """The runs [(a, b, tree)] cut to elements lo..hi, as order, equal neighbours merged."""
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


def launch(routine: str, world: int, tokens: int, hidden: int, *, first: int = 0, rows: int | None = None, node: dict | None = None,
           fused: str | None = None, eps: float | None = None, sm_count: int | None = None) -> dict:
    """`AllReduce_v1`'s statics for the call over rows first..first + rows of a launch of `tokens` rows of `hidden` bf16 over
    `world` ranks by `routine` (`ROUTINES`). `node` holds what the node decides: ``chain`` (NCCL's tree, root first), ``ring`` and
    ``channels`` (NCCL's ring), ``trees`` (one multimem tree per owner) and ``flush_subnormals``, ``stage`` (vLLM's custom kernel, else by
    size), ``fma`` and, for trtllm's fused kernel, ``cluster``. ``fused`` ("residual" or "rms_norm") is one row of FlashInfer's
    fused kernel: the norm reads ``eps`` and MNNVL's cluster ``sm_count``."""
    node = dict(node or {})
    rows = tokens - first if rows is None else rows
    if world < 2 or not 0 <= first < first + rows <= tokens:
        raise ValueError(f"world {world}, rows {first}..{first + rows} of {tokens}: at least two ranks, rows of the launch")
    if fused is not None and (routine not in ("mnnvl", "trtllm") or rows != 1):
        raise ValueError(f"fused={fused!r}: one row of FlashInfer's fused kernel (mnnvl or trtllm)")
    size, lo, hi = tokens * hidden, first * hidden, (first + rows) * hidden
    statics = dict(world=world, width=rows * hidden, flush_subnormals=False, shot=None, fusion=None)
    if routine == "nccl_tree":
        runs = [(0, size, nested(tuple(node["chain"])))]
        statics.update(reduction="bf16")
    elif routine == "nccl_ring":
        runs = _ring_runs(world, size, tuple(node["ring"]), int(node["channels"]))
        statics.update(reduction="bf16")
    elif routine == "custom":
        runs = _custom_runs(world, size, int(node.get("stage") or custom_stage(world, size * 2)))
        statics.update(reduction="f32")
    elif routine == "multimem":
        runs = _multimem_runs(world, size, tuple(node["trees"]))
        statics.update(reduction="f32", flush_subnormals=bool(node["flush_subnormals"]))
    elif routine == "mnnvl":
        runs = [(0, size, chain(tuple(range(world))))]
        statics.update(reduction="lamport", flush_subnormals=True, shot="one_shot" if tokens * hidden * world * 2 <= MNNVL_ONE_SHOT_BYTES else "two_shot")
    elif routine == "trtllm":
        if world != 8:
            raise ValueError(f"world {world}: trtllm's one-shot sizes are stated at 8 ranks")
        one = tokens * hidden * 2 <= TRTLLM_FUSED_ONE_SHOT_BYTES if fused else tokens * hidden * 2 * world * 2 <= TRTLLM_ONE_SHOT_BYTES
        runs = [(0, size, chain(tuple(range(world))))]
        statics.update(reduction="f32" if fused else "bf16", flush_subnormals=True, shot="one_shot" if one else "two_shot")
    else:
        raise ValueError(f"routine {routine!r}: one of {ROUTINES}")
    statics["order"] = _window(runs, lo, hi)
    if fused == "rms_norm":
        cluster = int(node["cluster"]) if routine == "trtllm" else mnnvl_cluster(tokens, hidden, sm_count)
        statics["fusion"] = ("rms_norm", cluster, eps, bool(node["fma"]))
    elif fused is not None:
        statics["fusion"] = fused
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

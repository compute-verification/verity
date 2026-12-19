"""`all_reduce.AllReduce`'s reference on bf16 words in numpy (uint16 arrays), and the fused norm's on the word primitives."""
from __future__ import annotations

import numpy as np
from verity.circuits.ops.fp32 import Bf16MulBf16, F32AddFtzV2, F32FmaFtzV2, F32MulFtzV2
from verity.circuits.ops.mufu import MufuRcpFtz, RsqrtApprox
from verity.circuits.ops.prims import Bf16ToF32, F2fpBf16

NAN_F2FP = 0x7FFF
SHOTS = {None: None, "one_shot": 1, "two_shot": 2}


def widen(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16(x: np.ndarray) -> np.ndarray:
    """RN to bf16, every NaN F2FP's 0x7FFF."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(np.isnan(x), np.uint16(NAN_F2FP), r)


def flush(x: np.ndarray) -> np.ndarray:
    """A subnormal f32 flushed to its signed zero."""
    u = np.asarray(x, np.float32).view(np.uint32)
    return np.where((u & 0x7F800000) == 0, u & 0x80000000, u).astype(np.uint32).view(np.float32)


def _add(a, b, ftz: bool):
    with np.errstate(all="ignore"):
        return flush(flush(a) + flush(b)) if ftz else np.float32(a) + np.float32(b)


def element(col: np.ndarray, reduction: str, tree, ftz: bool, shot) -> np.ndarray:
    """`AllReduceElement_v1` on a [WORLD, ...] array of bf16 words, every trailing position alike."""
    col, shot = np.asarray(col, np.uint16), SHOTS[shot]
    if reduction == "lamport" or shot == 1:
        col = np.where(col == 0x8000, np.uint16(0), col)
    if reduction == "lamport":
        acc = np.zeros(col.shape[1:], np.float32)
        for x in col:
            acc = _add(acc, widen(x), True)
        if shot == 2:
            acc = _add(np.zeros_like(acc), acc, True)
        return bf16(acc)

    def value(t):
        if isinstance(t, int):
            return widen(col[t])
        s = _add(value(t[0]), value(t[1]), ftz)
        return widen(bf16(s)) if reduction == "bf16" and t is not tree else s

    return bf16(value(tree))


def all_reduce(parts: np.ndarray, reduction: str, order, ftz: bool = False, shot=None) -> np.ndarray:
    """``AllReduce_v1{FUSED=None}`` on bf16 words: parts [WORLD, N] -> [N]."""
    parts = np.asarray(parts, np.uint16)
    out, lo = [], 0
    for n, t in order:
        out.append(element(parts[:, lo:lo + n], reduction, t, ftz, shot))
        lo += n
    return np.concatenate(out)


def residual(a: np.ndarray, res: np.ndarray, reduction: str) -> np.ndarray:
    """r = a + res: ``__hadd`` after the MNNVL sum, FADD.FTZ rounded once after trtllm's."""
    with np.errstate(all="ignore"):
        return bf16(widen(a) + widen(res)) if reduction == "lamport" else bf16(_add(widen(a), widen(res), True))


def rmsnorm(r: np.ndarray, w: np.ndarray, reduction: str, shot: int, cluster: int, eps: float, fma: bool) -> np.ndarray:
    """The fused kernel's normed row of r (one token), on the word primitives' evaluators."""
    N, shot = len(r), SHOTS[shot]
    warps = N // (8 * cluster) // 32
    lamport = reduction == "lamport"
    rf = [Bf16ToF32.evaluate(int(x)) for x in r]
    if (shot == 2) if lamport else True:
        step = lambda acc, j: F32FmaFtzV2.evaluate(rf[j], rf[j], acc)  # noqa: E731
    else:
        sq = [Bf16ToF32.evaluate(Bf16MulBf16.evaluate(int(x), int(x))) for x in r]
        step = lambda acc, j: F32AddFtzV2.evaluate(acc, sq[j])  # noqa: E731
    add = F32AddFtzV2.evaluate

    def butterfly(v):
        m = 16
        while m:
            v = [add(v[j], v[j + m]) for j in range(m)]
            m //= 2
        return v[0]

    sums = []
    for b in range(cluster):
        ws = []
        for k in range(warps):
            lanes = []
            for lane in range(32):
                j0, acc = b * (N // cluster) + 8 * (k * 32 + lane), 0
                for i in range(8):
                    acc = step(acc, j0 + i)
                lanes.append(acc)
            ws.append(butterfly(lanes))
        sums.append(butterfly(ws + [0] * (32 - warps)))
    total = sums[0]
    if cluster > 1:
        total = 0
        for s in sums:
            total = add(total, s)
    rcp = MufuRcpFtz.evaluate(int(np.float32(N).view(np.uint32)))
    e = int(np.float32(eps).view(np.uint32))
    arg = F32FmaFtzV2.evaluate(total, rcp, e) if fma else add(F32MulFtzV2.evaluate(total, rcp), e)
    rs = RsqrtApprox.evaluate(arg)
    mul = F32MulFtzV2.evaluate
    out = []
    for x, wi in zip(rf, w):
        g = add(0, Bf16ToF32.evaluate(int(wi)))
        out.append(F2fpBf16.evaluate(mul(mul(x, rs), g) if (shot if lamport else 1) == 1 else mul(mul(g, x), rs)))
    return np.array(out, np.uint16)


def all_gather(parts: np.ndarray, tail: np.ndarray | None = None) -> np.ndarray:
    """``AllGather_v1``: the ranks' rows in rank order, then the tail's."""
    flat = np.asarray(parts, np.uint16).reshape(-1)
    return flat if tail is None else np.concatenate([flat, np.asarray(tail, np.uint16).reshape(-1)])

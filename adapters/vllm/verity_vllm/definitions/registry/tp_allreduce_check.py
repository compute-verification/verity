"""numpy models of the all-reduces `tp_allreduce` states, over many tokens at once: GLM-5.3's TP8 ones on sm_90 and NCCL's tree:

* `mnnvl_rows`: FlashInfer's MNNVL all-reduce (one- or two-shot) of (WORLD, ..., N) bf16 words;
* `mnnvl_norm_rows`: its fused residual add + RMSNorm, (WORLD, M, N) partials with (M, N) residuals and an N weight;
* `custom_rows`: vLLM's custom all-reduce (1- or 2-stage) of (WORLD, SIZE) bf16 words;
* `multimem_rows`: torch's multimem all-reduce of (WORLD, SIZE) bf16 words at an owner's tree each;
* `nccl_tree_rows`: NCCL's intra-node tree all-reduce of (WORLD, ...) bf16 words down a chain, `hadd_bf16` per add;
* `trtllm_rows`, `trtllm_norm_rows`: FlashInfer's trtllm all-reduce and its fused residual add + RMSNorm (a node without
  multicast);
* `nccl_ring_rows`: NCCL's intra-node ring all-reduce of (WORLD, SIZE) bf16 words.

Written from the kernels (FlashInfer 0.6.18 `trtllm_mnnvl_allreduce.cuh` and `trtllm_allreduce_fusion.cuh`, vLLM d9105ea80
`csrc/custom_all_reduce.cuh`, torch 2.13
`CUDASymmetricMemoryOps.cu`, NCCL 2.29.7 `all_reduce.h` and `reduce_kernel.h`), not from the Definitions, so that a test comparing
the two compares two statements of the kernels. NaN payloads never reach an output: every output is F2FP's bf16 or ``__hadd2``'s,
whose NaN is 0x7FFF.
"""
from __future__ import annotations

import numpy as np

from verity_vllm.definitions.numerics import derived_rows as DR
from verity_vllm.definitions.registry import tp_allreduce as T
from verity_vllm.definitions.registry import tp_allreduce_nodes as TN
from verity_vllm.definitions.registry import tp_allreduce_ring as TR

U32 = np.uint32


def _widen(x: np.ndarray) -> np.ndarray:
    return DR.bf16_to_f32_words(x)


def _sanitize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.uint16)
    return np.where(x == 0x8000, np.uint16(0), x)


def mnnvl_sum(parts: np.ndarray, shot: int) -> np.ndarray:
    """f32 words of the MNNVL sum (before F2FP): +0, then ranks ascending, FADD.FTZ; two-shot once more onto +0."""
    zero = np.zeros(parts.shape[1:], U32)
    acc = zero
    for r in range(parts.shape[0]):
        acc = DR.add_ftz(acc, _widen(_sanitize(parts[r])))
    return DR.add_ftz(zero, acc) if shot == 2 else acc


def mnnvl_rows(parts: np.ndarray, shot: int) -> np.ndarray:
    return DR.f2fp_bf16(mnnvl_sum(np.asarray(parts, np.uint16), shot))


def _butterfly0(v: np.ndarray) -> np.ndarray:
    """Lane 0 of the xor butterfly over the last axis (32 lanes)."""
    m = T.WARP // 2
    while m:
        v = DR.add_ftz(v[..., :m], v[..., m:2 * m])
        m //= 2
    return v[..., 0]


def mnnvl_norm_rows(parts: np.ndarray, res: np.ndarray, w: np.ndarray, shot: int, cluster: int, eps: float,
                    fma: bool) -> tuple[np.ndarray, np.ndarray]:
    """(normed, residual') bf16 words (M, N) of `trtllm_allreduce_fusion(kARResidualRMSNorm)` on the MNNVL backend."""
    parts, res = np.asarray(parts, np.uint16), np.asarray(res, np.uint16)
    a = mnnvl_rows(parts, shot)
    r = DR.f2fp_bf16(DR.add_rn(_widen(a), _widen(res)))
    return mnnvl_norm_of(r, w, shot, cluster, eps, fma)[0], r


def mnnvl_norm_of(r: np.ndarray, w: np.ndarray, shot: int, cluster: int, eps: float, fma: bool, *,
                  fma_square: bool | None = None, order: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(normed bf16 words (M, N), the scale rs's f32 words (M,)) of `RmsNormMnnvl_v1` on the residual rows ``r``: the norm half
    of `mnnvl_norm_rows`, its scale `RmsNormMnnvlSumSq_v1`'s. `fma_square` (each square an FFMA, else ``bf16(r * r)`` added) and
    `order` (1: ``(r * rs) * g``, 2: ``(g * r) * rs``) default to MNNVL's at `shot`."""
    r, w = np.asarray(r, np.uint16), np.asarray(w, np.uint16)
    M, N = r.shape
    block = N // (8 * cluster)
    rf = _widen(r)
    fma_square = shot == 2 if fma_square is None else fma_square
    order = shot if order is None else order
    if not fma_square:
        sq = _widen(DR.f2fp_bf16(DR.mul_rn(rf, rf))).reshape(M, cluster, block, 8)
        acc = np.zeros(sq.shape[:-1], U32)
        for i in range(8):
            acc = DR.add_ftz(acc, sq[..., i])
    else:
        v = rf.reshape(M, cluster, block, 8)
        acc = np.zeros(v.shape[:-1], U32)
        for i in range(8):
            acc = DR.fma_ftz(v[..., i], v[..., i], acc)
    warps = block // T.WARP
    warp_sums = _butterfly0(acc.reshape(M, cluster, warps, T.WARP))
    padded = np.concatenate([warp_sums, np.zeros((M, cluster, T.WARP - warps), U32)], axis=-1)
    sums = _butterfly0(padded)
    total = sums[:, 0]
    if cluster > 1:
        total = np.zeros(M, U32)
        for b in range(cluster):
            total = DR.add_ftz(total, sums[:, b])
    rcp = DR.mufu_rcp_ftz(np.array([np.float32(N)]).view(U32))[0]
    e = U32(T.eps_bits(eps))
    arg = DR.fma_ftz(total, rcp, e) if fma else DR.add_ftz(DR.mul_ftz(total, rcp), e)
    rs = DR.rsqrt_approx(arg)
    g = DR.add_ftz(np.zeros(N, U32), _widen(w))[None, :]
    y = DR.mul_ftz(DR.mul_ftz(rf, rs[:, None]), g) if order == 1 else DR.mul_ftz(DR.mul_ftz(g, rf), rs[:, None])
    return DR.f2fp_bf16(y), rs


def trtllm_rows(parts: np.ndarray, shot: int, fp32_acc: bool = False) -> np.ndarray:
    """FlashInfer's trtllm all-reduce (`allreduce_sum`) of (WORLD, ...) bf16 words: rank 0's words, then each next rank's added
    by ``vec_add`` (FADD.FTZ of the two widened words), rounded to bf16 after each add, or once at the end under `fp32_acc`;
    the Lamport one-shot (`shot` 1) reads each -0 as +0 (``remove_neg_zero``)."""
    parts = np.asarray(parts, np.uint16)
    xs = [_sanitize(p) if shot == 1 else p for p in parts]
    acc = _widen(xs[0])
    for x in xs[1:]:
        acc = DR.add_ftz(acc, _widen(x))
        if not fp32_acc:
            acc = _widen(DR.f2fp_bf16(acc))
    return DR.f2fp_bf16(acc)


def trtllm_norm_rows(parts: np.ndarray, res: np.ndarray, w: np.ndarray, shot: int, cluster: int, eps: float,
                     fma: bool) -> tuple[np.ndarray, np.ndarray]:
    """(normed, residual') bf16 words (M, N) of `allreduce_fusion(kARResidualRMSNorm, fp32_acc)` on the trtllm backend
    (`trtllm_allreduce_fusion.cuh` `FusedOp`, `rms_norm`): the residual added by ``vec_add`` (FADD.FTZ), each square an FFMA
    into a sum from +0, and ``(r * rs) * (0 + w)``."""
    parts, res = np.asarray(parts, np.uint16), np.asarray(res, np.uint16)
    r = DR.f2fp_bf16(DR.add_ftz(_widen(trtllm_rows(parts, shot, True)), _widen(res)))
    return mnnvl_norm_of(r, w, shot, cluster, eps, fma, fma_square=True, order=1)[0], r


def custom_rows(parts: np.ndarray, stage: int) -> np.ndarray:
    """vLLM's custom all-reduce of (WORLD, SIZE) bf16 words: IEEE f32 from each element's owner rank, F2FP."""
    parts = np.asarray(parts, np.uint16)
    W, size = parts.shape
    out = np.empty(size, np.uint16)
    for lo, hi, owner in T.custom_owners(W, size, stage):
        order = T.custom_order(W, owner)
        acc = _widen(parts[order[0], lo:hi])
        for r in order[1:]:
            acc = DR.add_rn(acc, _widen(parts[r, lo:hi]))
        out[lo:hi] = DR.f2fp_bf16(acc)
    return out


def tree_sum(cols: np.ndarray, tree, ftz: bool) -> np.ndarray:
    """f32 words of `tree`'s adds over the (WORLD, ...) bf16 words `cols`."""
    add = DR.add_ftz if ftz else DR.add_rn
    if isinstance(tree, int):
        return _widen(cols[tree])
    return add(tree_sum(cols, tree[0], ftz), tree_sum(cols, tree[1], ftz))


def multimem_rows(parts: np.ndarray, trees, ftz: bool) -> np.ndarray:
    """torch's multimem all-reduce of (WORLD, SIZE) bf16 words: each owner's slice (`multimem_owners`) the f32 adds of its tree,
    RN to bf16."""
    parts = np.asarray(parts, np.uint16)
    W, size = parts.shape
    trees = TN.multimem_trees(trees, W)
    out = np.empty(size, np.uint16)
    for lo, hi, owner in T.multimem_owners(W, size):
        out[lo:hi] = DR.f2fp_bf16(tree_sum(parts[:, lo:hi], trees[owner], ftz))
    return out


def _bf16_value(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def hadd_bf16(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``__hadd2`` on bf16 words: the sum rounded once to bf16, nearest-even, subnormals kept, past the largest finite word
    infinity, every NaN 0x7FFF. The f64 sum of two bf16 values rounds to the same bf16 as the exact one (53 >= 2 * 8 + 2), and
    scaling by a power of two is exact, so ``rint`` at bf16's spacing near the sum is the one rounding."""
    s = _bf16_value(a) + _bf16_value(b)
    with np.errstate(all="ignore"):
        finite = np.isfinite(s) & (s != 0)
        _m, e = np.frexp(np.where(finite, s, 1.0))
        q = np.ldexp(1.0, np.maximum(e - 1, -126) - 7)
        r = np.where(finite, np.rint(s / q) * q, s)
        r = np.where(np.abs(r) >= 2.0 ** 128, np.copysign(np.inf, r), r)
    out = (r.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    return np.where(np.isnan(s), np.uint16(0x7FFF), out)


def nccl_tree_rows(parts: np.ndarray, chain) -> np.ndarray:
    """NCCL's tree all-reduce of (WORLD, ...) bf16 words down `chain` (root first): the leaf's words, then each rank up the chain
    adds its own input to what its child sent (`runTreeSplit`'s ``directRecvReduceDirectSend``, the root's
    ``directRecvReduceCopyDirectSend``), `FuncSum<__nv_bfloat16>` being ``__hadd2``."""
    parts = np.asarray(parts, np.uint16)
    acc = parts[chain[-1]]
    for r in reversed(tuple(chain)[:-1]):
        acc = hadd_bf16(parts[r], acc)
    return acc


def nccl_ring_rows(parts: np.ndarray, ring, channels: int) -> np.ndarray:
    """NCCL's ring all-reduce of (WORLD, SIZE) bf16 words: each element's chunk summed along the ring from the position after the
    one finishing it (`runRing`: a send, then ``directRecvReduceDirectSend`` at each next position, ``__hadd2`` per hop)."""
    parts = np.asarray(parts, np.uint16)
    W, size = parts.shape
    out = np.empty(size, np.uint16)
    for lo, hi, c in TR.nccl_ring_runs(W, size, channels):
        acc = parts[ring[(c + 1) % W], lo:hi]
        for i in range(2, W + 1):
            acc = hadd_bf16(parts[ring[(c + i) % W], lo:hi], acc)
        out[lo:hi] = acc
    return out

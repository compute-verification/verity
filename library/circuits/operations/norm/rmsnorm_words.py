"""vLLM's RMSNorm kernels on words.

    RMSNormTriton_v1{N, EPS}      (x, w) -> N. The Triton kernel: ``out_j = bf16((inv x_j) w_j)``,
                                  ``inv = div.full(1, sqrt.approx.ftz(fma(rcp(N), sum, EPS)))``; the sum of squares in chunks of
                                  1024 columns, 128 threads of 8 columns each (x1 x1, then FFMAs of x0, x2..x7), a warp's
                                  xor-butterfly 16, 8, 4, 2, 1, the block's ``(w0 + w2) + (w1 + w3)``, chunks added in order
                                  from +0
    RMSNormTriton_v5{N, EPS}      the same function, of each warp's butterfly only the adds lane 0 reads
    RMSNormFusedCuda_v2{N, EPS}   (x, res, w) -> (out, res'). CUDA's generic `fused_add_rms_norm_kernel`: ``res' = bf16(x +
                                  res)``; thread t of min(N, 1024) squares elements t, t + block, ...; `cub::BlockReduce`'s
                                  sum; ``s = rsqrtf(sum / N + EPS)``; ``out_j = bf16((res'_j s) w_j)``
    RMSNormFusedCuda_v1{N, EPS}   the same with the width-8 kernel's sum at one vector a thread: N / 8 threads, each the
                                  squares of its 8 elements added in adjacent pairs, the pairs left to right
    RMSNormFusedCudaVector8_v1{N, EPS, BLOCK}
                                  the width-8 kernel at a launch of BLOCK threads: thread t adds the sums of vectors t,
                                  t + BLOCK, ... left to right
    RMSNormCudaVector8_v1{N, EPS, BLOCK}
                                  (x, w) -> N. `rms_norm_kernel`'s width-8 path: thread t squares the elements of vectors t,
                                  t + BLOCK, ... in one chain of FMAs; the same reduce, scale and product

The first three are the kernels a batch-invariant launch runs.
"""
from __future__ import annotations

from verity.circuits.ops.fp32 import Bf16AddF2fp, F32Add, F32Div, F32Fma, F32Mul
from verity.circuits.ops.mufu import DivFullRcp, DivFullScaleA, MufuSqrtFtz, RsqrtApprox
from verity.circuits.ops.prims import ZERO32, Bf16ToF32, F2fpBf16
from verity.circuits.refs import Coll, tuple_of
from verity.circuits.types import Array, Tuple

from operations.math.words import BF16, f32c
from operations.unregistered import composite

__all__ = ["FUSED_BLOCK", "RMSNormCudaVector8", "RMSNormFusedCuda", "RMSNormFusedCudaV1", "RMSNormFusedCudaVector8V1",
           "RMSNormTriton", "RMSNormTritonV5"]

#: the fused kernel's block under a batch-invariant launch
FUSED_BLOCK = 1024
_MASKS = (16, 8, 4, 2, 1)


def _butterfly(B, lanes: list[Coll]) -> Coll:
    """Lane 0 after the rounds ``v[i] = v[i] + v[i ^ m]``, every lane's add made."""
    for m in _MASKS:
        lanes = [B.call(F32Add, v, lanes[i ^ m]) for i, v in enumerate(lanes)]
    return lanes[0]


def _butterfly_lane0(B, lanes: list[Coll]) -> Coll:
    """The same value from the adds lane 0 reads: in each round, the lanes an xor of the later masks reaches."""
    cur = dict(enumerate(lanes))
    for k, m in enumerate(_MASKS):
        reads = {0}
        for later in _MASKS[k + 1:]:
            reads |= {i ^ later for i in reads}
        cur = {i: B.call(F32Add, cur[i], cur[i ^ m]) for i in sorted(reads)}
    return cur[0]


def _triton(B, S, x, w, butterfly) -> Coll:
    N = S.N
    xf = B.batch(Bf16ToF32, x, axes=(0,))
    chunks = []
    for c0 in range(0, N, 1024):
        warps = []
        for warp in range(4):
            lanes = []
            for lane in range(32):
                base = c0 + 8 * (32 * warp + lane)
                if base >= N:
                    lanes.append(B.call(ZERO32))
                    continue
                acc = B.call(F32Mul, xf[base + 1], xf[base + 1])
                for j in (0, 2, 3, 4, 5, 6, 7):
                    acc = B.call(F32Fma, xf[base + j], xf[base + j], acc)
                lanes.append(acc)
            warps.append(butterfly(B, lanes))
        chunks.append(B.call(F32Add, B.call(F32Add, warps[0], warps[2]), B.call(F32Add, warps[1], warps[3])))
    total = B.call(ZERO32)
    for chunk in chunks:
        total = B.call(F32Add, total, chunk)
    rcp_n = B.call(DivFullRcp, B.call(f32c(float(N))))
    rms = B.call(MufuSqrtFtz, B.call(F32Fma, rcp_n, total, B.call(f32c(S.EPS))))
    inv = B.call(F32Mul, B.call(DivFullScaleA, B.call(f32c(1.0)), rms), B.call(DivFullRcp, rms))
    wf = B.batch(Bf16ToF32, w, axes=(0,))
    y = B.batch(F32Mul, B.batch(F32Mul, inv, xf, axes=(None, 0)), wf, axes=(0, 0))
    return B.batch(F2fpBf16, y, axes=(0,))


def _signature(S):
    return (("x", Array(S.N, BF16)), ("w", Array(S.N, BF16))), Array(S.N, BF16)


@composite("RMSNormTriton", 1, ["N", "EPS"], _signature, conformance="exact-model-tested")
def RMSNormTriton(B, S, x, w):
    return _triton(B, S, x, w, _butterfly)


@composite("RMSNormTriton", 5, ["N", "EPS"], _signature, conformance="exact-model-tested")
def RMSNormTritonV5(B, S, x, w):
    return _triton(B, S, x, w, _butterfly_lane0)


def _block_reduce(B, partials: list[Coll]) -> Coll:
    """`cub::BlockReduce`'s sum as thread 0 holds it: per warp, lane i adds lane i + offset where that lane exists, at offsets
    1, 2, 4, 8, 16; then the warps' sums in order from warp 0."""
    warps = []
    for w0 in range(0, len(partials), 32):
        lanes = dict(enumerate(partials[w0:w0 + 32]))
        for offset in (1, 2, 4, 8, 16):
            lanes = {i: B.call(F32Add, v, lanes[i + offset]) if i + offset in lanes else v
                     for i, v in lanes.items() if i % (2 * offset) == 0}
        warps.append(lanes[0])
    total = warps[0]
    for warp in warps[1:]:
        total = B.call(F32Add, total, warp)
    return total


def _scale(B, S, partials: list[Coll]) -> Coll:
    mean = B.call(F32Div, _block_reduce(B, partials), B.call(f32c(float(S.N))))
    return B.call(RsqrtApprox, B.call(F32Add, mean, B.call(f32c(S.EPS))))


def _scaled(B, xf: Coll, scale: Coll, w: Coll) -> Coll:
    wf = B.batch(Bf16ToF32, w, axes=(0,))
    y = B.batch(F32Mul, B.batch(F32Mul, xf, scale, axes=(0, None)), wf, axes=(0, 0))
    return B.batch(F2fpBf16, y, axes=(0,))


def _fused_signature(S):
    return (("x", Array(S.N, BF16)), ("res", Array(S.N, BF16)), ("w", Array(S.N, BF16))), Tuple(Array(S.N, BF16), Array(S.N, BF16))


@composite("RMSNormFusedCuda", 2, ["N", "EPS"], _fused_signature, conformance="exact-model-tested")
def RMSNormFusedCuda(B, S, x, res, w):
    N = S.N
    r = B.batch(Bf16AddF2fp, x, res, axes=(0, 0))
    rf = B.batch(Bf16ToF32, r, axes=(0,))
    threads = min(N, FUSED_BLOCK)
    partials = []
    for t in range(threads):
        acc = B.call(F32Mul, rf[t], rf[t])
        for j in range(t + threads, N, threads):
            acc = B.call(F32Fma, rf[j], rf[j], acc)
        partials.append(acc)
    return tuple_of(_scaled(B, rf, _scale(B, S, partials), w), r)


def _vector_squares(B, rf: Coll, vector: int, pairs_first: bool) -> Coll:
    """The squares of a vector's 8 elements: adjacent pairs added, then the four pairs left to right. ``pairs_first`` is
    the order of the nodes, which the id fixes: all four pairs before the adds that join them, or each pair as it is joined."""
    pairs = (B.call(F32Add, B.call(F32Mul, rf[j], rf[j]), B.call(F32Mul, rf[j + 1], rf[j + 1]))
             for j in range(8 * vector, 8 * vector + 8, 2))
    if pairs_first:
        pairs = iter(list(pairs))
    acc = next(pairs)
    for pair in pairs:
        acc = B.call(F32Add, acc, pair)
    return acc


def _fused_vector(B, S, x, res, block: int, pairs_first: bool):
    """(res', res' in f32, the kernel's scale) at a launch of ``block`` threads."""
    r = B.batch(Bf16AddF2fp, x, res, axes=(0, 0))
    rf = B.batch(Bf16ToF32, r, axes=(0,))
    vectors = S.N // 8
    partials = []
    for t in range(min(block, vectors)):
        acc = None
        for v in range(t, vectors, block):
            part = _vector_squares(B, rf, v, pairs_first)
            acc = part if acc is None else B.call(F32Add, acc, part)
        partials.append(acc)
    return r, rf, _scale(B, S, partials)


@composite("RMSNormFusedCuda", 1, ["N", "EPS"], _fused_signature, conformance="superseded: by RMSNormFusedCuda_v2")
def RMSNormFusedCudaV1(B, S, x, res, w):
    r, rf, scale = _fused_vector(B, S, x, res, S.N // 8, False)
    return tuple_of(_scaled(B, rf, scale, w), r)


def _launch(S, fused: bool) -> int:
    N, block = int(S.N), int(S.BLOCK)
    if N < 8 or N % 8:
        raise ValueError(f"N must be a positive multiple of 8, not {N}")
    most = min(N if fused else N // 8, 1024)
    if not 1 <= block <= most:
        raise ValueError(f"BLOCK={block} is outside 1..{most} for N={N}")
    return block


@composite("RMSNormFusedCudaVector8", 1, ["N", "EPS", "BLOCK"], _fused_signature, conformance="exact-model-tested")
def RMSNormFusedCudaVector8V1(B, S, x, res, w):
    r, _, scale = _fused_vector(B, S, x, res, _launch(S, True), True)
    # res' is widened a second time: the id fixes the Definition's nodes
    return tuple_of(_scaled(B, B.batch(Bf16ToF32, r, axes=(0,)), scale, w), r)


@composite("RMSNormCudaVector8", 1, ["N", "EPS", "BLOCK"],
           lambda S: ((("x", Array(S.N, BF16)), ("w", Array(S.N, BF16))), Array(S.N, BF16)), conformance="exact-model-tested")
def RMSNormCudaVector8(B, S, x, w):
    block, vectors = _launch(S, False), S.N // 8
    partials = []
    for t in range(block):
        xf = [B.call(Bf16ToF32, x[8 * v + j]) for v in range(t, vectors, block) for j in range(8)]
        acc = B.call(F32Mul, xf[0], xf[0])
        for z in xf[1:]:
            acc = B.call(F32Fma, z, z, acc)
        partials.append(acc)
    scale = _scale(B, S, partials)
    return _scaled(B, B.batch(Bf16ToF32, x, axes=(0,)), scale, w)

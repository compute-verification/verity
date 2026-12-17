"""numpy models of the torch 2.13 CUDA kernels behind vLLM's random sampling (`registry.torch_sampler`, `registry.rejection_sampler`), on f32 words (uint32):

* ``softmax_rows``: ``logits.softmax(dim=-1, dtype=torch.float32)`` on f32 rows longer than 2048 (`cunn_SoftMaxForward`).
* ``exponential_rows``: ``t.exponential_()`` on f32, from a CUDA generator's (seed, offset).
* ``uniform_rows``: ``torch.rand(n)`` / ``t.uniform_()`` on f32, likewise.
* ``offset_after``: a CUDA generator's Philox offset after one of those two distribution calls.
* ``uniform_double_rows``, ``offset_after_double``: ``t.uniform_()`` on float64 and the offset after it.
* ``recovered_tokens``, ``accept_random``: vLLM V1's `sample_recovered_tokens_kernel` and `rejection_random_sample_kernel`.
* ``argmax_rows``: ``torch.argmax(dim=-1)`` on f32 rows (the first index of the maximum, a NaN the maximum).

They are written from the kernels' source, independently of the gates. Every NaN they return is the GPU's 0x7FFFFFFF. The
libdevice and MUFU pieces are the repository's: `torch_kernels`' f32 operations, `derived_rows.fma_rn` and `mufu_ex2_ftz`, and
`sparse_mla_split_twins.mufu_lg2_words`.
"""
from __future__ import annotations

import numpy as np

from verity_vllm.definitions.numerics import torch_kernels as TK
from verity_vllm.definitions.numerics.derived_rows import fma_rn, mufu_ex2_ftz
from verity_vllm.definitions.numerics.sparse_mla_split_twins import mufu_lg2_words

U32, U64 = np.uint32, np.uint64
#: ``std::numeric_limits<float>::lowest()``, the max's start
LOWEST = 0xFF7FFFFF
THREADS, ILP = 1024, 4
LN2 = 0x3F317218
ONE_MINUS_HALF_EPS = 0x3F7FFFFF
HALF_EPS = 0x33800000


def expf(x) -> np.ndarray:
    """CUDA's accurate ``expf`` (`NvExpf_v2`), vectorised: t = fma(x, 0x3BBB989D, 0.5); s = cvt.sat(t) (NaN and -0 to +0);
    L = 1 + floor(252 s) (the low byte of fma.rm(s, 252, 12582913)), j = L - 127; f = fma(x, 0x3FB8AA3B, -j);
    f = fma(x, 0x32A57060, f); MUFU.EX2.ftz(f) * 2^j (mul.rn)."""
    x = np.asarray(x, U32)
    t = TK.as_f32(fma_rn(x, U32(0x3BBB989D), U32(0x3F000000))).astype(np.float64)
    s = np.where(np.isnan(t) | (t <= 0), 0.0, np.minimum(t, 1.0))
    L = 1 + np.floor(s * 252.0).astype(np.int64)
    negj = TK.as_u32((127 - L).astype(np.float32))
    f = fma_rn(x, U32(0x3FB8AA3B), negj)
    f = fma_rn(x, U32(0x32A57060), f)
    return TK.mul(mufu_ex2_ftz(f), (L << 23).astype(U32))


# --- softmax ---------------------------------------------------------------------------------------------------------------------

def ilp_order(V: int) -> np.ndarray:
    """`ilpReduce`'s visiting order on a 16-byte aligned row of V elements: (1024, n) row indices, thread t's in the order it
    folds them, -1 where it has none. Thread t takes the 4-vectors t, t + 1024, ... (elements 4v .. 4v + 3 in order) while
    4v < V - last, last = V mod 4096, then the tail elements V - last + t, + 1024, ...."""
    t = np.arange(THREADS)
    last = V % (ILP * THREADS)
    cols = [t * ILP + k * ILP * THREADS + j for k in range((V - last) // (ILP * THREADS)) for j in range(ILP)]
    for m in range(-(-last // THREADS)):
        o = V - last + t + m * THREADS
        cols.append(np.where(o < V, o, -1))
    return np.stack(cols, 1)


def block_reduce(v: np.ndarray, op) -> np.ndarray:
    """`cuda_utils::BlockReduce` at thread 0 over (R, 1024): each warp's shfl_down tree (offsets 16 .. 1, lane 0's value), then
    warp 0's tree over the 32 warp results."""
    R = v.shape[0]
    return TK.warp_reduce(TK.warp_reduce(v.reshape(R, THREADS // 32, 32), op), op)


def softmax_rows(x) -> np.ndarray:
    """``torch.softmax(x, -1, dtype=torch.float32)`` on 16-byte aligned f32 rows (R, V) that `cunn_SoftMaxForward<ILP=4>` runs
    with one block of 1024 threads a row (`torch_sampler.SoftmaxF32Row_v1` says for which V):

    1. Max: each thread's ``fmaxf`` from -FLT_MAX over its elements in `ilp_order`; `block_reduce` with ``a < b ? b : a``.
    2. Sum: each thread's ``sum + expf(x - max)`` from +0 in the same order; `block_reduce` with ``+``.
    3. Each output ``expf(x - max) / sum`` (div.rn)."""
    x = np.atleast_2d(np.asarray(x, U32))
    R, V = x.shape
    order = ilp_order(V)
    valid = order >= 0
    idx = np.where(valid, order, 0)
    m = np.full((R, THREADS), LOWEST, U32)
    for c in range(order.shape[1]):
        m = np.where(valid[:, c], TK.fmaxf(m, x[:, idx[:, c]]), m)
    mx = block_reduce(m, TK.max_combine)
    e = expf(TK.add(x, TK.neg(mx)[:, None]))
    s = np.zeros((R, THREADS), U32)
    for c in range(order.shape[1]):
        s = np.where(valid[:, c], TK.add(s, e[:, idx[:, c]]), s)
    return TK.div(e, block_reduce(s, TK.add)[:, None])


# --- Philox (curand) and the distribution kernels --------------------------------------------------------------------------------

M0, M1, W0, W1 = 0xD2511F53, 0xCD9E8D57, 0x9E3779B9, 0xBB67AE85
BLOCK = 256           # block_size_bound
UNROLL = 4            # sizeof(float4) / sizeof(float)


def philox4x32_10(c0, c1, c2, c3, k0, k1):
    """curand's ``curand_Philox4x32_10``: ten rounds (hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0) of the products M0 c0 and M1 c2,
    the key bumped by (W0, W1) between rounds. Words as uint64 arrays below 2^32."""
    m = U64(0xFFFFFFFF)
    c0, c1, c2, c3 = (np.asarray(c, U64) & m for c in (c0, c1, c2, c3))
    k0, k1 = U64(k0) & m, U64(k1) & m
    for _ in range(10):
        p0, p1 = U64(M0) * c0, U64(M1) * c2
        c0, c1, c2, c3 = (p1 >> U64(32)) ^ c1 ^ k0, p1 & m, (p0 >> U64(32)) ^ c3 ^ k1, p0 & m
        k0, k1 = (k0 + U64(W0)) & m, (k1 + U64(W1)) & m
    return c0, c1, c2, c3


def launch(numel: int, sms: int, threads_per_sm: int) -> tuple[int, int]:
    """`calc_execution_policy`: (grid, counter_offset). grid = min(sms (threads_per_sm // 256), ceil(numel / 256)) blocks of
    256; counter_offset = 4 ceil(numel / (256 grid 4))."""
    grid = min(sms * (threads_per_sm // BLOCK), -(-numel // BLOCK))
    return grid, ((numel - 1) // (BLOCK * grid * UNROLL) + 1) * UNROLL


def offset_after(offset: int, numel: int, sms: int, threads_per_sm: int) -> int:
    """The generator's ``philox_offset_per_thread`` after one `distribution_nullary_kernel` call on numel elements:
    ``philox_cuda_state(counter_offset)`` returns the old offset and adds counter_offset (a multiple of 4). numel = 0 launches
    nothing and leaves it."""
    return offset if numel == 0 else offset + launch(numel, sms, threads_per_sm)[1]


def curand_words(seed: int, offset: int, numel: int, sms: int, threads_per_sm: int) -> np.ndarray:
    """The u32 curand word each output element li of `distribution_elementwise_grid_stride_kernel` reads. With T = 256 grid
    threads (`launch`), thread idx = li mod T, j = li div T: call k = j div 4 of ``curand_uniform4``, component j mod 4.
    ``curand_init(seed, idx, offset)`` sets the counter (offset/4 + k as 64 bits, idx as 64 bits) and the key (seed lo, seed
    hi); call k returns Philox of that counter."""
    if offset % 4:
        raise ValueError("torch keeps the Philox offset a multiple of 4")
    T = BLOCK * launch(numel, sms, threads_per_sm)[0]
    li = np.arange(numel, dtype=np.int64)
    idx, j = li % T, li // T
    ctr = U64(offset // 4) + (j // UNROLL).astype(U64)
    out = philox4x32_10(ctr & U64(0xFFFFFFFF), ctr >> U64(32), idx.astype(U64), U64(0), seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF)
    return np.stack(out, 0)[j % UNROLL, np.arange(numel)].astype(U32)


def curand_uniform(w) -> np.ndarray:
    """``_curand_uniform``: RN(float(w) 2^-32 + 2^-33) as f32 words, in (0, 1]. float(w) is cvt.rn.f32.u32; the product is
    exact and the sum exact in double, so this is the FMA's one rounding."""
    wf = np.asarray(w, U32).astype(np.float32).astype(np.float64)
    return TK.as_u32((wf * 2.0 ** -32 + 2.0 ** -33).astype(np.float32))


def rand_words(w) -> np.ndarray:
    """`uniform_`'s value on [0, 1) from its curand word: u, and +0 where u is 1."""
    u = curand_uniform(w)
    return np.where(u == U32(0x3F800000), U32(0), u)


def exponential_words(w) -> np.ndarray:
    """`exponential_`'s value at lambda 1 from its curand word: -log, log = -2^-24 where u >= 1 - 2^-24, else ``__logf(u)`` =
    ``lg2.approx.f32(u) * LN2`` (mul.rn)."""
    u = curand_uniform(w)
    log = np.where(u >= U32(ONE_MINUS_HALF_EPS), U32(HALF_EPS | 0x80000000), TK.mul(mufu_lg2_words(u), U32(LN2)))
    return TK.neg(log)


def uniform_rows(seed: int, offset: int, numel: int, sms: int, threads_per_sm: int) -> np.ndarray:
    """``torch.rand(numel)`` / ``t.uniform_()`` on numel f32 elements from generator state (seed, offset)."""
    return rand_words(curand_words(seed, offset, numel, sms, threads_per_sm))


def exponential_rows(seed: int, offset: int, numel: int, sms: int, threads_per_sm: int) -> np.ndarray:
    """``t.exponential_()`` on numel f32 elements from generator state (seed, offset)."""
    return exponential_words(curand_words(seed, offset, numel, sms, threads_per_sm))


DOUBLE_UNROLL = 2     # curand4_engine_calls / 2: ``curand_uniform2_double`` gives two doubles a call


def offset_after_double(offset: int, numel: int, sms: int, threads_per_sm: int) -> int:
    """The generator's offset after `uniform_` on numel float64 elements: counter_offset = 4 ceil(numel / (256 grid 2))."""
    grid = launch(numel, sms, threads_per_sm)[0]
    return offset if numel == 0 else offset + ((numel - 1) // (BLOCK * grid * DOUBLE_UNROLL) + 1) * UNROLL


def uniform_double_words(x, y) -> np.ndarray:
    """``_curand_uniform_double_hq(x, y)`` then `uniform_`'s ``value == to ? from : value``, as f64 words (uint64): z = x ^ (y <<
    21), 53 bits, RN(z 2^-53 + 2^-54), and +0 where that is 1."""
    z = np.asarray(x, U64) ^ (np.asarray(y, U64) << U64(21))
    u = z.astype(np.float64) * 2.0 ** -53 + 2.0 ** -54
    return np.where(u == 1.0, 0.0, u).view(U64)


def uniform_double_rows(seed: int, offset: int, numel: int, sms: int, threads_per_sm: int) -> np.ndarray:
    """`uniform_` on numel float64 elements from generator state (seed, offset): element li of thread idx = li mod T, j = li div
    T, is component j mod 2 of its call j div 2 of ``curand_uniform2_double``, Philox words (0, 1) or (2, 3) of that call."""
    if offset % 4:
        raise ValueError("torch keeps the Philox offset a multiple of 4")
    T = BLOCK * launch(numel, sms, threads_per_sm)[0]
    li = np.arange(numel, dtype=np.int64)
    idx, j = li % T, li // T
    ctr = U64(offset // 4) + (j // DOUBLE_UNROLL).astype(U64)
    out = np.stack(philox4x32_10(ctr & U64(0xFFFFFFFF), ctr >> U64(32), idx.astype(U64), U64(0), seed & 0xFFFFFFFF,
                                 (seed >> 32) & 0xFFFFFFFF), 0)
    ii = (j % DOUBLE_UNROLL) * 2
    return uniform_double_words(out[ii, li], out[ii + 1, li])


# --- vLLM V1's rejection sampler ------------------------------------------------------------------------------------------------

def recovered_tokens(p, inv_q, d) -> np.ndarray:
    """`sample_recovered_tokens_kernel` (NO_DRAFT_PROBS) on rows of target probabilities p and their request's 1 / q, f32 words
    [R, V], with each row's draft d: the first index of the maximum of p inv_q, p zeroed at d (mul.rn); a NaN first, as
    `argmax_rows`, which is where the kernel's own reduction order would decide instead."""
    p, inv_q = np.atleast_2d(np.asarray(p, U32)), np.atleast_2d(np.asarray(inv_q, U32))
    hit = np.arange(p.shape[1])[None, :] == np.asarray(d, np.int64).reshape(-1, 1)
    return argmax_rows(TK.mul(np.where(hit, U32(0), p), inv_q))


def accept_random(p, u, d, recovered, bonus: int) -> np.ndarray:
    """`rejection_random_sample_kernel` (NO_DRAFT_PROBS) on one request of K drafts: p its f32 rows [K, V], u its f64 words, d
    its drafts and ``recovered`` their recovered tokens. Draft j is taken while every earlier one was and ``d_j >= 0`` and
    ``float64(p[j, d_j]) >= u_j``; the first one not taken gives its recovered token and ends the row; with none rejected slot K
    holds the bonus; the rest -1."""
    p = np.atleast_2d(np.asarray(p, U32))
    uf = np.asarray(u, U64).view(np.float64)
    out = np.full(len(d) + 1, -1, np.int64)
    for j, dj in enumerate(int(x) for x in d):
        target = float(TK.as_f32(p[j, [dj]])[0]) if 0 <= dj < p.shape[1] else 0.0
        if dj >= 0 and target >= uf[j]:
            out[j] = dj
            continue
        out[j] = int(recovered[j])
        return out
    out[len(d)] = bonus
    return out


# --- argmax --------------------------------------------------------------------------------------------------------------------

def argmax_rows(x) -> np.ndarray:
    """``torch.argmax(x, dim=-1)`` on f32 rows: the first index of a NaN if the row has one, else the first index of the
    maximum (+0 and -0 tie)."""
    xf = TK.as_f32(np.atleast_2d(np.asarray(x, U32)))
    nan = np.isnan(xf)
    return np.where(nan.any(1), nan.argmax(1), np.argmax(np.where(nan, -np.inf, xf), 1)).astype(np.int64)

"""`random`'s functions on words (numpy uint32 / uint64), from torch's and curand's source, independent of the gates."""
from __future__ import annotations

import numpy as np

KEY_A, KEY_B = 0x9E3779B9, 0xBB67AE85
ROUND_A, ROUND_B = 0xD2511F53, 0xCD9E8D57
F32_ONE, F64_ONE = 0x3F800000, 0x3FF0000000000000
ONE_MINUS_HALF_EPS, HALF_EPS, TWO_POW_M33, LN2 = 0x3F7FFFFF, 0x33800000, 0x2F000000, 0x3F317218
#: ``tl.rand``'s scale (2^23 - 1) 2^-54 and vLLM's floor on it, the same f32 word
TL_RAND_SCALE = TL_RAND_MIN = 0x2FFFFFFF
U32, U64 = np.uint32, np.uint64
M32 = 0xFFFFFFFF


def philox(c0, c1, c2, c3, k0, k1):
    """Philox4x32-10's four words, as uint64 arrays below 2^32."""
    m = U64(M32)
    c0, c1, c2, c3 = (np.asarray(c, U64) & m for c in (c0, c1, c2, c3))
    k0, k1 = U64(k0) & m, U64(k1) & m
    for _ in range(10):
        p0, p1 = U64(ROUND_A) * c0, U64(ROUND_B) * c2
        c0, c1, c2, c3 = (p1 >> U64(32)) ^ c1 ^ k0, p1 & m, (p0 >> U64(32)) ^ c3 ^ k1, p0 & m
        k0, k1 = (k0 + U64(KEY_A)) & m, (k1 + U64(KEY_B)) & m
    return c0, c1, c2, c3


def launch(count: int, multiprocessors: int, threads_per_multiprocessor: int, unroll: int = 4) -> tuple[int, int]:
    """(T, the offset's step)."""
    T = 256 * min(multiprocessors * (threads_per_multiprocessor // 256), -(-count // 256))
    return T, 4 * ((count - 1) // (unroll * T) + 1)


def offset(offset: int, count: int, distribution: str, multiprocessors: int, threads_per_multiprocessor: int) -> int:
    unroll = 2 if distribution == "uniform_double" else 4
    return (offset + launch(count, multiprocessors, threads_per_multiprocessor, unroll)[1]) % (1 << 64)


def _words(seed: int, offset: int, count: int, multiprocessors: int, threads_per_multiprocessor: int, unroll: int):
    T = launch(count, multiprocessors, threads_per_multiprocessor, unroll)[0]
    li = np.arange(count, dtype=np.int64)
    idx, j = li % T, li // T
    ctr = (U64(offset >> 2) + (j // unroll).astype(U64))
    out = np.stack(philox(ctr & U64(M32), ctr >> U64(32), idx.astype(U64), U64(0), seed & M32, (seed >> 32) & M32), 0)
    return out, j % unroll, li


def _f32(x) -> np.ndarray:
    return np.asarray(x, U32).view(np.float32)


def _u32(x) -> np.ndarray:
    return np.asarray(x, np.float32).view(U32)


def uniform_nonzero(w) -> np.ndarray:
    """RN(f32(w) 2^-32 + 2^-33), in (0, 1]: the product exact, the sum exact in double, so one rounding."""
    return _u32((np.asarray(w, U32).astype(np.float32).astype(np.float64) * 2.0 ** -32 + 2.0 ** -33).astype(np.float32))


def uniform(w) -> np.ndarray:
    u = uniform_nonzero(w)
    return np.where(u == U32(F32_ONE), U32(0), u)


def exponential(w) -> np.ndarray:
    """-log, log = -2^-24 where u >= 1 - 2^-24, else RN(lg2.approx(u) LN2)."""
    from op_circuits.numerics.sparse_mla_split_twins import mufu_lg2_words

    u = uniform_nonzero(w)
    with np.errstate(all="ignore"):
        log = _u32(_f32(mufu_lg2_words(u)) * np.float32(_f32(LN2)))
    log = np.where(u >= U32(ONE_MINUS_HALF_EPS), U32(HALF_EPS | 0x80000000), log)
    return log ^ U32(0x80000000)


def uniform_double(low, high) -> np.ndarray:
    z = np.asarray(low, U64) ^ (np.asarray(high, U64) << U64(21))
    u = z.astype(np.float64) * 2.0 ** -53 + 2.0 ** -54
    return np.where(u == 1.0, 0.0, u).view(U64)


def philox_row(seed: int, offset: int, count: int, distribution: str, multiprocessors: int,
               threads_per_multiprocessor: int) -> np.ndarray:
    """`Philox_v1`'s values: element li of thread li mod T is component (li div T) mod unroll of its call (li div T) div
    unroll."""
    if distribution == "uniform_double":
        out, c, li = _words(seed, offset, count, multiprocessors, threads_per_multiprocessor, 2)
        return uniform_double(out[2 * c, li], out[2 * c + 1, li])
    out, c, li = _words(seed, offset, count, multiprocessors, threads_per_multiprocessor, 4)
    return {"uniform": uniform, "uniform_nonzero": uniform_nonzero, "exponential": exponential}[distribution](out[c, li].astype(U32))


def stream_key(seed: int, position: int) -> int:
    """``tl.randint(seed, position)``."""
    return int(philox(position & M32, position >> 32 & M32, 0, 0, seed & M32, seed >> 32 & M32)[0])


def tl_rand(w: int) -> int:
    x = w - (1 << 32) if w >> 31 else w
    x = -x - 1 if x < 0 else x
    from op_circuits.registry.sampling import mul_ftz

    u = mul_ftz(int(_u32(np.float32(x))), TL_RAND_SCALE)
    return TL_RAND_MIN if _f32(u) < _f32(TL_RAND_MIN) else u


def lane(key: int, lane: int, distribution: str = "gumbel") -> int:
    """`PhiloxLane_v1`'s f32 word: ``-logf(-log1pf(-u))``, u = tl.rand(key, lane), libdevice's FTZ logs."""
    from op_circuits.registry.sampling import nv_log1pf_gpu, nv_logf_gpu

    u = tl_rand(stream_key(key, lane))
    return nv_logf_gpu(nv_log1pf_gpu(u ^ 0x80000000) ^ 0x80000000) ^ 0x80000000

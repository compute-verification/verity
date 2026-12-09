"""Independent CPU model of the two dense-MHA prefill kernels a B300 runs for GLM-5.3, written from their SASS and PTX apart from
the Definitions (`registry.ragged_mha_trtllm`, `registry.masked_mha_fa4`): ``cpp/blackwell_mha_model.cpp``, built and loaded here.

* :func:`trt_rows` -- the TRT-LLM-gen context kernels' rows (`trtllm_ragged_attention_deepseek`), each over keys 0..nvis-1;
* :func:`fa4_rows` -- FA4's `sm100_hd256_2cta_fmha_forward` rows, each over its visible keys;
* :func:`trt_lse` and :func:`fa4_lse` -- the lse each kernel writes, from the rows' (m, l).
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
from verity.circuits.ops.fp32 import F32FmaFtzV2, f32_fma_bits, f32_mul_bits

from verity_vllm.definitions.numerics import _jit
from verity_vllm.definitions.registry import sparse_mla as M
from verity_vllm.definitions.registry.sparse_mla_split import mufu_lg2_bits

HERE = Path(__file__).resolve().parent
CPP_SRC = HERE / "cpp" / "blackwell_mha_model.cpp"
SOURCES = (CPP_SRC, HERE / "cpp" / "fa2_model.cpp", HERE / "cpp" / "tc_model.cpp")
LIB = _jit.lib_path("libblackwell_mha_model.so")
LOG2E, LN2, NEG_INF = 0x3FB8AA3B, 0x3F317218, 0xFF800000

_lib = None


def build(force: bool = False) -> Path:
    return _jit.atomic_build(LIB, SOURCES, lambda out: _jit.cxx_compile(out, CPP_SRC, cwd=CPP_SRC.parent), force=force)


def lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        _lib = _jit.load(build, SOURCES)
        _jit.declare(_lib, "trt_rows", [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p, ctypes.c_float]
                     + [ctypes.c_void_p] * 4)
        _jit.declare(_lib, "fa4_rows", [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 2 + [ctypes.c_float]
                     + [ctypes.c_void_p] * 3)
    return _lib


def _scale_log2(scale: float) -> float:
    return float(np.uint32(M.scale_log2_bits(scale)).view(np.float32))


def _words(*a):
    return [np.ascontiguousarray(x, np.uint16) for x in a]


def trt_rows(q, k, v, nvis, scale: float, tables) -> tuple[np.ndarray, np.ndarray]:
    """q [n, D], k [L, D], v [L, DV] bf16 words, row i over keys [0, nvis[i]); ``tables`` `fa2_model.MufuTables`: out [n, DV]
    bf16 words and the stats [n, 2] f32 the kernel stores, (m * scale_log2 * ln2, l)."""
    q, k, v = _words(q, k, v)
    nv = np.ascontiguousarray(nvis, np.int32)
    out = np.zeros((q.shape[0], v.shape[1]), np.uint16)
    st = np.zeros((q.shape[0], 2), np.float32)
    lib().trt_rows(q.ctypes.data, k.ctypes.data, v.ctypes.data, q.shape[1], v.shape[1], q.shape[0], nv.ctypes.data,
                   _scale_log2(scale), tables.ex2.ctypes.data, tables.rcp.ctypes.data, out.ctypes.data, st.ctypes.data)
    return out, st


def fa4_rows(q, k, v, keys: list[np.ndarray], scale: float, tables) -> tuple[np.ndarray, np.ndarray]:
    """q [n, D], k [L, D], v [L, DV] bf16 words, row i over its visible keys ``keys[i]`` (ascending, < L): out [n, DV] bf16 words
    and each row's (m, l) [n, 2] f32."""
    q, k, v = _words(q, k, v)
    ptr = np.zeros(len(keys) + 1, np.int64)
    ptr[1:] = np.cumsum([len(x) for x in keys])
    flat = np.ascontiguousarray(np.concatenate(keys) if keys else np.zeros(0), np.int32)
    out = np.zeros((q.shape[0], v.shape[1]), np.uint16)
    st = np.zeros((q.shape[0], 2), np.float32)
    lib().fa4_rows(q.ctypes.data, k.ctypes.data, v.ctypes.data, q.shape[1], v.shape[1], q.shape[0], ptr.ctypes.data,
                   flat.ctypes.data, _scale_log2(scale), tables.ex2.ctypes.data, out.ctypes.data, st.ctypes.data)
    return out, st


def trt_lse(stats: np.ndarray) -> np.ndarray:
    """The lse `ComputeLSEFromMD` writes from `trt_rows`' stats, FFMA.FTZ(log2e, m', lg2(l')), in log2 units (vLLM's
    `log2_lse_to_ln` multiplies it by f32 ln2); f32 words."""
    return np.array([F32FmaFtzV2.evaluate(LOG2E, int(m), mufu_lg2_bits(int(l)))
                     for m, l in np.asarray(stats, np.float32).view(np.uint32)], np.uint32)


def fa4_lse(stats: np.ndarray, scale: float) -> np.ndarray:
    """FA4's lse from `fa4_rows`' (m, l): fma(scale, m, lg2(l) * ln2), -inf at l zero or NaN; f32 words."""
    sb = int(np.float32(scale).view(np.uint32))
    out = []
    for m, l in np.asarray(stats, np.float32).view(np.uint32):
        m, l = int(m), int(l)
        bad = (l & 0x7FFFFFFF) == 0 or ((l >> 23) & 0xFF == 0xFF and l & 0x7FFFFF)
        out.append(NEG_INF if bad else f32_fma_bits(sb, m, f32_mul_bits(mufu_lg2_bits(l), LN2)))
    return np.array(out, np.uint32)


__all__ = ["fa4_lse", "fa4_rows", "trt_lse", "trt_rows"]

"""[GLM-5.3] FP8 conversions under one registered f32 scale, as GLM-5.3's sparse MLA runs them with the standard ``fp8`` KV cache
(FLASHINFER_MLA_SPARSE on a B300), vLLM d9105ea80 (line numbers at that commit):

    Fp8StaticQuantRow_v1{N}    (x: N bf16, scale: f32) -> N e4m3
        the decode query's quantisation before the FP8 decode attention: `_DecodeConcatQuantFP8` (static, per tensor,
        model_executor/layers/attention/mla_attention.py:1464-1494) called at :1013 with the layer's q_scale.  It is registered
        as ``mla_decode_concat_quant_fp8``, which the FP8 checkpoint's ``+quant_fp8`` (config/vllm.py:1435-1438) does not name,
        so under ``none`` `CustomOp` dispatches its `forward_native` compiled by Inductor (quantization/input_quant_fp8.py:
        181-228): Triton lowers `scale.reciprocal()` to ``div.full.f32``, so r = `F32Mul(DivFullScaleA(1, scale),
        DivFullRcp(scale))`, and element e is `F32ToE4m3Sat(F32Mul_v2(Bf16ToF32(x[e]), r))`.  torch's clamp to ±448 before
        the conversion propagates NaN, so it changes no word `cvt.rn.satfinite` does not, and a NaN is 0x7F
        (`ops.scaled_fp8_quant`, the CUDA forward, clamps with fminf/fmaxf and writes 0x7E instead).
    Fp8StaticQuantCudaRow_v1{N}    (x: N bf16, scale: f32) -> N e4m3
        the same quantisation by its CUDA forward, `_C.static_scaled_fp8_quant` under one scale
        (`scaled_fp8_quant_kernel_strided_group_shape`, csrc/libtorch_stable/quantization/w8a8/fp8/common.cu:10-76, and
        `scaled_fp8_conversion<true>`, csrc/quantization/w8a8/fp8/common.cuh:57-77), which an engine that compiles nothing
        runs, every custom op being enabled there: inv = `F32Div(1, scale)`, an IEEE division, and element e is
        `F32ToE4m3Sat(F32Fmaxf(-448, F32Fminf(F32Mul_v2(Bf16ToF32(x[e]), inv), 448)))`.  fminf drops a NaN, so a NaN is
        0x7E; at a scale whose two reciprocals are equal (the served 1.0) every other word is `Fp8StaticQuantRow_v1`'s.
    Fp8KvDequantRow_v1{N}      (cache: N e4m3, scale: f32) -> N bf16
        a context row read back for the sparse prefill's dense MHA: `gather_and_maybe_dequant_cache` under ``fp8``
        (csrc/libtorch_stable/cache_kernels.cu:1178-1248, called at model_executor/layers/attention/sparse_mla_attention.py:750
        with the layer's k_scale), each byte through `fp8::scaled_convert` (`scaled_vec_conversion<__nv_bfloat16, uint8_t>`,
        quantization/w8a8/fp8/nvidia/quant_utils.cuh:111-123): `F2fpBf16(F32Mul_v2(E4m3ToF32(b), scale))`, the value
        `fp8_ds_mla_upconvert`'s NoPE values have under one scale for the whole row.

The gather itself moves rows: context token i of a request is cache row ``block_table[req, p // B] * B + p % B`` at its position p
(B the block size), the read `DsaHistoryReads_v1` states by position.
"""
from __future__ import annotations

import numpy as np
from verity.circuits.defs import composite
from verity.circuits.evaluation import register_kernel
from verity.circuits.kernels import tc as K
from verity.circuits.ops.fp32 import F32Div, F32Mul, F32MulV2
from verity.circuits.ops.mufu import DivFullRcp, DivFullScaleA
from verity.circuits.ops.prims import Bf16ToF32, E4m3ToF32, F2fpBf16, F32ToE4m3Sat
from verity.circuits.ops.scalar import F32Fmaxf, F32Fminf
from verity.circuits.types import Array

from verity_vllm.definitions.evidence import entry
from verity_vllm.definitions.registry.b1 import f32c
from verity_vllm.definitions.registry.fp8 import E4M3
from verity_vllm.definitions.registry.prims import BF16, F32

_GLUE = entry("glm53_b300_glue_capture", (10, 3))
_QUANT_CONF = ("exact-model-tested; B300 (cc 10.3, 148 SMs; vLLM d9105ea80, the compiled forward_native): property "
               "glm53_b300_glue_capture (record {record}, {run_record}), every one of 73,728 bytes equal at each of five scales"
               ).format(record=_GLUE["record"], run_record=_GLUE["run_record"])
_DEQUANT_CONF = ("exact-model-tested; B300 (cc 10.3, 148 SMs; vLLM d9105ea80): property glm53_b300_glue_capture (record {record}, "
                 "{run_record}), every one of 152,064 words equal at each of five scales and the workspace past them untouched"
                 ).format(record=_GLUE["record"], run_record=_GLUE["run_record"])

_CUDA_CONF = ("model-untested: read from vLLM d9105ea80 csrc/libtorch_stable/quantization/w8a8/fp8/common.cu:10-76 and "
              "csrc/quantization/w8a8/fp8/common.cuh:57-77 (nvcc without fast-math); no capture holds the kernel to it")

#: GLM-5.3's rows: a decode query token's 8 heads (64 over TP 8) of 512 + 64 values; a cache row's 512 + 64 bytes
GLM53_QUERY_N = 8 * 576
GLM53_CACHE_N = 576
C1 = f32c(1.0)
C448, C_NEG448 = f32c(448.0), f32c(-448.0)      # quant_type_max_v<fp8_e4m3fn> as float, and its negative


def _refuse(S: dict) -> str | None:
    return f"N={S['N']} must be at least 1" if S.get("N") is not None and S["N"] < 1 else None


@composite("Fp8StaticQuantRow", 1, ["N"], lambda S: ((("x", Array(S.N, BF16)), ("scale", F32)), Array(S.N, E4M3)),
           conformance=_QUANT_CONF, refuse=_refuse)
def Fp8StaticQuantRow(B, S, x, scale):
    """r = `F32Mul(DivFullScaleA(1, scale), DivFullRcp(scale))`; element e: `F32ToE4m3Sat(F32Mul_v2(Bf16ToF32(x[e]), r))`."""
    r = B.call(F32Mul, B.call(DivFullScaleA, B.call(C1), scale), B.call(DivFullRcp, scale))
    return B.batch(F32ToE4m3Sat, B.batch(F32MulV2, B.batch(Bf16ToF32, x, axes=(0,)), r, axes=(0, None)), axes=(0,))


@composite("Fp8StaticQuantCudaRow", 1, ["N"], lambda S: ((("x", Array(S.N, BF16)), ("scale", F32)), Array(S.N, E4M3)),
           conformance=_CUDA_CONF, refuse=_refuse)
def Fp8StaticQuantCudaRow(B, S, x, scale):
    """inv = `F32Div(1, scale)`; element e: `F32ToE4m3Sat(F32Fmaxf(-448, F32Fminf(F32Mul_v2(Bf16ToF32(x[e]), inv), 448)))`."""
    inv = B.call(F32Div, B.call(C1), scale)
    y = B.batch(F32MulV2, B.batch(Bf16ToF32, x, axes=(0,)), inv, axes=(0, None))
    y = B.batch(F32Fmaxf, B.call(C_NEG448), B.batch(F32Fminf, y, B.call(C448), axes=(0, None)), axes=(None, 0))
    return B.batch(F32ToE4m3Sat, y, axes=(0,))


@composite("Fp8KvDequantRow", 1, ["N"], lambda S: ((("cache", Array(S.N, E4M3)), ("scale", F32)), Array(S.N, BF16)),
           conformance=_DEQUANT_CONF, refuse=_refuse)
def Fp8KvDequantRow(B, S, cache, scale):
    """Element e: `F2fpBf16(F32Mul_v2(E4m3ToF32(cache[e]), scale))`."""
    return B.batch(F2fpBf16, B.batch(F32MulV2, B.batch(E4m3ToF32, cache, axes=(0,)), scale, axes=(0, None)), axes=(0,))


FP8_STATIC_COMPOSITES = [Fp8StaticQuantRow, Fp8StaticQuantCudaRow, Fp8KvDequantRow]


# ---- the same functions over numpy rows ---------------------------------------------------------------------------------------

def e4m3_sat_words(u: np.ndarray) -> np.ndarray:
    """`F32ToE4m3Sat` on every f32 word of `u` (each distinct word once)."""
    from verity.circuits.silicon.cast import f32_to_e4m3_sat_word

    u = np.asarray(u, dtype=np.uint32)
    vals, inv = np.unique(u, return_inverse=True)
    return np.array([f32_to_e4m3_sat_word(int(v)) for v in vals], dtype=np.uint8)[inv].reshape(u.shape)


def reciprocal_words(scale: np.ndarray) -> np.ndarray:
    """``div.full.f32`` of 1 by each f32 word of `scale`: `F32Mul(DivFullScaleA(1, s), DivFullRcp(s))`."""
    one = 0x3F800000
    return np.vectorize(lambda w: F32Mul.evaluate(DivFullScaleA.evaluate(one, int(w)), DivFullRcp.evaluate(int(w))),
                        otypes=[np.uint32])(np.asarray(scale, dtype=np.uint32))


def quant_rows(x, scale, **_statics):
    """`Fp8StaticQuantRow_v1` on rows: x (..., N) uint16, scale one f32 word (or one per row) -> (..., N) uint8.  numpy's f32
    multiply is IEEE RN with subnormals; a NaN product's payload is dropped by the conversion's 0x7F."""
    x = np.asarray(x, dtype=np.uint16)
    s = np.asarray(scale, dtype=np.uint32).reshape(np.shape(scale) + (1,) * (x.ndim - np.ndim(scale)))
    with np.errstate(all="ignore"):
        r = reciprocal_words(s).view(np.float32)
        y = (K.bf16_to_f32_batch(x)[0].view(np.float32) * r).astype(np.float32)
    return e4m3_sat_words(y.view(np.uint32)), None


def quant_cuda_rows(x, scale, **_statics):
    """`Fp8StaticQuantCudaRow_v1` on rows: x (..., N) uint16, scale one f32 word (or one per row) -> (..., N) uint8.  numpy's f32
    division and multiply are IEEE RN, and its fmin and fmax drop a NaN as fminf and fmaxf do."""
    x = np.asarray(x, dtype=np.uint16)
    s = np.asarray(scale, dtype=np.uint32).reshape(np.shape(scale) + (1,) * (x.ndim - np.ndim(scale)))
    with np.errstate(all="ignore"):
        inv = (np.float32(1.0) / s.view(np.float32)).astype(np.float32)
        y = (K.bf16_to_f32_batch(x)[0].view(np.float32) * inv).astype(np.float32)
        y = np.fmax(np.float32(-448.0), np.fmin(y, np.float32(448.0))).astype(np.float32)
    return e4m3_sat_words(y.view(np.uint32)), None


def dequant_rows(cache, scale, **_statics):
    """`Fp8KvDequantRow_v1` on rows: cache (..., N) uint8, scale one f32 word (or one per row) -> (..., N) uint16."""
    cache = np.asarray(cache, dtype=np.uint8)
    s = np.asarray(scale, dtype=np.uint32).reshape(np.shape(scale) + (1,) * (cache.ndim - np.ndim(scale)))
    with np.errstate(all="ignore"):
        y = (K.e4m3_to_f32_batch(cache)[0].view(np.float32) * s.view(np.float32)).astype(np.float32).view(np.uint32)
    return K.f2fp_bf16_batch(y)[0].astype(np.uint16), None


register_kernel(Fp8StaticQuantRow, quant_rows, domain="every row")
register_kernel(Fp8StaticQuantCudaRow, quant_cuda_rows, domain="every row")
register_kernel(Fp8KvDequantRow, dequant_rows, domain="every row")

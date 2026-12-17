"""A served cuBLAS route that departs from the pin computes other words than the Definition the pin binds.

A switched workload's AOT Program equals its traced Build because both read the same pin: the Build's binding
(`program/frontend/rules/vllm_bindings/bf16_gemm.py`), the fold (`observe/fold/patterns/cublas.py`) and the predictor
(`predict/dsa.py`) each take the split count of a bf16 GEMM from `bf16_gemm_check.default_cublas_route`,
a table of what cuBLAS chose on the capture box.  The serving process's cuBLAS decides its own route, and two environment variables
and two torch flags it inherits from whoever starts it move that route.  The capture of record (`glm53_bf16_gemm_capture`,
on an H200) measures it: GLM-5.3's MoE gate at M 17 runs `nvjet_tss_64x8_64x16_2x4_h_bz_splitK_TNT`
plus `cublasLt::splitKreduce_kernel` (split 4) at vLLM's default, and `nvjet_tss_64x8_64x16_2x4_h_bz_TNT` (no split, word-exact against
`GemmF32Out_v1`) under CUBLAS_WORKSPACE_CONFIG=:16:8, CUBLASLT_WORKSPACE_SIZE=1 and the reduced-precision flags off.

No engine, no torch: the route is a table, the arithmetic numpy models."""
from __future__ import annotations

import numpy as np

from verity_vllm.definitions.registry import bf16_gemm_check as BC

#: vLLM's batch-invariant cuBLAS configuration on cc 9.0 (determinism/batch_invariant.py), the capture's `split_k_off` variant
SWITCH_ENV = {"CUBLAS_WORKSPACE_CONFIG": ":16:8", "CUBLASLT_WORKSPACE_SIZE": "1"}
#: GLM-5.3's MoE gate (`GateLinear`, K 6144, N 256, f32 out) at the first M past ll_bf16, where cuBLAS takes it
ROUTER = ("router", 17, 6144, 256)


def _bf16(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def test_the_bound_route_is_the_pin_whatever_the_process_configures(monkeypatch):
    for k, v in SWITCH_ENV.items():
        monkeypatch.setenv(k, v)
    assert BC.default_cublas_route(*ROUTER) == ("splitk", {"SPLIT_K": 4})
    assert BC.default_cublas_route("linear", 16, 6144, 160) == ("splitk", {"SPLIT_K": 4})


def test_the_split_k_off_route_departs_from_the_bound_definition():
    """The router logits the switched process commits (the serial chain, `GemmF32Out_v1`) against the Program's split-K-4 route."""
    _, M, K, N = ROUTER
    rng = np.random.default_rng(0)
    x, w = _bf16(rng.standard_normal((M, K))), _bf16(rng.standard_normal((N, K)) * 0.02)
    served = BC.f32out_rows(x, w)
    bound = BC.cublas_splitk_rows(x, w, BC.default_cublas_route(*ROUTER)[1]["SPLIT_K"], out="f32")
    differ = served != bound
    assert differ.any(axis=1).all() and differ.mean() > 0.9

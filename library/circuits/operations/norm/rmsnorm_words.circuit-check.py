"""circuit-check's bindings of `operations.norm.rmsnorm_words`: each kernel at one warp's columns and at two chunks."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations.norm import rmsnorm_words as N

    return [
        ("RMSNormTriton_v1", lambda: bind(N.RMSNormTriton, N=64, EPS=1e-5)),
        ("RMSNormTriton_v1-wide", lambda: bind(N.RMSNormTriton, N=2048, EPS=1e-5)),
        ("RMSNormTriton_v5", lambda: bind(N.RMSNormTritonV5, N=64, EPS=1e-5)),
        ("RMSNormTriton_v5-wide", lambda: bind(N.RMSNormTritonV5, N=2048, EPS=1e-5)),
        ("RMSNormFusedCuda_v2", lambda: bind(N.RMSNormFusedCuda, N=64, EPS=1e-5)),
        ("RMSNormFusedCuda_v2-wide", lambda: bind(N.RMSNormFusedCuda, N=2048, EPS=1e-5)),
        ("RMSNormFusedCuda_v1", lambda: bind(N.RMSNormFusedCudaV1, N=64, EPS=1e-5)),
        ("RMSNormFusedCudaVector8_v1", lambda: bind(N.RMSNormFusedCudaVector8V1, N=64, EPS=1e-5, BLOCK=4)),
        ("RMSNormCudaVector8_v1", lambda: bind(N.RMSNormCudaVector8, N=64, EPS=1e-5, BLOCK=4)),
    ]

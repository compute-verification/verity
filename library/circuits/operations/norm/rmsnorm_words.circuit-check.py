"""circuit-check's bindings of `operations.norm.rmsnorm_words`: each kernel at one warp's columns and at two chunks."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations.norm import rmsnorm_words as N

    return [
        *((f"{d.name}_v{d.version}{tag}", lambda d=d, n=n: bind(d, N=n, EPS=1e-5))
          for d in (N.RMSNormTriton, N.RMSNormTritonV5, N.RMSNormFusedCuda, N.RMSNormFusedCudaV1)
          for n, tag in ((64, ""), (2048, "-wide"))),
        ("RMSNormFusedCudaVector8_v1", lambda: bind(N.RMSNormFusedCudaVector8V1, N=64, EPS=1e-5, BLOCK=4)),
        ("RMSNormCudaVector8_v1", lambda: bind(N.RMSNormCudaVector8, N=64, EPS=1e-5, BLOCK=4)),
    ]

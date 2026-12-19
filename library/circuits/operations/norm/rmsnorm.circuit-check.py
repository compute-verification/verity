"""circuit-check's bindings of `operations.norm.rmsnorm`, at the smallest statics that run each reduction."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.norm import rmsnorm as R

    return [
        bind(R.RmsNorm, N=16, REDUCTION="cuda_scalar", BLOCK=16, RESIDUAL="add"),
        bind(R.RmsNorm, N=16, REDUCTION="cuda_scalar", BLOCK=4, RESIDUAL="none"),
        bind(R.RmsNorm, N=16, REDUCTION="cuda_vector", BLOCK=2, RESIDUAL="none"),
        bind(R.RmsNorm, N=16, REDUCTION="cuda_vector", BLOCK=16, RESIDUAL="add"),
        bind(R.RmsNorm, N=16, REDUCTION="triton", BLOCK=1024, RESIDUAL="none"),
    ]

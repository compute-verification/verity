"""circuit-check's bindings of `operations.norm.rmsnorm`, at the smallest statics that run each reduction."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.norm import rmsnorm as R

    return [
        bind(R.RmsNorm, N=16, REDUCTION="cuda_scalar", BLOCK=16, WARPS=None, RESIDUAL="add"),
        bind(R.RmsNorm, N=16, REDUCTION="cuda_scalar", BLOCK=4, WARPS=None, RESIDUAL="none"),
        bind(R.RmsNorm, N=16, REDUCTION="cuda_vector", BLOCK=2, WARPS=None, RESIDUAL="none"),
        bind(R.RmsNorm, N=16, REDUCTION="cuda_vector", BLOCK=16, WARPS=None, RESIDUAL="add"),
        bind(R.RmsNorm, N=16, REDUCTION="triton_chunked", BLOCK=1024, WARPS=4, RESIDUAL="none"),
        bind(R.RmsNorm, N=128, REDUCTION="triton_block", BLOCK=128, WARPS=1, RESIDUAL="none"),
        bind(R.RmsNormBlockApply, G=8),
        bind(R.RmsNormApply, G=8, RESIDUAL="none"),
        bind(R.RmsNormApply, G=8, RESIDUAL="add"),
        bind(R.RmsNormScale, N=16, REDUCTION="cuda_vector", BLOCK=2, WARPS=None, RESIDUAL="none"),
    ]

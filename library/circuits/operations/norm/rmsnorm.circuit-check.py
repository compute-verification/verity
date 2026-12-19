"""circuit-check's bindings of `operations.norm.rmsnorm`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.norm import rmsnorm as R

    return [
        bind(R.RmsNorm, width=16, routine="cuda_scalar", block=16, warps=None, residual="add"),
        bind(R.RmsNorm, width=16, routine="cuda_scalar", block=4, warps=None, residual=None),
        bind(R.RmsNorm, width=16, routine="cuda_vector", block=2, warps=None, residual=None),
        bind(R.RmsNorm, width=16, routine="cuda_vector", block=16, warps=None, residual="add"),
        bind(R.RmsNorm, width=16, routine="triton_chunked", block=1024, warps=4, residual=None),
        bind(R.RmsNorm, width=128, routine="triton_block", block=128, warps=1, residual=None),
        bind(R.RmsNorm, width=128, routine="aten", block=32, warps=None, residual=None),
        bind(R.RmsNormBlockApply, width=8),
        bind(R.RmsNormApply, width=8, residual=None),
        bind(R.RmsNormApply, width=8, residual="add"),
        bind(R.RmsNormScale, width=16, routine="cuda_vector", block=2, warps=None, residual=None),
    ]

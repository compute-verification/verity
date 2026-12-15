"""circuit-check's bindings of `verity_vllm.definitions.registry.fp8_static`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """Each at GLM-5.3's row (a decode query token's 8 heads of 576 values, a cache row of 576 bytes) and at a small row."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import fp8_static as F

    return [
        ("Fp8StaticQuantRow_v1:glm53", lambda: bind(F.Fp8StaticQuantRow, N=F.GLM53_QUERY_N)),
        ("Fp8StaticQuantRow_v1:8", lambda: bind(F.Fp8StaticQuantRow, N=8)),
        ("Fp8StaticQuantCudaRow_v1:glm53", lambda: bind(F.Fp8StaticQuantCudaRow, N=F.GLM53_QUERY_N)),
        ("Fp8StaticQuantCudaRow_v1:8", lambda: bind(F.Fp8StaticQuantCudaRow, N=8)),
        ("Fp8KvDequantRow_v1:glm53", lambda: bind(F.Fp8KvDequantRow, N=F.GLM53_CACHE_N)),
        ("Fp8KvDequantRow_v1:8", lambda: bind(F.Fp8KvDequantRow, N=8)),
    ]

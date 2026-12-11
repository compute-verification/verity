"""circuit-check's bindings of `verity_vllm.definitions.registry.boolean_deepgemm`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """This module's Definitions in tiny whole-model configurations (`circuit_check.targets.TINY`, the vLLM tests'), and the
    leaf families they do not reach, at small statics."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import boolean_deepgemm as BDG

    return [
        # the leaves the flat group circuits trace inline rather than call
        ("F32LtFtz_v2", lambda: bind(BDG.F32LtFtzV2)),
        ("Fp8Ue8m0Ceil_v2", lambda: bind(BDG.Fp8Ue8m0CeilV2)),
        ("Fp8GroupScaleUe8m0_v2", lambda: bind(BDG.Fp8GroupScaleUe8m0V2, G=32)),
        ("Fp8GroupQuantUe8m0_v2", lambda: bind(BDG.Fp8GroupQuantUe8m0V2, K=64, G=32)),
        ("DeepGemmFp8Linear_v2", lambda: bind(BDG.DeepGemmFp8LinearV2, K=128, N=2)),
        ("FlashInferFp8Linear_v2", lambda: bind(BDG.FlashInferFp8LinearV2, K=128, N=2)),
        ("DeepGemmFp8LinearMxf8_v2", lambda: bind(BDG.DeepGemmFp8LinearMxf8V2, K=128, N=2)),
        ("ScaledMmMxf8Rows_v2", lambda: bind(BDG.ScaledMmMxf8RowsV2, K=256, N=2)),
        # two groups over two k blocks and a partial weight block (a whole one too, N = 34, is 4.5M gates, near
        # `Options.partition_max_gates`)
        ("ScaledMmFp8BlockGrouped_v2", lambda: bind(BDG.ScaledMmFp8BlockGroupedV2, H=2, K=64, N=2, G=32)),
    ]

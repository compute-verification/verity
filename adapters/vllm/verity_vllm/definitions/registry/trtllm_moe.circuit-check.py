"""circuit-check's bindings of `verity_vllm.definitions.registry.trtllm_moe`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """This module's Definitions at GLM-5.3's served statics (E = 256, top-8, x2.5; a TP8 rank's I = 256), and small ones."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import trtllm_moe as TM

    return [
        ("MoeRouterSigmoidBiasTrtllm_v1", lambda: bind(TM.MoeRouterSigmoidBiasTrtllm, E=256, TOPK=8, SCALE=2.5)),
        ("MoeRouterSigmoidBiasTrtllm_v1/small", lambda: bind(TM.MoeRouterSigmoidBiasTrtllm, E=16, TOPK=4, SCALE=1.0)),
        ("SiluMulFp8BlockQuantTrtllm_v1", lambda: bind(TM.SiluMulFp8BlockQuantTrtllm, I=256)),
        ("SiluMulFp8BlockQuantGroupTrtllm_v1", lambda: bind(TM.SiluMulFp8BlockQuantGroupTrtllm)),
        ("MoeSumCoordinateWTrtllm_v1", lambda: bind(TM.MoeSumCoordinateWTrtllm, K=8)),
        ("MoeExpertFp8BlockPromotionTrtllm_v1", lambda: bind(TM.MoeExpertFp8BlockPromotionTrtllm)),
        ("MoeExpertFp8BlockAccumulatorTrtllm_v1", lambda: bind(TM.MoeExpertFp8BlockAccumulatorTrtllm, K=6144)),
        ("MoeExpertFp8BlockGemmQuantGroupTrtllm_v1", lambda: bind(TM.MoeExpertFp8BlockGemmQuantGroupTrtllm)),
        ("F2fpBf16Satfinite_v1", lambda: bind(TM.F2fpBf16Satfinite)),
        ("MoeExpertFp8BlockCoordinateTrtllm_v1", lambda: bind(TM.MoeExpertFp8BlockCoordinateTrtllm, K=256)),
        ("MoeExpertFp8BlockGemmQuantTrtllm_v1/small", lambda: bind(TM.MoeExpertFp8BlockGemmQuantTrtllm, K=256, N=256)),
        ("MoeExpertFp8BlockGemmTrtllm_v1/small", lambda: bind(TM.MoeExpertFp8BlockGemmTrtllm, K=256, N=128)),
    ]

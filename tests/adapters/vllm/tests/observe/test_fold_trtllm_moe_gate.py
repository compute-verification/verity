"""The TRT-LLM MoE scope's gate on the B300: at most 16 tokens the cuteDSL ll_bf16 tier binds the Definition vLLM's cc 10.x table
names, past them the pin's f32-output cuBLAS route."""
from __future__ import annotations

from types import SimpleNamespace

from verity_vllm.observe.fold.profiles import gen_trtllm_moe_patterns as P
from verity_vllm.observe.fold.profiles.gen_shared_moe_patterns import (
    GATE_CUBLAS,
    GATE_CUTEDSL,
)
from verity_vllm.observe.fold.resolver import spec_label
from verity_vllm.program.frontend.target_profile import TargetProfile

B300_TP = TargetProfile(compute_capability=(10, 3), num_sms=148, batch_invariant=False)


def test_the_b300_gate_binds_the_cc10_ll_bf16_table_and_the_pins_cublas_route(monkeypatch):
    monkeypatch.setattr(P, "target_of", lambda ctx: (B300_TP, True))
    monkeypatch.setattr(P, "record_device", lambda ctx: "NVIDIA B300 SXM6 AC")
    spec = P.served_router_gate(SimpleNamespace())
    assert spec_label(spec(6144, 256, 1, GATE_CUTEDSL)[0]) == "LlBf16DotprodGemm_v1{N=256,K=6144,BS=256,VEC=8,FMA=1}"
    assert spec_label(spec(6144, 256, 2, GATE_CUTEDSL)[0]) == "LlBf16DotprodGemm_v1{N=256,K=6144,BS=128,VEC=8,FMA=1}"
    assert spec_label(spec(6144, 256, 12, GATE_CUTEDSL)[0]) == ("LlBf16SplitKGemm_v1{N=256,K=6144,SPLIT_K=8,TILE_K=256,WARPS=4,"
                                                                "DOT=HopperBF16WgmmaDot16_v1}")
    assert spec(6144, 256, 17, GATE_CUTEDSL) is None and spec(6144, 256, 16385, GATE_CUBLAS) is None, "a row count the pin does not hold"
    assert spec_label(spec(6144, 256, 32, GATE_CUBLAS)[0]).startswith("CublasSplitKGemmF32Out")

"""The Definitions whose program values are inputs (eps, the attention scale) compute what their constant-holding twins compute,
and hold none of those values as constants."""

from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.constants import program_data
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate
from verity.circuits.program import Program

from op_circuits.registry import b1, hopper
from op_circuits.registry import fa2_check_inf as F2
from op_circuits.registry import prims as P
from op_circuits.registry import value_inputs as VI


def _bf16(rng, n: int, scale: float = 1.0) -> list[int]:
    return [int(P.bits_of(np.float32(v))) >> 16 for v in rng.standard_normal(n).astype(np.float32) * scale]


def _flat(x) -> list[int]:
    return [int(v) for v in np.asarray(x).reshape(-1)]


def _held(spec) -> set[str]:
    return {cid for held in program_data(Program(spec).root).values() for _g, cid in held}


def _const_id(bits: int) -> str:
    return f"Const32[0x{bits:08x}]_v1"


@pytest.mark.parametrize("eps", [1e-5, 1e-6])
def test_rmsnorm_triton_eps_input(eps):
    rng = np.random.default_rng(1)
    N, eps_bits = 64, P.bits_of(np.float32(eps))
    old, new = bind(b1.RMSNormTriton, N=N, EPS=eps), bind(VI.RMSNormTritonV3, N=N)
    assert new.id == "RMSNormTriton_v3{N=64}"
    for _ in range(3):
        x, w = _bf16(rng, N), _bf16(rng, N)
        assert _flat(evaluate(new, x, w, eps_bits)) == _flat(evaluate(old, x, w))
    assert _const_id(eps_bits) in _held(old)
    assert _const_id(eps_bits) not in _held(new)


@pytest.mark.parametrize("eps", [1e-5, 1e-6])
def test_rmsnorm_fused_cuda_eps_input(eps):
    rng = np.random.default_rng(2)
    N, eps_bits = 64, P.bits_of(np.float32(eps))
    old, new = bind(b1.RMSNormFusedCuda, N=N, EPS=eps), bind(VI.RMSNormFusedCudaV4, N=N)
    assert new.id == "RMSNormFusedCuda_v4{N=64}"
    for _ in range(3):
        x, res, w = _bf16(rng, N), _bf16(rng, N), _bf16(rng, N)
        assert _flat(evaluate(new, x, res, w, eps_bits)) == _flat(evaluate(old, x, res, w))
    assert _const_id(eps_bits) in _held(old)
    assert _const_id(eps_bits) not in _held(new)


def test_attention_scale_input():
    """Two key blocks (T = BN + 4): the second block rescales, so every use of the scale is exercised."""
    rng = np.random.default_rng(3)
    T, NH, KVH, D, BN = 20, 2, 1, 16, 16
    scale = b1.scale_log2_bits(D)
    old = bind(b1.AttentionV3, T=T, NH=NH, KVH=KVH, D=D, BN=BN)
    new = bind(VI.AttentionV10, T=T, NH=NH, KVH=KVH, D=D, BN=BN)
    for _ in range(2):
        q, kc, vc = _bf16(rng, NH * D, 0.5), _bf16(rng, T * KVH * D, 0.5), _bf16(rng, T * KVH * D)
        assert _flat(evaluate(new, q, kc, vc, scale)) == _flat(evaluate(old, q, kc, vc))
    assert _const_id(scale) in _held(old)
    assert _const_id(scale) not in _held(new)


@pytest.mark.parametrize("masked_from", [0, 1])
def test_fa2_check_inf_attention_scale_input(masked_from):
    """The FA2 per-iteration Check_inf chain (`Attention_v5`, the RTX PRO 6000's) over two key blocks, block 0 guarded or not."""
    rng = np.random.default_rng(4)
    T, NH, KVH, D, BN = 20, 2, 1, 16, 16
    scale = b1.scale_log2_bits(D)
    st = dict(T=T, NH=NH, KVH=KVH, D=D, BN=BN, DOT=hopper.HopperBF16WgmmaDot16, INV=P.Fa2InvSum, MASKED_FROM=masked_from)
    old, new = bind(F2.AttentionV5, **st), bind(F2.AttentionV11, **st)
    assert new.id.startswith("Attention_v11{")
    for _ in range(2):
        q, kc, vc = _bf16(rng, NH * D, 0.5), _bf16(rng, T * KVH * D, 0.5), _bf16(rng, T * KVH * D)
        assert _flat(evaluate(new, q, kc, vc, scale)) == _flat(evaluate(old, q, kc, vc))
    assert _const_id(scale) in _held(old)
    assert _const_id(scale) not in _held(new)


def test_target_profile_registered_values_is_declared_true_or_absent():
    from verity_vllm.dispatch.target_profile import TargetProfile

    assert "registered_values" not in TargetProfile.default().to_json()
    assert TargetProfile.default().with_overrides(registered_values=True).to_json()["registered_values"] is True
    with pytest.raises(ValueError, match="None"):
        TargetProfile.default().with_overrides(registered_values=False)
    both = TargetProfile.default().with_overrides(registered_values=True, ir="boolean").to_json()
    assert both["registered_values"] is True and both["ir"] == "boolean"

"""The served vocabulary's roles bind the Definitions the targets name: the DSA norm and GPT-J RoPE roles, the block-FP8 MoE
`_dot` roles, each attention chain's value-input twin, the scalar-tensor multiply, and the Hopper MoE tile's step."""
from __future__ import annotations

import json

import pytest
from verity.circuits.defs import bind
from verity.circuits.ops.prims import HopperBF16WgmmaDot16, HopperE4m3MmaV2Dot32, HopperE4m3QgmmaDot32

from op_circuits.registry import dsa_norm, fp8_moe, moe
from op_circuits.registry.boolean_rope import RoPEHeadGptJV2
from verity_vllm.dispatch import targets as TG
from verity_vllm.dispatch.target_profile import TargetProfile
from verity_vllm.dispatch.targets import FP8_DOTS
from verity_vllm.dispatch.vocab import PROFILE_B1_EAGER_V3 as V
from verity_vllm.dispatch.vocab import PROFILES

H100 = dict(compute_capability=(9, 0), num_sms=132)
PRO6000 = dict(compute_capability=(12, 0), num_sms=188)


def test_the_served_vocabulary_binds_the_norm_and_gptj_rope_roles():
    N, EPS, R = 16, 1e-6, 16
    assert V.kind("dsa_rmsnorm", N=N, EPS=EPS).id == bind(dsa_norm.DsaRMSNorm, N=N, EPS=EPS).id
    assert V.kind("dsa_kv_rope", D=R).id == bind(RoPEHeadGptJV2, D=R).id
    assert V.kind("dsa_q_rope", D=R).id == bind(RoPEHeadGptJV2, D=R).id


def test_the_dot_roles_bind_the_pair_forms_under_a_block_and_keep_their_notes():
    """The block-FP8 forms are optional statics of the `_dot` roles: the roles and their notes, and with them the vocabulary's
    version, are unchanged, and without `G` the roles bind what they always did."""
    E, K, N, G = 3, 64, 40, 32
    dot = FP8_DOTS["BlackwellE4m3QmmaDot32"]
    assert V.kind("moe_expert_gemm_dot", E=E, K=K, N=N, DOT=dot, G=G, KB=32, SWAP=False).id == \
        f"MoeExpertFp8Gemm_v1{{E={E},K={K},N={N},G={G},KB=32,SWAP=False,DOT=BlackwellE4m3QmmaDot32_v1}}"
    assert V.kind("moe_expert_gemm_w_dot", E=E, K=K, N=N, DOT=dot, G=G, KB=32, SWAP=False).id.startswith("MoeExpertFp8GemmW_v1{")
    assert V.kind("moe_expert_gemm_dot", E=E, K=K, N=N, DOT=dot, G=G) is None
    assert V.kind("moe_expert_gemm_dot", E=E, K=K, N=N, DOT=HopperBF16WgmmaDot16).id == \
        bind(moe.MoeExpertGemmV2, E=E, K=K, N=N, DOT=HopperBF16WgmmaDot16).id
    assert "MoeExpertFp8" not in json.dumps(V.to_json())


@pytest.mark.parametrize("target,cap,const_base,value_base", [
    ({}, None, "Attention_v3", "Attention_v10"),
    ({}, 50.0, "AttentionSoftcap_v1", "AttentionSoftcap_v4"),
    (dict(H100, flash_attn_version=2), None, "Attention_v2", "Attention_v12"),
    (dict(H100, flash_attn_version=3), None, "Attention_v4", "Attention_v13"),
    (PRO6000, None, "Attention_v5", "Attention_v11"),
    (PRO6000, 50.0, "AttentionSoftcap_v2", "AttentionSoftcap_v5"),
])
def test_every_attention_chain_has_its_value_input_twin(target, cap, const_base, value_base):
    """`targets.attention_spec(..., scale_input=True)` is the constant chain's twin with its statics, less `CAP`; the vocabulary's kind
    for the target names the same Definition."""
    tp = TargetProfile.default().with_overrides(**target)
    T, NH, KVH, D = 33, 8, 4, 64
    const = TG.attention_spec(tp, T, NH, KVH, D, 1, row=0, own_rows=1, cap=cap)
    value = TG.attention_spec(tp, T, NH, KVH, D, 1, row=0, own_rows=1, cap=cap, scale_input=True)
    assert (const.base_id, value.base_id) == (const_base, value_base)
    assert value.bindings == {k: v for k, v in const.bindings.items() if k != "CAP"}
    kinds, g = PROFILES["b1-eager-v3"].kinds, value.bindings
    if TG.uses_accepted_kinds(tp):
        got = kinds["attention_softcap_value" if cap else "attention_value"](T=T, NH=NH, KVH=KVH, D=D)
    else:
        mf = {"FA2_MASKED_FROM": g["MASKED_FROM"]} if TG.fa2_check_inf(tp) else {"MASKED_FROM": g["MASKED_FROM"]} if "MASKED_FROM" in g else {}
        role = ("attention_softcap_dot_value" if cap else "attention_dot_value" if TG.fa2_check_inf(tp)
                else "attention_dot_fa3_value" if TG.fa3_check_inf(tp) else "attention_dot_plain_value")
        got = kinds[role](T=T, NH=NH, KVH=KVH, D=D, BN=g["BN"], DOT=g["DOT"], INV=g["INV"], **mf)
    assert got.id == value.id


def test_the_scalar_tensor_multiply_is_registered_in_the_pinned_vocabulary():
    fn = PROFILES["b1-eager-v3"].kinds["scale_tensor"](N=2304)
    assert fn.id == "Bf16MulScalarTensor_v1{N=2304}", fn.id
    assert "scale_tensor" not in PROFILES["b1-eager"].kinds, "the accepted b1-eager vocabulary is unchanged"


def test_the_wgmma_tile_matches_the_tuned_h200_entries():
    """GLM-5.3's TP8 shard on the H200: the 8x32 and 8x64 tiles are MMAv2; the entries from 16x64 onward are wgmma."""
    entries = {1: (8, 32), 2: (8, 32), 4: (8, 64), 8: (16, 64), 16: (16, 128), 512: (16, 128), 1024: (64, 128), 4096: (64, 128)}
    got = {m: fp8_moe.sm90_dot(bm, bn, 4, bm < 64 and bn >= 64) for m, (bm, bn) in entries.items()}
    mmav2, wgmma = HopperE4m3MmaV2Dot32, HopperE4m3QgmmaDot32
    assert got == {1: mmav2, 2: mmav2, 4: mmav2, 8: wgmma, 16: wgmma, 512: wgmma, 1024: wgmma, 4096: wgmma}

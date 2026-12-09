"""`vllm_dsa_dense.prefill_route`: vLLM's choice between dense MHA, masked MHA and the sparse decode path for a sparse attention call,
on a stand-in layer and, for the masked arm, vLLM's two predicates stood in by what they were asked."""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("torch")

from verity_vllm.program.frontend.rules import vllm_dsa_dense as D

TOPK = 2048


def _layer(masked: bool = False, prefill: bool = True, force_mqa: bool = False, dcp: int = 1):
    cfg = SimpleNamespace(attention_config=SimpleNamespace(sparse_mla_force_mqa=force_mqa),
                          parallel_config=SimpleNamespace(tensor_parallel_size=8))
    return SimpleNamespace(num_heads=8, prefill_backend=object() if prefill else None, _vllm_config=cfg, qk_nope_head_dim=192,
                           qk_rope_head_dim=64, v_head_dim=256, impl=SimpleNamespace(masked_mha_available=masked, dcp_world_size=dcp),
                           attn_backend=SimpleNamespace(get_name=lambda: "FLASHINFER_MLA_SPARSE"))


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's `_use_masked_mha` and `_masked_mha_workspace_fits`, each answering as set and recording what it was asked."""
    asked: dict[str, list] = {"thresholds": [], "workspace": []}
    answers = {"thresholds": True, "workspace": True}
    mla = ModuleType("vllm.model_executor.layers.attention.mla_attention")
    sparse = ModuleType("vllm.model_executor.layers.attention.sparse_mla_attention")
    mla._use_masked_mha = lambda **kw: asked["thresholds"].append(kw) or answers["thresholds"]
    sparse._masked_mha_workspace_fits = lambda **kw: asked["workspace"].append(kw) or answers["workspace"]
    sparse.GLOBAL_TOPK_MASK_MAX_BYTES = 128 << 20
    monkeypatch.setitem(sys.modules, mla.__name__, mla)
    monkeypatch.setitem(sys.modules, sparse.__name__, sparse)
    return asked, answers


@pytest.mark.parametrize("masked", [False, True])
def test_a_prefill_of_at_most_topk_keys_is_dense_and_a_decode_is_mqa(masked, vllm):
    layer = _layer(masked)
    assert D.prefill_route(layer, 257, 257, TOPK) == "dense" and D.takes_dense_mha(layer, 257, TOPK, TOPK)
    assert D.prefill_route(layer, 256, 256, TOPK) == "mqa"
    assert vllm[0] == {"thresholds": [], "workspace": []}


def test_past_topk_a_layer_with_no_masked_mha_takes_mqa(vllm):
    assert D.prefill_route(_layer(False), 3000, 3000, TOPK) == "mqa"
    assert D.prefill_route(_layer(True, dcp=2), 3000, 3000, TOPK) == "mqa"
    assert vllm[0] == {"thresholds": [], "workspace": []}


def test_past_topk_masked_mha_needs_the_thresholds_and_the_workspace(vllm):
    asked, answers = vllm
    layer = _layer(True)
    assert D.prefill_route(layer, 1000, 3000, TOPK) == "masked" and not D.takes_dense_mha(layer, 1000, 3000, TOPK)
    assert asked["thresholds"][0] == {"backend_name": "FLASHINFER_MLA_SPARSE", "tensor_parallel_size": 8, "qk_head_dim": 256,
                                      "v_head_dim": 256, "query_len": 1000, "seq_len": 3000, "has_context": True}
    assert asked["workspace"][0] == {"batch_size": 1, "max_query_len": 1000, "max_context_chunk_seq_len": 2000,
                                     "workspace_numel": 32 << 20}
    answers["workspace"] = False
    assert D.prefill_route(layer, 1000, 3000, TOPK) == "mqa"
    answers["workspace"], answers["thresholds"] = True, False
    assert D.prefill_route(layer, 1000, 3000, TOPK) == "mqa"


@pytest.mark.parametrize("layer", [_layer(True, prefill=False), _layer(True, force_mqa=True)])
def test_no_prefill_backend_or_forced_mqa_takes_mqa(layer, vllm):
    assert D.prefill_route(layer, 257, 257, TOPK) == D.prefill_route(layer, 3000, 3000, TOPK) == "mqa"


def test_the_masked_route_is_refused_by_name_and_its_definitions_say_so():
    from verity_vllm.definitions.registry import masked_mha_fa4
    assert "MaskedMhaBlackwell_v1" in D.MASKED_REFUSED
    assert "vllm_dsa_dense.MASKED_REFUSED" in masked_mha_fa4.Fa4Ex2Poly.conformance

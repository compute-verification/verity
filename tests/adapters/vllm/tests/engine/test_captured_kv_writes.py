"""`engine.captured_kv_writes`: inside a breakable capture with no attention metadata, the DSA attention's `fused_norm_rope`
gets the caches and slot mapping its metadata branch gives it; everywhere else vLLM's arguments stand."""
from __future__ import annotations

import sys
import textwrap
import types

import pytest

from verity_vllm.engine import captured_kv_writes as K

#: vLLM d9105ea80's `DeepseekV32Attention.forward` as far as its call of `fused_norm_rope` goes
_ATTENTION = textwrap.dedent('''
    from vllm.forward_context import get_forward_context

    CALLS = []


    def fused_norm_rope(positions, q_c, **kw):
        CALLS.append(kw)
        return q_c


    class DeepseekV32Attention:
        def __init__(self, name, use_pcp=False):
            self.layer_name, self.use_pcp = name, use_pcp
            self.kv_cache, self._k_scale = f"{name}.kv", f"{name}.scale"
            self.indexer = type("I", (), {"k_cache": type("C", (), {"kv_cache": f"{name}.index_k"})()})()

        def forward(self, positions, hidden_states):
            forward_context = get_forward_context()
            mla_slot = forward_context.slot_mapping.get(self.layer_name)
            indexer_k_cache = self.indexer.k_cache.kv_cache
            if forward_context.attn_metadata is None or self.use_pcp:
                mla_kv_cache = None
                mla_k_scale = None
                indexer_k_cache = None
                mla_slot = None
            else:
                mla_kv_cache = self.kv_cache
                mla_k_scale = self._k_scale
            return fused_norm_rope(positions, hidden_states, slot_mapping=mla_slot, indexer_k_cache=indexer_k_cache,
                                   mla_kv_cache=mla_kv_cache, mla_k_scale=mla_k_scale, has_indexer=True)
''')


class _Context:
    def __init__(self) -> None:
        self.attn_metadata = None
        self.slot_mapping: dict[str, str] = {}


@pytest.fixture
def vllm(tmp_path, monkeypatch):
    """A stand-in vLLM: the forward context, the breakable capture's flag and the attention module (`_ATTENTION`)."""
    ctx, capture = _Context(), types.SimpleNamespace(active=False)
    fc = types.ModuleType("vllm.forward_context")
    fc.get_forward_context = lambda: ctx
    bc = types.ModuleType("vllm.compilation.breakable_cudagraph")
    bc.BreakableCUDAGraphCapture = type("B", (), {"is_active": staticmethod(lambda: capture.active)})
    for name, m in (("vllm", types.ModuleType("vllm")), ("vllm.compilation", types.ModuleType("vllm.compilation")),
                    ("vllm.forward_context", fc), ("vllm.compilation.breakable_cudagraph", bc)):
        monkeypatch.setitem(sys.modules, name, m)
    path = tmp_path / "fake_dsa_attention.py"
    path.write_text(_ATTENTION)
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib

    mod = importlib.import_module("fake_dsa_attention")
    K.uninstall()
    yield types.SimpleNamespace(ctx=ctx, capture=capture, mod=mod)
    K.uninstall()
    sys.modules.pop("fake_dsa_attention", None)


def _call(v, layer):
    v.mod.CALLS.clear()
    layer.forward(0, "h")
    return v.mod.CALLS[-1]


def test_a_capture_without_metadata_writes_no_kv_on_the_pin(vllm) -> None:
    vllm.capture.active, vllm.ctx.slot_mapping = True, {"l0": "slots"}
    kw = _call(vllm, vllm.mod.DeepseekV32Attention("l0"))
    assert (kw["mla_kv_cache"], kw["slot_mapping"], kw["indexer_k_cache"], kw["mla_k_scale"]) == (None,) * 4


def test_the_fix_hands_a_capture_the_metadata_branchs_caches(vllm) -> None:
    K.install(vllm.mod)
    vllm.capture.active, vllm.ctx.slot_mapping = True, {"l0": "slots"}
    kw = _call(vllm, vllm.mod.DeepseekV32Attention("l0"))
    assert (kw["mla_kv_cache"], kw["slot_mapping"], kw["indexer_k_cache"], kw["mla_k_scale"]) == (
        "l0.kv", "slots", "l0.index_k", "l0.scale")


def test_the_fix_leaves_eager_steps_metadata_steps_and_pcp_as_vllm_has_them(vllm) -> None:
    K.install(vllm.mod)
    vllm.ctx.slot_mapping = {"l0": "slots"}
    layer = vllm.mod.DeepseekV32Attention("l0")
    assert _call(vllm, layer)["mla_kv_cache"] is None
    vllm.ctx.attn_metadata = {"l0": object()}
    assert _call(vllm, layer)["mla_kv_cache"] == "l0.kv"
    vllm.ctx.attn_metadata, vllm.capture.active = None, True
    assert _call(vllm, vllm.mod.DeepseekV32Attention("l0", use_pcp=True))["mla_kv_cache"] is None


def test_install_refuses_a_forward_without_the_pins_branch(vllm) -> None:
    vllm.mod.DeepseekV32Attention.forward = lambda self, positions, hidden_states: None
    with pytest.raises(RuntimeError, match="not the vLLM"):
        K.install(vllm.mod)
    assert not K.installed()


def test_uninstall_restores_vllms_forward_and_kernel(vllm) -> None:
    forward, kernel = vllm.mod.DeepseekV32Attention.forward, vllm.mod.fused_norm_rope
    K.install(vllm.mod)
    assert K.install(vllm.mod) is K.install(vllm.mod)
    K.uninstall()
    assert vllm.mod.DeepseekV32Attention.forward is forward and vllm.mod.fused_norm_rope is kernel and not K.installed()

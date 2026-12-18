"""`recorder.captured_kv_writes`: inside a breakable capture with no attention metadata, the DSA attention's `fused_norm_rope`
gets the caches and slot mapping its metadata branch gives it; everywhere else vLLM's arguments stand."""
from __future__ import annotations

import sys
import textwrap
import types

import pytest

from verity_vllm.recorder import captured_kv_writes as K

#: vLLM d9105ea80's `DeepseekV32Attention.forward` as far as its call of `fused_norm_rope` goes
_ATTENTION = textwrap.dedent('''
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.forward_context import get_forward_context

    CALLS = []
    READ = []


    def fused_norm_rope(positions, q_c, **kw):
        CALLS.append(kw)
        return q_c


    class DeepseekV32Attention:
        def __init__(self, name, use_pcp=False):
            self.layer_name, self.use_pcp = name, use_pcp
            self.kv_cache, self._k_scale = f"{name}.kv", f"{name}.scale"
            self.indexer = type("I", (), {"k_cache": type("C", (), {"kv_cache": f"{name}.index_k"})()})()
            self.skip_topk, self.topk_indices_buffer = False, None

        @eager_break_during_capture
        def _sparse_indexer_and_attn(self, positions):
            READ.append(list(self.topk_indices_buffer))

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

#: vLLM d9105ea80's `DeepseekV32MultiTokenPredictor.compact_topk_indices`
_MTP = textwrap.dedent('''
    class DeepseekV32MultiTokenPredictor:
        def __init__(self, layers):
            self.layers = layers

        def compact_topk_indices(self, slot_ids):
            num_slots = slot_ids.numel()
            for layer in self.layers.values():
                self_attn = getattr(layer.mtp_block, "self_attn", None)
                if self_attn is not None and hasattr(self_attn, "topk_indices_buffer"):
                    topk_indices_buffer = self_attn.topk_indices_buffer
                    topk_indices_buffer[:num_slots] = topk_indices_buffer[slot_ids]
''')


class _Rows:
    """A tensor's rows as far as the fix and the gather use them: slices are views, indexing by a list gathers."""

    def __init__(self, rows, base=None, start=0):
        self.rows, self.base, self.start = list(rows), base, start

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, i):
        if isinstance(i, _Rows):
            return _Rows([self.rows[j] for j in i])
        start = i.start or 0
        return _Rows(self.rows[i], base=self, start=start)

    def __setitem__(self, i, v):
        self.rows[i] = list(v)

    def copy_(self, src):
        for k, x in enumerate(src):
            self.base.rows[self.start + k] = x
        return self

    def numel(self):
        return len(self.rows)

    def clone(self):
        return _Rows(self.rows)

    @property
    def shape(self):
        return (len(self.rows),)


def _decorated(fn):
    """vLLM's decorator as it stands with breakable graphs on: the capture replays ``fn`` itself."""
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **k):
        return fn(*a, **k)
    return wrapper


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
    bc.eager_break_during_capture = _decorated
    for name, m in (("vllm", types.ModuleType("vllm")), ("vllm.compilation", types.ModuleType("vllm.compilation")),
                    ("vllm.forward_context", fc), ("vllm.compilation.breakable_cudagraph", bc)):
        monkeypatch.setitem(sys.modules, name, m)
    (tmp_path / "fake_dsa_attention.py").write_text(_ATTENTION)
    (tmp_path / "fake_dsa_mtp.py").write_text(_MTP)
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib

    mod = importlib.import_module("fake_dsa_attention")
    mtp = importlib.import_module("fake_dsa_mtp")
    monkeypatch.setitem(sys.modules, K.MTP_SITE, mtp)
    K.uninstall()
    yield types.SimpleNamespace(ctx=ctx, capture=capture, mod=mod, mtp=mtp)
    K.uninstall()
    sys.modules.pop("fake_dsa_attention", None)
    sys.modules.pop("fake_dsa_mtp", None)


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


def _draft(vllm, attn):
    """A draft round as the V1 proposer runs it: pass 0, the gather of its rows to the front, then passes 1+ (``skip_topk``
    on), each after a captured `fused_norm_rope` filled the rows with -1."""
    layer = types.SimpleNamespace(mtp_block=types.SimpleNamespace(self_attn=attn))
    mtp = vllm.mtp.DeepseekV32MultiTokenPredictor({"0": layer})
    vllm.mod.READ.clear()
    attn.skip_topk, attn.topk_indices_buffer = False, _Rows([[1], [2], [3], [4]])
    attn._sparse_indexer_and_attn(0)
    mtp.compact_topk_indices(_Rows([1, 3]))
    attn.skip_topk = True
    for _ in range(2):
        attn.topk_indices_buffer[:4] = [[-1]] * 4
        attn._sparse_indexer_and_attn(0)
    return vllm.mod.READ


def test_a_replayed_draft_pass_reads_the_rows_pass_0_left_on_the_fix_only(vllm) -> None:
    assert _draft(vllm, vllm.mod.DeepseekV32Attention("d0")) == [[[1], [2], [3], [4]], [[-1]] * 4, [[-1]] * 4]
    K.install(vllm.mod)
    assert _draft(vllm, vllm.mod.DeepseekV32Attention("d0")) == [
        [[1], [2], [3], [4]], [[2], [4], [-1], [-1]], [[2], [4], [-1], [-1]]]


def test_uninstall_restores_vllms_forward_and_kernel(vllm) -> None:
    forward, kernel = vllm.mod.DeepseekV32Attention.forward, vllm.mod.fused_norm_rope
    eager, compact = vllm.mod.DeepseekV32Attention._sparse_indexer_and_attn, vllm.mtp.DeepseekV32MultiTokenPredictor.compact_topk_indices
    K.install(vllm.mod)
    assert K.install(vllm.mod) is K.install(vllm.mod)
    assert vllm.mtp.DeepseekV32MultiTokenPredictor.compact_topk_indices is not compact
    K.uninstall()
    assert vllm.mod.DeepseekV32Attention.forward is forward and vllm.mod.fused_norm_rope is kernel and not K.installed()
    assert vllm.mod.DeepseekV32Attention._sparse_indexer_and_attn is eager
    assert vllm.mtp.DeepseekV32MultiTokenPredictor.compact_topk_indices is compact

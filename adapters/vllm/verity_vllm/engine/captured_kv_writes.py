"""The KV writes of a DSA model's attention in a step that replays a breakable CUDA graph, in every served engine.

vLLM d9105ea80's `DeepseekV32Attention.forward` (`SITE`, serving ``GlmMoeDsaForCausalLM``) writes the MLA cache and the
indexer's key cache from `fused_norm_rope`, in the graph's captured part, and hands it no caches and no slot mapping when
the forward context has no attention metadata. vLLM turns breakable CUDA graphs on for these models, and the V1 model
runner captures its piecewise graphs (every step of at most 1,024 tokens that is not a uniform decode) and the MTP
drafter captures all of its graphs with no metadata, so each replay of such a graph writes no KV: the step's decodes then
read whatever the blocks held before. `install` wraps `forward` so that inside a breakable capture with no metadata,
`fused_norm_rope` gets what the metadata branch gives it: the layer's caches, its scale and the forward context's slot
mapping, a slice of the runner's persistent buffer that each replay's step fills (padding rows -1). A captured segment
does not run while it is captured, so the capture writes nothing.

The drafter's graph is captured with ``skip_topk`` off, so its `fused_norm_rope` fills the top-k index rows with -1 in
every draft pass, also in passes 1+ (``skip_topk`` on), which read the rows pass 0 left and
``compact_topk_indices`` (`MTP_SITE`) gathered: eager, those passes fill nothing. `install` keeps the gathered rows and
puts them back in the attention's eager segment (`EAGER`) of each pass with ``skip_topk`` on, so a replayed pass reads
what an eager one does.

Importing this module `arm`\\ s it, as `engine.topp_pin` arms its pin, and an engine gets it through a vLLM general
plugin (`register`), which imports it in every process the engine starts. `install` refuses a `forward` without the
pin's branch (`BRANCH`).
"""
from __future__ import annotations

import contextvars
import importlib
import inspect
import sys
import weakref
from typing import Any

from verity_vllm.engine import hooks
from verity_vllm.engine.profiles.family_facts import FAMILY_FACTS

#: the sites of the one family whose facts name them (`FAMILY_FACTS[...]["captured_kv_writes"]`)
[_SITES] = [facts["captured_kv_writes"] for facts in FAMILY_FACTS.values() if "captured_kv_writes" in facts]
SITE, CLASS = _SITES["attention"]
MTP_SITE, MTP_CLASS = _SITES["drafter"]
#: the pin's line in `forward` that drops the caches when the step has no attention metadata
BRANCH = "if forward_context.attn_metadata is None or self.use_pcp:"
#: the attention's eager segment of a breakable capture, where the attention reads its top-k index rows
EAGER = "_sparse_indexer_and_attn"

_LAYER: contextvars.ContextVar[Any] = contextvars.ContextVar("captured_kv_writes_layer", default=None)
#: each drafter attention's top-k rows as `compact_topk_indices` gathered them, kept while the attention lives
_ROWS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_HOOKS: hooks.Hooks | None = None


def _capturing() -> bool:
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    return BreakableCUDAGraphCapture.is_active()


def _forward(original: Any) -> Any:
    from vllm.forward_context import get_forward_context

    def forward(self: Any, positions: Any, hidden_states: Any) -> Any:
        if self.use_pcp or get_forward_context().attn_metadata is not None or not _capturing():
            return original(self, positions, hidden_states)
        token = _LAYER.set(self)
        try:
            return original(self, positions, hidden_states)
        finally:
            _LAYER.reset(token)

    forward.verity_captured_kv_writes = True  # type: ignore[attr-defined]
    return forward


def _fused_norm_rope(original: Any) -> Any:
    from vllm.forward_context import get_forward_context

    def fused_norm_rope(*args: Any, **kwargs: Any) -> Any:
        layer = _LAYER.get()
        if layer is not None:
            kwargs["slot_mapping"] = get_forward_context().slot_mapping.get(layer.layer_name)
            kwargs["mla_kv_cache"] = layer.kv_cache
            kwargs["mla_k_scale"] = layer._k_scale
            if kwargs.get("has_indexer"):
                kwargs["indexer_k_cache"] = layer.indexer.k_cache.kv_cache
        return original(*args, **kwargs)

    return fused_norm_rope


def _eager(decorated: Any) -> Any:
    """``decorated`` (vLLM's `EAGER`) with the kept rows put back first; the breakable capture replays the function it
    decorates, so the decoration is redone around the wrapped one."""
    inner = getattr(decorated, "__wrapped__", None)

    def eager(self: Any, *args: Any, **kwargs: Any) -> Any:
        rows = _ROWS.get(self)
        if not self.skip_topk:
            _ROWS.pop(self, None)
        elif rows is not None:
            self.topk_indices_buffer[: rows.shape[0]].copy_(rows)
        return (inner or decorated)(self, *args, **kwargs)

    if inner is None:
        return eager
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture

    return eager_break_during_capture(eager)


def _compact(original: Any) -> Any:
    def compact_topk_indices(self: Any, slot_ids: Any) -> Any:
        out = original(self, slot_ids)
        n = slot_ids.numel()
        for layer in self.layers.values():
            attn = getattr(layer.mtp_block, "self_attn", None)
            if attn is not None and getattr(attn, "topk_indices_buffer", None) is not None:
                _ROWS[attn] = attn.topk_indices_buffer[:n].clone()
        return out

    return compact_topk_indices


def _install_mtp(module: Any) -> None:
    cls = getattr(module, MTP_CLASS)
    if "topk_indices_buffer[:num_slots]" not in inspect.getsource(cls.compact_topk_indices):
        raise RuntimeError(f"{MTP_SITE}.{MTP_CLASS}.compact_topk_indices does not gather to the buffer's front: not the "
                           "vLLM whose drafter's top-k rows this keeps")
    assert _HOOKS is not None
    _HOOKS.wrap(cls, "compact_topk_indices", _compact)


def install(module: Any = None) -> hooks.Hooks:
    """The fix on `SITE` (``module``: that module, imported when None), and on `MTP_SITE` once that is imported, once per
    process. Refused (`RuntimeError`) where `forward` has no `BRANCH` or the class no `EAGER`: that vLLM is not the pin
    this fix is for."""
    global _HOOKS
    if _HOOKS is not None:
        return _HOOKS
    if module is None:
        module = importlib.import_module(SITE)
    cls = getattr(module, CLASS)
    if BRANCH not in inspect.getsource(cls.forward) or not hasattr(cls, EAGER):
        raise RuntimeError(f"{SITE}.{CLASS}.forward has no `{BRANCH}` or the class no `{EAGER}`: not the vLLM whose "
                           "captured KV writes this fixes")
    h = hooks.Hooks(tag="captured_kv_writes")
    h.wrap(module, "fused_norm_rope", _fused_norm_rope)
    h.wrap(cls, "forward", _forward)
    h.wrap(cls, EAGER, _eager)
    _HOOKS = h
    h.at_import(MTP_SITE, _install_mtp)
    return h


class _OnImport(hooks.OnImport):
    """Runs `install` on ``site`` once its own code has run."""

    def __init__(self, site: str) -> None:
        super().__init__(site, install)


def arm(site: str = SITE) -> None:
    """`install` now if ``site`` is imported, else when it is: nothing is imported here. Once per process."""
    if site in sys.modules:
        install(sys.modules[site])
    elif not any(isinstance(f, _OnImport) and f.site == site for f in sys.meta_path):
        sys.meta_path.insert(0, _OnImport(site))


def uninstall() -> None:
    """Put vLLM's `forward` and `fused_norm_rope` back and disarm the import hook."""
    global _HOOKS
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _OnImport)]
    if _HOOKS is not None:
        _HOOKS.uninstall()
    _HOOKS = None


def installed() -> bool:
    """Whether this process's DSA attention writes its KV in captured graphs."""
    return _HOOKS is not None


def register() -> None:
    """The vLLM general plugin: the fix armed in this process."""
    arm()


arm()

__all__ = ["BRANCH", "CLASS", "EAGER", "MTP_CLASS", "MTP_SITE", "SITE", "arm", "install", "installed", "register",
           "uninstall"]

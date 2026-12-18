"""The engine pins: settings that change what vLLM computes, armed while serving and stated in the advice's header."""

from __future__ import annotations

import contextvars
import inspect
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..configuration import Configuration
from ..errors import Refused
from . import hooks


@dataclass(frozen=True, kw_only=True)
class Pin:
    """Engine pin ``name``, armed by replacing the hook sites of ``roles``."""

    name: str
    roles: tuple[str, ...]
    why: str


PINS: tuple[Pin, ...] = (
    Pin(name="topp-splits", roles=("topp-split",),
        why="the split top-p pipeline runs at the split count a lone row gets, whatever the sampler batch, so a "
            "request's nucleus does not depend on its batch-mates"),
    Pin(name="sparse-mla-one-split", roles=("sparse-mla-attention",),
        why="sparse MLA attention runs at one split, so no split chosen from the batch shape reorders its reduction"),
    Pin(name="captured-kv-writes", roles=("dsa-norm-rope", "dsa-forward", "dsa-eager", "dsa-draft-topk"),
        why="a step replaying a breakable CUDA graph writes the KV cache and reads the draft passes' top-k rows as an "
            "eager step does"),
)

# The environment variables that change what vLLM computes, beside those a configuration states: the header states
# each one that is set, so serving under one the configuration does not state is refused.
VARIABLES: tuple[str, ...] = (
    "VLLM_USE_V2_MODEL_RUNNER", "VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_USE_FLASHINFER_SAMPLER",
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM", "TORCHINDUCTOR_DYNAMIC_SCALE_RBLOCK", "VLLM_USE_DEEP_GEMM",
    "VLLM_USE_DEEP_GEMM_E8M0", "VLLM_MOE_USE_DEEP_GEMM", "VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER",
    "VLLM_USE_FUSED_MOE_GROUPED_TOPK", "VLLM_TUNED_CONFIG_FOLDER", "NCCL_P2P_DISABLE", "NCCL_ALGO", "NCCL_PROTO",
)
# vLLM's switch for batch-invariant kernels, which the header states as its mode
BATCH_INVARIANT = "VLLM_BATCH_INVARIANT"

_SPLIT_MAX = 32       # vLLM's `_SPLIT_MAX_SPLITS`
_BRANCH = "if forward_context.attn_metadata is None or self.use_pcp:"
_GATHER = "topk_indices_buffer[:num_slots]"


def required(configuration: Configuration) -> tuple[str, ...]:
    """The pins ``configuration``'s serving must arm, which its header must state: every pin with sites at its build."""
    return tuple(p.name for p in PINS if _at_build(p, configuration.build.vllm))


def arm(configuration: Configuration) -> Callable[[], None]:
    """Arm `required`'s pins in this process; the returned function disarms them. Refused ``hook-site-missing``."""
    wanted = set(required(configuration))
    wrappers: dict[str, Callable[[Any], Any]] = {}
    for pin in PINS:
        if pin.name in wanted:
            wrappers.update(_WRAPPERS[pin.name]())
    return hooks.install(configuration.build.vllm, wrappers)


def armed(build: str) -> tuple[str, ...]:
    """The pins in force in this process at ``build`` (`hooks.in_force`)."""
    return tuple(p.name for p in PINS if _at_build(p, build) and hooks.in_force(build, p.roles))


def _at_build(pin: Pin, build: str) -> bool:
    return all(any(s.build == build and s.role == r for s in hooks.SITES) for r in pin.roles)


def _topp_splits() -> Mapping[str, Callable[[Any], Any]]:
    def make(original: Any) -> Any:
        def _apply_topp_split(logits: Any, k: Any, p: Any, mask_value: float, num_sm: int) -> Any:
            splits = 1
            while splits < _SPLIT_MAX and splits * 2 <= num_sm:
                splits *= 2
            # vLLM doubles its split count while splits * 2 * batch <= num_sm: this num_sm stops it at a lone row's
            return original(logits, k, p, mask_value, splits * int(logits.shape[0]))
        return _apply_topp_split
    return {"topp-split": make}


def _one_split() -> Mapping[str, Callable[[Any], Any]]:
    def make(original: Any) -> Any:
        def flash_attn_varlen_func(*args: Any, **kwargs: Any) -> Any:
            return original(*args, **{**kwargs, "num_splits": 1})
        return flash_attn_varlen_func
    return {"sparse-mla-attention": make}


def _captured_kv_writes() -> Mapping[str, Callable[[Any], Any]]:
    """Inside a breakable capture with no attention metadata, the layer's `fused_norm_rope` gets the caches, scale and
    slot mapping the metadata branch gives it; a draft pass with ``skip_topk`` on gets back the top-k rows
    `compact_topk_indices` gathered, which the captured pass overwrote."""
    layer: contextvars.ContextVar[Any] = contextvars.ContextVar("verity_dsa_layer", default=None)
    rows: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()

    def forward(original: Any) -> Any:
        if _BRANCH not in inspect.getsource(original):
            raise Refused("hook-site-missing", f"the DSA attention's forward has no `{_BRANCH}`")
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        from vllm.forward_context import get_forward_context

        def wrapped(self: Any, positions: Any, hidden_states: Any) -> Any:
            if self.use_pcp or get_forward_context().attn_metadata is not None or not BreakableCUDAGraphCapture.is_active():
                return original(self, positions, hidden_states)
            token = layer.set(self)
            try:
                return original(self, positions, hidden_states)
            finally:
                layer.reset(token)
        return wrapped

    def norm_rope(original: Any) -> Any:
        from vllm.forward_context import get_forward_context

        def fused_norm_rope(*args: Any, **kwargs: Any) -> Any:
            current = layer.get()
            if current is not None:
                kwargs.update(slot_mapping=get_forward_context().slot_mapping.get(current.layer_name),
                              mla_kv_cache=current.kv_cache, mla_k_scale=current._k_scale)
                if kwargs.get("has_indexer"):
                    kwargs["indexer_k_cache"] = current.indexer.k_cache.kv_cache
            return original(*args, **kwargs)
        return fused_norm_rope

    def eager(decorated: Any) -> Any:
        inner = getattr(decorated, "__wrapped__", None)

        def put_back(self: Any, *args: Any, **kwargs: Any) -> Any:
            kept = rows.get(self)
            if not self.skip_topk:
                rows.pop(self, None)
            elif kept is not None:
                self.topk_indices_buffer[: kept.shape[0]].copy_(kept)
            return (inner or decorated)(self, *args, **kwargs)
        if inner is None:
            return put_back
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture

        # the capture replays the function the decorator wraps, so the decoration is redone around this one
        return eager_break_during_capture(put_back)

    def draft_topk(original: Any) -> Any:
        if _GATHER not in inspect.getsource(original):
            raise Refused("hook-site-missing", f"the drafter's compact_topk_indices does not gather to `{_GATHER}`")

        def compact_topk_indices(self: Any, slot_ids: Any) -> Any:
            out = original(self, slot_ids)
            for draft in self.layers.values():
                attention = getattr(draft.mtp_block, "self_attn", None)
                if attention is not None and getattr(attention, "topk_indices_buffer", None) is not None:
                    rows[attention] = attention.topk_indices_buffer[:slot_ids.numel()].clone()
            return out
        return compact_topk_indices

    return {"dsa-norm-rope": norm_rope, "dsa-forward": forward, "dsa-eager": eager, "dsa-draft-topk": draft_topk}


_WRAPPERS: Mapping[str, Callable[[], Mapping[str, Callable[[Any], Any]]]] = {
    "topp-splits": _topp_splits, "sparse-mla-one-split": _one_split, "captured-kv-writes": _captured_kv_writes}

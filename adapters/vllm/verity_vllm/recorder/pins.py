"""Arming the engine pins (`verity_vllm.pins`) in a process, and the environment variables the header states."""

from __future__ import annotations

import contextvars
import inspect
import os
import weakref
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from ..errors import Refused
from ..pins import PINS, Pin
from . import hooks


# The environment variables that change what vLLM computes, beside those a configuration states and those a pin sets:
# the header states each one that is set, so serving under one the configuration does not state is refused.
VARIABLES: tuple[str, ...] = (
    "VLLM_USE_V2_MODEL_RUNNER", "VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_USE_FLASHINFER_SAMPLER",
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM", "VLLM_USE_BREAKABLE_CUDAGRAPH", "VLLM_USE_DEEP_GEMM",
    "VLLM_USE_DEEP_GEMM_E8M0", "VLLM_MOE_USE_DEEP_GEMM", "VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER",
    "VLLM_USE_FUSED_MOE_GROUPED_TOPK", "VLLM_TUNED_CONFIG_FOLDER", "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
    "NCCL_P2P_DISABLE",
)
# vLLM's switch for batch-invariant kernels, which the header states as its mode
BATCH_INVARIANT = "VLLM_BATCH_INVARIANT"

_SPLIT_MAX = 32       # vLLM's `_SPLIT_MAX_SPLITS`
_BRANCH = "if forward_context.attn_metadata is None or self.use_pcp:"
_GATHER = "topk_indices_buffer[:num_slots]"
_PINNED = "verity_nccl_pinned"


def required(build: str) -> tuple[str, ...]:
    """The pins serving at vLLM ``build`` must arm, which its header must state: every armable pin with sites at the
    build."""
    return tuple(p.name for p in PINS if _at_build(p, build))


def cover(build: str, named: Iterable[Pin]) -> None:
    """Refuse ``pin-missing`` before serving where a kernel names a pin serving at ``build`` cannot arm: one outside
    `PINS`, one `unarmable`, or one with no sites at the build."""
    armable = set(required(build))
    if missing := sorted({p.name for p in named if p not in PINS or p.name not in armable}):
        why = {p.name: p.unarmable for p in PINS if p.unarmable is not None}
        raise Refused("pin-missing", f"kernels name {', '.join(missing)}; serving at vLLM {build} arms only "
                                     f"{', '.join(sorted(armable)) or 'none'}"
                                     + "".join(f"; {n}: {why[n]}" for n in missing if n in why))


def arm(build: str) -> Callable[[], None]:
    """Arm `required`'s pins in this process; the returned function disarms them. Refused ``setting-mismatch`` where
    the environment sets a pin's variable otherwise, and ``hook-site-missing``, each before anything is armed."""
    wanted = [p for p in PINS if p.name in set(required(build))]
    setting = dict(pair for p in wanted for pair in p.environment)
    if clash := sorted(k for k, v in setting.items() if os.environ.get(k, v) != v):
        raise Refused("setting-mismatch", ", ".join(f"{k}={os.environ[k]!r}, which a pin sets to {setting[k]!r}"
                                                    for k in clash))
    wrappers: dict[str, Callable[[Any], Any]] = {}
    for pin in wanted:
        wrappers.update(_WRAPPERS[pin.name]())
    restore = hooks.install(build, wrappers)
    before = {k: os.environ.get(k) for k in setting}
    os.environ.update(setting)

    def disarm() -> None:
        restore()
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return disarm


def armed(build: str) -> tuple[str, ...]:
    """The pins in force in this process at ``build``: their sites wrapped (`hooks.in_force`), their variables set."""
    return tuple(p.name for p in PINS if _at_build(p, build) and hooks.in_force(build, p.roles)
                 and all(os.environ.get(k) == v for k, v in p.environment))


def _at_build(pin: Pin, build: str) -> bool:
    return pin.unarmable is None and all(any(s.build == build and s.role == r for s in hooks.SITES) for r in pin.roles)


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


def _nccl_algorithm() -> Mapping[str, Callable[[Any], Any]]:
    """A NCCL communicator built while the pin is armed is marked; an all-reduce goes to its group's NCCL communicator,
    and is refused ``pin-missing`` where that communicator was built before the pin was armed, or has no NCCL."""
    def communicator(original: Any) -> Any:
        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            original(self, *args, **kwargs)
            setattr(self, _PINNED, True)
        return __init__

    def all_reduce(original: Any) -> Any:
        def all_reduce(self: Any, input_: Any) -> Any:
            nccl = self.pynccl_comm
            if nccl is None or nccl.disabled or not getattr(nccl, _PINNED, False):
                raise Refused("pin-missing", f"nccl-algorithm: group {self.unique_name}'s NCCL communicator was not "
                                             f"built while the pin was armed")
            return nccl.all_reduce(input_)
        return all_reduce

    return {"nccl-communicator": communicator, "nccl-all-reduce": all_reduce}


_WRAPPERS: Mapping[str, Callable[[], Mapping[str, Callable[[Any], Any]]]] = {
    "topp-splits": _topp_splits, "captured-kv-writes": _captured_kv_writes, "nccl-algorithm": _nccl_algorithm}

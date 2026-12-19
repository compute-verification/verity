"""Arming the engine pins (`verity_vllm.pins`) in a process, and the environment variables the header states."""

from __future__ import annotations

import contextvars
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import sys
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from ..errors import Refused
from ..configuration import Configuration, load
from ..pins import CANONICAL_DSA_TOPK, Pin
from . import hooks
from .api import VllmApi, api_for
from .hooks import HookSite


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
_STAGED = "return buf.uva[:n]"
# the worker's current CUDA device
STAGING_DEVICE = "cuda"

# the directory `build_ext.py --out` wrote: the canonical top-k selectors' builds, each entered in its manifest.json
SELECTORS = "VERITY_VLLM_SELECTORS"
SERVING_KERNELS = Path(__file__).resolve().parents[2] / "serving_kernels" / "dsa_topk"
# each hook role of canonical-dsa-topk and the op of `torch.ops._C` it replaces
_TOPK_OPS = {"dsa-topk-prefill": "top_k_per_row_prefill", "dsa-topk-decode": "top_k_per_row_decode",
             "dsa-topk-persistent": "persistent_topk", "dsa-topk-cooperative": "cooperative_topk"}


@dataclass(frozen=True, kw_only=True)
class Serving:
    """vLLM at build ``build``: its API, its hook sites, and the pins it arms there, which its header must state:
    those of a registry whose every role has a site at the build."""

    build: str
    api: VllmApi
    sites: tuple[HookSite, ...]
    pins: tuple[Pin, ...]

    @classmethod
    def at(cls, build: str, builds: Mapping[str, VllmApi], pins: Sequence[Pin], sites: Sequence[HookSite]) -> Serving:
        """Refused ``hook-site-missing`` for a build ``builds`` holds no API of."""
        sited = tuple(s for s in sites if s.build == build)
        roles = {s.role for s in sited}
        return cls(build=build, api=api_for(build, builds), sites=sited,
                   pins=tuple(p for p in pins if set(p.roles) <= roles))


def cover(serving: Serving, kernels: Iterable[Pin]) -> None:
    """Refuse ``pin-missing`` before serving where a kernel names a pin ``serving`` does not arm."""
    if missing := sorted({p.name for p in kernels if p not in serving.pins}):
        raise Refused("pin-missing", f"kernels name {', '.join(missing)}; serving at vLLM {serving.build} arms only "
                                     f"{', '.join(sorted(p.name for p in serving.pins)) or 'none'}")


def arm(configuration: Configuration, serving: Serving) -> Callable[[], None]:
    """Arm ``serving``'s pins in this process, each by its wrapper factory (`Pin.wrappers`) called with
    ``configuration``; the returned function disarms them. Refused ``setting-mismatch`` where the environment sets a
    pin's variable otherwise, a factory's refusal (canonical-dsa-topk: ``pin-missing``, ``build-mismatch``), and
    ``hook-site-missing``, each before anything is armed."""
    wanted = serving.pins
    setting = dict(pair for p in wanted for pair in p.environment)
    if clash := sorted(k for k, v in setting.items() if os.environ.get(k, v) != v):
        raise Refused("setting-mismatch", ", ".join(f"{k}={os.environ[k]!r}, which a pin sets to {setting[k]!r}"
                                                    for k in clash))
    wrappers: dict[str, Callable[[Any], Any]] = {}
    for pin in wanted:
        wrappers.update(_factory(pin)(configuration))
    restore = hooks.install(serving.sites, wrappers)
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


def armed(serving: Serving) -> tuple[str, ...]:
    """``serving``'s pins in force in this process: their sites wrapped (`hooks.in_force`), their variables set."""
    return tuple(p.name for p in serving.pins if hooks.in_force(serving.sites, p.roles)
                 and all(os.environ.get(k) == v for k, v in p.environment))


# a second engine's setting, in the environment of every one of its processes: a JSON object of the configuration's name
# and the `Extensions` it replays with, as ``module:attribute``
REPLAY = "VERITY_VLLM_REPLAY"


def named(setting: str, name: str) -> Any:
    """The `Extensions` at ``name``, ``module:attribute``. Refused ``configuration-malformed`` naming ``setting`` where
    it is not an importable one."""
    module, _, attribute = name.partition(":")
    try:
        found = getattr(importlib.import_module(module), attribute)
    except (ImportError, AttributeError, ValueError) as e:
        raise Refused("configuration-malformed", f"{setting}: extensions {name!r}: {e!r}") from e
    if not callable(getattr(found, "serving", None)):
        raise Refused("configuration-malformed", f"{setting}: extensions {name!r} is not an Extensions")
    return found


def replay(environ: Mapping[str, str]) -> Callable[[], None] | None:
    """Nothing where ``environ`` does not set `REPLAY`, else `arm` the pins of the configuration and `Extensions` it
    names, as this process starts: a pin armed later misses what vLLM built before it."""
    doc = _replay(environ)
    if doc is None:
        return None
    configuration = load(doc["configuration"])
    return arm(configuration, named(REPLAY, doc["extensions"]).serving(configuration.build.vllm))


def replaying(environ: Mapping[str, str], configuration: Configuration, extensions: Any) -> None:
    """Refuse a second engine before it builds vLLM: ``pin-missing`` where ``environ`` does not set `REPLAY`,
    ``setting-mismatch`` where it names another configuration or other `Extensions` than these."""
    doc = _replay(environ)
    if doc is None:
        raise Refused("pin-missing", f"{REPLAY} is not set: start the replay's process with {REPLAY}="
                                     f"'{{\"configuration\": \"{configuration.name}\", \"extensions\": "
                                     f"\"module:attribute\"}}' naming the Extensions it replays with, so every vLLM "
                                     f"process arms its pins as it starts")
    if doc["configuration"] != configuration.name or named(REPLAY, doc["extensions"]) != extensions:
        raise Refused("setting-mismatch", f"{REPLAY} names {doc['configuration']} and {doc['extensions']}, not "
                                          f"{configuration.name} and the Extensions the second engine was given")


def _replay(environ: Mapping[str, str]) -> dict[str, str] | None:
    value = environ.get(REPLAY)
    if value is None:
        return None
    try:
        doc = json.loads(value)
        if not isinstance(doc, dict) or sorted(doc) != ["configuration", "extensions"] \
                or not all(isinstance(v, str) for v in doc.values()):
            raise ValueError(value)
    except ValueError as e:
        raise Refused("configuration-malformed", f"{REPLAY}: a JSON object of configuration and extensions "
                                                 f"(module:attribute): {e}") from e
    return doc


def _factory(pin: Pin) -> Callable[[Configuration], Mapping[str, Callable[[Any], Any]]]:
    module, _, name = pin.wrappers.partition(":")
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as e:
        raise Refused("pin-missing", f"{pin.name}: no wrapper factory {pin.wrappers}: {e!r}") from e


def topp_splits(configuration: Configuration) -> Mapping[str, Callable[[Any], Any]]:
    def make(original: Any) -> Any:
        def _apply_topp_split(logits: Any, k: Any, p: Any, mask_value: float, num_sm: int) -> Any:
            splits = 1
            while splits < _SPLIT_MAX and splits * 2 <= num_sm:
                splits *= 2
            # vLLM doubles its split count while splits * 2 * batch <= num_sm: this num_sm stops it at a lone row's
            return original(logits, k, p, mask_value, splits * int(logits.shape[0]))
        return _apply_topp_split
    return {"topp-split": make}


def captured_kv_writes(configuration: Configuration) -> Mapping[str, Callable[[Any], Any]]:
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


def nccl_algorithm(configuration: Configuration) -> Mapping[str, Callable[[Any], Any]]:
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


def device_staged_inputs(configuration: Configuration) -> Mapping[str, Callable[[Any], Any]]:
    """Each `UvaBuffer`'s ``uva`` a tensor on `STAGING_DEVICE` in place of a device view of its pinned ``cpu``; each
    pooled staging, once vLLM has written the pinned buffer, copies the rows it wrote to that tensor, non-blocking on
    the current stream. Refused ``hook-site-missing`` where the staging does not return the buffer's ``uva`` rows."""
    def buffer(original: Any) -> Any:
        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            import torch

            original(self, *args, **kwargs)
            self.uva = torch.zeros_like(self.cpu, device=STAGING_DEVICE)
        return __init__

    def pool(original: Any) -> Any:
        if _STAGED not in inspect.getsource(original):
            raise Refused("hook-site-missing", f"UvaBufferPool.copy_to_uva does not `{_STAGED}`")

        def copy_to_uva(self: Any, x: Any) -> Any:
            staged = original(self, x)
            return staged.copy_(self._uva_bufs[self._curr].cpu[:staged.shape[0]], non_blocking=True)
        return copy_to_uva

    return {"uva-buffer": buffer, "uva-buffer-pool": pool}


def canonical_dsa_topk(configuration: Configuration) -> Mapping[str, Callable[[Any], Any]]:
    """Each of vLLM's indexer top-k ops replaced by the canonical one (`serving_kernels/dsa_topk`):
    ``top_k_per_row_prefill``, ``persistent_topk`` and ``cooperative_topk`` by the selectors of the build `SELECTORS`
    names for ``capability``, checked to be of the sources ``digest``; ``top_k_per_row_decode`` by vLLM's kernel and
    the canonical pass after it. A call on a device the build has no library for is refused ``pin-missing``."""
    digest, capability = configuration.build.extensions.get(CANONICAL_DSA_TOPK.name), configuration.card.capability
    if digest is None:
        raise Refused("pin-missing", f"{CANONICAL_DSA_TOPK.name}: the configuration's build.extensions names no "
                                     "sources of it")
    directory = os.environ.get(SELECTORS)
    if not directory:
        raise Refused("pin-missing", f"canonical-dsa-topk: {SELECTORS} names no selector build "
                                     f"({SERVING_KERNELS / 'build_ext.py'} --out DIR)")
    manifest, key = Path(directory) / "manifest.json", f"cc{capability[0]}.{capability[1]}"
    try:
        build = json.loads(manifest.read_text())["builds"][key]
        library, built, sources = Path(directory) / build["library"], build["sha256"], build["digest"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Refused("pin-missing", f"canonical-dsa-topk: {manifest} enters no selector build for {key}: {e!r}") from e
    if sources != digest:
        raise Refused("build-mismatch", f"canonical-dsa-topk: {manifest}'s {key} build is of sources {sources}, the "
                                        f"configuration's {digest}")
    if not library.is_file() or hashlib.sha256(library.read_bytes()).hexdigest() != built:
        raise Refused("build-mismatch", f"canonical-dsa-topk: {library} is not the library {manifest} enters")
    module = _serving_kernel("dsa_topk")
    loaded = module.extension(directory)

    def ops(device: Any) -> Any:
        found = loaded(device)
        if found is None:
            raise Refused("pin-missing", f"canonical-dsa-topk: {manifest} enters no selector build for {device}")
        return found

    made = module.wrappers(module.Canon(), {}, ops)

    def replace(op: str) -> Callable[[Any], Any]:
        def make(original: Any) -> Any:
            fn = made[op](original)
            # under a TorchDispatchMode, torch finds the op's overload as an attribute of `torch.ops._C.<op>`
            for overload in getattr(original, "overloads", lambda: [])():
                setattr(fn, overload, getattr(original, overload))
            return fn
        return make

    return {role: replace(op) for role, op in _TOPK_OPS.items()}


def _serving_kernel(name: str) -> ModuleType:
    """The module ``name`` of `SERVING_KERNELS`, loaded from its file once in this process."""
    key = f"verity_vllm_serving_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, SERVING_KERNELS / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


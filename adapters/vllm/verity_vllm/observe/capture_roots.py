"""What a capture installs of the model before it observes a step: its roots (every `named_parameters()` and
`named_buffers()` entry, the drafter's too), the buffers the observed computation fills, which are no roots, and the
hooks that mark the model's root forward.  Each function takes the `Capture`, typed `Any` here because `capture`
imports this module."""

from __future__ import annotations

from typing import Any

import torch

from verity_vllm.observe.capture_draft import DRAFTER_PREFIX
from verity_vllm.observe.events import Note, Root
from verity_vllm.observe.runners import input_buffers

__all__ = ["install_external_buffers", "install_root_phase_hooks", "install_roots"]


def install_roots(capture: Any) -> None:
    """The model's parameters and buffers, then (`ObserverConfig.draft`) the drafter's, named under `DRAFTER_PREFIX`; a
    tensor the drafter shares with the model stays the model's one root."""
    seen: set[int] = set()
    for module, prefix in ((capture.model, ""), *(((capture.drafter, DRAFTER_PREFIX),) if capture.drafter is not None else ())):
        for role, items, origin in (("weight", list(module.named_parameters()), "param"),
                                    ("buffer", list(module.named_buffers()), "buffer")):
            for name, t in items:
                if not isinstance(t, torch.Tensor) or id(t) in seen:
                    continue
                seen.add(id(t))
                view = capture.storage.view_of(t, origin=origin)
                capture.root_allocs.add(view.alloc)
                capture._root_ptrs.add(t.untyped_storage().data_ptr())
                for e in capture.storage.events_pending():
                    capture._write(e)
                r = Root(view, role, prefix + name)
                capture.roots.append(r)
                if role in ("weight", "buffer"):
                    capture._root_tensors.append((view, t))
                    capture._root_named[r.name] = t
                capture._write(r)


def install_external_buffers(capture: Any) -> None:
    """The runner's input buffers and the KV caches (the model's layers', the drafter's, the runner's own): allocations
    of origin "external" and a `Note` naming them, with the KV cache's page count, which the capture keeps."""
    named: dict[str, dict] = {}
    for name, t in input_buffers(capture.runner, capture.runner_kind):
        if isinstance(t, torch.Tensor) and t.numel():
            v = capture.storage.view_of(t, origin="external")
            named[name] = {"alloc": v.alloc, "shape": list(v.shape), "dtype": v.dtype}
    kvs = getattr(capture.runner, "kv_caches", None) or []
    layer_of_alloc: dict[int, list[str]] = {}
    modules = list(capture.model.named_modules())
    if capture.drafter is not None:
        modules += [(DRAFTER_PREFIX + name, mod) for name, mod in capture.drafter.named_modules()]
    for name, mod in modules:
        kc = getattr(mod, "kv_cache", None)
        if isinstance(kc, torch.Tensor) and kc.numel():
            v = capture.storage.view_of(kc, origin="external")
            layer_of_alloc.setdefault(v.alloc, []).append(name)
            named[f"kv_cache[{name}]"] = {"alloc": v.alloc, "shape": list(v.shape), "dtype": v.dtype, "offset": v.offset,
                                          "strides": list(v.strides)}
    for i, kc in enumerate(kvs):
        if isinstance(kc, torch.Tensor) and kc.numel():
            v = capture.storage.view_of(kc, origin="external")
            named.setdefault(f"runner.kv_caches[{i}]", {"alloc": v.alloc, "shape": list(v.shape), "dtype": v.dtype})
    try:
        capture._kv_num_blocks = int(capture.runner.kv_cache_config.num_blocks)
    except (AttributeError, TypeError, ValueError):
        capture._kv_num_blocks = None
    for e in capture.storage.events_pending():
        capture._write(e)
    try:
        block_size = int(capture.runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size)
    except (AttributeError, LookupError, TypeError, ValueError):
        block_size = None
    try:  # hybrid KV cache: the KV-cache groups (layer names, block size, spec kind) for the record
        groups_note = [{"layers": [str(x) for x in g.layer_names], "block_size": int(g.kv_cache_spec.block_size),
                        "spec": type(g.kv_cache_spec).__name__} for g in capture.runner.kv_cache_config.kv_cache_groups]
    except (AttributeError, TypeError, ValueError):
        groups_note = None
    capture._write(Note("external buffers (not roots): runner input buffers and KV caches",
                        {"buffers": named, "kv_num_blocks": capture._kv_num_blocks, "block_size": block_size,
                         "kv_cache_groups": groups_note, "storage_weakref_frees": capture.storage.use_weakrefs}))


def install_root_phase_hooks(capture: Any) -> None:
    """Hooks on the model's root forward that set the recorder's phase to "forward" inside it."""
    rec = capture.rec

    def pre(mod, args):
        if rec.active and rec.phase == "other":
            rec.phase = "forward"
            rec._root_forward = True

    def post(mod, args, out):
        if rec.active and getattr(rec, "_root_forward", False):
            rec.phase = "other"
            rec._root_forward = False

    capture._root_handles = [capture.model.register_forward_pre_hook(pre), capture.model.register_forward_hook(post)]

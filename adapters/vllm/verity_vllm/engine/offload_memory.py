"""vLLM's KV offload on a card whose driver refuses to register host memory.

vLLM d9105ea80's `SimpleCPUOffloadConnector` copies K/V blocks between the GPU and host memory that it pins with
``cudaHostRegister`` (`pin_tensor`, which each of `SITES` calls on the memory it allocates), and raises where the driver
refuses the registration, as a confidential VM's does: its engine then does not start. `install` wraps `pin_tensor` in
both: a refused registration (`REFUSED`) leaves the memory pageable, which the offload's batched copies take as they
take pinned memory, and any other failure stands.

An engine gets it through a vLLM general plugin (`register`), which vLLM imports in every process it starts.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from verity_vllm.engine import hooks

#: vLLM's modules that pin the offload's host memory: its worker (the host copy) and its disk backend (the staging
#: buffers)
SITES = ("vllm.v1.simple_kv_offload.worker", "vllm.v1.simple_kv_offload.disk_backend")
#: how `pin_tensor`'s error starts where the driver refuses the registration
REFUSED = "cudaHostRegister failed"

_HOOKS: hooks.Hooks | None = None


def _pin(original: Any) -> Any:
    def pin_tensor(tensor: Any) -> None:
        try:
            original(tensor)
        except RuntimeError as refusal:
            if not str(refusal).startswith(REFUSED):
                raise

    return pin_tensor


def install(modules: Sequence[Any] | None = None) -> hooks.Hooks:
    """The fallback on `SITES` (``modules``: those modules, imported when None), once per process."""
    global _HOOKS
    if _HOOKS is not None:
        return _HOOKS
    if modules is None:
        import vllm.v1.simple_kv_offload.disk_backend
        import vllm.v1.simple_kv_offload.worker

        modules = (vllm.v1.simple_kv_offload.worker, vllm.v1.simple_kv_offload.disk_backend)
    h = hooks.Hooks(tag="offload_memory")
    for module in modules:
        h.wrap(module, "pin_tensor", _pin)
    _HOOKS = h
    return h


def uninstall() -> None:
    """Put vLLM's `pin_tensor` back."""
    global _HOOKS
    if _HOOKS is not None:
        _HOOKS.uninstall()
    _HOOKS = None


def installed() -> bool:
    """Whether this process's offload falls back to pageable host memory."""
    return _HOOKS is not None


def register() -> None:
    """The vLLM general plugin: the fallback installed in this process."""
    install()


__all__ = ["REFUSED", "SITES", "install", "installed", "register", "uninstall"]

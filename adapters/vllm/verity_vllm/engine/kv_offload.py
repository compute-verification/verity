"""vLLM's KV offload connector, on a cache whose layers' pages differ and on a card whose driver refuses to register host
memory.

vLLM d9105ea80's `SimpleCPUOffloadConnector` copies K/V blocks between the GPU and host memory by whole blocks, on a copy
thread and on streams below the compute stream's priority, so the engine loop is never paused. Its worker takes the cache
for one allocation whose layers all hold pages of one size, and pins the host memory with ``cudaHostRegister``. So its
engine does not start on a cache that holds pages of two sizes (GLM-5.3's: the attention's latent K/V and the indexer's
keys, each layer's blocks laid one after another), nor where the driver refuses the registration, as a confidential VM's
does. `KVOffloadConnector` is that connector with a worker that differs in those two places and nowhere else:

* `regions` gives the ranges a block is copied from and to, read from the layers' own views of the allocation: one range
  for each layer whose blocks no earlier range holds, so a cache of one page size gives the ranges vLLM's worker takes;
* `host_copy` leaves the host copy pageable where the driver does not support the registration (`NOT_SUPPORTED`), which
  the batched copies take as they take registered memory. Any other failure stands. The disk backend's buffers are
  vLLM's own.

A server names it by module: ``--kv-transfer-config`` with ``kv_connector`` `CONNECTOR` and ``kv_connector_module_path``
`MODULE`; every other key is `SimpleCPUOffloadConnector`'s. The class is built when vLLM first asks this module for it,
so the module imports where vLLM is not installed.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping
from typing import Any

import torch

from verity_vllm.log import init_logger

__all__ = ["CONNECTOR", "MODULE", "NOT_SUPPORTED", "connector", "host_blocks", "host_copy", "regions"]

logger = init_logger(__name__)

CONNECTOR = "KVOffloadConnector"
MODULE = __name__
#: ``cudaErrorNotSupported``, the code a driver gives a host registration it does not support
NOT_SUPPORTED = 801


def regions(views: Mapping[str, torch.Tensor], num_blocks: int, nbytes: int) -> dict[str, torch.Tensor]:
    """The ranges of a KV cache that hold its blocks, each a ``[num_blocks, bytes]`` view of the cache's allocation whose
    row b holds block b of one or more layers: copying row b of every range copies block b whole.

    ``views`` are the layers' views of the allocation (vLLM's ``allocate_kv_cache``: block b of a layer starts a fixed
    stride after block b - 1), ``num_blocks`` the scheduler's blocks and ``nbytes`` the allocation's size. A layer whose
    blocks lie inside the rows of an earlier range (the layers of one block laid side by side, or a layer that shares
    another's cache) adds none. A range is named after the layer that starts it. Refused: a layer whose block runs into
    the next one, and a range whose last row ends past the allocation."""
    found: list[tuple[int, int, int, str, torch.Tensor]] = []
    for name, view in sorted(views.items(), key=lambda item: item[1].storage_offset() * item[1].element_size()):
        size = view.element_size()
        per_block, rest = divmod(view.shape[0], num_blocks)
        if rest or not per_block:
            raise ValueError(f"the KV cache of {name} holds {view.shape[0]} blocks, no multiple of the scheduler's "
                             f"{num_blocks}")
        stride = view.stride(0) * size * per_block
        start = int(view.storage_offset()) * size
        extent = size * (1 + (per_block - 1) * view.stride(0)
                         + sum((n - 1) * s for n, s in zip(view.shape[1:], view.stride()[1:])))
        if extent > stride:
            raise ValueError(f"a block of {name}'s KV cache spans {extent} bytes and the next starts {stride} after it: "
                             "no copy of whole blocks takes one without the next")
        storage = view.untyped_storage()
        if any(key == storage.data_ptr() and s == stride and 0 <= start - at and start - at + extent <= s
               for key, at, s, _, _ in found):
            continue
        if start + num_blocks * stride > nbytes:
            raise ValueError(f"the blocks of {name}'s KV cache start at byte {start}, {stride} apart, so the last of "
                             f"{num_blocks} ends past the allocation's {nbytes} bytes")
        raw = torch.empty(0, dtype=torch.int8, device=view.device).set_(storage)
        rows = raw[start:start + num_blocks * stride].view(num_blocks, stride)
        found.append((storage.data_ptr(), start, stride, name, rows))
    return {name: rows for _, _, _, name, rows in found}


def host_blocks(num_blocks: int, nbytes: int, capacity: int) -> int:
    """The blocks a rank's host copy holds within ``capacity`` bytes, as vLLM's scheduler counts them
    (``SimpleCPUOffloadScheduler._derive_cpu_config``), so a host block the scheduler names is one the rank holds."""
    return max(1, num_blocks * capacity // nbytes)


def host_copy(gpu: Mapping[str, torch.Tensor], blocks: int,
              register: Callable[[torch.Tensor], int] | None) -> dict[str, torch.Tensor]:
    """Host memory for ``blocks`` blocks of each range of ``gpu``, zeroed. ``register`` registers one range's with the
    driver and gives ``cudaHostRegister``'s code, 0 where it did (None where vLLM pins nothing). At `NOT_SUPPORTED` the
    memory stays pageable and no other range's is asked; any other code is an error.

    The CUDA runtime keeps a failed call's code as its thread's last error, which torch's next kernel launch would
    report as its own: a launch here takes it."""
    host = {name: torch.zeros((blocks, *rows.shape[1:]), dtype=rows.dtype, device="cpu") for name, rows in gpu.items()}
    if register is None:
        return host
    for name, memory in host.items():
        if not (code := register(memory)):
            continue
        if code != NOT_SUPPORTED:
            raise RuntimeError(f"cudaHostRegister failed with code {code} on the {memory.nbytes} bytes of {name}'s host copy")
        logger.warning("the KV offload's host memory stays pageable: the driver does not support registering it")
        with contextlib.suppress(torch.AcceleratorError):
            torch.zeros(1, device=gpu[name].device)
        break
    return host


def _register(memory: torch.Tensor) -> int:
    return int(torch.cuda.cudart().cudaHostRegister(memory.data_ptr(), memory.nbytes, 0).value)


def connector() -> type:
    """`KVOffloadConnector`: vLLM's `SimpleCPUOffloadConnector` whose worker takes `regions` and `host_copy`."""
    from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import SimpleCPUOffloadConnector
    from vllm.utils.torch_utils import PIN_MEMORY
    from vllm.v1.simple_kv_offload.copy_backend import DmaCopyBackend
    from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

    class Worker(SimpleCPUOffloadWorker):
        def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
            if not kv_caches:
                return
            config = self.kv_cache_config
            nbytes = config.kv_cache_tensors[0].size
            gpu = regions(kv_caches, config.num_blocks, nbytes)
            self.device = next(iter(kv_caches.values())).device
            self.num_cpu_blocks = host_blocks(config.num_blocks, nbytes, self.cpu_capacity_bytes)
            stream: Any = torch.cuda.Stream
            low, _ = stream.priority_range()
            self.load_stream, self.store_stream = stream(priority=low), stream(priority=low)
            self.gpu_kv_caches = gpu
            per_block = sum(rows.stride(0) for rows in gpu.values())
            if self.disk_mode:
                self._init_disk_mode(gpu, per_block, self.device)
            else:
                self._init_cpu_mode(gpu, per_block, self.device)

        def _init_cpu_mode(self, gpu: dict[str, torch.Tensor], per_block: int, device: torch.device) -> None:
            logger.info("the KV offload's host copy: %d ranges, %d blocks of %d bytes", len(gpu), self.num_cpu_blocks,
                        per_block)
            self.cpu_kv_caches = host_copy(gpu, self.num_cpu_blocks, _register if PIN_MEMORY else None)
            self._backend = DmaCopyBackend()
            self._backend.init(gpu, self.cpu_kv_caches, device, self.load_stream, self.store_stream)

    class KVOffloadConnector(SimpleCPUOffloadConnector):
        worker_handler: Any

        def __init__(self, vllm_config: Any, role: Any, kv_cache_config: Any) -> None:
            super().__init__(vllm_config, role, kv_cache_config)
            if (theirs := self.worker_handler) is not None:
                self.worker_handler = Worker(
                    vllm_config, kv_cache_config, theirs.cpu_capacity_bytes,
                    kv_offload_backend="disk" if theirs.disk_mode else "cpu", disk_path=theirs.disk_path,
                    disk_capacity_bytes=theirs.disk_capacity_bytes, disk_buffer_slots=theirs.disk_buffer_slots,
                    use_page_cache=theirs.use_page_cache)

    return KVOffloadConnector


def __getattr__(name: str) -> Any:
    if name != CONNECTOR:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[CONNECTOR] = made = connector()
    return made

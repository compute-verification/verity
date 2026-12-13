"""`engine.kv_offload`: the ranges a KV cache's blocks are copied by hold every layer's block whole whatever the layers'
page sizes, and are vLLM's own where the pages are of one size; a refused registration leaves the host copy pageable; and
the connector is vLLM's with that worker in place of its own."""
from __future__ import annotations

import pytest
import torch

from tests import fake_vllm
from verity_vllm.engine import kv_offload as K

BLOCKS = 5


def _layer(raw: torch.Tensor, at: int, shape: tuple[int, ...], strides: tuple[int, ...]) -> torch.Tensor:
    """A layer's ``[B, H, N, C]`` view of the allocation, as vLLM's ``create_kv_cache_views`` makes it."""
    return torch.as_strided(raw, size=shape, stride=strides, storage_offset=at)


def _two_page_sizes() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """An allocation of three layers of 12-byte pages and then two of 4-byte pages, each layer's blocks one after
    another: GLM-5.3's kind, the attention's pages and the indexer's."""
    raw = torch.arange(3 * BLOCKS * 12 + 2 * BLOCKS * 4, dtype=torch.int16).to(torch.int8)
    views = {f"attn.{i}": _layer(raw, i * BLOCKS * 12, (BLOCKS, 1, 3, 4), (12, 12, 4, 1)) for i in range(3)}
    views |= {f"indexer.{i}": _layer(raw, 3 * BLOCKS * 12 + i * BLOCKS * 4, (BLOCKS, 1, 2, 2), (4, 4, 2, 1))
              for i in range(2)}
    return raw, views


def _ranges(found: dict[str, torch.Tensor]) -> set[tuple[int, int, tuple[int, ...]]]:
    return {(rows.data_ptr(), rows.stride(0) * rows.element_size(), tuple(rows.shape)) for rows in found.values()}


def test_layers_of_two_page_sizes_give_a_range_each_whose_rows_are_the_layers_blocks():
    raw, views = _two_page_sizes()
    found = K.regions(views, BLOCKS, raw.numel())
    assert list(found) == list(views)
    assert [tuple(rows.shape) for rows in found.values()] == [(BLOCKS, 12)] * 3 + [(BLOCKS, 4)] * 2
    for name, rows in found.items():
        assert rows.dtype == torch.int8 and rows.data_ptr() == views[name].data_ptr()
        for b in range(BLOCKS):
            assert torch.equal(rows[b], views[name][b].reshape(-1))
    assert sum(rows.stride(0) for rows in found.values()) * BLOCKS == raw.numel()


def test_copying_a_row_of_every_range_moves_that_block_and_no_other():
    raw, views = _two_page_sizes()
    found = K.regions(views, BLOCKS, raw.numel())
    host = K.host_copy(found, 2, None)
    before = raw.clone()
    for name, rows in found.items():
        host[name][1] = rows[3]
    raw.zero_()
    for name, rows in found.items():
        rows[3] = host[name][1]
    for view, was in ((views[n], _two_page_sizes()[1][n]) for n in views):
        assert torch.equal(view[3], was[3]) and not view[[0, 1, 2, 4]].any()
    assert not torch.equal(raw, before)


def test_a_cache_of_one_page_size_gives_the_ranges_vllms_worker_takes():
    """vLLM's worker views the allocation as ``[-1, num_blocks, block_bytes]``: one range a layer where each layer's
    blocks lie one after another, and one range in all where a block's layers lie side by side."""
    layers, page = 3, 8
    raw = torch.zeros(layers * BLOCKS * page, dtype=torch.int8)
    after = {f"l{i}": _layer(raw, i * BLOCKS * page, (BLOCKS, 2, 2, 2), (page, 4, 2, 1)) for i in range(layers)}
    assert _ranges(K.regions(after, BLOCKS, raw.numel())) == {
        (r.data_ptr(), page, (BLOCKS, page)) for r in raw.view(-1, BLOCKS, page)}
    beside = {f"l{i}": _layer(raw, i * page, (BLOCKS, 2, 2, 2), (layers * page, 4, 2, 1)) for i in range(layers)}
    found = K.regions(beside, BLOCKS, raw.numel())
    assert list(found) == ["l0"]
    assert _ranges(found) == {(raw.data_ptr(), layers * page, (BLOCKS, layers * page))}


def test_kernel_blocks_typed_views_and_shared_caches_change_no_range():
    raw = torch.zeros(2 * BLOCKS * 16, dtype=torch.int8)
    whole = {"a": _layer(raw, 0, (BLOCKS, 1, 4, 4), (16, 16, 4, 1)), "b": _layer(raw, BLOCKS * 16, (BLOCKS, 1, 4, 4), (16, 16, 4, 1))}
    want = _ranges(K.regions(whole, BLOCKS, raw.numel()))
    split = {"a": _layer(raw, 0, (BLOCKS * 4, 1, 1, 4), (4, 4, 4, 1)), "b": whole["b"].view(torch.float16)}
    assert _ranges(K.regions(split, BLOCKS, raw.numel())) == want
    shared = K.regions(whole | {"c": whole["a"]}, BLOCKS, raw.numel())
    assert _ranges(shared) == want and len(shared) == 2


@pytest.mark.parametrize("views, why", [
    (lambda raw: {"a": _layer(raw, 0, (BLOCKS + 1, 1, 1, 4), (4, 4, 4, 1))}, "no multiple of the scheduler's"),
    (lambda raw: {"a": _layer(raw, 0, (BLOCKS, 1, 2, 4), (4, 8, 4, 1))}, "without the next"),
    (lambda raw: {"a": _layer(raw, 4, (BLOCKS, 1, 1, 4), (8, 4, 4, 1))}, "ends past the allocation"),
])
def test_a_cache_no_copy_of_whole_blocks_takes_is_refused(views, why):
    raw = torch.zeros(BLOCKS * 8, dtype=torch.int8)
    with pytest.raises(ValueError, match=why):
        K.regions(views(raw), BLOCKS, raw.numel())


def test_the_host_copy_holds_the_blocks_the_scheduler_counts():
    assert K.host_blocks(49087, 49087 * 3098112, 4 << 30) == (4 << 30) // 3098112
    assert K.host_blocks(100, 1000, 5) == 1


def _registers(code: int, asked: list[torch.Tensor]):
    def register(memory: torch.Tensor) -> int:
        asked.append(memory)
        return code
    return register


def test_the_host_copy_is_registered_range_by_range_where_the_driver_takes_it():
    raw, views = _two_page_sizes()
    gpu = K.regions(views, BLOCKS, raw.numel())
    asked: list[torch.Tensor] = []
    host = K.host_copy(gpu, 3, _registers(0, asked))
    assert [tuple(m.shape) for m in host.values()] == [(3, 12)] * 3 + [(3, 4)] * 2
    assert all(m.dtype == torch.int8 and not m.any() for m in host.values())
    assert [id(m) for m in asked] == [id(m) for m in host.values()] and list(K.host_copy(gpu, 3, None)) == list(gpu)


def test_a_registration_the_driver_does_not_support_leaves_the_host_copy_pageable_and_takes_its_error(monkeypatch):
    """The refusal's code stays the CUDA runtime's last error, which torch's next kernel launch reports as its own: the
    engine's start failed on it. The host copy's own launch takes it, once, and no other range is asked."""
    raw, views = _two_page_sizes()
    gpu = K.regions(views, BLOCKS, raw.numel())
    asked: list[torch.Tensor] = []
    launches: list[torch.device] = []
    zeros = torch.zeros

    def launch(*size, device=None, **more):
        if size == (1,):
            launches.append(device)
            raise torch.AcceleratorError("CUDA error: operation not supported")
        return zeros(*size, device=device, **more)

    monkeypatch.setattr(torch, "zeros", launch)
    host = K.host_copy(gpu, 3, _registers(K.NOT_SUPPORTED, asked))
    assert len(asked) == 1 and list(host) == list(gpu) and launches == [raw.device]


def test_any_other_failure_of_a_registration_stands():
    raw, views = _two_page_sizes()
    with pytest.raises(RuntimeError, match="code 2 on the 36 bytes"):
        K.host_copy(K.regions(views, BLOCKS, raw.numel()), 3, lambda _: 2)


class _Worker:
    """vLLM's worker, as far as the connector and ours read it."""

    def __init__(self, vllm_config, kv_cache_config, cpu_capacity_bytes, kv_offload_backend="cpu", disk_path=None,
                 disk_capacity_bytes=0, disk_buffer_slots=2, use_page_cache=False):
        self.kv_cache_config, self.cpu_capacity_bytes = kv_cache_config, cpu_capacity_bytes
        self.disk_mode, self.disk_path = kv_offload_backend == "disk", disk_path
        self.disk_capacity_bytes, self.disk_buffer_slots = disk_capacity_bytes, disk_buffer_slots
        self.use_page_cache = use_page_cache
        self.num_cpu_blocks, self.gpu_kv_caches, self._backend = 0, None, _Backend()

    def register_kv_caches(self, kv_caches):
        raise AssertionError("vLLM's own registration ran")


class _Connector:
    def __init__(self, vllm_config, role, kv_cache_config):
        self.scheduler_manager = "vLLM's scheduler side" if role == "scheduler" else None
        self.worker_handler = _Worker(vllm_config, kv_cache_config, 100, disk_buffer_slots=3) if role == "worker" else None


class _Backend:
    def init(self, gpu, cpu, device, load_stream, store_stream):
        self.gpu, self.cpu, self.streams = gpu, cpu, (load_stream, store_stream)


class _Stream:
    def __init__(self, priority):
        self.priority = priority

    @staticmethod
    def priority_range():
        return -7, 0


class _Config:
    def __init__(self, nbytes):
        self.num_blocks, self.kv_cache_tensors = BLOCKS, [type("T", (), {"size": nbytes})()]


@pytest.fixture
def made(monkeypatch):
    fake = fake_vllm.install(monkeypatch)
    pinned: list[torch.Tensor] = []
    fake.set("vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector:SimpleCPUOffloadConnector", _Connector)
    fake.set("vllm.v1.simple_kv_offload.worker:SimpleCPUOffloadWorker", _Worker)
    fake.set("vllm.v1.simple_kv_offload.copy_backend:DmaCopyBackend", _Backend)
    fake.set("vllm.utils.torch_utils:PIN_MEMORY", True)
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(K, "_register", _registers(0, pinned))
    monkeypatch.delitem(vars(K), K.CONNECTOR, raising=False)
    yield getattr(K, K.CONNECTOR), pinned
    vars(K).pop(K.CONNECTOR, None)


def test_the_connector_is_vllms_with_our_worker_at_its_settings(made):
    connector, pinned = made
    assert connector.__name__ == K.CONNECTOR and issubclass(connector, _Connector) and vars(K)[K.CONNECTOR] is connector
    scheduler = connector("config", "scheduler", None)
    assert scheduler.worker_handler is None and scheduler.scheduler_manager == "vLLM's scheduler side"
    raw, views = _two_page_sizes()
    worker = connector("config", "worker", _Config(raw.numel())).worker_handler
    assert isinstance(worker, _Worker) and type(worker) is not _Worker
    assert (worker.cpu_capacity_bytes, worker.disk_mode, worker.disk_buffer_slots) == (100, False, 3)
    worker.register_kv_caches(views)
    assert worker.num_cpu_blocks == K.host_blocks(BLOCKS, raw.numel(), 100) == 2
    assert _ranges(worker._backend.gpu) == _ranges(K.regions(views, BLOCKS, raw.numel()))
    assert [tuple(m.shape) for m in worker._backend.cpu.values()] == [(2, 12)] * 3 + [(2, 4)] * 2
    assert [id(m) for m in pinned] == [id(m) for m in worker._backend.cpu.values()]
    assert [s.priority for s in worker._backend.streams] == [-7, -7] and worker.gpu_kv_caches is worker._backend.gpu


def test_the_module_holds_no_other_name_vllm_could_ask_for():
    with pytest.raises(AttributeError, match="SimpleCPUOffloadConnector"):
        getattr(K, "SimpleCPUOffloadConnector")

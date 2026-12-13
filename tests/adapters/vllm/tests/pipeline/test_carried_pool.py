"""The carried pool at each window edge (`carried_pool`): the pool's index and rows, on stand-ins for vLLM d9105ea80's
block pool (blocks, the free queue's linked list, the hash map) and model runner (every layer's K/V a view of one
buffer, block-major or layer-major); the edge through the engine core's seam behind the cut, on `test_cut_plugin`'s scheduler and
engine core; and `load`, on a stand-in engine whose scheduler holds its requests as vLLM's does."""
from __future__ import annotations

import enum
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from tests import fake_vllm  # noqa: E402
from tests.pipeline.test_cut_plugin import Core, Queue, Req, Sched  # noqa: E402
from verity_vllm.engine import core_gate as cg  # noqa: E402
from verity_vllm.pipeline import carried_pool as P  # noqa: E402
from verity_vllm.pipeline import cut_plugin as CP  # noqa: E402

BLOCK_BYTES = 12


class Block:
    def __init__(self, i: int) -> None:
        self.block_id, self.ref_cnt, self.is_null = i, 0, False
        self._block_hash: bytes | None = None
        self._block_hash_num_tokens: int | None = None
        self.prev_free_block: Any = None
        self.next_free_block: Any = None


class Pool:
    """vLLM's `BlockPool` as the carried pool reads it: block 0 the null block, the rest free in block order; `use`
    takes a block off the free queue, `free` puts it at the back, and `cache` gives it a hash, a second block under one
    hash turning the map's entry into a dict and a second hash on one block going to ``cached_block_hashes_by_block``."""

    def __init__(self, n: int) -> None:
        self.blocks = [Block(i) for i in range(n)]
        head, tail = Block(-1), Block(-1)
        head.next_free_block, tail.prev_free_block = tail, head
        self.free_block_queue = NS(fake_free_list_head=head, fake_free_list_tail=tail, num_free_blocks=0)
        self.cached_block_hash_to_block = NS(_cache={})
        self.cached_block_hashes_by_block: dict[int, set[bytes]] = {}
        self.null_block = self.blocks[0]
        self.null_block.is_null = True
        for b in self.blocks[1:]:
            self.free(b, held=False)

    def use(self, i: int) -> Block:
        b = self.blocks[i]
        b.prev_free_block.next_free_block, b.next_free_block.prev_free_block = b.next_free_block, b.prev_free_block
        b.prev_free_block = b.next_free_block = None
        b.ref_cnt += 1
        self.free_block_queue.num_free_blocks -= 1
        return b

    def free(self, b: Block, held: bool = True) -> None:
        b.ref_cnt -= held
        tail = self.free_block_queue.fake_free_list_tail
        last = tail.prev_free_block
        last.next_free_block, b.prev_free_block, b.next_free_block, tail.prev_free_block = b, last, tail, b
        self.free_block_queue.num_free_blocks += 1

    def cache(self, i: int, h: bytes, tokens: int | None = None) -> None:
        b, cache = self.blocks[i], self.cached_block_hash_to_block._cache
        if b._block_hash is None:
            b._block_hash, b._block_hash_num_tokens = h, tokens
        else:
            self.cached_block_hashes_by_block.setdefault(i, set()).add(h)
        old = cache.get(h)
        cache[h] = b if old is None else {**(old if isinstance(old, dict) else {old.block_id: old}), i: b}

    def reset_hash(self) -> bool:
        """vLLM's: every hash forgotten, the free queue as it stands."""
        self.cached_block_hash_to_block._cache.clear()
        self.cached_block_hashes_by_block.clear()
        for b in self.blocks:
            b._block_hash = b._block_hash_num_tokens = None
        return True


def served_pool() -> Pool:
    """A pool of 8 blocks after some serving: blocks 1-4 cached (3 and 4 under one hash, 2 under a second hash too),
    block 5 used and freed without a hash, and the free queue in the order they were freed."""
    pool = Pool(8)
    for i in (1, 2, 3, 4, 5):
        pool.use(i)
    pool.cache(1, b"\x01" * 4)
    pool.cache(2, b"\x02" * 4, tokens=3)
    pool.cache(2, b"\x12" * 4)
    pool.cache(3, b"\x03" * 4)
    pool.cache(4, b"\x03" * 4)
    for i in (5, 3, 4, 2, 1):
        pool.free(pool.blocks[i])
    return pool


def test_an_index_put_into_a_fresh_pool_makes_it_the_indexed_pool() -> None:
    pool = served_pool()
    index = json.loads(json.dumps(P.pool_index(pool)))
    assert index["free"] == [6, 7, 5, 3, 4, 2, 1] and P.carried(index) == [1, 2, 3, 4]
    assert index["hash"]["2"] == ["02020202", 3] and index["more"] == {"2": ["12121212"]}
    assert index["cache"][-1] == ["03030303", [3, 4]]
    fresh = Pool(8)
    P.put_index(fresh, index)
    assert P.pool_index(fresh) == index
    cache = fresh.cached_block_hash_to_block._cache
    assert cache[b"\x01" * 4] is fresh.blocks[1] and cache[b"\x03" * 4] == {3: fresh.blocks[3], 4: fresh.blocks[4]}
    assert fresh.cached_block_hashes_by_block == {2: {b"\x12" * 4}}
    q = fresh.free_block_queue
    back, b = [], q.fake_free_list_tail.prev_free_block
    while b is not q.fake_free_list_head:
        back.append(b.block_id)
        b = b.prev_free_block
    assert back == index["free"][::-1] and q.num_free_blocks == 7


def test_an_index_is_refused_while_a_block_is_held_and_for_a_pool_that_is_not_fresh_or_of_another_size() -> None:
    pool = served_pool()
    index = P.pool_index(pool)
    pool.use(3)
    with pytest.raises(RuntimeError, match="1 blocks are still held"):
        P.pool_index(pool)
    with pytest.raises(ValueError, match="a pool of 9 blocks"):
        P.put_index(Pool(9), index)
    with pytest.raises(ValueError, match="put into a fresh engine's pool"):
        P.put_index(served_pool(), index)
    used = Pool(8)
    used.use(6)
    with pytest.raises(ValueError, match="6 blocks free of the index's 7"):
        P.put_index(used, index)


class Generator:
    """A CUDA `torch.Generator` as the first model runner keeps one a seeded request: its seed and Philox offset."""

    def __init__(self, device=None) -> None:
        self.device, self.offset = device, 0
        self.seed: int | None = None

    def manual_seed(self, seed: int) -> None:
        self.seed = seed

    def set_offset(self, offset: int) -> None:
        self.offset = offset

    def initial_seed(self) -> int | None:
        return self.seed

    def get_offset(self) -> int:
        return self.offset


def worker(rank: int = 0, ranks: int = 1, blocks: int = 8, fill: bool = True, requests: dict | None = None,
           layer_major: bool = False) -> NS:
    """A worker whose runner holds ``blocks`` blocks of K/V in one buffer, two layers' caches views of it (of 8 and 4
    bytes a block): a block's 12 bytes one run of it, or under ``layer_major`` the first layer's blocks and then the
    second's, whose view splits a block into two kernel blocks. Each byte is a function of its place where ``fill``."""
    buf = torch.zeros(blocks * BLOCK_BYTES, dtype=torch.int8)
    if fill:
        buf.copy_(((torch.arange(blocks * BLOCK_BYTES) * 7 + 3) % 251 - 125).to(torch.int8))
    rows = buf.view(blocks, BLOCK_BYTES)
    caches = [buf[:blocks * 8].view(blocks, 2, 4), buf[blocks * 8:].view(blocks * 2, 2)] if layer_major else \
        [rows[:, :8], rows[:, 8:]]
    runner = NS(kv_caches=caches, kv_cache_config=NS(num_blocks=blocks), requests=requests or {}, device="cpu")
    return NS(rank=rank, model_runner=runner, vllm_config=NS(parallel_config=NS(tensor_parallel_size=ranks)))


def rows_of(w: NS) -> Any:
    """The runner's K/V, a row a block: its parts side by side."""
    return torch.cat(P._parts(w.model_runner), dim=1)


def test_a_ranks_rows_are_copied_out_and_put_back_at_the_same_blocks(tmp_path: Path) -> None:
    held = {"a": NS(generator=(g := Generator())), "b": NS(generator=None)}
    g.manual_seed(7)
    g.set_offset(12)
    w = worker(requests=held)
    ids = [1, 2, 3, 6]
    out = P.copy_out(w, str(tmp_path), ids, ["a", "b", "gone"], False)
    P.settle(w)
    assert out["rank"] == 0 and out["blocks"] == 4 and out["bytes"] == 4 * BLOCK_BYTES and out["parts"] == 1
    assert out["generators"] == {"a": [7, 12]}
    assert json.loads((tmp_path / "rows-0.json").read_text()) == {"rank": 0, "blocks": ids, "parts": [BLOCK_BYTES]}
    assert (tmp_path / "rows-0.bin").read_bytes() == rows_of(w)[ids].numpy().tobytes()
    assert not (tmp_path / "rows-0.bin.tmp").exists()
    fresh = worker(fill=False)
    assert P.copy_in(fresh, str(tmp_path), False) == {"rank": 0, "blocks": 4, "bytes": 4 * BLOCK_BYTES}
    assert torch.equal(rows_of(fresh)[ids], rows_of(w)[ids])
    assert not rows_of(fresh)[[0, 4, 5, 7]].any()


def test_a_layer_major_buffers_rows_are_copied_part_by_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM lays some models' K/V out a layer after another: a block's bytes are then one run in each layer's part."""
    monkeypatch.setattr(P, "CHUNK", 20)                         # two blocks of the first part a copy, five of the second
    w = worker(layer_major=True)
    first, second = P._parts(w.model_runner)
    assert first.shape == (8, 8) and second.shape == (8, 4)
    assert torch.equal(first.reshape(-1), w.model_runner.kv_caches[0].reshape(-1).view(torch.uint8))
    assert torch.equal(second.reshape(-1), w.model_runner.kv_caches[1].reshape(-1).view(torch.uint8))
    ids = [1, 2, 3, 6, 7]
    out = P.copy_out(w, str(tmp_path), ids, [], False)
    P.settle(w)
    assert out["bytes"] == 5 * BLOCK_BYTES and out["parts"] == 2
    assert json.loads((tmp_path / "rows-0.json").read_text()) == {"rank": 0, "blocks": ids, "parts": [8, 4]}
    assert (tmp_path / "rows-0.bin").read_bytes() == first[ids].numpy().tobytes() + second[ids].numpy().tobytes()
    fresh = worker(fill=False, layer_major=True)
    assert P.copy_in(fresh, str(tmp_path), False) == {"rank": 0, "blocks": 5, "bytes": 5 * BLOCK_BYTES}
    assert torch.equal(rows_of(fresh)[ids], rows_of(w)[ids]) and not rows_of(fresh)[[0, 4, 5]].any()
    with pytest.raises(RuntimeError, match=r"parts of \[8, 4\] bytes a block, and this engine's K/V is in parts of \[12\]"):
        P.copy_in(worker(fill=False), str(tmp_path), False)


def test_a_second_edge_reuses_the_host_buffer_once_the_first_is_written(tmp_path: Path) -> None:
    w = worker()
    (tmp_path / "e0").mkdir()
    (tmp_path / "e1").mkdir()
    P.copy_out(w, str(tmp_path / "e0"), [1, 2, 3], [], False)
    host = w._verity_carried_pool.host
    P._parts(w.model_runner)[0][2] += 1
    P.copy_out(w, str(tmp_path / "e1"), [2, 3], [], False)
    assert P.settle(w) == 0 and P.settle(worker(1, 2)) == 1          # the second has copied nothing
    assert w._verity_carried_pool.host is host
    assert (tmp_path / "e0" / "rows-0.bin").read_bytes()[BLOCK_BYTES:2 * BLOCK_BYTES] != \
        (tmp_path / "e1" / "rows-0.bin").read_bytes()[:BLOCK_BYTES]
    assert (tmp_path / "e1" / "rows-0.bin").read_bytes() == rows_of(w)[[2, 3]].numpy().tobytes()


def test_under_shard_each_rank_copies_its_share_and_every_rank_loads_them_all(tmp_path: Path) -> None:
    ws = [worker(r, 2) for r in range(2)]
    ids = [1, 2, 3, 5, 6]
    outs = [P.copy_out(w, str(tmp_path), ids, [], True) for w in ws]
    for w in ws:
        P.settle(w)
    assert [o["blocks"] for o in outs] == [2, 3] and outs[0]["sample"] == outs[1]["sample"]
    assert json.loads((tmp_path / "rows-1.json").read_text())["blocks"] == [3, 5, 6]
    for r in range(2):
        fresh = worker(r, 2, fill=False)
        assert P.copy_in(fresh, str(tmp_path), True)["blocks"] == 5
        assert torch.equal(rows_of(fresh)[ids], rows_of(ws[0])[ids]) and not rows_of(fresh)[[0, 4, 7]].any()
    P._parts(ws[1].model_runner)[0][5] += 1
    (tmp_path / "again").mkdir()
    again = [P.copy_out(w, str(tmp_path / "again"), ids, [], True) for w in ws]
    assert again[0]["sample"] != again[1]["sample"]


def test_rows_are_refused_where_the_views_dont_cover_one_buffer_and_where_a_rank_has_no_file(tmp_path: Path) -> None:
    w = worker()
    w.model_runner.kv_caches = [torch.zeros(8, 8, dtype=torch.int8), torch.zeros(8, 4, dtype=torch.int8)]
    with pytest.raises(RuntimeError, match="views of several allocations"):
        P.copy_out(w, str(tmp_path), [1], [], False)
    w = worker()
    w.model_runner.kv_caches = w.model_runner.kv_caches[:1]
    with pytest.raises(RuntimeError, match="cover 8 bytes a block in 1 parts, and the allocation is 96 bytes for 8 blocks"):
        P.copy_out(w, str(tmp_path), [1], [], False)
    with pytest.raises(RuntimeError, match="holds no rows for rank 0"):
        P.copy_in(worker(), str(tmp_path), False)


def test_the_first_runner_is_given_each_resumed_requests_state(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_vllm.install(monkeypatch).set("vllm.v1.worker.gpu_input_batch:CachedRequestState", lambda **kw: NS(**kw))
    monkeypatch.setattr(torch, "Generator", Generator)
    w = worker()
    assert P.carry_requests(w, [("a", [1, 2], "params", [5, 6], [7, 12]), ("b", [3], None, [], None)]) == 2
    a, b = w.model_runner.requests["a"], w.model_runner.requests["b"]
    assert (a.req_id, a.prompt_token_ids, a.sampling_params, a.output_token_ids) == ("a", [1, 2], "params", [5, 6])
    assert (a.generator.device, a.generator.seed, a.generator.offset) == ("cpu", 7, 12) and b.generator is None
    assert a.num_computed_tokens == 0 and a.block_ids == ([],) and a.mm_features == []
    v2 = NS(rank=0, model_runner=NS(req_states=object()))
    assert P.carry_requests(v2, [("a", [1], None, [], None)]) == 0


def executor(workers: list[NS]) -> NS:
    return NS(collective_rpc=lambda fn, args=(): [fn(w, *args) for w in workers])


@pytest.fixture
def seams():
    made = []

    def build(cut, directory: Path, shard: bool = False, keep=None):
        cls = type("C", (Core,), {})
        seam = cg.EngineCoreGate(proc=cls, core=cls, clock=lambda: 0.0)
        if cut is not None:
            seam.edge("cut", lambda core: cut)
        seam.edge("boundary", lambda core: P.CarriedPool(directory, shard, lambda c: seam.made(c, "cut"),
                                                         clock=lambda: 0.0, keep=keep))
        made.append(seam)
        return cls, seam
    yield build
    for seam in made:
        seam.uninstall()


def test_the_pool_is_copied_at_each_cut_once_every_request_is_waiting(seams, tmp_path: Path) -> None:
    """Every 4 steps the seam takes the cut and then the carried pool: the index holds the requests in the order the cut
    requeued them, those it preempted as preempted, and each rank's rows of the cached blocks are written."""
    sched, cut = Sched(), CP.Cut(every_steps=4)
    sched.kv_cache_manager.block_pool = served_pool()
    ws = [worker(r, 2) for r in range(2)]
    cls, seam = seams(cut, tmp_path)
    core = cls(sched)
    core.model_executor = executor(ws)
    reqs = [Req(i) for i in (3, 1, 4, 0, 2)]
    for r in reqs:
        sched.add_request(r)
    for _ in range(6):
        core.step()
    for w in ws:
        P.settle(w)
    pool = seam.made(core, "boundary")
    assert pool.edge == 1 and [e["step"] for e in pool.edges] == [4] == [e["step"] for e in cut.edges]
    index = json.loads((tmp_path / "edge-0" / "index.json").read_text())
    assert [h["id"] for h in index["held"]] == cut.edges[0]["requeued"] == ["req-3", "req-1", "req-4", "req-0", "req-2"]
    assert [(h["n"], h["status"], h["preemptions"]) for h in index["held"]] == [(4, "PREEMPTED", 1)] * 3 + [(0, "WAITING", 0)] * 2
    assert index["preempted"] == ["req-1", "req-3", "req-4"]
    assert index["at"] is None and index["generators"] == {} and index["pool"] == P.pool_index(served_pool())
    rows = index["rows"]
    assert rows["agree"] and rows["kept"] and not rows["shard"] and rows["blocks"] == 4
    assert rows["bytes"] == 2 * 4 * BLOCK_BYTES
    assert [r["rank"] for r in rows["ranks"]] == [0, 1] and "generators" not in rows["ranks"][0]
    for rank in range(2):
        assert (tmp_path / "edge-0" / f"rows-{rank}.bin").read_bytes() == rows_of(ws[rank])[[1, 2, 3, 4]].numpy().tobytes()
    assert {k: v for k, v in index.items() if k != "pool"} == pool.edges[0]


def test_an_edge_not_kept_is_copied_and_indexed_and_writes_no_rows(seams, tmp_path: Path) -> None:
    sched = Sched()
    sched.kv_cache_manager.block_pool = served_pool()
    ws = [worker(r, 2) for r in range(2)]
    cls, seam = seams(CP.Cut(every_steps=2), tmp_path, keep=[1])
    core = cls(sched)
    core.model_executor = executor(ws)
    sched.add_request(Req(0))
    for _ in range(6):
        core.step()
    for w in ws:
        P.settle(w)
    first, second = seam.made(core, "boundary").edges[:2]
    assert (first["rows"]["kept"], second["rows"]["kept"]) == (False, True)
    assert first["rows"]["bytes"] == second["rows"]["bytes"] == 2 * 4 * BLOCK_BYTES
    assert sorted(p.name for p in (tmp_path / "edge-0").iterdir()) == ["index.json"]
    assert sorted(p.name for p in (tmp_path / "edge-1").iterdir()) == [
        "index.json", "rows-0.bin", "rows-0.json", "rows-1.bin", "rows-1.json"]
    eng, _, load_seam, _ = fresh_engine(seams, tmp_path / "rerun", CP.Cut(every_steps=2), ws)
    with pytest.raises(ValueError, match="edge 0's rows were not kept"):
        P.load(eng, tmp_path / "edge-0", {"req-0": ([1], None, [9] * 8)}, seam=load_seam)


def test_an_edge_is_refused_without_a_cut_and_under_shard_where_the_ranks_differ(seams, tmp_path: Path) -> None:
    cls, _ = seams(None, tmp_path / "none")
    core = cls(Sched())
    core.scheduler.add_request(Req(0))
    with pytest.raises(RuntimeError, match="this engine core has no cut"):
        core.step()
    sched = Sched()
    sched.kv_cache_manager.block_pool = served_pool()
    ws = [worker(r, 2) for r in range(2)]
    P._parts(ws[1].model_runner)[0][1] += 1
    cls, _ = seams(CP.Cut(every_steps=2), tmp_path / "shard", shard=True)
    core = cls(sched)
    core.model_executor = executor(ws)
    sched.add_request(Req(0))
    with pytest.raises(RuntimeError, match="the 2 ranks hold different K/V"):
        for _ in range(4):
            core.step()


class Status(enum.Enum):
    WAITING = enum.auto()
    PREEMPTED = enum.auto()


class Request:
    def __init__(self, rid: str, prompt: list[int], params) -> None:
        self.request_id, self.prompt_token_ids, self.sampling_params = rid, prompt, params
        self.status = Status.WAITING
        self.num_preemptions = 0
        self.outputs: list[int] = []

    @property
    def num_output_tokens(self) -> int:
        return len(self.outputs)

    def append_output_token_ids(self, ids: list[int]) -> None:
        self.outputs.extend(ids)


def fresh_engine(seams, directory: Path, cut, workers: list[NS]):
    """An in-process engine as `engine.handle` walks one, its core behind a seam with ``cut`` and a carried pool. An
    aborted request leaves the scheduler at once, and the scheduler has it to tell the runners until the next step."""
    pool = Pool(8)
    sched = NS(requests={}, waiting=Queue(), running=[], skipped_waiting=Queue(), current_step=0,
               reset_preempted_req_ids=set(), prev_step_scheduled_req_ids=set(), finished=[],
               kv_cache_manager=NS(block_pool=pool), reset_prefix_cache=pool.reset_hash)
    sched.has_requests = lambda: bool(sched.requests or sched.finished)
    cls, seam = seams(cut, directory)
    core = cls(sched)
    core.model_executor = executor(workers)

    def add_request(rid: str, prompt: dict, params) -> None:
        sched.requests[rid] = r = Request(rid, prompt["prompt_token_ids"], params)
        sched.waiting.add_request(r)

    def abort_request(ids: list[str], internal: bool = False) -> None:
        assert internal, "the scheduler's ids are the engine's internal ones"
        sched.waiting.remove_requests([sched.requests.pop(rid) for rid in ids])
        sched.finished.extend(ids)

    def step() -> list:
        eng.steps += 1
        if eng.stuck:
            return []
        sched.finished.clear()
        return []
    eng = NS(engine_core=NS(engine_core=core), add_request=add_request, abort_request=abort_request, step=step, steps=0,
             stuck=False)
    return eng, sched, seam, core


def kept_edge(directory: Path) -> tuple[Path, list[NS]]:
    """Edge 3 as a serve of two ranks kept it at scheduler step 40: `served_pool`'s blocks cached, request ``a``
    preempted, a second time, after 2 outputs with its generator, ``b`` waiting."""
    ws = [worker(r, 2, requests={"a": NS(generator=Generator())}) for r in range(2)]
    for w in ws:
        w.model_runner.requests["a"].generator.manual_seed(7)
        w.model_runner.requests["a"].generator.set_offset(8)
    sched = NS(running=[], skipped_waiting=[], current_step=40, kv_cache_manager=NS(block_pool=served_pool()),
               reset_preempted_req_ids={"a"},
               waiting=[NS(request_id="a", num_output_tokens=2, status=Status.PREEMPTED, num_preemptions=2),
                        NS(request_id="b", num_output_tokens=0, status=Status.WAITING, num_preemptions=0)])
    pool = P.CarriedPool(directory, False, lambda c: None, clock=lambda: 0.0)
    pool.edge = 3
    pool.take(NS(scheduler=sched, model_executor=executor(ws)), None)
    for w in ws:
        P.settle(w)
    return directory / "edge-3", ws


def test_a_fresh_engine_is_started_from_a_kept_edge(seams, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The fresh engine's pool, rows, requests and runners are the edge's; its cut falls due when the rerun closes the
    window and no sooner, and the pool it then copies is numbered as the edge after."""
    fake_vllm.install(monkeypatch).set("vllm.v1.worker.gpu_input_batch:CachedRequestState", lambda **kw: NS(**kw))
    monkeypatch.setattr(torch, "Generator", Generator)
    d, served = kept_edge(tmp_path / "served")
    ws = [worker(r, 2, fill=False) for r in range(2)]
    cut = CP.Cut(every_steps=10)
    eng, sched, seam, core = fresh_engine(seams, tmp_path / "rerun", cut, ws)
    requests = {"a": ([1, 2, 3], "sampled", [9, 8, 7, 6]), "b": ([4], "greedy", [5]), "later": ([0], None, [])}
    got = P.load(eng, d, requests, seam=seam)
    assert got["edge"] == 3 and got["step"] == 40 and got["resumed"] == 1 and "pool" not in got
    assert [x["blocks"] for x in got["loaded"]] == [4, 4]
    assert P.pool_index(sched.kv_cache_manager.block_pool) == P.pool_index(served_pool())
    for w, s in zip(ws, served):
        assert torch.equal(rows_of(w)[[1, 2, 3, 4]], rows_of(s)[[1, 2, 3, 4]]) and not rows_of(w)[[0, 5, 6, 7]].any()
    a, b = sched.waiting
    assert (a.request_id, a.outputs, a.status, a.prompt_token_ids) == ("a", [9, 8], Status.PREEMPTED, [1, 2, 3])
    assert (b.request_id, b.outputs, b.status) == ("b", [], Status.WAITING) and list(sched.requests) == ["a", "b"]
    assert (a.num_preemptions, b.num_preemptions) == (2, 0)     # vLLM takes a resumed request's cache hit past its prompt
    assert sched.reset_preempted_req_ids == {"a"}               # the next scheduler output names it, as serving's did
    for w in ws:
        (rid, state), = w.model_runner.requests.items()
        assert (rid, state.prompt_token_ids, state.sampling_params, state.output_token_ids) == ("a", [1, 2, 3], "sampled", [9, 8])
        assert (state.generator.seed, state.generator.offset) == (7, 8)
    assert sched.current_step == 40 and seam.made(core, "boundary").edge == 4
    sched.current_step = 10_000                                  # however many schedules the rerun makes
    assert not cut.due(core)
    P.close(eng, seam=seam)
    assert cut.due(core)


def test_a_reruns_engine_is_emptied_and_started_from_an_edge_again(seams, tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """`clear` aborts what the engine holds, steps it until the scheduler has told the runners, empties the prefix cache
    and forgets what the scheduler and the cut kept; `load` then takes the engine as it takes a fresh one, and removes
    the closing edge the last rerun of the window left."""
    fake_vllm.install(monkeypatch).set("vllm.v1.worker.gpu_input_batch:CachedRequestState", lambda **kw: NS(**kw))
    monkeypatch.setattr(torch, "Generator", Generator)
    d, served = kept_edge(tmp_path / "served")
    ws = [worker(r, 2, fill=False) for r in range(2)]
    cut = CP.Cut(every_steps=10)
    eng, sched, seam, core = fresh_engine(seams, tmp_path / "rerun", cut, ws)
    requests = {"a": ([1, 2, 3], "sampled", [9, 8, 7, 6]), "b": ([4], "greedy", [5])}
    P.load(eng, d, requests, seam=seam)
    P.close(eng, seam=seam)
    cut.seq.update(a=0, b=1)
    cut.carried["a"] = 2
    sched.prev_step_scheduled_req_ids.add("a")
    (tmp_path / "rerun" / "edge-4").mkdir(parents=True)
    assert P.clear(eng, seam=seam) == 2 and eng.steps == 1
    assert not sched.requests and not sched.finished and not sched.prev_step_scheduled_req_ids
    assert cut.next_due == float("inf") and not cut.seq and not cut.carried
    assert not sched.kv_cache_manager.block_pool.cached_block_hash_to_block._cache
    got = P.load(eng, d, requests, seam=seam)
    assert got["resumed"] == 1 and [r.request_id for r in sched.waiting] == ["a", "b"]
    assert P.pool_index(sched.kv_cache_manager.block_pool) == P.pool_index(served_pool())
    assert not (tmp_path / "rerun" / "edge-4").exists()
    eng.stuck = True
    with pytest.raises(RuntimeError, match="still holds requests or a step in flight 64 steps after its 2 requests"):
        P.clear(eng, seam=seam)


def test_a_load_is_refused_into_an_engine_that_is_not_the_reruns(seams, tmp_path: Path) -> None:
    d, _ = kept_edge(tmp_path / "served")
    requests = {"a": ([1, 2, 3], None, [9, 8]), "b": ([4], None, [])}
    eng, sched, seam, _ = fresh_engine(seams, tmp_path / "no-cut", None, [worker()])
    with pytest.raises(RuntimeError, match="built under VERITY_CUT"):
        P.load(eng, d, requests, seam=seam)
    eng, sched, seam, _ = fresh_engine(seams, tmp_path / "short", CP.Cut(every_s=5.0), [worker()])
    with pytest.raises(ValueError, match="1 requests the edge held are not given with their outputs so far \\(a first\\)"):
        P.load(eng, d, {**requests, "a": ([1, 2, 3], None, [9])}, seam=seam)
    eng.add_request("x", {"prompt_token_ids": [1]}, None)
    with pytest.raises(RuntimeError, match="already holds 1 requests"):
        P.load(eng, d, requests, seam=seam)


def test_the_setting_is_a_directory_a_shard_switch_and_the_edges_kept() -> None:
    assert P.pool_config({}) is None
    assert P.pool_config({P.POOL_ENV: '{"dir": "/x"}'}) == {"dir": "/x", "shard": False, "keep": None}
    assert P.pool_config({P.POOL_ENV: '{"dir": "/x", "shard": true}'})["shard"] is True
    assert P.pool_config({P.POOL_ENV: '{"dir": "/x", "keep": [2, 3]}'})["keep"] == [2, 3]
    for bad, why in (('{"shard": true}', "a JSON object with dir"), ('{"dir": "/x", "every": 2}', "unknown keys"),
                     ('{"dir": "/x", "shard": 1}', "shard is true or false"), ("[]", "a JSON object with dir"),
                     ('{"dir": "/x", "keep": 2}', "keep is a list of edge numbers"),
                     ('{"dir": "/x", "keep": [true]}', "keep is a list of edge numbers")):
        with pytest.raises(ValueError, match=why):
            P.pool_config({P.POOL_ENV: bad})


def test_the_plugin_is_declared_beside_the_cuts() -> None:
    root = next(p for p in Path(__file__).resolve().parents if (p / "adapters/vllm/pyproject.toml").is_file())
    plugins = tomllib.loads((root / "adapters/vllm/pyproject.toml").read_text())["project"]["entry-points"]["vllm.general_plugins"]
    assert plugins["verity_carried_pool"] == "verity_vllm.pipeline.carried_pool:register" and "verity_cut" in plugins


def test_the_seam_gives_a_cores_edge_by_name(seams, tmp_path: Path) -> None:
    cut = CP.Cut(every_steps=3)
    cls, seam = seams(cut, tmp_path)
    core = cls(Sched())
    assert seam.made(core, "cut") is cut and isinstance(seam.made(core, "boundary"), P.CarriedPool)
    assert seam.made(core, "release") is None

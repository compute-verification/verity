"""The carried pool at each window edge, under vLLM's engine core: copied out while the engine is stopped for the cut, and
put back into a second engine, which reruns the window the edge opens.

`register`, a vLLM general plugin, adds the edge ``"boundary"`` to the engine core's seam
(`verity_vllm.engine.core_gate.SEAM`), which takes it right after the cut (`cut_plugin`) at the same stop: every request
is waiting, no block is held, and the prefix cache holds exactly the K/V the next window starts from. `CarriedPool.take`
writes that state as one directory, ``edge-K``:

- ``index.json``: the scheduler step the edge falls before and, where a step trace (`engine.step_trace`) is on the
  scheduler, its place in the trace's steps (``at``); the pool's index (`pool_index`: each cached block's hash, the hash
  map, the free queue's order); the requests the engine holds, in waiting order, each with its output count and whether
  it had run (``held``); each resumed request's sampling generator (``generators``); and what the copy took.
- ``rows-R.bin`` and ``rows-R.json``: rank R's K/V bytes of the carried blocks, one row a block in ascending block id
  (`copy_out`), and the ids. The engine stops for the copy from the card to host memory only; a thread of the worker
  writes the file, and ``rows-R.json`` appears once it is whole (`settle` waits for it).

Every rank copies the whole pool unless ``shard`` is set: then rank r copies the r-th of the carried blocks' equal
shares, so the stop is the copy of one pool's bytes spread over every card, which holds where the ranks hold equal K/V
bytes (a model whose K/V projections are replicated). Each rank hashes the same few blocks, and an edge whose ranks'
hashes differ is refused under ``shard`` and recorded (``rows.agree``) without.

`load` starts a fresh engine from an edge: the pool's index and rows go back at the same block ids, each held request is
added in order with its outputs so far, one that had run as preempted, so the scheduler resumes it as serving did, and the
first model runner, which resumes only a request it holds, is given each one's state with its generator where serving
left it (Model Runner V2 holds none: it keys each sample's noise by the request's seed and the token's position). The
rerun's cut then falls due at the step the closing edge fell before, and its own ``edge-K+1`` is what serving's is
compared with.

``VERITY_CARRIED_POOL`` is a JSON object: ``dir`` (the directory, which holds request values) and ``shard`` (false by
default). It needs ``VERITY_CUT``: the pool is copied at the cut's edges. Refused at an edge: a block still held, a
request the scheduler keeps outside its waiting queue, and K/V that is not vLLM's one block-major allocation.

vLLM loads its general plugins in each of its processes, so this module imports only the stdlib and
`verity_vllm.settings` at import; the seam, torch and vLLM are imported where an edge or a worker uses them.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from verity_vllm import settings

__all__ = ["POOL_ENV", "CarriedPool", "carried", "carry_requests", "copy_in", "copy_out", "load", "make", "pool_config",
           "pool_index", "put_index", "register", "settle"]

#: `register`'s configuration, a JSON object (`pool_config`)
POOL_ENV = "VERITY_CARRIED_POOL"
#: how many carried blocks every rank hashes at an edge, spread evenly over them
SAMPLE = 8
#: the most bytes `copy_in` reads from a file at once
CHUNK = 1 << 28


def pool_config(environ: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    """``VERITY_CARRIED_POOL``'s JSON object (in ``environ``, by default the process environment), None where it isn't
    set: ``dir`` (a directory) and ``shard`` (false by default)."""
    cfg = settings.get(POOL_ENV, environ)
    if cfg is None:
        return None
    if not isinstance(cfg, dict) or not isinstance(cfg.get("dir"), str) or not cfg["dir"]:
        raise ValueError(f"{POOL_ENV}: a JSON object with dir, a directory, not {json.dumps(cfg)[:80]!r}")
    if unknown := set(cfg) - {"dir", "shard"}:
        raise ValueError(f"{POOL_ENV}: unknown keys {sorted(unknown)}")
    if type(cfg.get("shard", False)) is not bool:
        raise ValueError(f"{POOL_ENV}: shard is true or false, not {cfg['shard']!r}")
    return {"dir": cfg["dir"], "shard": cfg.get("shard", False)}


# ------------------------------------------------------------------------------------------------- the pool's index

def _free_order(pool: Any) -> list[int]:
    fq = pool.free_block_queue
    out, b = [], fq.fake_free_list_head.next_free_block
    while b is not None and b is not fq.fake_free_list_tail:
        out.append(b.block_id)
        b = b.next_free_block
    return out


def pool_index(pool: Any) -> dict[str, Any]:
    """vLLM's block pool with no block held, without its K/V: each cached block's own hash and the tokens it covers
    (``hash``), the hash map in its order, a hash's one block or its several (``cache``), a block's further hashes
    (``more``), and the free queue from the block reused first (``free``). Hashes are hex. Refused while a block is
    held."""
    blocks = pool.blocks
    if held := [b.block_id for b in blocks if b.ref_cnt and not b.is_null]:
        raise RuntimeError(f"{len(held)} blocks are still held (block {held[0]} first): the carried pool is the prefix "
                           "cache once the cut has preempted every request")
    return {"blocks": len(blocks), "null": pool.null_block.block_id,
            "hash": {str(b.block_id): [b._block_hash.hex(), b._block_hash_num_tokens]
                     for b in blocks if b._block_hash is not None},
            "cache": [[h.hex(), v.block_id if hasattr(v, "block_id") else list(v)]
                      for h, v in pool.cached_block_hash_to_block._cache.items()],
            "more": {str(i): sorted(h.hex() for h in hs) for i, hs in pool.cached_block_hashes_by_block.items()},
            "free": _free_order(pool)}


def carried(index: Mapping[str, Any]) -> list[int]:
    """The blocks a pool's index (`pool_index`) caches, ascending: the carried pool's."""
    return sorted({i for _, v in index["cache"] for i in ([v] if isinstance(v, int) else v)})


def put_index(pool: Any, index: Mapping[str, Any]) -> None:
    """Make a fresh block pool the one ``index`` (`pool_index`) describes: the same blocks cached under the same hashes,
    and the same free queue, so that it hits, allocates and evicts as the indexed pool did. Refused for a pool of another
    size, and for one that has cached or handed out a block."""
    blocks = pool.blocks
    if len(blocks) != index["blocks"] or pool.null_block.block_id != index["null"]:
        raise ValueError(f"a pool of {len(blocks)} blocks with null block {pool.null_block.block_id}, not "
                         f"{index['blocks']} with {index['null']}: not the engine the index was taken on")
    cache = pool.cached_block_hash_to_block._cache
    free = _free_order(pool)
    if cache or sorted(free) != sorted(index["free"]):
        raise ValueError(f"the pool caches {len(cache)} hashes and has {len(free)} blocks free of the index's "
                         f"{len(index['free'])}: an index is put into a fresh engine's pool")
    for i, (h, tokens) in index["hash"].items():
        b = blocks[int(i)]
        b._block_hash, b._block_hash_num_tokens = bytes.fromhex(h), tokens
    for h, v in index["cache"]:
        cache[bytes.fromhex(h)] = blocks[v] if isinstance(v, int) else {i: blocks[i] for i in v}
    pool.cached_block_hashes_by_block.update({int(i): {bytes.fromhex(h) for h in hs} for i, hs in index["more"].items()})
    fq = pool.free_block_queue
    prev = fq.fake_free_list_head
    for i in index["free"]:
        b = blocks[i]
        prev.next_free_block, b.prev_free_block, prev = b, prev, b
    prev.next_free_block, fq.fake_free_list_tail.prev_free_block = fq.fake_free_list_tail, prev


# -------------------------------------------------------------------------------------------- a rank's rows, in a worker

def _rows(runner: Any) -> Any:
    """The runner's K/V as bytes, one row a block: vLLM allocates every layer's cache in one backing buffer, block-major,
    so a block's bytes over all layers are one contiguous run of it. Refused for any other layout."""
    import torch

    caches = list(runner.kv_caches)
    n = int(runner.kv_cache_config.num_blocks)
    if not caches:
        raise RuntimeError("the model runner holds no K/V")
    first = caches[0]
    storage = first.untyped_storage()
    stride = first.stride(0) * first.element_size() * (first.shape[0] // n)
    if any(c.untyped_storage().data_ptr() != storage.data_ptr() for c in caches) or storage.nbytes() != n * stride:
        raise RuntimeError(f"the K/V is not one allocation of {n} blocks of {stride} bytes ({storage.nbytes()} bytes): "
                           "the carried pool copies vLLM's block-major backing buffer")
    return torch.empty(0, dtype=torch.uint8, device=first.device).set_(storage).view(n, -1)


def _runs(ids: Sequence[int]) -> Iterator[tuple[int, int, int]]:
    """``ids``, ascending, as runs of consecutive blocks: each run's place in ``ids`` and its first and past-last block."""
    start = 0
    for k in range(1, len(ids) + 1):
        if k == len(ids) or ids[k] != ids[k - 1] + 1:
            yield start, ids[start], ids[k - 1] + 1
            start = k


def _share(ids: Sequence[int], rank: int, ranks: int, shard: bool) -> Sequence[int]:
    return ids[rank * len(ids) // ranks:(rank + 1) * len(ids) // ranks] if shard else ids


class _Out:
    """A worker's side of the copy, kept from edge to edge: the host buffer the rows are copied into, which is reused
    because fresh host pages cost about what the copy does, and the thread writing the last edge's file from it."""

    def __init__(self) -> None:
        self.host: Any = None
        self.writer: threading.Thread | None = None
        self.failed: BaseException | None = None

    def wait(self) -> None:
        if self.writer is not None:
            self.writer.join()
            self.writer = None
        if self.failed is not None:
            raise RuntimeError(f"the last edge's rows were not written: {self.failed!r}")

    def buffer(self, blocks: int, block_bytes: int) -> Any:
        import torch

        need = blocks * block_bytes
        if self.host is None or self.host.numel() < need:
            self.host = None
            self.host = torch.empty(need + need // 4, dtype=torch.uint8)
        return self.host[:need].view(blocks, block_bytes)

    def write(self, stem: Path, meta: dict[str, Any], rows: Any) -> None:
        def run() -> None:
            try:
                tmp = stem.with_suffix(".bin.tmp")
                with open(tmp, "wb") as f:
                    rows.numpy().tofile(f)
                os.replace(tmp, stem.with_suffix(".bin"))
                stem.with_suffix(".json").write_text(json.dumps(meta, separators=(",", ":")))
            except OSError as e:             # reported by the next edge's wait
                self.failed = e
        self.writer = threading.Thread(target=run, name="carried-pool-writer")
        self.writer.start()


def copy_out(worker: Any, directory: str, ids: Sequence[int], resumed: Sequence[str], shard: bool) -> dict[str, Any]:
    """In a worker (the executor's ``collective_rpc``): copy this rank's rows of the carried blocks ``ids`` (ascending),
    or under ``shard`` its share of them, to host memory, and start writing ``directory``/rows-RANK. Returns the rank,
    what it copied and how long it took, a SHA-512 over `SAMPLE` of the blocks, the same on every rank, and each of
    ``resumed``'s sampling generator (its seed and offset) where the runner keeps one."""
    runner, rank = worker.model_runner, int(worker.rank)
    out = getattr(worker, "_verity_carried_pool", None)
    if out is None:
        out = worker._verity_carried_pool = _Out()
    t0 = time.monotonic()
    out.wait()
    rows = _rows(runner)
    ranks = int(worker.vllm_config.parallel_config.tensor_parallel_size)
    mine = list(_share(ids, rank, ranks, shard))
    host = out.buffer(len(mine), rows.shape[1])
    t1 = time.monotonic()
    runs = 0
    for at, a, b in _runs(mine):
        host[at:at + b - a].copy_(rows[a:b])
        runs += 1
    t2 = time.monotonic()
    digest = hashlib.sha512()
    for i in ids[::max(1, len(ids) // SAMPLE)][:SAMPLE]:
        digest.update(rows[i].cpu().numpy().tobytes())
    held = getattr(runner, "requests", None) or {}
    generators = {rid: [int(g.initial_seed()), int(g.get_offset())] for rid in resumed
                  if rid in held and (g := held[rid].generator) is not None}
    out.write(Path(directory) / f"rows-{rank}", {"rank": rank, "blocks": mine, "block_bytes": int(rows.shape[1])}, host)
    return {"rank": rank, "blocks": len(mine), "bytes": len(mine) * int(rows.shape[1]), "runs": runs,
            "wait_s": t1 - t0, "copy_s": t2 - t1, "sample": digest.hexdigest(), "generators": generators}


def settle(worker: Any) -> int:
    """In a worker: wait until this rank's rows of the last edge are on disk, which `copy_out` only starts. Returns the
    rank; raises where the write failed."""
    out = getattr(worker, "_verity_carried_pool", None)
    if out is not None:
        out.wait()
    return int(worker.rank)


def copy_in(worker: Any, directory: str, shard: bool) -> dict[str, Any]:
    """In a worker: put an edge's rows (``directory``'s, `copy_out`'s) back into this rank's K/V at the same block ids:
    this rank's file, or under ``shard`` every rank's share. Returns the rank and what it loaded."""
    import numpy as np
    import torch

    rank, d = int(worker.rank), Path(directory)
    rows = _rows(worker.model_runner)
    metas = [json.loads(p.read_text()) for p in sorted(d.glob("rows-*.json"))]
    metas = metas if shard else [m for m in metas if m["rank"] == rank]
    if not metas:
        raise RuntimeError(f"{d} holds no rows for rank {rank}: its file is written once the edge's copy is whole")
    blocks = 0
    for m in metas:
        bb = int(m["block_bytes"])
        if bb != rows.shape[1]:
            raise RuntimeError(f"rows of {bb} bytes a block, and this engine's blocks are {rows.shape[1]}")
        with open(d / f"rows-{m['rank']}.bin", "rb") as f:
            for at, a, b in _runs(m["blocks"]):
                f.seek(at * bb)
                step = max(1, CHUNK // bb)
                for lo in range(a, b, step):
                    hi = min(b, lo + step)
                    raw = np.fromfile(f, dtype=np.uint8, count=(hi - lo) * bb)
                    if raw.size != (hi - lo) * bb:
                        raise RuntimeError(f"{f.name} ends inside block {lo + raw.size // bb}")
                    rows[lo:hi].copy_(torch.from_numpy(raw).view(hi - lo, bb))
        blocks += len(m["blocks"])
    return {"rank": rank, "blocks": blocks, "bytes": blocks * int(rows.shape[1])}


def carry_requests(worker: Any, states: Sequence[tuple[str, list[int], Any, list[int], list[int] | None]]) -> int:
    """In a worker: give the model runner each resumed request's state (its id, prompt, sampling parameters, outputs so
    far and its generator's seed and offset), as it keeps a request the scheduler preempted: the first model runner
    resumes only a request it holds, and samples a seeded one from the generator it made when the request was new.
    Nothing for a runner that keeps no such state (Model Runner V2). Returns how many it holds now."""
    runner = worker.model_runner
    if not isinstance(getattr(runner, "requests", None), dict):
        return 0
    import torch
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

    for rid, prompt, params, outputs, generator in states:
        g = None
        if generator is not None:
            g = torch.Generator(device=runner.device)
            g.manual_seed(generator[0])
            g.set_offset(generator[1])
        runner.requests[rid] = CachedRequestState(
            req_id=rid, prompt_token_ids=list(prompt), mm_features=[], sampling_params=params, generator=g,
            block_ids=([],), num_computed_tokens=0, output_token_ids=list(outputs))
    return len(runner.requests)


# ------------------------------------------------------------------------------------------------------------ the edge

def _at(sched: Any) -> dict[str, int] | None:
    """Where the scheduler is in its step trace, where it has one: the index the next step that schedules tokens gets,
    and the schedules that scheduled nothing since the last one."""
    from verity_vllm.engine import scheduler_step

    for part in scheduler_step.parts(sched):
        trace = getattr(part, "trace", None)
        if trace is not None and hasattr(trace, "scheduled") and hasattr(trace, "empty"):
            return {"before_step": int(trace.scheduled), "after_empty": int(trace.empty)}
    return None


class CarriedPool:
    """One engine core's carried pools, an `engine.core_gate.Edge` due whenever the core's cut is (``cut_of(core)``, its
    `cut_plugin.Cut`): `take`, after the cut's, writes ``directory``/edge-K (the module's docstring) and keeps the
    edge's record, without the pool's index, in ``edges``. ``edge`` is the next edge's number."""

    def __init__(self, directory: Path, shard: bool, cut_of: Callable[[Any], Any],
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.dir, self.shard, self.cut_of, self.clock = Path(directory), shard, cut_of, clock
        self.edge = 0
        self.edges: list[dict[str, Any]] = []

    def due(self, core: Any) -> bool:
        cut = self.cut_of(core)
        if cut is None:
            raise RuntimeError(f"{POOL_ENV} copies the pool each cut leaves, and this engine core has no cut: set "
                               "VERITY_CUT and load its plugin (verity_cut)")
        return bool(cut.due(core))

    def take(self, core: Any, drained: Any) -> None:
        from verity_vllm.engine import handle

        sched = core.scheduler
        t0 = self.clock()
        outside = [r.request_id for q in ("running", "skipped_waiting") for r in getattr(sched, q, ())]
        if outside:
            raise RuntimeError(f"{len(outside)} requests are outside the waiting queue at the edge ({outside[0]} first): "
                               "the carried pool is taken after the cut, and a rerun starts from waiting requests alone")
        index = pool_index(sched.kv_cache_manager.block_pool)
        held = [{"id": r.request_id, "n": int(r.num_output_tokens), "status": getattr(r.status, "name", str(r.status))}
                for r in sched.waiting]
        d = self.dir / f"edge-{self.edge}"
        d.mkdir(parents=True)
        t1 = self.clock()
        ranks = handle.core_executor(core).collective_rpc(
            copy_out, args=(str(d), carried(index), [h["id"] for h in held if h["status"] == "PREEMPTED"], self.shard))
        t2 = self.clock()
        ranks = sorted(ranks, key=lambda r: r["rank"])
        agree = len({r["sample"] for r in ranks}) == 1
        if self.shard and not agree:
            raise RuntimeError(f"the {len(ranks)} ranks hold different K/V for the same blocks, so a share of each is not "
                               f"the pool: set {POOL_ENV}'s shard to false")
        rec = {"edge": self.edge, "step": int(sched.current_step), "at": _at(sched), "held": held,
               "generators": ranks[0].pop("generators"),
               "rows": {"shard": self.shard, "agree": agree, "blocks": len(carried(index)),
                        "bytes": sum(r["bytes"] for r in ranks), "index_s": t1 - t0, "copy_s": t2 - t1,
                        "ranks": [{k: v for k, v in r.items() if k != "generators"} for r in ranks]}}
        (d / "index.json").write_text(json.dumps({**rec, "pool": index}, separators=(",", ":")))
        self.edges.append(rec)
        self.edge += 1


def load(engine: Any, directory: str | Path, requests: Mapping[str, tuple[Sequence[int], Any, Sequence[int]]],
         until: int, *, seam: Any = None) -> dict[str, Any]:
    """Start ``engine`` (an in-process ``LLMEngine`` that has served nothing, built under the cut's and this module's
    plugins) from the edge kept in ``directory``: the pool's index and rows put back, and each request the edge held
    added in its order from ``requests`` (its prompt ids, sampling parameters and served output ids), with the outputs
    it had at the edge. The engine's cut falls due at scheduler step ``until`` (the closing edge's ``step``), and its
    carried pool is then written as the edge after this one. Returns the edge's record with what each rank loaded."""
    from verity_vllm.engine import handle

    if seam is None:
        from verity_vllm.engine import core_gate
        seam = core_gate.SEAM
    index = json.loads((Path(directory) / "index.json").read_text())
    sched, executor, core = handle.scheduler(engine), handle.executor(engine), handle.core(engine)
    cut, edge = seam.made(core, "cut"), seam.made(core, "boundary")
    if cut is None or edge is None or cut.every_steps is None:
        raise RuntimeError(f"a rerun's engine is built under VERITY_CUT with every_steps, whose edge falls due by "
                           f"scheduler step, and {POOL_ENV}")
    if sched.requests:
        raise RuntimeError(f"the engine already holds {len(sched.requests)} requests: an edge is loaded into a fresh one")
    if short := [h["id"] for h in index["held"] if h["id"] not in requests or len(requests[h["id"]][2]) < h["n"]]:
        raise ValueError(f"{len(short)} requests the edge held are not given with their outputs so far ({short[0]} first)")
    put_index(sched.kv_cache_manager.block_pool, index["pool"])
    loaded = executor.collective_rpc(copy_in, args=(str(directory), index["rows"]["shard"]))
    states = []
    for h in index["held"]:
        rid, n = h["id"], h["n"]
        prompt, params, outputs = requests[rid]
        engine.add_request(rid, {"prompt_token_ids": list(prompt)}, params)
        q = sched.requests[rid]
        if n:
            q.append_output_token_ids(list(outputs[:n]))
        if h["status"] == "PREEMPTED":
            q.status = type(q.status).PREEMPTED
            states.append((rid, list(prompt), q.sampling_params, list(outputs[:n]), index["generators"].get(rid)))
    executor.collective_rpc(carry_requests, args=(states,))
    sched.current_step = index["step"]
    cut.next_due = float(until)
    edge.edge = index["edge"] + 1
    return {**{k: v for k, v in index.items() if k != "pool"}, "resumed": len(states),
            "loaded": sorted(loaded, key=lambda r: r["rank"])}


def make(cfg: Mapping[str, Any]) -> Callable[[Any], CarriedPool]:
    """``cfg``'s (`pool_config`'s) edge maker for the seam: ``make(cfg)(core)`` is the core's `CarriedPool`, which reads
    the core's cut from the seam."""
    def for_core(core: Any) -> CarriedPool:
        from verity_vllm.engine.core_gate import SEAM

        Path(cfg["dir"]).mkdir(parents=True, exist_ok=True)
        return CarriedPool(Path(cfg["dir"]), cfg["shard"], lambda c: SEAM.made(c, "cut"))
    return for_core


_REGISTERED: list[Any] = []


def register() -> None:
    """The carried pool at each window edge, as a vLLM general plugin (entry point group ``vllm.general_plugins``, run in
    each of its processes): with ``VERITY_CARRIED_POOL`` set (`pool_config`), this process's engine core seam takes the
    edge ``"boundary"`` (`make`). Idempotent."""
    cfg = pool_config()
    if cfg is None or _REGISTERED:
        return
    from verity_vllm.engine.core_gate import SEAM
    SEAM.edge("boundary", make(cfg))
    _REGISTERED.append(SEAM)

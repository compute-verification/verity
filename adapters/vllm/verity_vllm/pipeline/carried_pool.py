"""The carried pool at each window edge, under vLLM's engine core: copied out while the engine is stopped for the cut, and
put back into a second engine, which reruns the window the edge opens.

`register`, a vLLM general plugin, adds the edge ``"boundary"`` to the engine core's seam
(`verity_vllm.engine.core_gate.SEAM`), which takes it right after the cut (`cut_plugin`) at the same stop: every request
is waiting, no block is held, and the prefix cache holds exactly the K/V the next window starts from. `CarriedPool.take`
writes that state as one directory, ``edge-K``:

- ``index.json``: the scheduler step the edge falls before and, where a step trace (`engine.step_trace`) is on the
  scheduler, its place in the trace's steps (``at``); the pool's index (`pool_index`: each cached block's hash, the hash
  map, the free queue's order); the requests the engine holds, in waiting order, each with its output count, whether
  it had run and how often it was preempted (``held``); the requests preempted since the scheduler's last output,
  which its next one names (``preempted``); each resumed request's sampling generator (``generators``); and what the
  copy took.
- ``rows-R.bin`` and ``rows-R.json``: rank R's K/V bytes of the carried blocks (`copy_out`), and the ids. vLLM keeps
  every layer's K/V in one buffer, a block's bytes in one run of it or in one run a layer, as the model's layout has
  it; the file holds each run's bytes of every carried block in ascending block id, run after run, and
  ``rows-R.json`` each run's bytes a block (``parts``). The engine stops for the copy from the card to host memory
  only; a thread of the worker writes the file, and ``rows-R.json`` appears once it is whole (`settle` waits for it).

Every rank copies the whole pool unless ``shard`` is set: then rank r copies the r-th of the carried blocks' equal
shares, so the stop is the copy of one pool's bytes spread over every card, which holds where the ranks hold equal K/V
bytes (a model whose K/V projections are replicated). Each rank hashes the same few blocks, and an edge whose ranks'
hashes differ is refused under ``shard`` and recorded (``rows.agree``) without.

`load` starts a fresh engine from an edge: the pool's index and rows go back at the same block ids, each held request is
added in order with its outputs so far, one that had run as preempted, so the scheduler resumes it as serving did, and the
first model runner, which resumes only a request it holds, is given each one's state with its generator where serving
left it (Model Runner V2 holds none: it keys each sample's noise by the request's seed and the token's position). The
rerun's cut then falls due only when its driver says the window is over (`close`), which it reads from the step trace:
the cut's own period counts every schedule, those that scheduled nothing too, so a second engine reaches it at another
step of the window. The rerun's own ``edge-K+1`` is what serving's is compared with. `clear` empties the engine of the
window it reran, so that one engine reruns window after window (`window_rerun.Rerun` drives it).

``VERITY_CARRIED_POOL`` is a JSON object: ``dir`` (the directory, which holds request values), ``shard`` (false by
default) and ``keep``, the numbers of the edges whose rows are written (every edge's, by default): every edge is copied
to host memory and has its index either way, so its stop is the same, and one not kept holds no rows to start a rerun
from, for a server whose only storage is host memory and whose reruns are named before it serves. It needs
``VERITY_CUT``: the pool is copied at the cut's edges. Refused at an edge: a block still held, a request the scheduler
keeps outside its waiting queue, and K/V whose layers' views don't cover one allocation.

vLLM loads its general plugins in each of its processes, so this module imports only the stdlib and
`verity_vllm.settings` at import; the seam, torch and vLLM are imported where an edge or a worker uses them.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from verity_vllm import settings

__all__ = ["POOL_ENV", "CarriedPool", "carried", "carry_requests", "clear", "close", "copy_in", "copy_out", "load",
           "make", "pool_config", "pool_index", "put_index", "register", "settle"]

#: `register`'s configuration, a JSON object (`pool_config`)
POOL_ENV = "VERITY_CARRIED_POOL"
#: how many carried blocks every rank hashes at an edge, spread evenly over them
SAMPLE = 8
#: the most bytes gathered on the card for one copy to the host, and read from a file for one copy back
CHUNK = 1 << 28


def pool_config(environ: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    """``VERITY_CARRIED_POOL``'s JSON object (in ``environ``, by default the process environment), None where it isn't
    set: ``dir`` (a directory), ``shard`` (false by default) and ``keep`` (edge numbers, or None for every edge)."""
    cfg = settings.get(POOL_ENV, environ)
    if cfg is None:
        return None
    if not isinstance(cfg, dict) or not isinstance(cfg.get("dir"), str) or not cfg["dir"]:
        raise ValueError(f"{POOL_ENV}: a JSON object with dir, a directory, not {json.dumps(cfg)[:80]!r}")
    if unknown := set(cfg) - {"dir", "shard", "keep"}:
        raise ValueError(f"{POOL_ENV}: unknown keys {sorted(unknown)}")
    if type(cfg.get("shard", False)) is not bool:
        raise ValueError(f"{POOL_ENV}: shard is true or false, not {cfg['shard']!r}")
    keep = cfg.get("keep")
    if keep is not None and not (isinstance(keep, list) and all(type(k) is int and k >= 0 for k in keep)):
        raise ValueError(f"{POOL_ENV}: keep is a list of edge numbers, not {keep!r}")
    return {"dir": cfg["dir"], "shard": cfg.get("shard", False), "keep": keep}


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

def _parts(runner: Any) -> list[Any]:
    """The runner's K/V as bytes: the parts of vLLM's one backing buffer, in its order, each a view of a row a block. A
    layer's view puts block b at its first byte plus b strides, so a part is what the layers whose blocks are a same
    stride apart address in a block, joined where they touch: one part of whole blocks where the buffer is block-major,
    and one a layer where it is layer-major. Refused where the layers' views are of several allocations or leave bytes
    of the buffer to no block."""
    import torch

    caches = list(runner.kv_caches)
    n = int(runner.kv_cache_config.num_blocks)
    if not caches:
        raise RuntimeError("the model runner holds no K/V")
    storage = caches[0].untyped_storage()
    spans = set()
    for c in caches:
        if c.untyped_storage().data_ptr() != storage.data_ptr():
            raise RuntimeError("the layers' K/V are views of several allocations: the carried pool copies vLLM's one "
                               "backing buffer")
        each, step = c.shape[0] // n, c.stride(0) * c.element_size()
        last = sum((size - 1) * stride for size, stride in zip(c.shape[1:], c.stride()[1:]))
        spans.add((step * each, c.data_ptr() - storage.data_ptr(), step * (each - 1) + (last + 1) * c.element_size()))
    parts: list[list[int]] = []
    for stride, at, width in sorted(spans):
        if parts and parts[-1][0] == stride and at <= parts[-1][1] + parts[-1][2]:
            parts[-1][2] = max(parts[-1][2], at + width - parts[-1][1])
        else:
            parts.append([stride, at, width])
    if any(width > stride for stride, _, width in parts) or n * sum(p[2] for p in parts) != storage.nbytes():
        raise RuntimeError(f"the layers' K/V cover {sum(p[2] for p in parts)} bytes a block in {len(parts)} parts, and "
                           f"the allocation is {storage.nbytes()} bytes for {n} blocks: the carried pool copies every "
                           "byte of vLLM's backing buffer")
    raw = torch.empty(0, dtype=torch.uint8, device=caches[0].device).set_(storage)
    return [torch.as_strided(raw, (n, width), (stride, 1), at) for stride, at, width in sorted(parts, key=lambda p: p[1])]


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

    def buffer(self, need: int) -> Any:
        import torch

        if self.host is None or self.host.numel() < need:
            self.host = None
            self.host = torch.empty(need + need // 4, dtype=torch.uint8)
        return self.host[:need]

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


def copy_out(worker: Any, directory: str, ids: Sequence[int], resumed: Sequence[str], shard: bool,
             keep: bool = True) -> dict[str, Any]:
    """In a worker (the executor's ``collective_rpc``): copy this rank's rows of the carried blocks ``ids`` (ascending),
    or under ``shard`` its share of them, to host memory, part by part (`_parts`), each part's rows gathered on the card
    and copied as one run, and, under ``keep``, start writing ``directory``/rows-RANK. Returns the rank, what it copied
    and how long it took, a SHA-512 over `SAMPLE` of the blocks, the same on every rank, and each of ``resumed``'s
    sampling generator (its seed and offset) where the runner keeps one."""
    import torch

    runner, rank = worker.model_runner, int(worker.rank)
    out = getattr(worker, "_verity_carried_pool", None)
    if out is None:
        out = worker._verity_carried_pool = _Out()
    t0 = time.monotonic()
    out.wait()
    parts = _parts(runner)
    widths = [int(p.shape[1]) for p in parts]
    ranks = int(worker.vllm_config.parallel_config.tensor_parallel_size)
    mine = list(_share(ids, rank, ranks, shard))
    host = out.buffer(len(mine) * sum(widths))
    t1 = time.monotonic()
    pick = torch.as_tensor(mine, dtype=torch.long, device=parts[0].device)
    at = 0
    for part, width in zip(parts, widths):
        step = max(1, CHUNK // width)
        for lo in range(0, len(mine), step):
            got = part.index_select(0, pick[lo:lo + step])
            host[at:at + got.numel()].view(got.shape).copy_(got)
            at += got.numel()
    t2 = time.monotonic()
    digest = hashlib.sha512()
    sample = torch.as_tensor(ids[::max(1, len(ids) // SAMPLE)][:SAMPLE], dtype=torch.long, device=parts[0].device)
    for part in parts:
        digest.update(part.index_select(0, sample).cpu().numpy().tobytes())
    held = getattr(runner, "requests", None) or {}
    generators = {rid: [int(g.initial_seed()), int(g.get_offset())] for rid in resumed
                  if rid in held and (g := held[rid].generator) is not None}
    if keep:
        out.write(Path(directory) / f"rows-{rank}", {"rank": rank, "blocks": mine, "parts": widths}, host)
    return {"rank": rank, "blocks": len(mine), "bytes": len(mine) * sum(widths), "parts": len(parts),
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
    parts = _parts(worker.model_runner)
    widths = [int(p.shape[1]) for p in parts]
    metas = [json.loads(p.read_text()) for p in sorted(d.glob("rows-*.json"))]
    metas = metas if shard else [m for m in metas if m["rank"] == rank]
    if not metas:
        raise RuntimeError(f"{d} holds no rows for rank {rank}: its file is written once the edge's copy is whole")
    blocks = 0
    for m in metas:
        if m["parts"] != widths:
            raise RuntimeError(f"rows in parts of {m['parts']} bytes a block, and this engine's K/V is in parts of {widths}")
        pick = torch.as_tensor(m["blocks"], dtype=torch.long, device=parts[0].device)
        with open(d / f"rows-{m['rank']}.bin", "rb") as f:
            for part, width in zip(parts, widths):
                step = max(1, CHUNK // width)
                for lo in range(0, len(pick), step):
                    to = pick[lo:lo + step]
                    raw = np.fromfile(f, dtype=np.uint8, count=len(to) * width)
                    if raw.size != len(to) * width:
                        raise RuntimeError(f"{f.name} ends inside its rows")
                    part.index_copy_(0, to, torch.from_numpy(raw).view(len(to), width).to(part.device))
        blocks += len(m["blocks"])
    return {"rank": rank, "blocks": blocks, "bytes": blocks * sum(widths)}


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
    edge's record, without the pool's index, in ``edges``. ``edge`` is the next edge's number, and ``keep`` the edges
    whose rows are written, None for every edge."""

    def __init__(self, directory: Path, shard: bool, cut_of: Callable[[Any], Any],
                 clock: Callable[[], float] = time.monotonic, keep: Sequence[int] | None = None) -> None:
        self.dir, self.shard, self.cut_of, self.clock = Path(directory), shard, cut_of, clock
        self.keep = None if keep is None else frozenset(keep)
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
        held = [{"id": r.request_id, "n": int(r.num_output_tokens), "status": getattr(r.status, "name", str(r.status)),
                 "preemptions": int(r.num_preemptions)} for r in sched.waiting]
        d = self.dir / f"edge-{self.edge}"
        d.mkdir(parents=True)
        t1 = self.clock()
        kept = self.keep is None or self.edge in self.keep
        ranks = handle.core_executor(core).collective_rpc(
            copy_out, args=(str(d), carried(index), [h["id"] for h in held if h["status"] == "PREEMPTED"], self.shard,
                            kept))
        t2 = self.clock()
        ranks = sorted(ranks, key=lambda r: r["rank"])
        agree = len({r["sample"] for r in ranks}) == 1
        if self.shard and not agree:
            raise RuntimeError(f"the {len(ranks)} ranks hold different K/V for the same blocks, so a share of each is not "
                               f"the pool: set {POOL_ENV}'s shard to false")
        rec = {"edge": self.edge, "step": int(sched.current_step), "at": _at(sched), "held": held,
               "preempted": sorted(sched.reset_preempted_req_ids), "generators": ranks[0].pop("generators"),
               "rows": {"shard": self.shard, "agree": agree, "kept": kept, "blocks": len(carried(index)),
                        "bytes": sum(r["bytes"] for r in ranks), "index_s": t1 - t0, "copy_s": t2 - t1,
                        "ranks": [{k: v for k, v in r.items() if k != "generators"} for r in ranks]}}
        (d / "index.json").write_text(json.dumps({**rec, "pool": index}, separators=(",", ":")))
        self.edges.append(rec)
        self.edge += 1


def _seam(seam: Any) -> Any:
    if seam is None:
        from verity_vllm.engine import core_gate
        seam = core_gate.SEAM
    return seam


def load(engine: Any, directory: str | Path, requests: Mapping[str, tuple[Sequence[int], Any, Sequence[int]]],
         *, seam: Any = None) -> dict[str, Any]:
    """Start ``engine`` (an in-process ``LLMEngine`` that has served nothing, built under the cut's and this module's
    plugins, or one `clear` has emptied) from the edge kept in ``directory``: the pool's index and rows put back, and
    each request the edge held added in its order from ``requests`` (its prompt ids, sampling parameters and served
    output ids), with the outputs it had at the edge. The engine's cut falls due at `close` and no sooner, and its
    carried pool is then written as the edge after this one, in place of one an earlier rerun of the window left.
    Returns the edge's record with what each rank loaded."""
    from verity_vllm.engine import handle

    seam = _seam(seam)
    index = json.loads((Path(directory) / "index.json").read_text())
    sched, executor, core = handle.scheduler(engine), handle.executor(engine), handle.core(engine)
    cut, edge = seam.made(core, "cut"), seam.made(core, "boundary")
    if cut is None or edge is None:
        raise RuntimeError(f"a rerun's engine is built under VERITY_CUT and {POOL_ENV}, as the served one was")
    if sched.requests:
        raise RuntimeError(f"the engine already holds {len(sched.requests)} requests: an edge is loaded into a fresh "
                           "one, or one `clear` has emptied")
    if not index["rows"]["kept"]:
        raise ValueError(f"edge {index['edge']}'s rows were not kept ({POOL_ENV}'s keep): a rerun starts from an edge "
                         "that was")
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
        q.num_preemptions = h["preemptions"]
        if h["status"] == "PREEMPTED":
            q.status = type(q.status).PREEMPTED
            states.append((rid, list(prompt), q.sampling_params, list(outputs[:n]), index["generators"].get(rid)))
    executor.collective_rpc(carry_requests, args=(states,))
    sched.reset_preempted_req_ids = set(index["preempted"])
    sched.current_step = index["step"]
    cut.next_due = math.inf
    edge.edge = index["edge"] + 1
    shutil.rmtree(edge.dir / f"edge-{edge.edge}", ignore_errors=True)
    return {**{k: v for k, v in index.items() if k != "pool"}, "resumed": len(states),
            "loaded": sorted(loaded, key=lambda r: r["rank"])}


#: the most steps `clear` gives an engine to drop the requests it aborted
CLEAR_STEPS = 64


def clear(engine: Any, *, seam: Any = None) -> int:
    """Empty a rerun's ``engine`` of the window it reran, so that `load` starts it from another edge: every request it
    holds is aborted, the engine stepped until its runners have dropped them and no step is in flight, the prefix cache
    emptied, and what the scheduler and the cut keep of a request from step to step forgotten. Returns how many
    requests it aborted."""
    from verity_vllm.engine import handle

    sched, core = handle.scheduler(engine), handle.core(engine)
    cut = _seam(seam).made(core, "cut")
    cut.next_due = math.inf
    ids = list(sched.requests)
    engine.abort_request(ids, internal=True)
    for _ in range(CLEAR_STEPS):
        if not sched.has_requests() and not getattr(core, "batch_queue", None):
            break
        engine.step()
    else:
        raise RuntimeError(f"the engine still holds requests or a step in flight {CLEAR_STEPS} steps after its "
                           f"{len(ids)} requests were aborted")
    if not sched.reset_prefix_cache():
        raise RuntimeError("the prefix cache could not be emptied: a block is still held with every request aborted")
    sched.prev_step_scheduled_req_ids.clear()
    cut.seq.clear()
    cut.carried.clear()
    return len(ids)


def close(engine: Any, *, seam: Any = None) -> None:
    """The window a rerun's ``engine`` (`load`) is in is over: its cut is due at its next step, so the engine drains,
    cuts and writes its carried pool before it schedules another."""
    from verity_vllm.engine import handle

    _seam(seam).made(handle.core(engine), "cut").next_due = 0.0


def make(cfg: Mapping[str, Any]) -> Callable[[Any], CarriedPool]:
    """``cfg``'s (`pool_config`'s) edge maker for the seam: ``make(cfg)(core)`` is the core's `CarriedPool`, which reads
    the core's cut from the seam."""
    def for_core(core: Any) -> CarriedPool:
        from verity_vllm.engine.core_gate import SEAM

        Path(cfg["dir"]).mkdir(parents=True, exist_ok=True)
        return CarriedPool(Path(cfg["dir"]), cfg["shard"], lambda c: SEAM.made(c, "cut"), keep=cfg["keep"])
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

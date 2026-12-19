"""The KV state at a boundary: its copy-out while serving, its file format, and its one reader.

At a boundary every request is preempted, so no block is held: the prefix cache holds every cached block's KV, and each
request's uncached tail is recomputed when it resumes. A cached block's rows change only when the block pool hands it out again, so a boundary copies the cached blocks handed
out since the epoch's boundary before (every cached block at an epoch's first); its index names, for each cached
block, the boundary of the epoch whose files hold its rows.
"""

from __future__ import annotations

import json
import mmap
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import Refused
from ..store import Layout
from .trace import Trace

if TYPE_CHECKING:
    import torch

    from .api import VllmApi, Waiting

INDEX = "index.json"
# the most bytes of one part copied to host memory at once
CHUNK = 1 << 28


@dataclass(frozen=True, kw_only=True)
class PoolIndex:
    """vLLM's block pool with no block held, without its KV: each cached block's hash (hex) and the tokens it covers,
    the hash map in its order (a hash's one block, or its several), a block's further hashes, and the free queue from
    the block reused first."""

    blocks: int
    null: int
    hashes: Mapping[int, tuple[str, int]]
    cache: tuple[tuple[str, int | tuple[int, ...]], ...]
    more: Mapping[int, tuple[str, ...]]
    free: tuple[int, ...]


@dataclass(frozen=True, kw_only=True)
class WaitingRequest:
    """A request waiting at a boundary, ``outputs`` of its tokens emitted; ``preempted`` where it had run."""

    request: int
    outputs: int
    preempted: bool


@dataclass(frozen=True, kw_only=True)
class KvState:
    """The state replay block ``boundary`` starts from, before step ``before_step``: the block pool, the waiting
    requests in queue order, the requests the scheduler's next output names as preempted, the boundary whose files
    hold each cached block's rows, and the bytes a block of each part of a rank's KV buffer."""

    boundary: int
    before_step: int
    pool: PoolIndex
    waiting: tuple[WaitingRequest, ...]
    preempted: tuple[int, ...]
    rows: Mapping[int, int]
    parts: tuple[int, ...]


class Boundaries:
    """The boundaries of engine core ``core``: `take` stops the drained core for one."""

    def __init__(self, core: Any, api: VllmApi) -> None:
        self.core, self.api = core, api
        self.pool = api.block_pool(core)
        self.written: set[int] = set()
        self.copied: dict[int, int] = {}
        self.waiting: tuple[tuple[Waiting, ...], tuple[str, ...]] = ((), ())

    def handed_out(self, pool: Any, blocks: Sequence[int]) -> None:
        """``pool`` handed out ``blocks``: noted where it is this core's."""
        if pool is self.pool:
            self.written.update(blocks)

    def stop(self) -> tuple[Waiting, ...]:
        """With nothing in flight: preempt every running request and requeue the waiting ones in arrival order (vLLM's
        order of its request table); the waiting requests."""
        self.waiting = self.api.stop(self.core)
        return self.waiting[0]

    def take(self, layout: Layout, trace: Trace, boundary: int) -> KvState:
        """After `stop`: write boundary ``boundary`` of ``trace``'s epoch, its index and each rank's new rows, and its
        advice record."""
        ids = trace.requests
        pool = self.api.index(self.pool)
        cached = sorted({b for _, v in pool.cache for b in ((v,) if isinstance(v, int) else v)})
        if boundary == 0:
            self.written.update(self.copied)
            self.copied = {}
        if unseen := [b for b in cached if b not in self.written and b not in self.copied]:
            raise Refused("boundary-unrecordable", f"boundary {boundary}: cached block {unseen[0]} was never handed out")
        new = [b for b in cached if b in self.written]
        where = layout.boundary(boundary)
        where.mkdir(parents=True)
        parts = {tuple(p) for p in self.api.ranks(self.core, copy_rank, self.api, str(where), new)}
        if len(parts) != 1:
            raise Refused("boundary-unrecordable",
                          f"boundary {boundary}: the ranks' KV buffers differ in layout: {sorted(parts)}")
        self.copied = {b: boundary if b in self.written else self.copied[b] for b in cached}
        self.written.clear()
        waiting, preempted = self.waiting
        state = KvState(boundary=boundary, before_step=trace.scheduled, pool=pool,
                        waiting=tuple(WaitingRequest(request=ids[w.request_id], outputs=w.outputs, preempted=w.preempted)
                                      for w in waiting),
                        preempted=tuple(sorted(ids[r] for r in preempted)), rows=dict(self.copied),
                        parts=parts.pop())
        (where / INDEX).write_text(_index(state))
        trace.boundary(boundary)
        return state


def copy_rank(worker: Any, api: VllmApi, directory: str, ids: Sequence[int]) -> tuple[int, ...]:
    """In a worker, through the executor's ``collective_rpc``: `copy_out` of its KV."""
    caches, blocks = api.kv(worker)
    return copy_out(caches, blocks, ids, Path(directory) / f"rank-{api.rank(worker)}")


def copy_out(caches: Sequence[torch.Tensor], blocks: int, ids: Sequence[int], stem: Path) -> tuple[int, ...]:
    """Write the rows of blocks ``ids`` (ascending) of the ``blocks``-block KV buffer the layers' ``caches`` view to
    ``stem``.bin, part after part, and ``stem``.json once it is whole; the bytes a block of each part. Refused
    ``values-unavailable`` where the views are of several allocations or leave bytes of it to no block."""
    import torch

    parts = buffer_parts(caches, blocks)
    pick = torch.as_tensor(list(ids), dtype=torch.long, device=parts[0].device)
    tmp = stem.with_suffix(".bin.tmp")
    with open(tmp, "wb") as f:
        for part in parts:
            step = max(1, CHUNK // int(part.shape[1]))
            for lo in range(0, len(ids), step):
                f.write(part.index_select(0, pick[lo:lo + step]).cpu().numpy().tobytes())
    os.replace(tmp, stem.with_suffix(".bin"))
    widths = tuple(int(p.shape[1]) for p in parts)
    stem.with_suffix(".json").write_text(json.dumps({"blocks": list(ids), "parts": widths}, separators=(",", ":")))
    return widths


def buffer_parts(caches: Sequence[torch.Tensor], blocks: int) -> list[torch.Tensor]:
    """The KV buffer as bytes: its parts in address order, each a view of a row a block. A layer's view puts block b at
    its first byte plus b strides, so a part is what the layers whose blocks are a same stride apart address in a
    block, joined where they touch: one part where the buffer is block-major, one a layer where it is layer-major."""
    import torch

    if not caches:
        raise Refused("boundary-unrecordable", "the model runner holds no KV")
    storage = caches[0].untyped_storage()
    spans = set()
    for c in caches:
        if c.untyped_storage().data_ptr() != storage.data_ptr():
            raise Refused("boundary-unrecordable", "the layers' KV are views of several allocations")
        each, step = c.shape[0] // blocks, c.stride(0) * c.element_size()
        last = sum((size - 1) * stride for size, stride in zip(c.shape[1:], c.stride()[1:]))
        spans.add((step * each, c.data_ptr() - storage.data_ptr(), step * (each - 1) + (last + 1) * c.element_size()))
    joined: list[list[int]] = []
    for stride, at, width in sorted(spans):
        if joined and joined[-1][0] == stride and at <= joined[-1][1] + joined[-1][2]:
            joined[-1][2] = max(joined[-1][2], at + width - joined[-1][1])
        else:
            joined.append([stride, at, width])
    if any(width > stride for stride, _, width in joined) or blocks * sum(p[2] for p in joined) != storage.nbytes():
        raise Refused("boundary-unrecordable", f"the layers' KV cover {sum(p[2] for p in joined)} bytes a block of a "
                                               f"{storage.nbytes()}-byte buffer of {blocks} blocks")
    raw = torch.empty(0, dtype=torch.uint8, device=caches[0].device).set_(storage)
    return [torch.as_strided(raw, (blocks, width), (stride, 1), at)
            for stride, at, width in sorted(joined, key=lambda p: p[1])]


def read_boundary(layout: Layout, boundary: int) -> KvState:
    """The state boundary ``boundary`` of ``layout``'s epoch holds. Refused ``values-unavailable`` for an index that is not
    one whole."""
    path = layout.boundary(boundary) / INDEX
    try:
        doc = json.loads(path.read_text())
        pool = doc["pool"]
        return KvState(
            boundary=doc["boundary"], before_step=doc["before_step"],
            pool=PoolIndex(blocks=pool["blocks"], null=pool["null"],
                      hashes={int(b): (h, n) for b, (h, n) in pool["hashes"].items()},
                      cache=tuple((h, v if isinstance(v, int) else tuple(v)) for h, v in pool["cache"]),
                      more={int(b): tuple(hs) for b, hs in pool["more"].items()}, free=tuple(pool["free"])),
            waiting=tuple(WaitingRequest(request=r, outputs=n, preempted=p) for r, n, p in doc["waiting"]),
            preempted=tuple(doc["preempted"]), rows={int(b): k for b, k in doc["rows"].items()},
            parts=tuple(doc["parts"]))
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Refused("values-unavailable", f"{path}: {e!r}") from e


def read_rows(layout: Layout, state: KvState, rank: int) -> Iterator[tuple[tuple[int, ...], int, bytes]]:
    """Rank ``rank``'s rows of every cached block of ``state``, from the boundary that copied each: the blocks' ids,
    the part, and their bytes of it, a row a block. Refused ``values-unavailable`` where a file does not hold its blocks."""
    by: dict[int, list[int]] = {}
    for b, k in sorted(state.rows.items()):
        by.setdefault(k, []).append(b)
    for k, want in sorted(by.items()):
        stem = layout.boundary(k) / f"rank-{rank}"
        try:
            meta = json.loads(stem.with_suffix(".json").read_text())
            with open(stem.with_suffix(".bin"), "rb") as f:
                data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if os.fstat(f.fileno()).st_size else b""
        except (OSError, ValueError) as e:
            raise Refused("values-unavailable", f"{stem}: {e!r}") from e
        at = {b: i for i, b in enumerate(meta["blocks"])}
        if tuple(meta["parts"]) != state.parts or len(data) != len(at) * sum(state.parts) or any(b not in at for b in want):
            raise Refused("values-unavailable", f"{stem}: not the rows of blocks {want[:4]} in parts of {state.parts} bytes")
        start = 0
        for part, width in enumerate(state.parts):
            yield tuple(want), part, b"".join(data[start + at[b] * width:start + (at[b] + 1) * width] for b in want)
            start += len(at) * width


def _index(state: KvState) -> str:
    p = state.pool
    return json.dumps({
        "boundary": state.boundary, "before_step": state.before_step,
        "pool": {"blocks": p.blocks, "null": p.null, "hashes": {str(b): list(v) for b, v in p.hashes.items()},
                 "cache": [[h, v if isinstance(v, int) else list(v)] for h, v in p.cache],
                 "more": {str(b): list(hs) for b, hs in p.more.items()}, "free": list(p.free)},
        "waiting": [[h.request, h.outputs, h.preempted] for h in state.waiting], "preempted": list(state.preempted),
        "rows": {str(b): k for b, k in sorted(state.rows.items())}, "parts": list(state.parts)},
        sort_keys=True, separators=(",", ":"))

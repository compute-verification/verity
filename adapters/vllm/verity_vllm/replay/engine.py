"""The second engine: built as the header says the served one was, restored from a boundary, run eagerly step by step."""

from __future__ import annotations

import os
import struct
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from ..advice import Arrive, Boundary, Header, Step
from ..compiler.programs import BLOCKS
from ..configuration import Configuration, Mode
from ..errors import Refused
from ..kernels import attention
from ..model.architectures import ARCHITECTURES
from ..model.describe import Attention, Model, SparseMLA, describe
from ..model.weights import F32_BLOCKS, regions
from ..recorder import boundary as kv
from ..recorder import arming
from ..recorder.api import VllmApi
from ..recorder.hooks import HookSite
from ..recorder.trace import versions
from ..store import Layout
from .align import Observed
from .values import Moment

if TYPE_CHECKING:
    from ..extensions import Extensions
    from .observe import Observer

SEED = 0
"""The seed each rank's own generators restart from at a boundary: no seeded request's token reads what they make, and
every replay of a block makes the same."""

SIZES = ("max_model_len", "block_size", "num_gpu_blocks_override", "max_num_seqs", "max_num_batched_tokens")
"""The engine settings `allocations` reads: an engine served with a configuration's holds what `fit` accepted of it,
whatever else it leaves to vLLM's defaults."""

UTILIZATION = (92, 100)
"""vLLM's default ``gpu_memory_utilization`` as a fraction: the share of a card its memory profile budgets, the rest
left outside it (`request_memory`)."""

REPLAY: Mapping[str, Any] = {"enforce_eager": True, "async_scheduling": False}
"""Engine settings the replay holds whatever served: no CUDA graph, so every launch is observed, and one step in flight,
so each is observed alone. Eager is also no torch.compile, which is what serves under the configuration's
compilation mode NONE, which the header states."""


class SecondEngine(Protocol):
    def restore(self, layout: Layout, boundary: Boundary, waiting: Sequence[Arrive]) -> None:
        """Put back the KV state ``layout`` holds at ``boundary`` (`recorder.boundary.read_boundary`): its block pool and
        each rank's rows of its cached blocks, with ``waiting`` the requests open there in waiting order, each with its
        prompt and the tokens it emitted before the boundary's step; restart every rank's own generators."""
        ...

    def step(self, step: Step, joining: Sequence[Arrive], finished: Collection[int],
             keep: Sequence[Collection[Moment]]) -> tuple[tuple[Observed, ...], ...]:
        """Drop ``finished``, add ``joining``, run ``step`` and keep ``keep[rank]`` of each rank; the launches each rank
        made, by rank. Refused ``launch-diverged`` where the engine schedules other spans than ``step``'s."""
        ...

    def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
        """A moment rank ``rank`` kept in the last step. Refused ``values-unavailable`` for one not kept."""
        ...

    def close(self) -> None:
        ...


class Engine:
    """vLLM, built from the header ``header`` (held to ``configuration`` when its advice was compiled) with
    ``configuration``'s build, settings and environment through the build's API of ``extensions``, loading the
    checkpoint in ``checkpoint``, run without CUDA graphs at the launch sizes serving reported. It names a request by the advice's number; vLLM's own id for it is
    kept in `_add` alone. Refused ``build-mismatch`` where the installed vLLM or a library is not the header's,
    ``configuration-malformed`` for an engine setting vLLM has no argument for, ``pin-missing`` where the process does not
    set `arming.REPLAY` or a rank has not armed a pin the header states, ``setting-mismatch`` where `arming.REPLAY`
    names another configuration or other extensions."""

    def __init__(self, header: Header, configuration: Configuration, checkpoint: Path, extensions: Extensions) -> None:
        serving = extensions.serving(configuration.build.vllm)
        self._api, self._sites = serving.api, serving.sites
        installed = versions(configuration, self._api)
        if (installed["vllm"], {k: v for k, v in installed.items() if k != "vllm"}) != (header.vllm,
                                                                                      dict(header.libraries)):
            raise Refused("build-mismatch", f"installed {dict(installed)}, the header's vLLM {header.vllm} with "
                                            f"{dict(header.libraries)}")
        arming.replaying(os.environ, configuration, extensions)
        os.environ.update(configuration.environment)
        os.environ[arming.BATCH_INVARIANT] = "1" if configuration.mode is Mode.BATCH_INVARIANT else "0"
        self._llm = self._api.engine({**arguments(configuration, self._api, checkpoint), **REPLAY})
        self._core = self._api.core(self._llm)
        self._layout: Layout | None = None
        self._kept: tuple[Mapping[Moment, np.ndarray | Refused], ...] = ()
        self._vllm: dict[int, str] = {}
        self._number: dict[str, int] = {}
        for rank, names in enumerate(self._each(_armed, serving)):
            if missing := sorted(set(header.pins) - set(names)):
                raise Refused("pin-missing", f"rank {rank}: {', '.join(missing)} not armed in the replay")
        self._scheduled: dict[int, tuple[int, int]] = {}
        self._api.watch(self._core, self._watched)

    def _watched(self, scheduled: Mapping[str, tuple[int, int]]) -> None:
        if unknown := sorted(set(scheduled) - set(self._number)):
            raise Refused("launch-diverged", f"the second engine scheduled requests {unknown} it was not given")
        self._scheduled = {self._number[r]: span for r, span in scheduled.items()}

    def restore(self, layout: Layout, boundary: Boundary, waiting: Sequence[Arrive]) -> None:
        self._layout = layout
        state = kv.read_boundary(layout, boundary.boundary)
        if (state.boundary, state.before_step) != (boundary.boundary, boundary.before_step) or \
                [h.request for h in state.waiting] != [a.request for a in waiting]:
            raise Refused("values-unavailable", f"boundary {boundary.boundary}: the store's KV state is not the advice's")
        self._api.abort(self._llm, self._api.requests(self._core))
        self._vllm, self._number = {}, {}
        self._api.restore(self._api.block_pool(self._core), state.pool)
        self._each(_load, str(layout.directory), state)
        for arrive in waiting:
            self._add(arrive, [t for s, t in _pairs(layout.emitted(arrive.request)) if s < boundary.before_step])

    def step(self, step: Step, joining: Sequence[Arrive], finished: Collection[int],
             keep: Sequence[Collection[Moment]]) -> tuple[tuple[Observed, ...], ...]:
        if unknown := sorted(set(finished) - set(self._vllm)):
            raise Refused("values-unavailable", f"step {step.step}: requests {unknown} finish but were not added")
        if finished:
            self._api.abort(self._llm, [self._vllm.pop(r) for r in finished])
        for arrive in joining:
            self._add(arrive, [])
        self._each(_open, self._sites, [tuple(k) for k in keep], step.launch_tokens)
        self._scheduled = {}
        try:
            self._api.step(self._llm)
        finally:
            taken = self._each(_take)
        want = {s.request: (s.start, s.length) for s in step.spans}
        if self._scheduled != want:
            raise Refused("launch-diverged", f"step {step.step}: the second engine scheduled {self._scheduled} "
                                             f"(request: start, length), the advice {want}")
        self._kept = tuple(kept for _, kept in taken)
        return tuple(launches for launches, _ in taken)

    def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
        kept = self._kept[rank].get((launch, argument, end)) if rank < len(self._kept) else None
        if kept is None:
            raise Refused("values-unavailable", f"rank {rank}: argument {argument} of launch {launch} at its "
                                        f"{'end' if end else 'start'} was not kept")
        if isinstance(kept, Refused):
            raise kept
        return kept

    def close(self) -> None:
        self._api.close(self._llm)

    def _add(self, arrive: Arrive, emitted: Sequence[int]) -> None:
        """Add ``arrive``'s request, which finishes only when the advice says: no stop and no length of its own. vLLM
        names it by an id of its own, which this keeps beside the advice's number."""
        assert self._layout is not None, "restore comes before the first step"
        prompt = [t for (t,) in _words(self._layout.prompt(arrive.request), 1)]
        try:
            sampling = struct.unpack("<fiff", self._layout.sampling(arrive.request).read_bytes())
        except (OSError, struct.error) as e:
            raise Refused("values-unavailable", f"request {arrive.request}'s sampling values: {e}") from e
        internal = self._api.add(self._llm, str(arrive.request), prompt, sampling, arrive.seed, emitted)
        self._vllm[arrive.request], self._number[internal] = internal, arrive.request

    def _each(self, method: Callable[..., Any], *args: Any) -> list[Any]:
        """``method`` in every rank's worker, by rank: what each returned, or the refusal one returned raised here."""
        out = sorted(self._api.ranks(self._core, method, self._api, *args), key=lambda r: r[0])
        for _, refused, _ in out:
            if refused is not None:
                raise refused
        return [value for _, _, value in out]


def arguments(configuration: Configuration, api: VllmApi, checkpoint: Path) -> dict[str, Any]:
    """vLLM's engine arguments for ``configuration`` from the checkpoint in ``checkpoint`` (`VllmApi.arguments`), its
    generators seeded at `SEED`. Refused as `fit` refuses."""
    config = checkpoint / "config.json"
    if not config.is_file():
        raise Refused("model-undescribed", f"{checkpoint} holds no config.json")
    fit(configuration, config.read_bytes())
    return {**api.arguments(configuration, checkpoint), "seed": SEED}


def allocations(configuration: Configuration, model: Model) -> dict[str, int]:
    """The bytes a card of ``model``'s rank holds that ``configuration`` states: the rank's weights (FP8 scales in the
    checkpoint's layout), the KV pool of ``num_gpu_blocks_override`` blocks where the engine states one and, with a
    sparse indexer, its decode logits (`attention.decode_logits`, the kernel warm-up's among them: the target's and
    the drafter's indexers allocate them in turn, never together), prefill logits, prefill key workspace and top-k
    buffers. What vLLM measures as it builds (activations, the CUDA-graph pool, the CUDA context) is not among them.
    Refused ``memory-exceeded`` for an attention whose cache this does not size: a windowed one, or of another kind."""
    e, c = configuration.engine, configuration
    layers = (*model.layers, *(() if model.draft is None else (model.draft,)))
    caches = [x.attention for x in layers if isinstance(x.attention, SparseMLA) or
              isinstance(x.attention, Attention) and not x.attention.window]
    if len(caches) < len(layers):
        raise Refused("memory-exceeded", f"{c.name}: no rule sizes the cache of a windowed or {model.architecture} "
                                         "attention")
    held = {"weights": sum(r.leaves * r.leaf_bits // 8 for r in regions(model, lambda _: F32_BLOCKS,
                                                                          {k: b.regions for k, b in BLOCKS.items()}))}
    if "num_gpu_blocks_override" in e:
        held["KV pool"] = int(e["num_gpu_blocks_override"]) * int(e["block_size"]) * sum(
            attention.kv_bytes(a, c.kv_cache_dtype) for a in caches)
    indexers = [x.attention.indexer for x in layers if isinstance(x.attention, SparseMLA)]
    if indexers:
        ix = indexers[0]
        held |= {"indexer decode logits": 4 * attention.decode_logits(c),
                 "indexer prefill logits": 4 * attention.MAX_LOGITS,
                 "indexer prefill keys": attention.GATHERED * int(e["max_model_len"]) * attention.indexer_key_bytes(ix),
                 "top-k buffers": (1 + (model.draft is not None)) * int(e["max_num_batched_tokens"]) * ix.topk * 4}
    return held


def fit(configuration: Configuration, config_json: bytes) -> None:
    """Refuse ``memory-exceeded`` where a rank's `allocations` for the model ``config_json`` states are more than the
    configuration's card's memory, naming each. An engine that states no ``num_gpu_blocks_override`` leaves the pool
    to vLLM's memory profile, which fills `UTILIZATION` of the card with the pool and what its run held, of the
    indexer's logits `attention.MAX_LOGITS` alone: refused where the decode logits past those are more than the rest
    of the card."""
    c = configuration
    describers = {kind: b.describe for kind, b in BLOCKS.items()}
    for rank in range(c.world):
        held = allocations(c, describe(config_json, c.checkpoint, c.world, rank, ARCHITECTURES, describers))
        said = ", ".join(f"{k} {v} B" for k, v in held.items())
        if sum(held.values()) > c.card.memory:
            raise Refused("memory-exceeded", f"{c.name} rank {rank}: {said}, {sum(held.values())} B in all, past the "
                                             f"{c.card.sku}'s {c.card.memory} B")
        share, of = UTILIZATION
        outside = c.card.memory - -(-c.card.memory * share // of)
        unprofiled = held.get("indexer decode logits", 0) - held.get("indexer prefill logits", 0)
        if "KV pool" not in held and unprofiled > outside:
            raise Refused("memory-exceeded", f"{c.name} rank {rank}: {said}, and no num_gpu_blocks_override, so vLLM "
                                             f"sizes the KV pool to fill {share}/{of} of the {c.card.sku}'s "
                                             f"{c.card.memory} B around a run that held indexer prefill logits alone: "
                                             f"the decode logits are {unprofiled} B past them, the card's rest "
                                             f"{outside} B; state num_gpu_blocks_override")


def _words(path: Path, width: int) -> list[tuple[int, ...]]:
    data = np.fromfile(path, dtype="<u4")
    if data.size % width:
        raise Refused("values-unavailable", f"{path}: {data.size} words, not groups of {width}")
    return [tuple(int(w) for w in row) for row in data.reshape(-1, width)]


def _pairs(path: Path) -> list[tuple[int, int]]:
    return [(s, t) for s, t in _words(path, 2)]


def _worker(run: Callable[..., Any]) -> Callable[..., tuple[int, Refused | None, Any]]:
    """``run`` in a worker, its refusal returned as a value: vLLM's RPC carries a worker's return, not its exception."""
    def wrapped(worker: Any, api: VllmApi, *args: Any) -> tuple[int, Refused | None, Any]:
        try:
            return api.rank(worker), None, run(worker, api, *args)
        except Refused as e:
            return api.rank(worker), e, None
    wrapped.__name__ = wrapped.__qualname__ = run.__name__
    return wrapped


def _armed_in(worker: Any, api: VllmApi, serving: arming.Serving) -> tuple[str, ...]:
    """``serving``'s pins in force in this rank's process, which armed them as it started (`arming.replay`)."""
    return arming.armed(serving)


def _load_in(worker: Any, api: VllmApi, directory: str, state: kv.KvState) -> None:
    """Put this rank's rows of every block ``state`` caches back at the same block, in every part of its KV buffer
    (all KV cache groups share it), and restart this rank's own generators."""
    import torch

    rank = api.rank(worker)
    parts = kv.buffer_parts(*api.kv(worker))
    if tuple(int(p.shape[1]) for p in parts) != state.parts:
        raise Refused("values-unavailable", f"rank {rank}: KV parts of {[int(p.shape[1]) for p in parts]} bytes a "
                                    f"block, the boundary's {list(state.parts)}")
    for ids, part, data in kv.read_rows(Layout(Path(directory)), state, rank):
        at = torch.tensor(ids, dtype=torch.long, device=parts[part].device)
        rows = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(len(ids), state.parts[part])
        parts[part][at] = rows.to(parts[part].device)
    torch.manual_seed(SEED)


def _open_in(worker: Any, api: VllmApi, sites: Sequence[HookSite], keep: Sequence[Collection[Moment]],
             launch_tokens: int) -> None:
    """Observe this rank's next step, launched at ``launch_tokens`` as serving launched it, with no graph."""
    from .observe import Observer  # torch's import maps 3 GB: a process that only closes epochs never makes it

    rank = api.rank(worker)
    api.pad(worker, launch_tokens)
    observer = Observer(sites, api.triton, rank, keep[rank])
    observer.__enter__()
    worker.verity_observer = observer


def _take_in(worker: Any, api: VllmApi) -> tuple[tuple[Observed, ...], dict[Moment, np.ndarray | Refused]]:
    api.pad(worker, None)
    observer: Observer = worker.verity_observer
    del worker.verity_observer
    observer.__exit__(None, None, None)
    kept: dict[Moment, np.ndarray | Refused] = {}
    for moment in observer.keep:
        try:
            kept[moment] = observer.read(*moment)
        except Refused as e:
            kept[moment] = e  # raised where the moment is read: alignment names a diverged replay first
    return observer.launches(), kept


_armed, _load, _open, _take = (_worker(f) for f in (_armed_in, _load_in, _open_in, _take_in))

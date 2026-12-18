"""The second engine: built as the header says the served one was, restored from a boundary, run eagerly step by step."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import os
import struct
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from ..advice import Arrive, Boundary, Header, Step, served
from ..configuration import Configuration, Mode
from ..errors import Refused
from ..recorder import boundary as kv
from ..recorder import pins
from ..store import Layout
from .align import Observed
from .observe import Observer
from .values import Moment

if TYPE_CHECKING:
    from vllm import LLM

SEED = 0
"""The seed each rank's own generators restart from at a boundary: no seeded request's token reads what they make, and
every replay of a block makes the same."""

REPLAY: Mapping[str, Any] = {"enforce_eager": True, "async_scheduling": False}
"""Engine settings the replay holds whatever served: no CUDA graph, so every launch is observed, and one step in flight,
so each is observed alone."""

BATCH_INVARIANT = "VLLM_BATCH_INVARIANT"
KV_CACHE_DTYPE = {"bf16": "bfloat16", "fp8": "fp8"}
COMPILATION = ("mode", "cudagraph_mode", "cudagraph_capture_sizes", "max_cudagraph_capture_size", "splitting_ops",
               "use_inductor_graph_partition")
"""The fields of the served compilation configuration that decide the size a step is launched at."""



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
        """A moment rank ``rank`` kept in the last step. Refused ``unsupplied`` for one not kept."""
        ...

    def close(self) -> None:
        ...


class Engine:
    """vLLM, built from ``header`` with ``configuration``'s build, settings and environment, run without CUDA graphs at
    the served launch sizes. Refused ``build-mismatch`` where the installed vLLM or a library is not the header's,
    ``configuration-malformed`` for an engine setting vLLM has no argument for, ``setting-mismatch`` where the
    settings give other capture sizes than the configuration's, ``pin-missing`` where a pin the header states does not
    arm here."""

    llm: LLM

    def __init__(self, header: Header, configuration: Configuration) -> None:
        served(header, configuration, pins.required(configuration))
        _installed(header, configuration)
        os.environ.update(configuration.environment)
        os.environ[BATCH_INVARIANT] = "1" if configuration.mode is Mode.BATCH_INVARIANT else "0"
        arguments = _arguments(configuration)
        compilation = _compilation(arguments, configuration)
        from vllm import LLM

        self.llm = LLM(**{**arguments, **REPLAY})
        self._configuration = configuration
        self._layout: Layout | None = None
        self._kept: tuple[Mapping[Moment, np.ndarray], ...] = ()
        armed = self._each(_prepare, configuration, compilation)
        for rank, names in enumerate(armed):
            if missing := sorted(set(header.pins) - set(names)):
                raise Refused("pin-missing", f"rank {rank}: {', '.join(missing)} not armed in the replay")
        self._scheduled: dict[int, tuple[int, int]] = {}
        scheduler = self._scheduler()
        schedule = scheduler.schedule

        def watched(*args: Any, **kwargs: Any) -> Any:
            out = schedule(*args, **kwargs)
            self._scheduled = {int(r): (scheduler.requests[r].num_computed_tokens - n, n)
                               for r, n in out.num_scheduled_tokens.items()}
            return out

        scheduler.schedule = watched

    def restore(self, layout: Layout, boundary: Boundary, waiting: Sequence[Arrive]) -> None:
        self._layout = layout
        state = kv.read_boundary(layout, boundary.boundary)
        if (state.boundary, state.before_step) != (boundary.boundary, boundary.before_step) or \
                [h.request for h in state.waiting] != [a.request for a in waiting]:
            raise Refused("unsupplied", f"boundary {boundary.boundary}: the store's KV state is not the advice's")
        self.llm.llm_engine.abort_request(list(self._scheduler().requests))
        _pool(self._scheduler().kv_cache_manager.block_pool, state.pool)
        self._each(_load, str(layout.directory), state)
        for arrive in waiting:
            request = self._add(arrive)
            request.append_output_token_ids([t for s, t in _pairs(layout.emitted(arrive.request))
                                             if s < boundary.before_step])

    def step(self, step: Step, joining: Sequence[Arrive], finished: Collection[int],
             keep: Sequence[Collection[Moment]]) -> tuple[tuple[Observed, ...], ...]:
        if finished:
            self.llm.llm_engine.abort_request([str(r) for r in finished])
        for arrive in joining:
            self._add(arrive)
        self._each(_open, self._configuration.build.vllm, [tuple(k) for k in keep])
        self._scheduled = {}
        self.llm.llm_engine.step()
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
            raise Refused("unsupplied", f"rank {rank}: argument {argument} of launch {launch} at its "
                                        f"{'end' if end else 'start'} was not kept")
        return kept

    def close(self) -> None:
        self.llm.llm_engine.engine_core.shutdown()

    def _scheduler(self) -> Any:
        return self.llm.llm_engine.engine_core.engine_core.scheduler

    def _add(self, arrive: Arrive) -> Any:
        """Add ``arrive``'s request, which finishes only when the advice says: no stop and no length of its own."""
        from vllm import SamplingParams

        assert self._layout is not None, "restore comes before the first step"
        prompt = [t for (t,) in _words(self._layout.prompt(arrive.request), 1)]
        try:
            temperature, top_k, top_p, min_p = struct.unpack("<fiff", self._layout.sampling(arrive.request).read_bytes())
        except (OSError, struct.error) as e:
            raise Refused("unsupplied", f"request {arrive.request}'s sampling values: {e}") from e
        model_len = self.llm.llm_engine.vllm_config.model_config.max_model_len
        self.llm.llm_engine.add_request(str(arrive.request), {"prompt_token_ids": prompt},
                                        SamplingParams(temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                                       seed=arrive.seed, ignore_eos=True,
                                                       max_tokens=model_len - len(prompt)))
        return self._scheduler().requests[str(arrive.request)]

    def _each(self, method: Callable[..., Any], *args: Any) -> list[Any]:
        """``method`` in every rank's worker, by rank: what each returned, or the refusal one returned raised here."""
        out = sorted(self.llm.collective_rpc(method, args=args), key=lambda r: r[0])
        for _, refused, _ in out:
            if refused is not None:
                raise refused
        return [value for _, _, value in out]


def _installed(header: Header, configuration: Configuration) -> None:
    import vllm

    version = str(vllm.__version__)
    commit = version.partition("+g")[2].partition(".")[0]
    if len(commit) < 7 or not header.vllm.startswith(commit):
        raise Refused("build-mismatch", f"vLLM {version} is installed, the header's is {header.vllm}")
    for library, wanted in configuration.build.libraries.items():
        try:
            have = importlib.metadata.version(library)
        except importlib.metadata.PackageNotFoundError:
            have = "none"
        if have != wanted:
            raise Refused("build-mismatch", f"{library} {have} is installed, the configuration's is {wanted}")


def _arguments(configuration: Configuration) -> dict[str, Any]:
    from vllm.engine.arg_utils import EngineArgs

    c = configuration
    unknown = sorted(set(c.engine) - {f.name for f in dataclasses.fields(EngineArgs)})
    if unknown:
        raise Refused("configuration-malformed", f"{c.name}.engine: {', '.join(unknown)}: no vLLM engine argument")
    drafting = None if c.drafting is None else {"method": c.drafting.method, "num_speculative_tokens": c.drafting.tokens}
    return {**c.engine, "model": c.checkpoint.repo, "revision": c.checkpoint.revision, "tensor_parallel_size": c.world,
            "kv_cache_dtype": KV_CACHE_DTYPE[c.kv_cache_dtype], "speculative_config": drafting, "seed": SEED}


def _compilation(arguments: Mapping[str, Any], configuration: Configuration) -> dict[str, Any]:
    """The served compilation configuration's `COMPILATION` fields, as vLLM's server makes them of ``arguments``."""
    from vllm.engine.arg_utils import EngineArgs
    from vllm.usage.usage_lib import UsageContext

    made = EngineArgs(**arguments).create_engine_config(UsageContext.OPENAI_API_SERVER).compilation_config
    sizes = tuple(made.cudagraph_capture_sizes or ())
    if sizes != configuration.capture_sizes:
        raise Refused("setting-mismatch", f"the engine settings capture {sizes}, the configuration {configuration.capture_sizes}")
    fields = {name: getattr(made, name) for name in COMPILATION}
    return {name: value.name if name in ("mode", "cudagraph_mode") else value for name, value in fields.items()}


def _pool(pool: Any, index: kv.Pool) -> None:
    """Make the replay's block pool, with no block held, the served one ``index`` states: the same blocks hashed and
    cached, and the same free order, so the scheduler resumes each waiting request from the prefix cache as serving
    did after the boundary."""
    from vllm.v1.core.block_pool import BlockHashToBlockMap
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue

    if len(pool.blocks) != index.blocks or pool.null_block.block_id != index.null or \
            pool.get_num_free_blocks() != len(pool.blocks) - 1:
        raise Refused("unsupplied", f"the replay's block pool ({len(pool.blocks)} blocks) is not the served one "
                                    f"({index.blocks} blocks) with no block held")
    blocks = pool.blocks
    for b in blocks:
        b.reset_hash()
    for b, (h, n) in index.hashes.items():
        blocks[b]._block_hash, blocks[b]._block_hash_num_tokens = bytes.fromhex(h), n
    cache = BlockHashToBlockMap()
    for h, v in index.cache:
        cache._cache[bytes.fromhex(h)] = blocks[v] if isinstance(v, int) else {b: blocks[b] for b in v}
    pool.cached_block_hash_to_block = cache
    pool.cached_block_hashes_by_block = {b: {bytes.fromhex(h) for h in hs} for b, hs in index.more.items()}
    pool.free_block_queue = FreeKVCacheBlockQueue([blocks[b] for b in index.free])


def _words(path: Path, width: int) -> list[tuple[int, ...]]:
    data = np.fromfile(path, dtype="<u4")
    if data.size % width:
        raise Refused("unsupplied", f"{path}: {data.size} words, not groups of {width}")
    return [tuple(int(w) for w in row) for row in data.reshape(-1, width)]


def _pairs(path: Path) -> list[tuple[int, int]]:
    return [(s, t) for s, t in _words(path, 2)]


def _worker(run: Callable[..., Any]) -> Callable[..., tuple[int, Refused | None, Any]]:
    """``run`` in a worker, its refusal returned as a value: vLLM's RPC carries a worker's return, not its exception."""
    def wrapped(worker: Any, *args: Any) -> tuple[int, Refused | None, Any]:
        try:
            return int(worker.rank), None, run(worker, *args)
        except Refused as e:
            return int(worker.rank), e, None
    wrapped.__name__ = wrapped.__qualname__ = run.__name__
    return wrapped


def _prepare_in(worker: Any, configuration: Configuration, compilation: Mapping[str, Any]) -> tuple[str, ...]:
    """Arm the pins, and have this rank's runner and drafter size each batch as an engine compiled under
    ``compilation`` does: padded to the size of the CUDA graph it would replay, under that graph's mode, run eagerly."""
    import copy

    from vllm.config import CompilationMode, CUDAGraphMode

    pins.arm(configuration)
    runner = worker.model_runner
    made = copy.copy(runner.compilation_config)
    for name, value in compilation.items():
        enum = {"mode": CompilationMode, "cudagraph_mode": CUDAGraphMode}.get(name)
        setattr(made, name, value if enum is None else enum[value])
    drafter: Any = getattr(runner, "drafter", None)
    dispatchers = [runner.cudagraph_dispatcher, *([drafter.cudagraph_dispatcher]
                                                  if hasattr(drafter, "cudagraph_dispatcher") else [])]
    had = runner.compilation_config
    runner.compilation_config = made
    for d in dispatchers:
        d.compilation_config = made
    try:
        runner._check_and_update_cudagraph_mode([{g.backend for g in groups} for groups in runner.attn_groups],
                                                runner.kv_cache_config.kv_cache_groups)
    finally:
        runner.compilation_config = had
    if len(dispatchers) > 1 and runner.cudagraph_dispatcher.cudagraph_mode.mixed_mode() != CUDAGraphMode.NONE:
        # the drafter's own rule leaves its batches unpadded on an engine that runs eagerly
        dispatchers[1].initialize_cudagraph_keys(CUDAGraphMode.PIECEWISE)
    return pins.armed(configuration.build.vllm)


def _load_in(worker: Any, directory: str, state: kv.KvState) -> None:
    """Put this rank's rows of every block ``state`` caches back at the same block, in every part of its KV buffer
    (all KV cache groups share it), and restart this rank's own generators."""
    import torch

    runner = worker.model_runner
    parts = kv.buffer_parts(list(runner.kv_caches), int(runner.kv_cache_config.num_blocks))
    if tuple(int(p.shape[1]) for p in parts) != state.parts:
        raise Refused("unsupplied", f"rank {int(worker.rank)}: KV parts of {[int(p.shape[1]) for p in parts]} bytes a "
                                    f"block, the boundary's {list(state.parts)}")
    for ids, part, data in kv.read_rows(Layout(Path(directory)), state, int(worker.rank)):
        at = torch.tensor(ids, dtype=torch.long, device=parts[part].device)
        rows = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(len(ids), state.parts[part])
        parts[part][at] = rows.to(parts[part].device)
    torch.manual_seed(SEED)


def _open_in(worker: Any, build: str, keep: Sequence[Collection[Moment]]) -> None:
    rank = int(worker.rank)
    observer = Observer(build, rank, keep[rank])
    observer.__enter__()
    worker.verity_observer = observer


def _take_in(worker: Any) -> tuple[tuple[Observed, ...], dict[Moment, np.ndarray]]:
    observer: Observer = worker.verity_observer
    del worker.verity_observer
    observer.__exit__(None, None, None)
    kept = {}
    for moment in observer.keep:
        try:
            kept[moment] = observer.read(*moment)
        except Refused:
            continue
    return observer.launches(), kept


_prepare, _load, _open, _take = (_worker(f) for f in (_prepare_in, _load_in, _open_in, _take_in))

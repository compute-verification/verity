"""The one interface through which the recorder and the second engine reach vLLM: one implementation per build family
(`recorder.builds`), chosen by the configuration's build. A vLLM change is a new or edited build file."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ..advice import Device, Sampling
from ..configuration import Configuration, Drafting, KvFormat, Setting
from ..errors import Refused

if TYPE_CHECKING:
    import torch

    from .boundary import PoolIndex
    from .trace import Trace


@dataclass(frozen=True, kw_only=True)
class ServingSettings:
    """What an engine core serves with, as the header states it."""

    kv_format: KvFormat
    drafting: Drafting | None
    capture_sizes: tuple[int, ...]
    engine: Mapping[str, Setting]


@dataclass(frozen=True, kw_only=True)
class Arrival:
    """A request as it joins: every token it holds, its four recorded sampling values and its seed."""

    request_id: str
    tokens: tuple[int, ...]
    sampling: Sampling
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    seed: int | None
    cache_salt: str | None = field(default=None, repr=False)


@dataclass(frozen=True, kw_only=True)
class StepFacts:
    """A step as scheduled and run: the model runner's rows, the tokens each scheduled request ran, the first position
    the scheduler counted for each, those new or resumed, the preempted, the draft tokens each verifies, the tokens each
    sampled, the launch size (None where unreported) and the name of a CUDA graph mode that pads requests, where one
    ran."""

    rows: tuple[str, ...]
    scheduled: Mapping[str, int]
    start: Mapping[str, int]
    first: Collection[str]
    preempted: tuple[str, ...]
    drafts: Mapping[str, int]
    sampled: Mapping[str, int]
    launch_tokens: int | None
    full_graph: str | None


@dataclass(frozen=True, kw_only=True)
class Waiting:
    """A request waiting at a boundary: ``outputs`` of its tokens emitted; ``preempted`` where it had run."""

    request: Any
    request_id: str
    outputs: int
    preempted: bool


class Recording(Protocol):
    """What a build's wrappers call: the open trace of a scheduler, and the engine core's recording."""

    def trace_of(self, scheduler: Any) -> Trace | None: ...

    def adopt(self, core: Any) -> None: ...

    def handed_out(self, pool: Any, blocks: Sequence[int]) -> None: ...

    def due(self, core: Any) -> bool: ...

    def boundary(self) -> None: ...


class VllmApi(Protocol):
    """vLLM at one build family. ``triton`` is the module and attribute every direct Triton launch passes."""

    triton: tuple[str, str]

    def commit(self) -> str:
        """The installed vLLM's commit as it reports it. Refused ``build-mismatch`` where it reports none."""
        ...

    def device(self, worker: Any) -> Device:
        """In a worker: its GPU."""
        ...

    def rank(self, worker: Any) -> int: ...

    def ranks(self, core: Any, run: Callable[..., Any], *args: Any) -> list[Any]:
        """``run(worker, *args)`` in every worker of engine core ``core``; what each returned."""
        ...

    def serving_settings(self, core: Any) -> ServingSettings:
        """Refused ``setting-mismatch`` for a KV cache format the configuration cannot name."""
        ...

    def wrappers(self, recording: Recording) -> Mapping[str, Callable[[Any], Any]]:
        """The recorder's wraps by hook role: the engine core's and the scheduler's calls, each reporting to
        ``recording``."""
        ...

    def arrival(self, request: Any) -> Arrival:
        """Refused ``sampling-unrecorded`` for a request that sets a sampling parameter the store does not hold."""
        ...

    def block_pool(self, core: Any) -> Any:
        """Refused ``setting-mismatch`` where a boundary cannot requeue the core's waiting requests in arrival order."""
        ...

    def index(self, pool: Any) -> PoolIndex:
        """``pool``'s index. Refused ``boundary-unrecordable`` while a block is held."""
        ...

    def stop(self, core: Any) -> tuple[tuple[Waiting, ...], tuple[str, ...]]:
        """With nothing in flight: preempt every running request and requeue the waiting ones in arrival order; the
        waiting requests in queue order, and those the scheduler's next output names as preempted."""
        ...

    def kv(self, worker: Any) -> tuple[list[torch.Tensor], int]:
        """In a worker: each layer's KV cache view and the buffer's blocks."""
        ...

    def arguments(self, configuration: Configuration, checkpoint: Path) -> dict[str, Any]:
        """vLLM's engine arguments for ``configuration`` from the checkpoint in ``checkpoint``, without its capture sizes.
        Refused ``configuration-malformed`` for an engine setting vLLM has no argument for."""
        ...

    def engine(self, arguments: Mapping[str, Any]) -> Any:
        """vLLM built in this process from ``arguments``."""
        ...

    def core(self, llm: Any) -> Any: ...

    def watch(self, core: Any, scheduled: Callable[[Mapping[str, tuple[int, int]]], None]) -> None:
        """After each schedule of ``core``, ``scheduled`` of each request's first position and length."""
        ...

    def add(self, llm: Any, request_id: str, prompt: Sequence[int], sampling: tuple[float, int, float, float],
            seed: int | None, emitted: Sequence[int], *, cache_salt: str | None = None) -> str:
        """Add a request that finishes only when aborted, ``emitted`` its tokens so far; vLLM's id of it."""
        ...

    def requests(self, core: Any) -> list[str]: ...

    def abort(self, llm: Any, request_ids: Sequence[str]) -> None: ...

    def step(self, llm: Any) -> None: ...

    def close(self, llm: Any) -> None: ...

    def restore(self, pool: Any, index: PoolIndex) -> None:
        """Make ``pool``, with no block held, the one ``index`` states. Refused ``values-unavailable`` for another pool."""
        ...

    def pad(self, worker: Any, launch_tokens: int | None) -> None:
        """In a worker: launch every step at ``launch_tokens`` with no CUDA graph, refusing ``launch-diverged`` for a
        larger one; None undoes it."""
        ...


def api_for(build: str, builds: Mapping[str, VllmApi]) -> VllmApi:
    """The API of vLLM ``build``. Refused ``hook-site-missing`` where ``builds`` has none."""
    api = builds.get(build)
    if api is None:
        raise Refused("hook-site-missing", f"no vLLM API at build {build}: {', '.join(sorted(builds)) or 'none'} have one")
    return api

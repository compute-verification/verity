"""The adapter's interface with Core: what is registered, and each epoch's advice, circuit and block values; and how much
of an epoch's plans the replay aligns and the proof backend's precheck accepts."""

from __future__ import annotations

import fcntl
import hashlib
import shutil
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from verity.circuits.program import Program

from .advice import Close, Header, parse
from .compiler.circuit import Application, Emitted, Prechecked, ReplayBlock
from .compiler.circuit import size as circuit_size
from .compiler.epoch import Compiler, digest
from .compiler.plan import CallId, Output, Slice, StepPlan
from .configuration import Configuration
from .errors import Reason, Refused
from .extensions import Extensions
from .model.describe import Model
from .model.weights import Region
from .recorder.boundary import INDEX, read_boundary, read_rows
from .recorder.arming import cover
from .replay.align import Divergence, DivergenceKind, Observed, PriorRows, align, aligning, writer_rows
from .replay.engine import SecondEngine
from .replay.values import Values, application_values, carried_outputs, emitted, keep
from .store import Layout

Block = ReplayBlock | Application
WORD_DTYPE = np.dtype("<u4")


@dataclass(frozen=True, kw_only=True)
class RegistrationInputs:
    """What is registered before an epoch: the compiler's digest, the cap on its advice in bits, and every rank's
    regions of the registered weights."""

    compiler: str
    advice_bits: int
    regions: tuple[Region, ...]


SecondEngineFactory = Callable[[Header, Configuration, Path, Extensions], SecondEngine]


class Adapter:
    """vLLM serving ``configuration`` from the checkpoint in ``checkpoint``, recording its epochs in ``store``, with
    the package's registries and ``extensions``' entries (`extensions.DEFAULT` for the package's alone);
    ``second_engine`` builds the engine that replays a block from the served engine's header. ``models`` are the
    model's ranks. Refused here, before serving, for a build with no vLLM API, a model the configuration does not
    describe, an operation no kernel of the configuration computes, or a pin its kernels name that serving cannot arm.
    A step whose shape or schedule a kernel or the plan refuses is known only once served, and is refused by
    `Epoch.end_epoch`."""

    models: tuple[Model, ...]

    def __init__(self, configuration: Configuration, store: Path, checkpoint: Path, second_engine: SecondEngineFactory,
                 advice_bits: int, extensions: Extensions) -> None:
        serving = extensions.serving(configuration.build.vllm)
        try:
            config_json = (checkpoint / "config.json").read_bytes()
        except OSError as e:
            raise Refused("model-undescribed", f"{checkpoint}: {e}") from e
        self._configuration, self._store = configuration, store
        self._second_engine: Callable[[Header], SecondEngine] = \
            lambda header: second_engine(header, configuration, checkpoint, extensions)
        self._advice_bits = advice_bits
        self._dispatch = extensions.resolve(configuration, config_json)
        self.models = self._dispatch.models
        cover(serving, self._dispatch.pins)
        self._required = tuple(p.name for p in serving.pins)
        self._last: Epoch | None = None

    @property
    def registration_inputs(self) -> RegistrationInputs:
        return RegistrationInputs(compiler=digest(self._dispatch), advice_bits=self._advice_bits,
                                  regions=self._dispatch.registered)

    def begin_epoch(self) -> Epoch:
        """The epoch serving records next: the first in the store not asked to stop. Refused ``epoch-open`` while
        serving has not closed this adapter's last epoch."""
        if self._last is not None and not self._last.closed:
            raise Refused("epoch-open", f"epoch {self._last.layout.directory} has not ended")
        n = 0
        while (self._store / str(n) / "stop").exists():
            n += 1
        compiler = Compiler(self._dispatch, self._required, self._advice_bits)
        self._last = Epoch(Layout(self._store / str(n)), Layout(self._store / str(n + 1)), self._configuration,
                           compiler, self._second_engine)
        return self._last


class Epoch:
    """One epoch in the store: ``advice`` is the advice's file. Serving closes it with no last boundary: its last
    replay block closes at boundary 0 of the epoch ``following``, which carries the requests still open. ``closed`` once
    `end_epoch` has read what serving closed."""

    advice: Path
    closed: bool

    def __init__(self, layout: Layout, following: Layout, configuration: Configuration, compiler: Compiler,
                 second_engine: Callable[[Header], SecondEngine]) -> None:
        self.layout, self.advice, self._following = layout, layout.advice, following
        self._configuration, self._compiler, self._second_engine = configuration, compiler, second_engine
        self._circuit: Emitted | None = None
        self._refused: Refused | None = None
        self._second: SecondEngine | None = None
        self.advice_sha256: str | None = None
        self._planned = False
        self._released = False
        self.closed = False

    @property
    def circuit(self) -> Program:
        """The epoch's Program, built on first read (its Boolean map builds every Definition it reaches). Refused
        ``epoch-open`` before `end_epoch` returns."""
        return self._closed.program

    @property
    def _closed(self) -> Emitted:
        if self._circuit is None:
            raise Refused("epoch-open", f"epoch {self.layout.directory} has not ended")
        return self._circuit

    @property
    def blocks(self) -> tuple[Block, ...]:
        """The circuit's blocks: its replay blocks, then its applications in the root's order. Refused ``epoch-open``
        before `end_epoch` returns."""
        self._closed  # noqa: B018 -- refuses before end_epoch
        return self._compiler.blocks

    def end_epoch(self) -> None:
        """Ask serving to stop at its next boundary and, once it has closed the epoch, compile the advice, the header
        held to the configuration first (`Compiler.feed`). Serving releases the epoch only once the following epoch's
        boundary 0 is written (`Layout`). Refused ``epoch-open`` while serving has not opened or not yet closed the
        epoch (it closes at its next step; call again), ``values-unavailable`` where it ended without a close or without the
        following boundary 0. A refusal of the advice or its circuit is final: a later call repeats it."""
        if self._circuit is not None:
            return
        self._plan_recording(stop=True)
        try:
            self._circuit = self._compiler.emitted()
        except Refused as e:
            self._refused = e
            raise

    def plan_recording(self) -> None:
        """Read a completed recording for alignment without asking serving to stop or emitting a circuit.

        Validate the header, advice, close and following boundary as in `end_epoch`. Only `end_epoch` checks the
        additional advice charged by emission and makes the circuit and its blocks available.
        """
        self._plan_recording(stop=False)

    def _plan_recording(self, *, stop: bool) -> None:
        if self._refused is not None:
            raise self._refused
        if self._planned:
            return
        if not self.advice.exists():
            raise Refused("epoch-open", f"epoch {self.layout.directory}: serving has not opened it")
        if stop:
            self.layout.stop.touch()
        with self.advice.open("rb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise Refused("epoch-open", f"epoch {self.layout.directory}: serving has not closed it yet") from e
            data = f.read()
        self.closed = True
        *lines, tail = data.split(b"\n")
        records = tuple(parse(line + b"\n") for line in lines)
        if tail or not records or not isinstance(records[-1], Close):
            raise Refused("values-unavailable", f"epoch {self.layout.directory}: serving ended without a close")
        if not (self._following.boundary(0) / INDEX).exists():
            raise Refused("values-unavailable", f"epoch {self._following.directory}: serving ended without its boundary 0")
        try:
            for record in records:
                self._compiler.feed(record)
            self.advice_sha256 = hashlib.sha256(data).hexdigest()
            self._planned = True
        except Refused as e:
            self._refused = e
            raise

    def materialize_io(self, blocks: Iterable[Block]) -> dict[Block, tuple[Values, Values]]:
        """Each of ``blocks`` with its input and output values: a replay block's from the store, an application's from a
        replay of its replay block. Refused ``values-unavailable`` naming every block it cannot supply, rather than leave one
        out."""
        self._closed  # noqa: B018 -- refuses before end_epoch
        out: dict[Block, tuple[Values, Values]] = {}
        why: dict[Block, str] = {}
        replays: dict[int, list[Application]] = defaultdict(list)
        for block in dict.fromkeys(blocks):
            if self._released:
                why[block] = "the epoch's values are released"
            elif isinstance(block, Application):
                replays[block.replay_block].append(block)
            else:
                try:
                    out[block] = self._stored(block)
                except Refused as e:
                    why[block] = str(e)
                except OSError as e:
                    why[block] = f"the store: {e}"
        for k, instances in replays.items():
            try:
                out.update(self._replay(k, instances, why))
            except Refused as e:
                why.update((i, str(e)) for i in instances if i not in why)
            except OSError as e:
                why.update((i, f"the store: {e}") for i in instances if i not in why)
        if why:
            raise Refused("values-unavailable", "; ".join(f"{_name(b)}: {w}" for b, w in why.items()))
        return out

    def release_values(self) -> None:
        """Delete the epoch's values and replays; the advice and the circuit stay. Refused ``values-unreleased`` where the
        store does not delete them."""
        self._closed  # noqa: B018 -- refuses before end_epoch
        self._released = True
        if self._second is not None:
            self._second.close()
            self._second = None
        for path in self.layout.values:
            try:
                if path.exists():
                    shutil.rmtree(path)
            except OSError as e:
                raise Refused("values-unreleased", f"{path}: {e}") from e

    def _stored(self, block: ReplayBlock) -> tuple[Values, Values]:
        if self._compiler.held(block) is None:
            raise Refused("values-unavailable", "not a replay block of this epoch's circuit")
        opening = self._compiler.opening(block.boundary)
        closing, requests = opening.closing, opening.requests
        inputs = {**self._kv(self.layout, block.boundary),
                  **{f"prompt/{r}": self.layout.read_prompt(r) for r in requests},
                  **{f"sampling/{r}": self.layout.read_sampling(r) for r in requests}}
        after = self._kv(self.layout, closing) if closing is not None else self._kv(self._following, 0)
        outputs = {**after, **{f"emitted/{r}": self._emitted(r, block.steps) for r in requests}}
        return inputs, outputs

    def _replay(self, k: int, asked: Sequence[Application], why: dict[Block, str]) -> dict[Block, tuple[Values, Values]]:
        block = self._compiler.replay_block(k)
        steps: dict[int, list[tuple[Application, Application]]] = defaultdict(list)
        for i in asked:
            try:
                held = self._compiler.held(i)
                if not isinstance(held, Application) or held.call.step not in block.steps:
                    raise Refused("values-unavailable", "not an application of this epoch's circuit")
                steps[held.call.step].append((i, held))
            except Refused as e:
                why[i] = str(e)
        if not steps:
            return {}
        calls = {s: [held.call for _, held in at] for s, at in steps.items()}
        out: dict[Block, tuple[Values, Values]] = {}
        emissions = _Emissions(self)
        for plan, seen, engine, prior in _replaying(self, block, range(block.steps.start, max(steps) + 1), calls):
            alignments = [align(plan, rank, seen[rank], engine, prior) for rank in range(len(seen))]
            served = emissions.step(plan)
            for rank in range(len(seen)):
                _check_tokens(plan, engine, rank, served)
            for i, held in steps.get(plan.step, ()):
                out[i] = application_values(held, plan, alignments[held.call.rank], engine, self._closed.advice)
        return out

    def _kv(self, layout: Layout, boundary: int) -> dict[str, np.ndarray]:
        """Boundary ``boundary``'s KV state: the cached blocks' ids, and each rank's rows of them, part by part."""
        state = read_boundary(layout, boundary)
        blocks: list[int] = []
        rows: dict[str, list[bytes]] = defaultdict(list)
        for rank in range(self._configuration.world):
            for ids, part, data in read_rows(layout, state, rank):
                if rank == 0 and part == 0:
                    blocks += ids
                rows[f"r{rank}/kv/{part}"].append(data)
        return {"kv/blocks": np.asarray(blocks, WORD_DTYPE),
                **{name: np.frombuffer(b"".join(data), np.uint8) for name, data in rows.items()}}

    def _emitted(self, request: int, steps: range) -> np.ndarray:
        pairs = self.layout.read_emitted(request)
        return pairs[(pairs[:, 0] >= steps.start) & (pairs[:, 0] < steps.stop), 1]


@dataclass(frozen=True, kw_only=True)
class Aligned:
    """Rank ``rank``'s launches in step ``step`` of replay block ``replay_block``: ``planned``, and ``aligned`` before
    the first divergence, its ``reason`` and ``detail`` (None where all aligned); ``tokens``, whether this rank's
    replayed tokens are the served ones (False where they could not be read). ``served_tokens`` is zero on a
    prefill chunk with no output. The token refusal is separate from the first launch divergence."""

    replay_block: int
    step: int
    rank: int
    planned: int
    aligned: int
    reason: Reason | None
    detail: str | None
    tokens: bool
    served_tokens: int
    token_reason: Reason | None = None
    token_error: str | None = None
    divergence_kind: DivergenceKind | None = None


def planned_launches(epoch: Epoch) -> Iterator[tuple[int, int, tuple[int, ...]]]:
    """Yield block, step and per-rank launch counts from closed plans, independent of the second engine."""
    for block in epoch._compiler.replay_blocks:
        for step in block.steps:
            yield block.boundary, step, tuple(map(len, epoch._compiler.plan(step).launches))


def scheduled_positions(epoch: Epoch) -> Iterator[tuple[int, int]]:
    """Scheduled and launched positions per planned step, including control requests, once across all ranks."""
    for block in epoch._compiler.replay_blocks:
        for step in block.steps:
            record = epoch._compiler.scheduled(step).step
            yield sum(span.length for span in record.spans), record.launch_tokens


def capture_steps(epoch: Epoch) -> int:
    """Run the second engine with alignment's retention plan. The recording engine saves the observations.

    This checks the rank count and nonempty launches, leaving signature, source and token checks to offline
    alignment. It neither emits a circuit nor asks for application values.
    """
    if epoch._released:
        raise Refused("values-unavailable", "the epoch's values are released")
    count = 0
    for block in epoch._compiler.replay_blocks:
        for plan, seen, _, _ in _replaying(epoch, block, block.steps, {}):
            if not all(seen) or not all(plan.launches):
                raise Refused("launch-diverged", f"step {plan.step}: empty rank in capture or plan")
            count += 1
    if count == 0:
        raise Refused("values-unavailable", "no step captured")
    return count


def aligned(epoch: Epoch) -> tuple[Aligned, ...]:
    """Every replay block of ``epoch`` replayed from its plans alone, as `Epoch.materialize_io` replays it, with no
    circuit: where the circuit is refused too. A step's refusal outside alignment ends its replay block, each rank of it
    and of the steps after aligning none. Refused ``epoch-open`` before serving closed the epoch,
    ``values-unavailable`` once its values are released."""
    return tuple(iter_aligned(epoch))


def iter_aligned(epoch: Epoch) -> Iterator[Aligned]:
    """Stream completed rank checks in replay order. An unexpected engine error interrupts the stream."""
    if epoch._released:
        raise Refused("values-unavailable", "the epoch's values are released")
    world = epoch._configuration.world
    for block in epoch._compiler.replay_blocks:
        emissions = _Emissions(epoch)
        steps = iter(block.steps)
        try:
            for plan, seen, engine, prior in _replaying(epoch, block, block.steps, {}):
                next(steps)
                served: dict[int, tuple[int, ...]] | Refused
                try:
                    served = emissions.step(plan)
                except Refused as e:
                    served = e
                count = 0 if isinstance(served, Refused) else sum(map(len, served.values()))
                for rank in range(world):
                    error = served if isinstance(served, Refused) else None
                    if not isinstance(served, Refused):
                        try:
                            _check_tokens(plan, engine, rank, served)
                        except Refused as e:
                            error = e
                    n, diverged = 0, None
                    try:
                        for _ in aligning(plan, rank, seen[rank], engine, prior):
                            n += 1
                    except Refused as e:
                        diverged = e
                    yield _row(block, plan.step, rank, len(plan.launches[rank]), n, diverged, count, error)
        except Refused as e:
            for s in steps:
                for rank in range(world):
                    yield _row(block, s, rank, len(epoch._compiler.plan(s).launches[rank]), 0, e, 0, e)


def prechecked(epoch: Epoch) -> Prechecked:
    """``epoch``'s calls whose template the proof backend's precheck accepts, from the plans alone: where the circuit is
    refused too. Refused ``epoch-open`` before serving closed the epoch."""
    return epoch._compiler.prechecked()


def size(epoch: Epoch) -> tuple[int, int]:
    """``epoch``'s Program description: the nodes of the program function and of the composites the adapter states,
    and the bytes of their canonical entries (`compiler.circuit.size`). Refused ``epoch-open`` before `end_epoch`
    returns."""
    return circuit_size(epoch._closed)


def _row(block: ReplayBlock, step: int, rank: int, planned: int, n: int, diverged: Refused | None,
         count: int, token_error: Refused | None) -> Aligned:
    return Aligned(replay_block=block.boundary, step=step, rank=rank, planned=planned, aligned=n,
                   reason=None if diverged is None else diverged.reason,
                   divergence_kind=diverged.kind if isinstance(diverged, Divergence) else None,
                   detail=None if diverged is None else diverged.detail, tokens=token_error is None, served_tokens=count,
                   token_reason=None if token_error is None else token_error.reason,
                   token_error=None if token_error is None else token_error.detail)


def _replaying(epoch: Epoch, block: ReplayBlock, steps: range, asked: Mapping[int, Sequence[CallId]]
               ) -> Iterator[tuple[StepPlan, tuple[tuple[Observed, ...], ...], SecondEngine, PriorRows]]:
    """Steps ``steps`` of ``block`` on the epoch's second engine, restored at its boundary: each one's plan and the
    launches each rank made, the moments of the calls ``asked`` kept. Refused ``launch-diverged`` for a step replayed
    on another number of ranks than the configuration's."""
    if epoch._second is None:
        epoch._second = epoch._second_engine(epoch._compiler.header)
    engine, world = epoch._second, epoch._configuration.world
    opening = epoch._compiler.opening(block.boundary)
    engine.restore(epoch.layout, opening.boundary, opening.waiting)
    needed = carried_outputs(epoch._compiler.plan(s) for s in steps)
    prior = _restored_tokens(epoch, steps.start, needed)
    for s in steps:
        scheduled, plan = epoch._compiler.scheduled(s), epoch._compiler.plan(s)
        seen = engine.step(scheduled.step, scheduled.joining, scheduled.finished,
                           keep(plan, asked.get(s, ()), needed.get(s, ())))
        if len(seen) != world:
            raise Refused("launch-diverged", f"step {s}: {len(seen)} ranks replayed, the configuration has {world}")
        yield plan, seen, engine, prior
        # Engine storage may be reused at the next step. Copy only live rows, never an entire writer tensor.
        prior = {p: v for p, v in prior.items() if needed[p.call.step][p] > s}
        for piece in needed.get(s, ()):
            prior[piece] = writer_rows(plan, piece, engine).copy()


def _restored_tokens(epoch: Epoch, first: int, needed: Mapping[int, Mapping[Output, int]]) -> dict[Output, np.ndarray]:
    """Bind cross-block MTP reads to emitted IDs in the restored request history.

    Each producer rank's sampler outputs are checked against this same sequence
    when its block replays. Never substitute a draft or an unserved logits row.
    Writers inside this block are retained directly from the replay engine.
    """
    by_request: dict[int, list[tuple[int, int, Output, int]]] = defaultdict(list)
    for step, outputs in needed.items():
        if step >= first:
            continue
        positions = {p: (request, i) for rank in epoch._compiler.plan(step).rank_outputs
                     for request, pieces in rank.items() for i, p in enumerate(pieces)}
        for piece in outputs:
            # The planner merges adjacent token rows of the same writer.
            rows = piece.rows
            parts = [piece] if rows is None else [
                replace(piece, rows=Slice(start=i, stop=i + 1)) for i in range(rows.start, rows.stop)]
            if not parts or parts[0] not in positions:
                raise Refused("values-unavailable", f"step {step}: carried writer outside the earlier sampler outputs")
            request, index = positions[parts[0]]
            if any(positions.get(p) != (request, index + i) for i, p in enumerate(parts)):
                raise Refused("values-unavailable", f"step {step}: carried sampler rows are not consecutive")
            by_request[request].append((step, index, piece, len(parts)))
    prior = {}
    for request, reads in by_request.items():
        pairs = epoch.layout.read_emitted(request)
        steps = pairs[:, 0]
        if np.any(steps[1:] < steps[:-1]):
            raise Refused("values-unavailable", f"request {request}: out-of-order emissions")
        for step, index, piece, length in reads:
            row = int(steps.searchsorted(step)) + index
            end = row + length
            if end > len(steps) or steps[end - 1] != step:
                raise Refused("values-unavailable", f"request {request}: missing emission {index} at step {step}")
            prior[piece] = pairs[row:end, 1:2].copy()
    return prior


class _Emissions:
    """One forward pass through a closed replay block. Keep only active requests' packed words."""

    def __init__(self, epoch: Epoch) -> None:
        self.epoch = epoch
        self.active: dict[int, tuple[np.ndarray, int]] = {}

    def step(self, plan: StepPlan) -> dict[int, tuple[int, ...]]:
        scheduled = self.epoch._compiler.scheduled(plan.step)
        for request in scheduled.finished:
            self.active.pop(request, None)
        return {span.request: self._tokens(span.request, plan.step) for span in scheduled.step.spans}

    def _tokens(self, request: int, step: int) -> tuple[int, ...]:
        if request in self.active:
            pairs, start = self.active[request]
            if start < len(pairs) and int(pairs[start, 0]) < step:
                raise Refused("values-unavailable", f"request {request}: skipped emitted step before {step}")
        else:
            pairs = self.epoch.layout.read_emitted(request)
            steps = pairs[:, 0]
            if np.any(steps[1:] < steps[:-1]):
                raise Refused("values-unavailable", f"request {request}: out-of-order emissions")
            # A later block may restore a request that emitted tokens before its boundary.
            start = int(steps.searchsorted(step))
        end = start
        while end < len(pairs) and int(pairs[end, 0]) == step:
            end += 1
        self.active[request] = pairs, end
        return tuple(pairs[start:end, 1].tolist())


def _check_tokens(plan: StepPlan, engine: SecondEngine, rank: int, served: Mapping[int, tuple[int, ...]]) -> None:
    """Check this rank against the emitted prefix. Draft candidates beyond a request's stop are not outputs."""
    for request, tokens in served.items():
        replayed = emitted(plan, request, engine, rank)
        if replayed[:len(tokens)] != tokens:
            raise Refused("replay-diverged", f"step {plan.step}: request {request} replayed tokens {replayed} "
                                            f"on rank {rank}, serving emitted {tokens}")


def _name(block: Block) -> str:
    if isinstance(block, ReplayBlock):
        return f"replay block {block.boundary}"
    return f"{block.definition} at {block.path}"

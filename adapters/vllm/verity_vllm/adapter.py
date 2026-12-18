"""The adapter's interface with Core: what is registered, and each epoch's advice, circuit and block values."""

from __future__ import annotations

import fcntl
import shutil
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from verity.commitments.periods.interface import Circuit

from .advice import Arrive, Boundary, Close, Finish, Header, Record, Step, parse
from .compiler.circuit import Instance, ReplayBlock
from .compiler.epoch import Compiler, digest
from .compiler.plan import CallId, registered
from .configuration import Configuration
from .errors import Refused
from .extensions import Extensions
from .kernels.dispatch import Dispatch
from .model.describe import Model, describe
from .model.weights import Region
from .recorder.boundary import INDEX, read_boundary, read_rows
from .recorder.pins import cover, required
from .replay.align import align
from .replay.engine import SecondEngine
from .replay.values import Values, emitted, instance_values, keep
from .store import Layout

Block = ReplayBlock | Instance
WORD = np.dtype("<u4")


@dataclass(frozen=True, kw_only=True)
class RegistrationInputs:
    """What is registered before an epoch: the compiler's digest, the cap on its advice in bits, and every rank's
    regions of the registered weights."""

    compiler: str
    advice_bits: int
    regions: tuple[Region, ...]


SecondEngineOf = Callable[[Header, Configuration, Extensions], SecondEngine]


class Adapter:
    """vLLM serving ``configuration`` from the checkpoint in ``checkpoint``, recording its epochs in ``store``, with
    the package's registries and ``extensions``' entries (`extensions.DEFAULT` for the package's alone);
    ``second_engine`` builds the engine that replays a block from the served engine's header. ``models`` are the
    model's ranks. Refused here, before serving, for a build with no vLLM API, a model the configuration does not
    describe, an operation no kernel of the configuration computes, or a pin its kernels name that serving cannot arm.
    A step whose shape or schedule a kernel or the circuit's form refuses is known only once served, and is refused by
    `Epoch.end_epoch`."""

    models: tuple[Model, ...]

    def __init__(self, configuration: Configuration, store: Path, checkpoint: Path, second_engine: SecondEngineOf,
                 advice_bits: int, extensions: Extensions) -> None:
        extensions.api(configuration.build.vllm)
        try:
            config_json = (checkpoint / "config.json").read_bytes()
        except OSError as e:
            raise Refused("undescribed-model", f"{checkpoint}: {e}") from e
        self._configuration, self._store = configuration, store
        self._second_engine: Callable[[Header, Configuration], SecondEngine] = \
            lambda header, c: second_engine(header, c, extensions)
        self._advice_bits = advice_bits
        self.models = tuple(describe(config_json, configuration.checkpoint, configuration.world, rank)
                            for rank in range(configuration.world))
        self._dispatch = Dispatch.of(configuration, self.models[0], extensions.choices)
        cover(configuration.build.vllm, self._dispatch.pins, extensions.pins, extensions.sites)
        self._required = required(configuration.build.vllm, extensions.pins, extensions.sites)
        self._last: Epoch | None = None

    @property
    def registration_inputs(self) -> RegistrationInputs:
        return RegistrationInputs(compiler=digest(self._configuration), advice_bits=self._advice_bits,
                                  regions=registered(self._dispatch, self.models))

    def begin_epoch(self) -> Epoch:
        """The epoch serving records next: the first in the store not asked to stop. Refused ``epoch-open`` while
        serving has not closed this adapter's last epoch."""
        if self._last is not None and not self._last.closed:
            raise Refused("epoch-open", f"epoch {self._last.layout.directory} has not ended")
        n = 0
        while (self._store / str(n) / "stop").exists():
            n += 1
        compiler = Compiler(self._configuration, self._dispatch, self.models, self._required, self._advice_bits)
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
                 second_engine: Callable[[Header, Configuration], SecondEngine]) -> None:
        self.layout, self.advice, self._following = layout, layout.advice, following
        self._configuration, self._compiler, self._second_engine = configuration, compiler, second_engine
        self._records: tuple[Record, ...] = ()
        self._header: Header | None = None
        self._steps: dict[int, Step] = {}
        self._circuit: Circuit | None = None
        self._second: SecondEngine | None = None
        self._released = False
        self.closed = False

    @property
    def circuit(self) -> Circuit:
        """Refused ``epoch-open`` before `end_epoch` returns."""
        if self._circuit is None:
            raise Refused("epoch-open", f"epoch {self.layout.directory} has not ended")
        return self._circuit

    @property
    def blocks(self) -> tuple[Block, ...]:
        """The circuit's blocks: its replay blocks, then its units in the circuit's order. Refused ``epoch-open`` before
        `end_epoch` returns."""
        self.circuit  # noqa: B018 -- refuses before end_epoch
        return self._compiler.blocks

    def end_epoch(self) -> None:
        """Ask serving to stop at its next boundary and, once it has closed the epoch, compile the advice, the header
        held to the configuration first (`Compiler.feed`). Serving releases the epoch only once the following epoch's
        boundary 0 is written (`Layout`). Refused ``epoch-open`` while serving has not opened or not yet closed the
        epoch (it closes at its next step; call again), ``unsupplied`` where it ended without a close or without the
        following boundary 0."""
        if self._circuit is not None:
            return
        if not self.advice.exists():
            raise Refused("epoch-open", f"epoch {self.layout.directory}: serving has not opened it")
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
            raise Refused("unsupplied", f"epoch {self.layout.directory}: serving ended without a close")
        if not (self._following.boundary(0) / INDEX).exists():
            raise Refused("unsupplied", f"epoch {self._following.directory}: serving ended without its boundary 0")
        for record in records:
            self._compiler.feed(record)
        self._circuit = self._compiler.circuit()
        header = records[0]
        assert isinstance(header, Header)  # the compiler refuses an advice that does not open with one
        self._records, self._header = records, header
        self._steps = {r.step: r for r in records if isinstance(r, Step)}

    def materialize_io(self, blocks: Iterable[Block]) -> dict[Block, tuple[Values, Values]]:
        """Each of ``blocks`` with its input and output values: a replay block's from the store, an instance's from a
        replay of its replay block. Refused ``unsupplied`` naming every block it cannot supply, rather than leave one
        out."""
        self.circuit  # noqa: B018 -- refuses before end_epoch
        out: dict[Block, tuple[Values, Values]] = {}
        why: dict[Block, str] = {}
        replays: dict[int, list[Instance]] = defaultdict(list)
        for block in dict.fromkeys(blocks):
            if self._released:
                why[block] = "the epoch's values are released"
            elif isinstance(block, Instance):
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
            raise Refused("unsupplied", "; ".join(f"{_name(b)}: {w}" for b, w in why.items()))
        return out

    def release_values(self) -> None:
        """Delete the epoch's values and replays; the advice and the circuit stay. Refused ``unreleased`` where the
        store does not delete them."""
        self.circuit  # noqa: B018 -- refuses before end_epoch
        self._released = True
        if self._second is not None:
            self._second.close()
            self._second = None
        for path in self.layout.values:
            try:
                if path.exists():
                    shutil.rmtree(path)
            except OSError as e:
                raise Refused("unreleased", f"{path}: {e}") from e

    def _stored(self, block: ReplayBlock) -> tuple[Values, Values]:
        if self._compiler.replay_block(block.boundary) != block:
            raise Refused("unsupplied", "not a replay block of this epoch's circuit")
        opened = self._position(block.boundary)
        closing = next((r.boundary for r in self._records[opened:]
                        if isinstance(r, Boundary) and r.before_step == block.steps.stop), None)
        start, stop = block.steps.start, block.steps.stop
        finished = {r.request: r.after_step for r in self._records if isinstance(r, Finish)}
        requests = [a.request for _, a in self._arrivals()
                    if a.before_step < stop and finished.get(a.request, start) >= start]
        inputs = {**self._kv(self.layout, block.boundary),
                  **{f"prompt/{r}": self._words(self.layout.prompt(r)) for r in requests},
                  **{f"sampling/{r}": self._words(self.layout.sampling(r)) for r in requests}}
        after = self._kv(self.layout, closing) if closing is not None else self._kv(self._following, 0)
        outputs = {**after, **{f"emitted/{r}": self._emitted(r, block.steps) for r in requests}}
        return inputs, outputs

    def _replay(self, k: int, instances: Sequence[Instance], why: dict[Block, str]) -> dict[Block, tuple[Values, Values]]:
        block = self._compiler.replay_block(k)
        steps: dict[int, list[Instance]] = defaultdict(list)
        for i in instances:
            try:
                if i.step not in block.steps or self._compiler.instance(i.template, i.unit) != i:
                    raise Refused("unsupplied", "not a unit of this epoch's circuit")
                steps[i.step].append(i)
            except Refused as e:
                why[i] = str(e)
        if not steps:
            return {}
        if self._second is None:
            assert self._header is not None
            self._second = self._second_engine(self._header, self._configuration)
        engine, world = self._second, self._configuration.world
        opened = self._position(k)
        boundary = self._records[opened]
        assert isinstance(boundary, Boundary)
        ended = {r.request for r in self._records[:opened] if isinstance(r, Finish)}
        engine.restore(self.layout, boundary, [a for at, a in self._arrivals() if at < opened and a.request not in ended])
        out: dict[Block, tuple[Values, Values]] = {}
        for s in range(block.steps.start, max(steps) + 1):
            later = self._records[opened + 1:]
            joining = [r for r in later if isinstance(r, Arrive) and r.before_step == s]
            finished = {r.request for r in later if isinstance(r, Finish) and r.after_step == s - 1}
            plan = self._compiler.plan(s)
            asked = [CallId(step=s, rank=i.rank, launch=i.launch, call=i.call) for i in steps.get(s, ())]
            seen = engine.step(self._steps[s], joining, finished, keep(plan, asked))
            if len(seen) != world:
                raise Refused("launch-diverged", f"step {s}: {len(seen)} ranks replayed, the configuration has {world}")
            aligned = [align(plan, rank, seen[rank], engine) for rank in range(world)]
            for span in self._steps[s].spans:
                served = self._served(span.request, s)
                replayed = emitted(plan, span.request, engine)
                if replayed[:len(served)] != served:
                    raise Refused("replay-diverged", f"step {s}: request {span.request} replayed tokens {replayed}, "
                                                    f"serving emitted {served}")
            for i in steps.get(s, ()):
                out[i] = instance_values(i, plan, aligned[i.rank], engine)
        return out

    def _position(self, boundary: int) -> int:
        for at, r in enumerate(self._records):
            if isinstance(r, Boundary) and r.boundary == boundary:
                return at
        raise Refused("unsupplied", f"the advice has no boundary {boundary}")

    def _arrivals(self) -> list[tuple[int, Arrive]]:
        return [(at, r) for at, r in enumerate(self._records) if isinstance(r, Arrive)]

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
        return {"kv/blocks": np.asarray(blocks, WORD),
                **{name: np.frombuffer(b"".join(data), np.uint8) for name, data in rows.items()}}

    def _words(self, path: Path) -> np.ndarray:
        data = path.read_bytes()
        if len(data) % WORD.itemsize:
            raise Refused("unsupplied", f"{path} is not whole words")
        return np.frombuffer(data, WORD)

    def _pairs(self, request: int) -> np.ndarray:
        pairs = self._words(self.layout.emitted(request))
        if len(pairs) % 2:
            raise Refused("unsupplied", f"{self.layout.emitted(request)} is not (step, token) pairs")
        return pairs.reshape(-1, 2)

    def _emitted(self, request: int, steps: range) -> np.ndarray:
        pairs = self._pairs(request)
        return pairs[(pairs[:, 0] >= steps.start) & (pairs[:, 0] < steps.stop), 1]

    def _served(self, request: int, step: int) -> tuple[int, ...]:
        pairs = self._pairs(request)
        return tuple(int(t) for t in pairs[pairs[:, 0] == step, 1])


def _name(block: Block) -> str:
    if isinstance(block, ReplayBlock):
        return f"replay block {block.boundary}"
    return f"{block.template} unit {block.unit} (step {block.step}, rank {block.rank})"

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

from .advice import Arrive, Boundary, Close, Finish, Header, Record, Step, parse, served
from .compiler.circuit import Instance, ReplayBlock
from .compiler.epoch import Compiler, digest
from .configuration import Configuration
from .errors import Refused
from .kernels.dispatch import Dispatch
from .model.describe import describe
from .model.weights import Region, regions
from .recorder.boundary import KvState, read_boundary
from .recorder.pins import required
from .replay.align import Storage, align
from .replay.engine import SecondEngine
from .replay.values import Values, instance_values

Block = ReplayBlock | Instance
WORD = np.dtype("<u4")


@dataclass(frozen=True, kw_only=True)
class RegistrationInputs:
    """What is registered before an epoch: the compiler's digest, the cap on its advice in bits, and every rank's
    regions of the registered weights."""

    compiler: str
    advice_bits: int
    regions: tuple[Region, ...]


@dataclass(frozen=True)
class Layout:
    """Epoch ``directory`` of the store, ``<store>/<n>/``, as serving writes it. The recorder holds an exclusive
    `fcntl.flock` on ``advice`` while it may append, and takes the next epoch's before it releases this one's; it closes
    the epoch at its first boundary after ``stop`` exists. The values are 32-bit little-endian words."""

    directory: Path

    @property
    def advice(self) -> Path:
        return self.directory / "advice"

    @property
    def stop(self) -> Path:
        return self.directory / "stop"

    def prompt(self, request: int) -> Path:
        """The request's prompt token ids, written at its arrival."""
        return self.directory / "prompts" / str(request)

    def emitted(self, request: int) -> Path:
        """(step, token) pairs, one a token the request emitted; created at its arrival."""
        return self.directory / "emitted" / str(request)

    def boundary(self, boundary: int) -> Path:
        """The directory `recorder.boundary.copy_out` writes each rank's KV state at ``boundary`` into."""
        return self.directory / "boundaries" / str(boundary)

    @property
    def values(self) -> tuple[Path, ...]:
        return self.directory / "prompts", self.directory / "emitted", self.directory / "boundaries"


class Adapter:
    """vLLM serving ``configuration`` from the checkpoint in ``checkpoint``, recording its epochs in ``store``;
    ``second_engine`` builds the engine that replays a block from the served engine's header. Refused here, before
    serving, for a model the configuration cannot compile."""

    def __init__(self, configuration: Configuration, store: Path, checkpoint: Path,
                 second_engine: Callable[[Header, Configuration], SecondEngine], advice_bits: int) -> None:
        try:
            config_json = (checkpoint / "config.json").read_bytes()
        except OSError as e:
            raise Refused("undescribed-model", f"{checkpoint}: {e}") from e
        self._configuration, self._store, self._second_engine = configuration, store, second_engine
        self._advice_bits = advice_bits
        self._models = tuple(describe(config_json, configuration.checkpoint, configuration.world, rank)
                             for rank in range(configuration.world))
        self._dispatch = Dispatch.of(configuration, self._models[0])
        self._last: Epoch | None = None

    @property
    def registration_inputs(self) -> RegistrationInputs:
        return RegistrationInputs(compiler=digest(self._configuration), advice_bits=self._advice_bits,
                                  regions=tuple(r for model in self._models for r in regions(model)))

    def begin_epoch(self) -> Epoch:
        """The epoch serving records next: the first in the store not asked to stop. Refused ``epoch-open`` while
        this adapter's last epoch is not."""
        if self._last is not None and not self._last.layout.stop.exists():
            raise Refused("epoch-open", f"epoch {self._last.layout.directory} has not ended")
        n = 0
        while (self._store / str(n) / "stop").exists():
            n += 1
        compiler = Compiler(self._configuration, self._dispatch, self._models, self._advice_bits)
        self._last = Epoch(Layout(self._store / str(n)), self._configuration, compiler, self._second_engine)
        return self._last


class Epoch:
    """One epoch in the store: ``advice`` is the advice's file."""

    advice: Path

    def __init__(self, layout: Layout, configuration: Configuration, compiler: Compiler,
                 second_engine: Callable[[Header, Configuration], SecondEngine]) -> None:
        self.layout, self.advice = layout, layout.advice
        self._configuration, self._compiler, self._second_engine = configuration, compiler, second_engine
        self._records: tuple[Record, ...] = ()
        self._header: Header | None = None
        self._steps: dict[int, Step] = {}
        self._circuit: Circuit | None = None
        self._second: SecondEngine | None = None
        self._released = False

    @property
    def circuit(self) -> Circuit:
        """Refused ``epoch-open`` before `end_epoch` returns."""
        if self._circuit is None:
            raise Refused("epoch-open", f"epoch {self.layout.directory} has not ended")
        return self._circuit

    def end_epoch(self) -> None:
        """Stop serving at its next boundary, wait for the advice's close and compile it. Refused ``unsupplied``
        where serving ended without a close."""
        if self._circuit is not None:
            return
        self.layout.directory.mkdir(parents=True, exist_ok=True)
        self.layout.stop.touch()
        try:
            with self.advice.open("rb") as f:
                fcntl.flock(f, fcntl.LOCK_SH)
                data = f.read()
        except FileNotFoundError as e:
            raise Refused("unsupplied", f"epoch {self.layout.directory}: serving recorded no advice") from e
        *lines, tail = data.split(b"\n")
        records = tuple(parse(line + b"\n") for line in lines)
        if tail or not records or not isinstance(records[-1], Close):
            raise Refused("unsupplied", f"epoch {self.layout.directory}: serving ended without a close")
        header = records[0]
        if not isinstance(header, Header):
            raise Refused("advice-malformed", f"epoch {self.layout.directory}: the first record is not the header")
        served(header, self._configuration, required(self._configuration))
        for record in records:
            self._compiler.feed(record)
        self._circuit = self._compiler.circuit()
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
        """Delete the epoch's values and replays; the advice and the circuit stay."""
        self.circuit  # noqa: B018 -- refuses before end_epoch
        self._released = True
        if self._second is not None:
            self._second.close()
            self._second = None
        for path in self.layout.values:
            if path.exists():
                shutil.rmtree(path)

    def _stored(self, block: ReplayBlock) -> tuple[Values, Values]:
        if self._compiler.replay_block(block.boundary) != block:
            raise Refused("unsupplied", "not a replay block of this epoch's circuit")
        opened = self._position(block.boundary)
        closing = next((r.boundary for r in self._records[opened:]
                        if isinstance(r, Boundary) and r.before_step == block.steps.stop), None)
        if closing is None:
            raise Refused("unsupplied", f"no boundary closes it before step {block.steps.stop}")
        start, stop, closed = block.steps.start, block.steps.stop, self._position(closing)
        finished = {r.request: r.after_step for r in self._records if isinstance(r, Finish)}
        requests = [a.request for at, a in self._arrivals()
                    if at < closed and a.before_step < stop and finished.get(a.request, start) >= start]
        inputs = {**_kv(self._kv(block.boundary)), **{f"prompt/{r}": self._words(self.layout.prompt(r)) for r in requests}}
        outputs = {**_kv(self._kv(closing)), **{f"emitted/{r}": self._emitted(r, block.steps) for r in requests}}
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
        engine.restore(self.layout.boundary(k))
        opened = self._position(k)
        out: dict[Block, tuple[Values, Values]] = {}
        for s in range(block.steps.start, max(steps) + 1):
            joining = {a.request: self._words(self.layout.prompt(a.request)).tolist() for at, a in self._arrivals()
                       if at > opened and a.before_step == s}
            seen = engine.step(self._steps[s], joining)
            if len(seen) != world:
                raise Refused("launch-diverged", f"step {s}: {len(seen)} ranks replayed, the configuration has {world}")
            plan = self._compiler.plan(s)
            aligned = [align(plan, rank, seen[rank]) for rank in range(world)]
            for i in steps.get(s, ()):
                out[i] = instance_values(i, plan, aligned[i.rank], _Rank(engine, i.rank))
        return out

    def _position(self, boundary: int) -> int:
        for at, r in enumerate(self._records):
            if isinstance(r, Boundary) and r.boundary == boundary:
                return at
        raise Refused("unsupplied", f"the advice has no boundary {boundary}")

    def _arrivals(self) -> list[tuple[int, Arrive]]:
        return [(at, r) for at, r in enumerate(self._records) if isinstance(r, Arrive)]

    def _kv(self, boundary: int) -> list[KvState]:
        states = sorted((read_boundary(p) for p in sorted(self.layout.boundary(boundary).iterdir())), key=lambda s: s.rank)
        if [(s.boundary, s.rank) for s in states] != [(boundary, r) for r in range(self._configuration.world)]:
            raise Refused("unsupplied", f"boundary {boundary} does not hold each rank's KV state once")
        return states

    def _words(self, path: Path) -> np.ndarray:
        data = path.read_bytes()
        if len(data) % WORD.itemsize:
            raise Refused("unsupplied", f"{path} is not whole words")
        return np.frombuffer(data, WORD)

    def _emitted(self, request: int, steps: range) -> np.ndarray:
        pairs = self._words(self.layout.emitted(request))
        if len(pairs) % 2:
            raise Refused("unsupplied", f"{self.layout.emitted(request)} is not (step, token) pairs")
        pairs = pairs.reshape(-1, 2)
        return pairs[(pairs[:, 0] >= steps.start) & (pairs[:, 0] < steps.stop), 1]


@dataclass(frozen=True)
class _Rank:
    engine: SecondEngine
    rank: int

    def read(self, storage: Storage) -> np.ndarray:
        return self.engine.read(self.rank, storage)


def _kv(states: Sequence[KvState]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for s in states:
        out |= {f"r{s.rank}/kv/{layer}": np.frombuffer(data, np.uint8) for layer, data in sorted(s.layers.items())}
        out |= {f"r{s.rank}/pages/{request}": np.asarray(pages, WORD) for request, pages in sorted(s.pages.items())}
    return out


def _name(block: Block) -> str:
    if isinstance(block, ReplayBlock):
        return f"replay block {block.boundary}"
    return f"{block.template} unit {block.unit} (step {block.step}, rank {block.rank})"


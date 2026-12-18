"""Epoch's contract with Core, on a stored epoch of two steps at two ranks, with stand-ins for the parts the adapter
glues (the compiler past the header, alignment, the values read from a replay) and a second engine that replays
recorded observations."""

from __future__ import annotations

import dataclasses
import fcntl
import json
import re
import threading
import tomllib
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from verity_vllm2 import adapter as M
from verity_vllm2 import advice as A
from verity_vllm2 import configuration as C
from verity_vllm2.compiler import epoch as E
from verity_vllm2.compiler.circuit import Instance, ReplayBlock
from verity_vllm2.compiler.plan import CallId
from verity_vllm2.errors import Refused
from verity_vllm2.kernels.kernel import Entry
from verity_vllm2.model.weights import Region
from verity_vllm2.recorder import boundary as B
from verity_vllm2.replay.align import Alignment, Observed, Storage
from verity_vllm2.replay.values import Moment

CONFIGURATION = dataclasses.replace(C.load(next(iter(tomllib.loads(C.SUPPORTED.read_text())))), world=2)
WORLD = range(CONFIGURATION.world)
CIRCUIT = object()
UNITS = tuple(Instance(template="t", unit=s * 2 + r, replay_block=0, step=s, rank=r, launch=0, call=0)
              for s in (0, 1) for r in WORLD)


def header(**edit: Any) -> A.Header:
    c = CONFIGURATION
    arch = re.fullmatch(r"sm_(\d+)(\d)a?", c.card.arch)
    assert arch is not None
    device = A.Device(name=c.card.drivers[0], capability=(int(arch[1]), int(arch[2])), sms=c.card.sms)
    fields = {"configuration": c.name, "vllm": c.build.vllm, "libraries": dict(c.build.libraries),
              "devices": (device,) * c.world, "mode": c.mode, "kv_cache_dtype": c.kv_cache_dtype,
              "drafting": c.drafting, "capture_sizes": c.capture_sizes, "engine": dict(c.engine),
              "environment": dict(c.environment), "pins": ()}
    return A.Header(**(fields | edit))


ADVICE: tuple[A.Record, ...] = (
    header(),
    A.Boundary(boundary=0, before_step=0),
    A.Arrive(request=7, before_step=0, prompt_tokens=3, sampling=A.Sampling.RANDOM, seed=11),
    A.Step(step=0, spans=(A.Span(request=7, start=0, length=3),), cached={}, preempted=(), launch_tokens=6,
           accepted={}),
    A.Arrive(request=8, before_step=1, prompt_tokens=2, sampling=A.Sampling.GREEDY, seed=None),
    A.Step(step=1, spans=(A.Span(request=7, start=3, length=1), A.Span(request=8, start=0, length=2)), cached={},
           preempted=(), launch_tokens=6, accepted={}),
    A.Finish(request=7, after_step=1, reason="stop"),
    A.Close(before_step=2),
)
TOKENS = {(0, 7): (30,), (1, 7): (31, 99), (1, 8): (40,)}
"""What the stand-in replay computes at each step and request's logits rows; serving emitted a prefix of each."""


class Compiler:
    """The registered compiler as the adapter uses it: fed the advice, the header held by the real one, one replay
    block, the units of `UNITS`."""

    def __init__(self, configuration: C.Configuration, dispatch: object, models: Sequence[object],
                 pins: Collection[str], bits: int) -> None:
        self.fed: list[A.Record] = []
        self.real = E.Compiler(configuration, dispatch, models, pins, bits)  # type: ignore[arg-type]

    def feed(self, record: A.Record) -> None:
        if isinstance(record, A.Header):
            self.real.feed(record)
        self.fed.append(record)

    def circuit(self) -> object:
        if not self.fed or not isinstance(self.fed[-1], A.Close):
            raise Refused("epoch-open", "no close fed")
        return CIRCUIT

    def plan(self, step: int) -> int:
        return step

    def replay_block(self, boundary: int) -> ReplayBlock:
        if boundary != 0:
            raise Refused("unsupplied", f"no replay block {boundary}")
        return ReplayBlock(boundary=0, steps=range(0, 2))

    def instance(self, template: str, unit: int) -> Instance:
        if template != "t" or unit >= len(UNITS):
            raise Refused("unsupplied", f"no unit {unit} of {template}")
        return UNITS[unit]


class Engine:
    """Replays recorded observations: each step makes one launch a rank, whose one argument is read back as
    (step, rank, allocation)."""

    def __init__(self, ranks: int = CONFIGURATION.world) -> None:
        self.ranks, self.closed = ranks, False
        self.restored: list[tuple[int, list[int]]] = []
        self.joined: dict[int, list[int]] = {}

    def restore(self, layout: M.Layout, boundary: A.Boundary, waiting: Sequence[A.Arrive]) -> None:
        self.restored.append((boundary.boundary, [a.request for a in waiting]))

    def step(self, step: A.Step, joining: Sequence[A.Arrive], finished: Collection[int],
             keep: Sequence[Collection[Moment]]) -> tuple[tuple[Observed, ...], ...]:
        self.joined[step.step], self.at = [a.request for a in joining], step.step
        return tuple((Observed(symbol="k", entry=next(iter(Entry)), constants={}, warps=None, grid=(1,),
                               arguments={"x": Storage(allocation=step.step * 10 + r, offset=0, shape=(1,), strides=(1,),
                                                       dtype="uint32")}),) for r in range(self.ranks))

    def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
        return np.array([self.at, rank, launch], np.uint32)

    def close(self) -> None:
        self.closed = True


def align(plan: int, rank: int, seen: Sequence[Observed]) -> Alignment:
    if seen[0].arguments["x"].allocation != plan * 10 + rank:
        raise Refused("launch-diverged", f"step {plan}, rank {rank}, launch 0")
    return Alignment(step=plan, rank=rank, ports={CallId(step=plan, rank=rank, launch=0, call=0): {}}, observed=(0,))


def instance_values(instance: Instance, plan: int, alignment: Alignment, reader: Any) -> tuple[dict, dict]:
    return {"x": reader.read(instance.launch, "x", False)}, {}


@pytest.fixture
def engines(monkeypatch: pytest.MonkeyPatch) -> list[Engine]:
    made: list[Engine] = []
    monkeypatch.setattr(M, "describe", lambda config, checkpoint, world, rank: rank)
    monkeypatch.setattr(M.Dispatch, "of", classmethod(lambda cls, c, m: object()))
    monkeypatch.setattr(M, "Compiler", Compiler)
    monkeypatch.setattr(M, "digest", lambda c: "d" * 128)
    monkeypatch.setattr(M, "regions", lambda rank: (Region(name=f"r{rank}/w", rank=rank, parameter="w", leaf_bits=16,
                                                           leaves=4),))
    monkeypatch.setattr(M, "required", lambda c: ())
    monkeypatch.setattr(M, "align", align)
    monkeypatch.setattr(M, "instance_values", instance_values)
    monkeypatch.setattr(M, "keep", lambda plan, asked: tuple(frozenset() for _ in WORLD))
    monkeypatch.setattr(M, "emitted", lambda plan, request, reader: TOKENS.get((plan, request), ()))
    return made


def adapter(tmp: Path, made: list[Engine], ranks: int = CONFIGURATION.world) -> M.Adapter:
    (tmp / "checkpoint").mkdir(exist_ok=True)
    (tmp / "checkpoint" / "config.json").write_bytes(b"{}")

    def second(h: A.Header, c: C.Configuration) -> Engine:
        made.append(Engine(ranks))
        return made[-1]

    return M.Adapter(CONFIGURATION, tmp / "store", tmp / "checkpoint", second, advice_bits=1 << 20)


def kv(layout: M.Layout, epoch: int) -> None:
    """Boundary 0 of ``layout``'s epoch as `recorder.boundary` writes it: one cached block, whose row on rank ``r`` is
    the bytes ``epoch, r``."""
    where = layout.boundary(0)
    where.mkdir(parents=True)
    pool = B.Pool(blocks=2, null=0, hashes={1: ("ab", 16)}, cache=(("ab", 1),), more={}, free=(1,))
    state = B.KvState(boundary=0, before_step=0, pool=pool, waiting=(), preempted=(), rows={1: 0}, parts=(2,))
    (where / B.INDEX).write_text(B._index(state))
    for rank in WORLD:
        (where / f"rank-{rank}.json").write_text(json.dumps({"blocks": [1], "parts": [2]}))
        (where / f"rank-{rank}.bin").write_bytes(bytes([epoch, rank]))


def serve(layout: M.Layout, records: Sequence[A.Record] = ADVICE) -> None:
    """What the recorder leaves in an epoch's directory, and the next epoch's opening boundary."""
    layout.directory.mkdir(parents=True, exist_ok=True)
    layout.advice.write_bytes(b"".join(map(A.write, records)))
    for request, prompt in ((7, [1, 2, 3]), (8, [4, 5])):
        layout.prompt(request).parent.mkdir(exist_ok=True)
        layout.prompt(request).write_bytes(np.array(prompt, M.WORD).tobytes())
        layout.sampling(request).parent.mkdir(exist_ok=True)
        layout.sampling(request).write_bytes(np.array([request, 0, 0, 0], M.WORD).tobytes())
    for request, pairs in ((7, [0, 30, 1, 31]), (8, [1, 40])):
        layout.emitted(request).parent.mkdir(exist_ok=True)
        layout.emitted(request).write_bytes(np.array(pairs, M.WORD).tobytes())
    kv(layout, 0)
    kv(M.Layout(layout.directory.parent / str(int(layout.directory.name) + 1)), 1)


def ended(tmp: Path, made: list[Engine]) -> tuple[M.Adapter, M.Epoch]:
    a = adapter(tmp, made)
    epoch = a.begin_epoch()
    serve(epoch.layout)
    epoch.end_epoch()
    return a, epoch


def test_registration_names_every_ranks_regions(tmp_path: Path, engines: list[Engine]) -> None:
    """Registration holds the compiler's digest, the advice cap and the regions of every rank, before any epoch."""
    r = adapter(tmp_path, engines).registration_inputs
    assert (r.compiler, r.advice_bits, [x.name for x in r.regions]) == ("d" * 128, 1 << 20, ["r0/w", "r1/w"])


def test_nothing_is_reachable_before_end_epoch(tmp_path: Path, engines: list[Engine]) -> None:
    """Before `end_epoch` returns the circuit, the values and their release are refused, and no second epoch begins."""
    a = adapter(tmp_path, engines)
    epoch = a.begin_epoch()
    for reach in (lambda: epoch.circuit, lambda: epoch.materialize_io([UNITS[0]]), epoch.release_values,
                  a.begin_epoch):
        with pytest.raises(Refused) as e:
            reach()
        assert e.value.reason == "epoch-open"
    serve(epoch.layout)
    epoch.end_epoch()
    assert epoch.circuit is CIRCUIT
    assert a.begin_epoch().layout.directory.name == "1"


def test_every_asked_block_is_returned(tmp_path: Path, engines: list[Engine]) -> None:
    """A replay block's values come from the store, closed by the next epoch's opening boundary; an instance's from
    one replay of its replay block, at its step and rank, each request handed to the engine at the step it joins."""
    _, epoch = ended(tmp_path, engines)
    block = ReplayBlock(boundary=0, steps=range(0, 2))
    got = epoch.materialize_io([block, UNITS[1], UNITS[2]])
    assert list(got) == [block, UNITS[1], UNITS[2]]
    inputs, outputs = got[block]
    assert {k: v.tolist() for k, v in inputs.items()} == {
        "kv/blocks": [1], "r0/kv/0": [0, 0], "r1/kv/0": [0, 1], "prompt/7": [1, 2, 3], "prompt/8": [4, 5],
        "sampling/7": [7, 0, 0, 0], "sampling/8": [8, 0, 0, 0]}
    assert {k: v.tolist() for k, v in outputs.items()} == {"kv/blocks": [1], "r0/kv/0": [1, 0], "r1/kv/0": [1, 1],
                                                          "emitted/7": [30, 31], "emitted/8": [40]}
    assert got[UNITS[1]][0]["x"].tolist() == [0, 1, 0]
    assert got[UNITS[2]][0]["x"].tolist() == [1, 0, 0]
    (engine,) = engines
    assert engine.restored == [(0, [])]
    assert engine.joined == {0: [7], 1: [8]}


def test_a_replayed_token_serving_did_not_emit_is_refused(tmp_path: Path, engines: list[Engine],
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """The replay's tokens are held to the emitted ones, and the first difference refuses its block's instances."""
    _, epoch = ended(tmp_path, engines)
    monkeypatch.setitem(TOKENS, (1, 8), (41,))
    with pytest.raises(Refused) as e:
        epoch.materialize_io([UNITS[2]])
    assert e.value.reason == "unsupplied" and "step 1: request 8 replayed tokens (41,), serving emitted (40,)" in \
        e.value.detail


def test_a_refusal_names_each_block_it_cannot_supply(tmp_path: Path, engines: list[Engine]) -> None:
    """Rather than leave a block out, `materialize_io` refuses ``unsupplied`` naming every one it cannot supply."""
    _, epoch = ended(tmp_path, engines)
    stranger = dataclasses.replace(UNITS[0], unit=9)
    later = ReplayBlock(boundary=1, steps=range(2, 3))
    with pytest.raises(Refused) as e:
        epoch.materialize_io([UNITS[0], stranger, later])
    assert e.value.reason == "unsupplied"
    assert "t unit 9" in e.value.detail and "replay block 1" in e.value.detail and "t unit 0" not in e.value.detail


def test_a_diverged_replay_refuses_its_instances(tmp_path: Path, engines: list[Engine]) -> None:
    """A replay that does not follow the plan supplies none of its block's instances, and says where it diverged."""
    a = adapter(tmp_path, engines, ranks=1)
    epoch = a.begin_epoch()
    serve(epoch.layout)
    epoch.end_epoch()
    with pytest.raises(Refused) as e:
        epoch.materialize_io(UNITS[:2])
    assert e.value.reason == "unsupplied"
    assert e.value.detail.count("launch-diverged: step 0") == 2


def test_release_deletes_values_and_keeps_advice_and_circuit(tmp_path: Path, engines: list[Engine]) -> None:
    """`release_values` deletes the values and closes the replay; the advice and the circuit stay."""
    _, epoch = ended(tmp_path, engines)
    epoch.materialize_io([UNITS[0]])
    epoch.release_values()
    assert [p.exists() for p in epoch.layout.values] == [False] * 4
    assert epoch.advice.read_bytes() == b"".join(map(A.write, ADVICE)) and epoch.circuit is CIRCUIT
    assert engines[0].closed
    with pytest.raises(Refused) as e:
        epoch.materialize_io([UNITS[0]])
    assert (e.value.reason, e.value.detail) == ("unsupplied", "t unit 0 (step 0, rank 0): the epoch's values are released")


def test_a_store_that_does_not_delete_is_refused(tmp_path: Path, engines: list[Engine],
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    _, epoch = ended(tmp_path, engines)

    def fail(path: Path) -> None:
        raise PermissionError(path)

    monkeypatch.setattr(M.shutil, "rmtree", fail)
    with pytest.raises(Refused) as e:
        epoch.release_values()
    assert e.value.reason == "unreleased"


def test_serving_that_ends_without_a_close_is_refused(tmp_path: Path, engines: list[Engine]) -> None:
    """An advice that ends without its close is refused ``unsupplied``, and the next epoch can begin."""
    a = adapter(tmp_path, engines)
    epoch = a.begin_epoch()
    serve(epoch.layout, ADVICE[:-1])
    with pytest.raises(Refused) as e:
        epoch.end_epoch()
    assert e.value.reason == "unsupplied"
    assert a.begin_epoch().layout.directory.name == "1"


def test_a_header_not_the_configurations_is_refused(tmp_path: Path, engines: list[Engine]) -> None:
    """The header is held to the configuration before anything is compiled."""
    a = adapter(tmp_path, engines)
    epoch = a.begin_epoch()
    serve(epoch.layout, (header(vllm="0" * 40), *ADVICE[1:]))
    with pytest.raises(Refused) as e:
        epoch.end_epoch()
    assert e.value.reason == "build-mismatch"


def test_end_epoch_reads_the_advice_once_serving_releases_it(tmp_path: Path, engines: list[Engine]) -> None:
    """`end_epoch` waits on serving's lock on the advice, not on a clock: it reads the close written before release."""
    a = adapter(tmp_path, engines)
    epoch = a.begin_epoch()
    serve(epoch.layout, ADVICE[:-1])
    with epoch.advice.open("ab") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        done: list[Refused | None] = []
        thread = threading.Thread(target=lambda: done.append(_run(epoch.end_epoch)))
        thread.start()
        held.write(A.write(ADVICE[-1]))
        held.flush()
    thread.join()
    assert done == [None] and epoch.circuit is CIRCUIT


def _run(f: Any) -> Refused | None:
    try:
        f()
    except Refused as e:
        return e
    return None

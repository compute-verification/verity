"""An epoch's record under vLLM's engine core (`epoch_plugin`): its boundaries through the seam, on `test_cut_plugin`'s
scheduler and engine core and `test_carried_pool`'s block pool and workers, and the advice recorder on
`fake_scheduler`'s scheduler."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("torch")

from tests.recorder.fake_scheduler import FakeRequest, FakeScheduler, drive
from tests.recorder.test_carried_pool import Pool, executor, worker
from tests.recorder.test_cut_plugin import Core, Req, Sched
from verity_vllm.recorder import core_gate as cg
from verity_vllm.recorder import step_trace as ST
from verity_vllm.recorder import carried_pool as P
from verity_vllm.recorder import cut_plugin as CP
from verity_vllm.recorder import epoch_plugin as EP


class Trace:
    """The scheduler's step trace as an edge sees it: its place, and the records an edge writes into it."""

    def __init__(self, sched: Sched) -> None:
        self.sched, self.empty, self.seen = sched, 0, []

    @property
    def scheduled(self) -> int:
        return self.sched.current_step

    def boundary(self, k: int) -> None:
        self.seen.append(("boundary", k, self.scheduled))

    def close(self) -> None:
        self.seen.append(("close", None, self.scheduled))


@pytest.fixture
def serving(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An engine core of two ranks behind a seam with a cut every 4 steps and the epoch's boundaries, its clock the
    test's."""
    now = [0.0]
    sched = Sched()
    sched.kv_cache_manager.block_pool = Pool(8)
    trace = Trace(sched)
    monkeypatch.setattr(EP, "trace_of", lambda s: trace)
    monkeypatch.setattr(P, "trace_of", lambda s: trace)
    cls = type("C", (Core,), {})
    seam = cg.EngineCoreGate(proc=cls, core=cls, clock=lambda: now[0])
    seam.edge("cut", lambda core: CP.Cut(every_steps=4))
    seam.edge("boundary", lambda core: EP.Boundary(tmp_path / EP.BOUNDARIES, False, lambda c: seam.named(c, "cut"),
                                                   tmp_path / EP.CLOSE, clock=lambda: now[0]).watch(
        core.scheduler.kv_cache_manager.block_pool))
    core = cls(sched)
    core.model_executor = executor([worker(r, 2) for r in range(2)])
    yield NS(core=core, sched=sched, trace=trace, now=now, edge=seam.named(core, "boundary"), dir=tmp_path)
    seam.uninstall()


def index(d: Path, k: int) -> dict:
    return json.loads((d / EP.BOUNDARIES / f"edge-{k}" / "index.json").read_text())


def test_boundary_0_is_taken_before_the_first_step_and_the_next_at_each_cut(serving) -> None:
    s = serving
    for i in range(2):
        s.sched.add_request(Req(i, max_tokens=40))
    for _ in range(6):
        s.core.step()
    assert s.trace.seen == [("boundary", 0, 0), ("boundary", 1, 4)] and s.edge.edge == 2
    first, second = index(s.dir, 0), index(s.dir, 1)
    assert first["step"] == 0 and [(h["id"], h["n"], h["status"]) for h in first["held"]] == [
        ("req-0", 0, "WAITING"), ("req-1", 0, "WAITING")] and first["from"] == {}
    assert [(h["n"], h["status"]) for h in second["held"]] == [(4, "PREEMPTED")] * 2


def test_the_epoch_closes_at_the_step_after_its_close_file_is_seen_and_the_engine_serves_on_with_no_boundary(serving) -> None:
    s = serving
    s.sched.add_request(Req(0, max_tokens=40))
    for _ in range(2):
        s.core.step()
    (s.dir / EP.CLOSE).touch()
    s.core.step()                                  # looked for a second ago at most: not seen
    assert not s.edge.closing
    s.now[0] += EP.LOOK_S
    s.core.step()                                  # seen: the cut is due at the next step
    assert s.edge.closing and not s.edge.closed and s.edge.edge == 1
    s.core.step()
    assert s.edge.closed and s.trace.seen == [("boundary", 0, 0), ("boundary", 1, 4), ("close", None, 4)]
    assert [(h["n"], h["status"]) for h in index(s.dir, 1)["held"]] == [(4, "PREEMPTED")]
    for _ in range(12):
        s.core.step()
    assert s.edge.edge == 2 and len(s.trace.seen) == 3 and s.sched.requests["req-0"].num_preemptions == 1


def test_a_close_seen_at_a_step_whose_cut_is_due_closes_at_that_cut(serving) -> None:
    s = serving
    s.sched.add_request(Req(0, max_tokens=40))
    for _ in range(4):
        s.core.step()
    (s.dir / EP.CLOSE).touch()
    s.now[0] += EP.LOOK_S
    s.core.step()
    assert s.edge.closed and s.trace.seen == [("boundary", 0, 0), ("boundary", 1, 4), ("close", None, 4)]


def test_the_setting_is_a_directory_a_spacing_and_a_shard_switch() -> None:
    assert EP.epoch_config({}) is None
    assert EP.epoch_config({EP.EPOCH_ENV: '{"dir": "/x", "every_s": 600}'}) == {
        "dir": "/x", "every_s": 600.0, "every_steps": None, "shard": False, "hold_s": 30.0}
    assert EP.epoch_config({EP.EPOCH_ENV: '{"dir": "/x", "every_steps": 8, "shard": true}'})["shard"] is True
    for bad, why in (('{"every_s": 1}', "a JSON object with dir"), ('{"dir": "/x"}', "one of every_s"),
                     ('{"dir": "/x", "every_s": 1, "every_steps": 2}', "one of every_s"),
                     ('{"dir": "/x", "every_steps": 0}', "one of every_s"),
                     ('{"dir": "/x", "every_s": 1, "first": true}', "unknown keys"),
                     ('{"dir": "/x", "every_s": 1, "shard": 1}', "shard is true or false")):
        with pytest.raises(ValueError, match=why):
            EP.epoch_config({EP.EPOCH_ENV: bad})


def test_the_advice_holds_each_reset_its_values_are_beside_it_and_a_second_engine_is_refused_the_directory(tmp_path: Path) -> None:
    sched = FakeScheduler(budget=8, max_seqs=4)
    sched.reset_prefix_cache = lambda: True
    trace = EP.record(sched, tmp_path)
    drive(sched, {0: [FakeRequest("a", [10, 11, 12], [5, 6, 2], 8, sampling_params=NS(temperature=0.0, max_tokens=8))]})
    assert sched.reset_prefix_cache() is True
    trace.close()
    advice = ST.load(tmp_path / EP.ADVICE)
    assert [r["kind"] for r in advice] == ["header", "arrive", "step", "step", "step", "reset", "close"]
    assert advice[1]["kinds"] == ["greedy"] and not any({"prompt", "tokens", "sampling"} & set(r) for r in advice)
    recs = list(ST.joined(advice, map(json.loads, (tmp_path / EP.VALUES).read_text().splitlines())))
    assert recs[1]["prompt"] == [10, 11, 12] and [t for r in recs[2:5] for t in r["tokens"].get("a", [])] == [5, 6, 2]
    with pytest.raises(RuntimeError, match="an epoch's directory holds one engine's record"):
        EP.record(FakeScheduler(), tmp_path)
    (tmp_path / EP.ADVICE).unlink()
    with pytest.raises(RuntimeError, match="values.jsonl exists"):
        EP.record(FakeScheduler(), tmp_path)


def test_the_plugin_is_declared_beside_the_cuts() -> None:
    root = next(p for p in Path(__file__).resolve().parents if (p / "adapters/vllm/pyproject.toml").is_file())
    plugins = tomllib.loads((root / "adapters/vllm/pyproject.toml").read_text())["project"]["entry-points"]["vllm.general_plugins"]
    assert plugins["verity_epoch"] == "verity_vllm.recorder.epoch_plugin:register"

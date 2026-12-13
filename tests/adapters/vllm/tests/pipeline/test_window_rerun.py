"""A window's recorded steps (`window_rerun.observe`, `observed`): the observer a rank's worker is given and what it
says it kept, on a stand-in for the worker and for `observe.capture.Capture`. The rerun's loop is held in
``tests/benchmarks/serve_tax``, on a stand-in engine."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("torch")

from verity_vllm.observe import capture as C
from verity_vllm.pipeline import window_rerun as WR


class Observer:
    """`Capture` as a rank's worker uses it: installed once, and at its close the statistics of the steps it saw."""

    made: list[Observer] = []

    def __init__(self, engine, *, header, log_path, config) -> None:
        self.engine, self.header, self.log_path, self.cfg, self.installed = engine, header, log_path, config, False
        Observer.made.append(self)

    def install(self) -> None:
        self.installed = True

    def close(self) -> dict:
        self.installed = False
        return {"steps": 3, "events_written": 40, "snapshot_files": 5, "snapshot_bytes": 96,
                "errors": [{"where": "snapshot", "step": 2, "error": "ValueError('a value of a request')"}],
                "step_times": [{"step": k, "num_reqs": 2, "num_tokens": 7 + k, "events": 10 + k, "snapshots": 3 * (k != 1),
                                "forward_s": 0.5} for k in range(3)]}


def worker(rank: int = 0, eager: bool = True):
    runner = NS(model="the model")
    return NS(rank=rank, model_runner=runner, vllm_config=NS(model_config=NS(enforce_eager=eager)))


@pytest.fixture(autouse=True)
def observer(monkeypatch: pytest.MonkeyPatch):
    Observer.made = []
    monkeypatch.setattr(C, "Capture", Observer)


def test_a_rank_is_given_an_observer_that_records_and_keeps_the_named_steps_in_its_own_directory(tmp_path: Path) -> None:
    w = worker(rank=3)
    assert WR.observe(w, str(tmp_path / "recorded"), [0, 2]) == 3
    (made,) = Observer.made
    d = tmp_path / "recorded" / "rank3"
    assert made.installed and made.header is None and made.log_path == d / "log.jsonl.gz" and d.is_dir()
    assert (made.engine.runner, made.engine.model, made.engine.llm) == (w.model_runner, "the model", None)
    cfg = made.cfg
    assert (cfg.mode, cfg.draft, cfg.snapshot_steps, cfg.snapshot_dir, cfg.write_log) == ("record", True, frozenset({0, 2}), d, True)


def test_an_engine_that_replays_cuda_graphs_is_refused_an_observer(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="replays CUDA graphs.*executes eagerly"):
        WR.observe(worker(eager=False), str(tmp_path), [0])
    assert not Observer.made and not list(tmp_path.iterdir())


def test_a_rank_says_what_its_observer_kept_by_number_and_keeps_what_it_failed_with_beside_the_values(tmp_path: Path) -> None:
    w = worker(rank=1)
    WR.observe(w, str(tmp_path), [0, 2])
    got = WR.observed(w)
    assert not Observer.made[0].installed and not hasattr(w, "_verity_window_observer")
    assert got == {"rank": 1, "observed": 3, "events": 40, "snapshot_files": 5, "snapshot_bytes": 96, "errors": ["snapshot"],
                   "steps": [{"step": 0, "num_reqs": 2, "num_tokens": 7, "events": 10, "snapshots": 3},
                             {"step": 2, "num_reqs": 2, "num_tokens": 9, "events": 12, "snapshots": 3}]}
    assert "a value of a request" not in json.dumps(got)
    assert json.loads((tmp_path / "rank1" / "stats.json").read_text())["errors"][0]["error"] == "ValueError('a value of a request')"

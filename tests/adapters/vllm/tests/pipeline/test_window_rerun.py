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


class Model:
    """A model whose MoE gates take their cuteDSL tier and whose fused-MoE layers carry one experts class."""

    def modules(self):
        return [NS(allow_ll_bf16_gemm=True), NS(quant_method=NS(experts_cls=type("TritonExperts", (), {}))), NS()]


MODEL = Model()


def worker(rank: int = 0, eager: bool = True):
    runner = NS(model=MODEL)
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
    assert (made.engine.runner, made.engine.model, made.engine.llm) == (w.model_runner, MODEL, None)
    # what the layers attest of their kernels is kept beside the log, as a run header's backends
    assert json.loads((d / "backends.json").read_text()) == {"moe_experts_class": "TritonExperts", "moe_gate_ll_bf16_gemm": True}
    cfg = made.cfg
    assert (cfg.mode, cfg.draft, cfg.snapshot_steps, cfg.snapshot_dir, cfg.write_log) == ("record", True, frozenset({0, 2}), d, True)


def test_a_window_observed_whole_logs_the_named_steps_hashes_and_keeps_the_views_named_for_the_rank(tmp_path: Path) -> None:
    wanted = {3: {41: {"outs": [[0, [2], [1], "float32"]]}}, 0: {7: {}}}
    WR.observe(worker(rank=3), str(tmp_path), [2], False, [1], True, wanted)
    WR.observe(worker(rank=1), str(tmp_path), [], False, [], [0, 2], wanted)
    whole, other = (o.cfg for o in Observer.made)
    assert (whole.log_steps, whole.snapshot_steps, whole.digest_dir, whole.digest_steps) == (frozenset({1, 2}), frozenset({2}), tmp_path / "rank3", None)
    assert whole.snapshot_wanted == wanted[3] and other.snapshot_wanted == {}
    assert (other.log_steps, other.digest_dir, other.digest_steps) == (frozenset(), tmp_path / "rank1", frozenset({0, 2}))


def test_a_ranks_own_generators_restart_at_a_windows_opening_edge() -> None:
    import torch

    assert WR.restart_generators(NS(rank=3), WR.WINDOW_SEED) == 3
    first = torch.rand(4)
    torch.rand(4)
    assert WR.restart_generators(NS(rank=3), WR.WINDOW_SEED) == 3 and torch.equal(torch.rand(4), first)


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


def test_a_served_line_s_compilation_is_what_vllm_s_server_makes_of_its_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fields `size_as_compiled` takes, read off the configuration vLLM makes for its OpenAI server."""
    import sys

    monkeypatch.setitem(sys.modules, "vllm", NS())
    monkeypatch.setitem(sys.modules, "vllm.usage", NS())
    monkeypatch.setitem(sys.modules, "vllm.usage.usage_lib", NS(UsageContext=NS(OPENAI_API_SERVER="server")))
    made = NS(mode=NS(name="VLLM_COMPILE"), cudagraph_mode=NS(name="FULL_AND_PIECEWISE"), cudagraph_capture_sizes=(1, 8),
              max_cudagraph_capture_size=8, splitting_ops=["attention"], use_inductor_graph_partition=False)
    asked = []
    args = NS(create_engine_config=lambda context: asked.append(context) or NS(compilation_config=made))
    assert WR.compilation_of(args) == {
        "mode": "VLLM_COMPILE", "cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": [1, 8],
        "max_cudagraph_capture_size": 8, "splitting_ops": ["attention"], "use_inductor_graph_partition": False}
    assert asked == ["server"]


def test_an_eager_rank_sizes_each_batch_as_a_compiled_engine_does_and_still_executes_eagerly(monkeypatch: pytest.MonkeyPatch) -> None:
    """The runner's and the drafter's dispatchers resolve the compiled engine's mode and sizes through the runner's own
    rule, read under that engine's compilation configuration; the runner's own stays the eager one, under which vLLM
    wraps no graph."""
    import enum
    import sys

    class Graphs(enum.Enum):
        NONE, PIECEWISE, FULL_AND_PIECEWISE = 0, 1, 2

        def mixed_mode(self) -> Graphs:
            return Graphs.NONE if self is Graphs.NONE else Graphs.PIECEWISE

    Compiled = enum.Enum("Compiled", "NONE VLLM_COMPILE")
    monkeypatch.setitem(sys.modules, "vllm", NS())
    monkeypatch.setitem(sys.modules, "vllm.config", NS(CUDAGraphMode=Graphs, CompilationMode=Compiled))

    class Dispatcher:
        def __init__(self, config) -> None:
            self.compilation_config, self.cudagraph_mode, self.cudagraph_keys = config, Graphs.NONE, {}

        def initialize_cudagraph_keys(self, mode, query_len: int = 1) -> None:
            self.cudagraph_mode = mode
            self.cudagraph_keys = {mode: set(self.compilation_config.cudagraph_capture_sizes)}

    eager = NS(mode=Compiled.NONE, cudagraph_mode=Graphs.NONE, cudagraph_capture_sizes=[], max_cudagraph_capture_size=0)
    runner = NS(compilation_config=eager, cudagraph_dispatcher=Dispatcher(eager), drafter=NS(cudagraph_dispatcher=Dispatcher(eager)),
                attn_groups=[[NS(backend="sparse")], [NS(backend="indexer")]], kv_cache_config=NS(kv_cache_groups=["a", "b"]))

    def resolve(backends, groups) -> None:
        assert (backends, groups) == ([{"sparse"}, {"indexer"}], ["a", "b"]) and runner.compilation_config is not eager
        made = runner.compilation_config
        made.cudagraph_capture_sizes = [6 * -(-n // 6) for n in made.cudagraph_capture_sizes]   # a multiple of the draft's rows
        runner.cudagraph_dispatcher.initialize_cudagraph_keys(made.cudagraph_mode, 6)
        # the drafter's rule on an engine that executes eagerly: no graph of its own

    runner._check_and_update_cudagraph_mode = resolve
    got = WR.size_as_compiled(NS(rank=3, model_runner=runner), {
        "mode": "VLLM_COMPILE", "cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": [1, 8, 16],
        "max_cudagraph_capture_size": 16})
    assert got == {"rank": 3, "mode": "FULL_AND_PIECEWISE", "sizes": [6, 12, 18], "largest": 16,
                   "keys": {"FULL_AND_PIECEWISE": 3}, "drafter": "PIECEWISE"}
    assert runner.compilation_config is eager and eager.cudagraph_capture_sizes == []
    made = runner.cudagraph_dispatcher.compilation_config
    assert made is runner.drafter.cudagraph_dispatcher.compilation_config and made.mode is Compiled.VLLM_COMPILE
    assert runner.drafter.cudagraph_dispatcher.cudagraph_keys == {Graphs.PIECEWISE: {6, 12, 18}}

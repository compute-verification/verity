"""The serving benchmark's pure parts: the arguments, its refusals, the server's flags and environment, the workload,
the figures, the numbers and the guard."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import bench as B
from benchmarks.serving import benchmark as R
from benchmarks.serving import client
from benchmarks.serving.evidence import cost


@pytest.mark.parametrize(("name", "fixture"), [
    ("glm53-7l-fp8-b300-tp1-mtp5", "GLM53-7l-tp1"),
    ("glm53-fp8-b300-tp8-mtp5", "GLM53"),
])
def test_checkpoint_provenance_round_trips_registered_sources(name, fixture, tmp_path, monkeypatch):
    from verity_vllm.configuration import Generated

    config = R.named(name)
    source = config.checkpoint.source
    fixtures = Path(__file__).resolve().parents[2] / "adapters/vllm/fixtures/configs"
    (tmp_path / "config.json").write_bytes((fixtures / f"{fixture}.config.json").read_bytes())
    installed = {"vllm": config.build.vllm, **config.build.libraries}
    monkeypatch.setattr("verity_vllm.recorder.trace.versions", lambda *_: installed)
    monkeypatch.setattr("verity_measure.result.gpus", lambda: ((), None))
    monkeypatch.setattr("verity_measure.result.commit", lambda: ("fixture", False))
    doc = R.provenance(config, {}, tmp_path, 0, True, "isolated")
    saved = json.loads(json.dumps(doc))["checkpoint_source"]
    if isinstance(source, Generated):
        assert saved == {"base": source.base, "seed": source.seed, "sizes": dict(source.sizes)}
        with pytest.raises(TypeError):
            source.sizes["num_hidden_layers"] = 0
    else:
        assert saved == {"repo": source.repo, "revision": source.revision}


@pytest.mark.parametrize(("parameters", "refusal"), [
    *(({"arm": arm}, f"--arm {arm} needs {R.REFUSED[arm]}") for arm in R.REFUSED),
    ({"arm": "nothing"}, "--arm nothing: one of stock, settings, recording, commitments, pouw, memory, attester, all"),
    ({}, "--checkpoint"),
    ({"checkpoint": "/ck", "passes": 0}, "--passes: a positive integer"),
    ({"checkpoint": "/ck", "dataset": "8x2"}, "--dataset 8x2 --split '': workload '8x2/256'"),
    ({"checkpoint": "/ck", "dataset": "nope"}, "--dataset nope --split '': workload 'nope/256': no input dataset"),
    ({"checkpoint": "/ck", "timing": "rate"}, "--timing rate needs a finite positive --rate"),
])
def test_an_arm_with_no_driver_and_a_missing_or_empty_size_are_refused_by_name(
        tmp_path: Path, parameters: dict, refusal: str) -> None:
    with pytest.raises(B.Refused, match=refusal):
        B.run("serving", R.BENCHMARK, "c", parameters, tmp_path)
    assert not (tmp_path / "result.json").exists()


def test_the_numbers_one_sample_a_pass_and_the_guard() -> None:
    plain = client.summary([(1.0, 10), (2.0, 10), (3.0, 10)], 2.0)
    recorded = client.summary([(1.5, 10), (3.0, 10), (4.5, 10)], 2.5)
    s = R.samples([plain, plain], [recorded, plain])
    assert s["throughput_ratio"] == [pytest.approx(0.8), 1.0]
    assert s["latency_p90_ratio"] == [pytest.approx(4.2 / 2.8), 1.0]
    assert set(s) == {n.name for n in R.BENCHMARK.numbers}
    figure = {"aligned": 40, "planned": 40, "steps": 2, "steps_tokens_equal": 2}
    served, closed = [R.row("w", True)], [R.row("w", True, epoch=0)]
    control = {"throughput_ratio": [1.0, 0.98], "latency_p90_ratio": [1.01, 1.0]}
    said = "stock against stock: throughput ratio 1, 0.98; latency p90 ratio 1.01, 1"
    assert R.guard(served, closed, [R.row("w", True, epoch=0, aligned=figure)], control) == B.Guard(
        True, "1 recorded epochs closed and their replay aligned 40 of 40 planned launches; 2 of 2 steps replayed the "
              f"served tokens; {said}")
    for edit in ({"aligned": True, "planned": 1}, {"steps": 1, "steps_tokens_equal": True},
                 {"aligned": 40.0}, {"aligned": 33}, {"steps_tokens_equal": 1}, {"steps": 0, "steps_tokens_equal": 0}):
        assert not R.guard(served, closed, [R.row("w", True, epoch=0, aligned=figure | edit)], control).held
    assert not R.guard(served, closed, [R.row("w", True, epoch=1, aligned=figure)], control).held
    assert R.guard(served, None, [], control) == B.Guard(True, f"every pass served by every run; {said}")
    assert R.guard(served, closed, [R.row("w", False, "no-evidence", "why", epoch=0, aligned=figure)], control) == \
        B.Guard(False, "epoch 0's replay failed: no-evidence: why")
    assert not R.guard(served, closed, [R.row("w", True, aligned={**figure, "planned": 0})], control).held
    assert not R.guard(served, closed, [], control).held and not R.guard(served, [], [], control).held
    assert R.guard(served, [R.row("w", False, "circuit-malformed", "why", epoch=0)], [], control) == B.Guard(
        False, "epoch 0 did not close: circuit-malformed: why")
    assert R.guard([R.row("w", False, "engine died", "log")], closed, [], control).checked == \
        "pass w was not served: engine died: log"


def test_each_pass_serves_stock_the_arm_and_stock_again_each_first_in_turn() -> None:
    assert R.order("recording", 3) == [(0, "stock"), (0, "recording"), (0, "control"), (1, "recording"),
                                       (1, "control"), (1, "stock"), (2, "control"), (2, "stock"), (2, "recording")]
    assert R.order("stock", 2) == [(0, "stock"), (0, "control"), (1, "control"), (1, "stock")]
    assert set(R.ARMS) == {*R.PHASE, *R.REFUSED}



def test_the_arguments_and_the_workload_list() -> None:
    a = R.parse(["record", "--configuration", "c", "--checkpoint", "/ck", "--store", "/s", "--out", "/o"])
    assert (a.configuration, a.checkpoint, a.store, a.port) == ("c", Path("/ck"), Path("/s"), 0)
    assert [w.name for w in R.workloads(a.workloads)][:2] == ["1x8x2@1/256", "4x64x16@4/256"]
    assert R.workloads("2x16x24@1/8") == [R.Workload("2x16x24", "", 1, 8)]
    assert R.workloads("glm53_requests_1_8_2,glm53_requests_64_512_128@16") == [
        R.Workload("glm53_requests_1_8_2", "", 1, 256), R.Workload("glm53_requests_64_512_128", "", 16, 256)]
    assert R.parse(["replay", "--store", "/s", "--checkpoint", "/ck", "--out", "/o", "--epochs", "0,2"]).epochs == [0, 2]
    for argv in ([], ["plain", "--configuration", "c", "--checkpoint", "/ck", "--out", "/o", "--workloads", "0x8x2"],
                 ["record", "--configuration", "c", "--checkpoint", "/ck", "--out", "/o", "--workloads", "8x2"],
                 ["record", "--configuration", "c", "--checkpoint", "/ck", "--out", "/o", "--workloads", "1x8x2:head"],
                 ["plain", "--configuration", "c", "--checkpoint", "/ck", "--out", "/o", "--workloads", "nope@2"]):
        with pytest.raises(SystemExit):
            R.parse(argv)


def test_engine_arguments_become_the_servers_flags() -> None:
    assert R.flags({"tensor_parallel_size": 8, "enable_prefix_caching": True, "async_scheduling": False,
                    "speculative_config": None, "compilation_config": {"mode": "NONE", "cudagraph_mode": "PIECEWISE"}}) == [
        "--tensor-parallel-size", "8", "--enable-prefix-caching", "--no-async-scheduling", "--compilation-config",
        '{"cudagraph_mode": "PIECEWISE", "mode": "NONE"}']


def test_serving_captures_graphs_at_the_configurations_sizes_or_runs_eager() -> None:
    base = {"model": "m", "compilation_config": {"mode": "NONE"}}
    assert R.serving(base, (1, 2, 4))["compilation_config"] == {"mode": "NONE", "cudagraph_capture_sizes": [1, 2, 4]}
    assert R.serving(base, ())["enforce_eager"] is True and base == {"model": "m", "compilation_config": {"mode": "NONE"}}


def test_the_plain_arm_is_stock_vllm_and_only_the_recording_arm_has_the_adapters_settings() -> None:
    """The plain arm: the launch's environment with no plugin, and the model's own engine arguments with the sizes."""
    base = {"PATH": "/bin", "REC": "left over", "PYTHONPATH": "/tree"}
    plain = R.environment(base, {"V": "1"}, ("BI", "0"), "REC", None, "/site")
    recording = R.environment(base, {"V": "1"}, ("BI", "0"), "REC", R.recording("c", Path("/s"), 64), "/site")
    assert plain == {"PATH": "/bin", "PYTHONPATH": "/tree"}
    assert json.loads(recording.pop("REC")) == {"configuration": "c", "store": "/s", "every_steps": 64,
                                                 "extensions": "verity_vllm.extensions:DEFAULT"}
    assert recording == {"PATH": "/bin", "V": "1", "BI": "0", "PYTHONPATH": "/site:/tree"}
    settings = R.environment(base, {"V": "1"}, ("BI", "0"), "ARM", R.replaying("c"), "/site")
    assert json.loads(settings.pop("ARM")) == json.loads(R.replaying("c"))
    assert settings == {**recording, "REC": "left over"}
    served = {"model": "/ck", "tensor_parallel_size": 8, "kv_cache_dtype": "fp8", "seed": 0,
              "speculative_config": {"method": "mtp"}, "async_scheduling": True, "block_size": 32,
              "compilation_config": {"mode": "NONE"}, "max_model_len": 128, "num_gpu_blocks_override": 5,
              "max_num_seqs": 4, "max_num_batched_tokens": 64, "enable_prefix_caching": True}
    assert R.stock(served) == {k: v for k, v in served.items()
                               if k not in ("async_scheduling", "compilation_config", "enable_prefix_caching")}


def test_the_plain_arm_serves_with_every_size_the_memory_rule_reads() -> None:
    """With one left to vLLM (the pool, to its memory profile) the plain engine holds other bytes than `fit` accepted."""
    from verity_vllm.replay.engine import SIZES

    assert set(SIZES) <= set(R.STOCK)


def test_both_arms_send_the_same_requests_for_one_seed_a_spelled_workload_a_token_requests_dataset() -> None:
    (w,) = R.workloads("3x5x7")
    (identity, one), (_, two) = w.requests("m", 100, 1), w.requests("m", 100, 1)
    assert one == two and one != w.requests("m", 100, 2)[1]
    assert identity.startswith("generated:token-requests/v1:seed=1:")
    assert all(len(b["prompt"]) == 5 and max(b["prompt"]) < 100 and b["max_tokens"] == 7 and b["ignore_eos"]
               and b["temperature"] == 0.0 and b["model"] == "m" for b in one)
    (named,) = R.workloads("glm53_requests_1_8_2")
    assert [(w.name, w.concurrency, w.every_steps) for w in R.workloads("8x4-64x2-16@4/32")] == [("8x4-64x2-16@4/32", 4, 32)]
    (spelled,) = R.workloads("1x8x2")
    assert named.requests("m", 154820, 0) == spelled.requests("m", 154820, 0)


def test_the_figures_and_the_cost() -> None:
    plain = client.summary([(1.0, 10), (2.0, 10), (3.0, 10)], 2.0)
    assert plain == {"requests": 3, "output_tokens": 30, "wall_s": 2.0, "tokens_per_s": 15.0, "latency_p50_s": 2.0,
                     "latency_p90_s": pytest.approx(2.8), "latency_max_s": 3.0}
    recorded = client.summary([(1.5, 10), (3.0, 10), (4.5, 10)], 2.5)
    c = cost(plain, recorded)
    assert c["throughput_ratio"] == pytest.approx(0.8) and c["extra_percent"] == pytest.approx(25.0)
    assert c["latency_p50_ratio"] == pytest.approx(1.5)


def test_blocks_are_chosen_by_index() -> None:
    assert R.chosen("all", 3) == [0, 1, 2] and R.chosen("2,0", 3) == [2, 0]
    with pytest.raises(ValueError, match="3 blocks"):
        R.chosen("3", 3)


TOKEN_A, TOKEN_B, TOKEN_C = ("tokens:" + digit * 64 for digit in "abc")


def test_incomplete_token_evidence_cannot_establish_equality() -> None:
    row = {"served": client.summary([(0.1, 2)], 0.1), "dataset": "d"}
    for outputs in ([], ["text:" + "a" * 64], [TOKEN_A, TOKEN_B], ["tokens:"]):
        with pytest.raises(R.Unmatched):
            R.paired(row | {"outputs": outputs}, row | {"outputs": outputs}, "trial")
    with pytest.raises(R.Unmatched):
        R.paired(row, row, "trial")


def test_the_replay_and_precheck_figures_with_their_parts() -> None:
    def row(step: int, rank: int, planned: int, done: int, reason: str | None = None, tokens: bool = True) -> SimpleNamespace:
        return SimpleNamespace(replay_block=0, step=step, rank=rank, planned=planned, aligned=done, reason=reason,
                               detail=None if reason is None else "launch 3", tokens=tokens)
    rows = [row(0, 0, 10, 10), row(0, 1, 10, 3, "launch-diverged"), row(1, 0, 10, 10, tokens=False), row(1, 1, 10, 10)]
    a = R.aligned(rows)
    assert (a["ratio"], a["aligned"], a["planned"], a["steps"], a["steps_tokens_equal"]) == (0.825, 33, 40, 2, 1)
    assert a["first_divergence"] == {**vars(rows[1])} and len(a["rows"]) == 4
    assert R.aligned([])["ratio"] == 0.0 and R.aligned([])["first_divergence"] is None
    assert R.prechecked(SimpleNamespace(calls=0, accepted=0, refused={}, messages={}))["ratio"] == 0.0
    e = R.prechecked(SimpleNamespace(calls=8, accepted=3, refused={"size": 3, "small": 2}, messages={"t": "why"}))
    assert e == {"ratio": 0.375, "accepted": 3, "calls": 8, "refused": {"size": 3, "small": 2}, "messages": {"t": "why"}}
    served = client.summary([(1.0, 5), (1.0, 5)], 1.0)
    same = {"commit": "c", "dirty": False, "configuration": "x", "seed": 0, "engine": {"block_size": 64}}
    slow = {**served, "tokens_per_s": 9.0}
    plain = {"provenance": same, "workloads": [R.row("w", True, served=served, dataset="d", outputs=[TOKEN_A, TOKEN_B])] * 2}
    record = {"provenance": same, "workloads": [
        R.row("w", True, served=slow, dataset="d", epoch=0, outputs=[TOKEN_A, TOKEN_B]),
        R.row("w", True, served={**slow, "tokens_per_s": 5.0}, dataset="d", epoch=1, outputs=[TOKEN_A, TOKEN_C])]}
    got = R.figures_of(plain, record, {"epochs": [R.row("w", True, prechecked=e, program={"bytes": 512}, epoch=0)]},
                       {"epochs": [R.row("w", True, aligned=a, epoch=0)]})
    assert got == {"w": {"recording_excluded": ["missing or incorrect arm identity"], "trials": [
        {"outputs_equal": True, "first_output_mismatch": None,
         "aligned_launches_ratio": 0.825, "prechecked_calls_ratio": 0.375, "program_bytes": 512},
        {"outputs_equal": False, "first_output_mismatch": 1}]}}
    for other in ({**record, "provenance": {**same, "commit": "d"}}, {**record, "provenance": None},
                  {**record, "workloads": [R.row("w", True, served=slow, dataset="other", epoch=0)]},
                  {**record, "workloads": [R.row("w", True, served={**slow, "output_tokens": 9}, dataset="d", epoch=0)]}):
        with pytest.raises(R.Unmatched):
            R.figures_of(plain if other["provenance"] else {**plain, "provenance": None}, other, None, None)
    assert R.figures_of(None, {"workloads": [R.row("w", False, "engine died")]}, None, None) == {"w": {"trials": [{}]}}


def test_the_settings_arm_is_set_against_plain_beside_the_recording_arm() -> None:
    """Plain to settings is what serving replayably costs; plain to record adds the recorder."""
    served = client.summary([(1.0, 10)], 1.0)
    same = {"commit": "c", "dirty": False, "configuration": "x", "seed": 0, "engine": {"block_size": 64}}

    def doc(rate: float, outputs: list[str], **more: int) -> dict:
        return {"provenance": same, "workloads": [R.row("w", True, served={**served, "tokens_per_s": rate}, dataset="d",
                                                        outputs=outputs, **more)]}
    got = R.figures_of(doc(10.0, [TOKEN_A]), doc(6.0, [TOKEN_A], epoch=0), None, None, settings=doc(8.0, [TOKEN_B]))
    assert got == {"w": {"recording_excluded": ["missing or incorrect arm identity"],
                         "record_over_settings_excluded": ["missing or incorrect arm identity"],
                         "settings_excluded": ["missing or incorrect arm identity"], "trials": [
        {"settings_outputs_equal": False, "settings_first_output_mismatch": 0,
         "outputs_equal": True, "first_output_mismatch": None}]}}
    with pytest.raises(R.Unmatched, match="settings"):
        R.figures_of(doc(10.0, [TOKEN_A]), None, None, None, settings={**doc(8.0, [TOKEN_A]), "provenance": {**same, "seed": 1}})


def test_a_requests_output_is_its_token_ids_where_the_server_returns_them() -> None:
    class Server:
        def __init__(self, choice: dict) -> None:
            self.choice = choice

        def post(self, body: dict) -> dict:
            return {"usage": {"completion_tokens": 2}, "choices": [self.choice]}
    ids, other = (client.drive(Server(c), [{}], 1)[1][0] for c in (
        {"text": "ab", "token_ids": [5, 6]}, {"text": "ab", "token_ids": [5, 7]}))
    assert ids.startswith("tokens:") and other.startswith("tokens:") and ids != other
    for choice in ({"text": "ab"}, {"token_ids": [5]}, {"token_ids": [5, False]}):
        with pytest.raises(ValueError, match="completion token IDs"):
            client.drive(Server(choice), [{}], 1)


def test_the_second_engine_is_set_to_replay_the_configuration_with_the_recorders_extensions() -> None:
    assert json.loads(R.replaying("c")) == {"configuration": "c", "extensions": json.loads(R.recording("c", Path("/s"), 1))["extensions"]}


def test_the_plugin_site_declares_the_adapters_entry_points_as_its_pyproject_states(tmp_path: Path) -> None:
    """vLLM finds general plugins by `importlib.metadata`: the site holds the adapter's distribution with the entry
    points adapters/vllm/pyproject.toml declares."""
    import importlib.metadata
    import tomllib

    pyproject = Path(__file__).resolve().parents[3] / "adapters/vllm/pyproject.toml"
    site = R.plugin_site(tmp_path / "site", pyproject)
    (dist,) = importlib.metadata.distributions(path=[str(site)])
    want = tomllib.loads(pyproject.read_text())["project"]
    assert (dist.metadata["Name"], dist.version) == (want["name"], want["version"])
    assert {(e.group, e.name, e.value) for e in dist.entry_points} == {
        (g, k, v) for g, points in want["entry-points"].items() for k, v in points.items()}
    assert ("vllm.general_plugins", "verity_vllm", "verity_vllm.recorder.plugin:register") in {
        (e.group, e.name, e.value) for e in dist.entry_points}


def test_the_launch_unsets_what_the_header_states_and_refuses_an_arm_that_ran_no_recorder(tmp_path: Path) -> None:
    environ = {"PATH": "/bin", "NCCL_ALGO": "ring", "VLLM_USE_V2_MODEL_RUNNER": "0"}
    R.unset(environ, {"NCCL_ALGO", "VLLM_USE_V2_MODEL_RUNNER", "VERITY_VLLM_RECORD"})
    assert environ == {"PATH": "/bin"}
    advice = tmp_path / "store" / "0" / "advice"
    with pytest.raises(RuntimeError, match="no recorder.*did not load the plugin verity_vllm"):
        R.recorded(advice, tmp_path / "recording.log")
    advice.parent.mkdir(parents=True)
    advice.write_bytes(b"")
    R.recorded(advice, tmp_path / "recording.log")


def test_the_plain_arm_routes_cooperative_topk_to_vllms_own_rebuilt_and_nothing_else(tmp_path: Path) -> None:
    """The plain arm's one setting beside stock vLLM: the DSA top-k plugin first on its path in ``stock-rebuilt``, which
    routes cooperative_topk alone (the pinned wheel has no sm_103 image of it); the recording arm gets none of it."""
    import importlib.metadata

    base = {"PATH": "/bin", "PYTHONPATH": "/tree"}
    plain_topk = R.stock_topk(tmp_path / "site-plain", tmp_path / "stock", base)
    assert plain_topk == {"VERITY_DSA_TOPK": "stock-rebuilt", "VERITY_DSA_TOPK_EXT": str(tmp_path / "stock"),
                          "PYTHONPATH": f"{tmp_path / 'site-plain'}:/tree"}
    (dist,) = importlib.metadata.distributions(path=[str(tmp_path / "site-plain")])
    assert {(e.group, e.value) for e in dist.entry_points} == {("vllm.general_plugins", "dsa_topk:register")}
    assert (tmp_path / "site-plain" / "dsa_topk.py").is_file()
    plain = R.environment(base, {"V": "1"}, ("BI", "0"), "REC", None, "/site", plain_topk)
    recording = R.environment(base, {"V": "1"}, ("BI", "0"), "REC", "{}", "/site", plain_topk)
    assert plain == {"PATH": "/bin", **plain_topk}
    assert not {"VERITY_DSA_TOPK", "VERITY_DSA_TOPK_EXT"} & set(recording)
    assert R.parse(["plain", "--configuration", "c", "--checkpoint", "/ck", "--out", "/o", "--stock-topk", "/st"]
                   ).stock_topk == Path("/st")


ENGINE_LOG = """\
(EngineCore pid=7) WARNING 12-19 04:30:00 [cuda.py:235] Failed to import from vllm._C_stable_libtorch: x
(APIServer pid=6) Traceback (most recent call last):
(APIServer pid=6)   File "/v/vllm/utils.py", line 3, in probe
(APIServer pid=6) ImportError: an earlier, harmless one
(EngineCore pid=7) ERROR 12-19 04:37:49 [core.py:1385] EngineCore failed to start.
(EngineCore pid=7) ERROR 12-19 04:37:49 [core.py:1385] Traceback (most recent call last):
(EngineCore pid=7) ERROR 12-19 04:37:49 [core.py:1385]   File "/v/vllm/model_executor/layers/sparse_attn_indexer.py", \
line 635, in sparse_attn_indexer
(EngineCore pid=7) ERROR 12-19 04:37:49 [core.py:1385]     torch.ops._C.cooperative_topk(
(EngineCore pid=7) ERROR 12-19 04:37:49 [core.py:1385] RuntimeError: cooperative_topk launch failed: no kernel image \
is available for execution on the device
(APIServer pid=6) Traceback (most recent call last):
(APIServer pid=6)   File "/v/vllm/v1/engine/utils.py", line 1320, in wait_for_engine_startup
(APIServer pid=6) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
"""


def test_a_server_whose_engine_dies_is_refused_at_once_naming_the_engines_error(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cause a dead engine's log names is the engine core's first exception, not the API server's last line; a
    server whose engine core died is refused at its next poll and its process group killed, though it has not exited."""
    log = tmp_path / "plain.log"
    log.write_text(ENGINE_LOG)
    want = ("RuntimeError: cooperative_topk launch failed: no kernel image is available for execution on the device "
            "(at sparse_attn_indexer.py:635 in sparse_attn_indexer)")
    assert R.first_error(log) == want
    assert R.first_error(tmp_path / "none.log") is None
    assert R.died(log, 0) == (True, len(ENGINE_LOG.encode()))
    assert R.died(log, len(ENGINE_LOG.encode())) == (False, len(ENGINE_LOG.encode()))

    class Hung:
        pid, returncode, signals = 4242, None, []

        def __init__(self, argv, stdout, **kw):
            stdout.write(ENGINE_LOG)
            stdout.flush()

        def poll(self):
            return self.returncode

        def send_signal(self, s):
            self.signals.append(s)
            self.returncode = -s

        def wait(self, timeout=None):
            return self.returncode

    polls = []

    def health(url, timeout):
        polls.append(url)
        raise OSError("refused")
    killed = []
    monkeypatch.setattr(R.subprocess, "Popen", Hung)
    monkeypatch.setattr(R, "health", health)
    monkeypatch.setattr(R, "time", SimpleNamespace(monotonic=lambda: 0.0, sleep=lambda s: pytest.fail("it waited")))
    monkeypatch.setattr(R.os, "killpg", lambda pid, s: killed.append(pid))
    with pytest.raises(RuntimeError, match="lost its engine core before it was ready: RuntimeError: cooperative_topk"):
        R.launch({"model": "/ck"}, {}, 0, tmp_path / "served.log", 3600.0)
    assert Hung.signals and killed == [4242] and polls == []


def test_a_tensor_parallel_workers_traceback_is_read_through_its_prefix(tmp_path: Path) -> None:
    """Past one rank each worker is a process vLLM names by its rank (``Worker_TP3``) in its log prefix."""
    log = tmp_path / "record.log"
    log.write_text("(Worker_TP3 pid=9) ERROR 12-19 04:37:49 [multiproc_executor.py:880] Traceback (most recent call last):\n"
                   '(Worker_TP3 pid=9) ERROR 12-19 04:37:49 [multiproc_executor.py:880]   File "/v/x.py", line 5, in f\n'
                   "(Worker_TP3 pid=9) ERROR 12-19 04:37:49 [multiproc_executor.py:880] ValueError: rank 3's own\n")
    assert R.first_error(log) == "ValueError: rank 3's own (at x.py:5 in f)"


def test_the_command_refuses_an_arm_with_no_driver(tmp_path: Path) -> None:
    """`verity bench serving` runs bench.py as a module: a refusal raised in the benchmark is the command's exit 2."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[3]
    module = ".".join(B.HERE.relative_to(root).parts) + ".bench"
    p = subprocess.run([sys.executable, "-m", module, "serving", "--configuration", "c", "--arm", "memory", "--out",
                        str(tmp_path)], cwd=root, capture_output=True, text=True)
    assert (p.returncode, p.stderr) == (2, f"verity bench serving: refused: --arm memory needs {R.REFUSED['memory']}\n")


def test_a_replay_that_shows_nothing_is_no_pass(capsys) -> None:
    def shown(step: int, rank: int, planned: int = 3) -> SimpleNamespace:
        return SimpleNamespace(replay_block=0, step=step, rank=rank, planned=planned, aligned=planned, reason=None,
                               detail=None, tokens=True, served_tokens=1)
    assert R.unshown([shown(s, r) for s in range(2) for r in range(8)], 8) is None
    assert R.unshown([shown(0, 0), shown(0, 0)], 1)
    assert R.unshown([shown(0, 0), shown(0, 1)], 1)
    partial = shown(0, 0)
    partial.aligned -= 1
    assert R.unshown([partial], 1)
    chunk = shown(0, 0)
    chunk.served_tokens = 0
    assert R.unshown([chunk], 1)
    assert R.unshown([chunk, shown(1, 0)], 1) is None
    assert R.unshown([], 8) == "the replay aligned no step"
    assert R.unshown([shown(0, r) for r in range(7)], 8) == "block 0 step 0 has no row of ranks [7]"
    assert R.unshown([shown(0, 0), shown(0, 1, planned=0)], 2) == "block 0 step 0 rank 1 planned no launch"
    assert R.verdict([], "the store holds no epoch") == 1 and "no-evidence: the store holds no epoch" in capsys.readouterr().err
    assert R.verdict([R.row("e", True)], "") == 0 and R.verdict([R.row("e", True), R.row("f", False, "x")], "") == 1


def test_all_serving_arms_use_the_same_trial(tmp_path: Path) -> None:
    trial = R.ServingTrial(configuration="c", checkpoint=tmp_path, workloads="1x8x2,1x8x2", seed=7,
                           warmup=False, startup_s=123, advice_bits=456)
    for phase in R.SERVED:
        args = R.parse(trial.command(phase, tmp_path / phase, stock=tmp_path / "kernel", store=tmp_path / "store"))
        assert all(getattr(args, k) == value for k, value in vars(trial).items())
        assert hasattr(args, "stock_topk") == (phase == "plain")
        assert hasattr(args, "store") == (phase == "record")
    with pytest.raises(ValueError, match="store"):
        trial.command("record", tmp_path)


def test_prefix_isolation_preserves_existing_partitions() -> None:
    requests = [{"prompt": [1], "cache_salt": s} for s in ("a", "b", "a")]
    isolated = R.isolate(requests, "w", 0, warmup=False)
    assert isolated[0] == isolated[2] != isolated[1]
    assert requests[0]["cache_salt"] == "a"


def test_offered_load_counts_queue_wait_and_keeps_http_separate(monkeypatch) -> None:
    class Clock:
        now = 0.0

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.now += seconds

        def post(self, body):
            self.now += 2.0
            return {"usage": {"completion_tokens": 1}, "choices": [{"token_ids": [body["id"]]}]}

    clock = Clock()
    monkeypatch.setattr(client, "time", clock)
    bodies = [{"id": 1}, {"id": 2}]
    paced, ids = client.drive(clock, bodies, 1, [1.0, 1.0])
    burst, original = client.drive(clock, bodies, 1)
    assert ids == original and ids[0] != ids[1]
    assert paced["wall_s"] == 5 and paced["last_arrival_s"] == 1
    assert paced["latency_p50_s"] == 3 and paced["latency_max_s"] == 4
    assert paced["dispatch_lag_max_s"] == 2 and paced["http_p90_s"] == 2
    assert burst["wall_s"] == 4 and burst["latency_max_s"] == 2
    for offsets in ([1], [2, 1], [-1, 0], [0, float("nan")]):
        with pytest.raises(ValueError, match="arrival"):
            client.drive(clock, bodies, 1, offsets)


def test_seeded_arrivals_independent_of_tokens(tmp_path: Path) -> None:
    w, = R.workloads("5x2x3")
    first = w.schedule("m", 100, 3, 2.5, 17)
    again = w.schedule("m", 100, 3, 2.5, 17)
    other = w.schedule("m", 100, 3, 2.5, 18)
    assert first == again and first.identity != other.identity
    assert [t for t, _ in first.requests] != [t for t, _ in other.requests]
    assert [body for _, body in first.requests] == [body for _, body in other.requests]
    for rate in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="rate"):
            R.ServingTrial(configuration="c", checkpoint=tmp_path, workloads="1x1x1", rate=rate)


def test_completion_budget_is_checked_per_request_even_if_the_total_matches():
    class Server:
        def post(self, body):
            return {"usage": {"completion_tokens": 2}, "choices": [{"token_ids": [7, 8]}]}

    bodies = [{"max_tokens": k, "ignore_eos": True} for k in (3, 1)]
    with pytest.raises(ValueError, match="request 0: expected exactly 3 completion tokens, got 2"):
        client.drive(Server(), bodies, 1)
    for edit in ({"ignore_eos": False}, {"stop": ["end"]}, {"stop_token_ids": [8]}):
        client.drive(Server(), [bodies[0] | edit], 1)
        with pytest.raises(ValueError, match="expected at most 1"):
            client.drive(Server(), [bodies[1] | edit], 1)
    with pytest.raises(ValueError, match="number of completion choices"):
        client.drive(Server(), [{"n": 2}], 1)


def test_strict_rate_plan_requires_every_pass_at_the_requested_load():
    spec = ",".join(["4x2x1"] * 4)
    rates = "1,2,1,2"
    names = [w.name for w in R.workloads(spec, rates)]
    plain = {"provenance": {"workload_plan": [names], "traffic": {"rates": [1, 2, 1, 2]}}}
    scores = {name: {"recording_pairs": 2} for name in names}
    R.require_paired(spec, plain, scores, rates)
    with pytest.raises(R.Unmatched, match="qualified recording"):
        R.require_paired(spec, plain, {names[0]: scores[names[0]]}, rates)
    with pytest.raises(R.Unmatched, match="workload plan"):
        R.require_paired(spec, plain, scores, "1,1,2,2")
    plain["provenance"]["traffic"]["rates"] = [2, 1, 2, 1]
    with pytest.raises(R.Unmatched, match="rate plan"):
        R.require_paired(spec, plain, scores, rates)

"""`verity bench overhead`'s command: each step a research run, and the table under one."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from overhead_standins import CUBIN, REPO, Store, stored_points, timed
from overhead_standins import scheme as scheme
from overhead_standins import stamped as stamped
from verity_bench import overhead as O
from verity_bench import overhead_node
from verity_bench import overhead_records as R
from verity_bench.cli import main

#: a launch's GPU node, which the door takes as given and never defaults; its card is its record's
NODE = "gpu-node-1"
ON = ["--on", NODE]
#: a register entry made up for the tests (`fixtures/machines`), every property read
ONE_CARD = Path(__file__).parent / "fixtures" / "machines" / "one-card.toml"


def _machine(directory: Path, name: str, kind: str, card: str) -> None:
    text = ONE_CARD.read_text().replace('"h100-sxm-80gb-x1"', f'"{kind}"').replace('"h100-sxm-80gb"', f'"{card}"')
    (directory / f"{name}.toml").write_text(text.replace("research run --on one-card", f"research run --on {name}"))


@pytest.fixture(autouse=True)
def machines(tmp_path, monkeypatch):
    """The machine register `--on` is read from: NODE an H200 node, and a node with a card the door doesn't measure on."""

    directory = tmp_path / "machines.d"
    directory.mkdir()
    _machine(directory, NODE, "h200-sxm-141gb-x1", "h200-sxm-141gb")
    _machine(directory, "l40s-node", "l40s-x1", "l40s")
    monkeypatch.setenv("RESEARCH_MACHINES_D", str(directory))
    return directory

SMALL, MEMBER = "llama3.2-1b", "llama-3.2-1b-h200"

# ---- the command ------------------------------------------------------------------------------------------------------------------


def job(argv: list[str], minutes: str, *lease: str) -> list[str]:
    """The node job's arguments in a launch: the command after `research run`'s `--` is the node job under a lease of one
    GPU (with the gpu-lease options `lease`) for the run's bound, which the job takes itself (a node whose GPUs gpu-lease
    doesn't hand out refuses `--gpus`)."""

    cmd = argv[argv.index("--") + 1:]
    head = ["gpu-lease", "1", "--wait", *lease, "--max-min", minutes, "--", "bash"]
    assert cmd[:len(head)] == head and cmd[len(head)] == R.NODE_JOB
    return cmd[len(head) + 1:]


def test_the_command_launches_each_step_as_a_research_run_on_one_gpu_and_ships_the_points(tmp_path, monkeypatch, capsys):
    s = Store(tmp_path)
    art = stored_points(tmp_path, s, "r20261104-020000-0001")
    monkeypatch.setenv("RESEARCH_STORE", str(tmp_path / "producer"))
    monkeypatch.setenv("RESEARCH_STORE_CONFIG", str(s.config))
    monkeypatch.delenv("VERITY_BENCH_VENV", raising=False)
    launched = []

    def execute(argv, root):
        argv = list(argv)
        sent = [Path(argv[i + 1]) for i, a in enumerate(argv) if a == "--send"]
        launched.append((argv, [p.read_bytes() for p in sent]))
        return 0

    monkeypatch.setattr(R, "_execute", execute)
    assert main(["overhead", "points", *ON]) == 0
    assert main(["overhead", "run", "--scheme", "stock", "--point", "L", "--local-only", *ON]) == 0
    assert main(["overhead", "run", "--scheme", "pearl-plus", "--cubin", s.cubin, "--local-only", *ON]) == 0
    (points, _), (run, sent), (armed, armed_sent) = launched
    assert job(armed, "60") == ["run", "--card", "h200", "--scheme", "pearl-plus", "--points", "points.json",
                                             "--points-art", art, "--point", "all", "--cubin", "arm.cubin",
                                             "--cubin-art", s.cubin]
    assert armed_sent == [Path(s.store.fetch(art)).read_bytes(), CUBIN]
    with pytest.raises(SystemExit):
        main(["overhead", "run", "--scheme", "stock", "--cubin", s.cubin, "--local-only", *ON])
    assert "stock has no arm to load it" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["overhead", "run", "--scheme", "pearl-plus", "--cubin", "art:" + "f" * 64, "--local-only", *ON])
    assert "isn't in the store" in capsys.readouterr().err
    (tmp_path / "cubins").mkdir()
    (tmp_path / "cubins" / "a.cubin").write_bytes(CUBIN)
    tree = s.store.put_artifact("cubin/v1", {}, tree=tmp_path / "cubins")
    with pytest.raises(SystemExit):
        main(["overhead", "run", "--scheme", "pearl-plus", "--cubin", tree, "--local-only", *ON])
    assert "isn't one file" in capsys.readouterr().err
    for argv in (points, run):
        assert argv[:4] == ["research", "run", "--on", NODE] and "--require-result" in argv
        assert argv[argv.index("--cwd") + 1] == "source" and "--gpus" not in argv
    assert job(points, "150") == ["points", "--card", "h200", "--model", O.KERNEL_MODEL, "--precision", "fp8"]
    assert job(run, "60") == ["run", "--card", "h200", "--scheme", "stock", "--points", "points.json",
                              "--points-art", art, "--point", "L"]
    assert sent == [Path(s.store.fetch(art)).read_bytes()] and run[run.index("--timeout") + 1] == "60m"
    with pytest.raises(SystemExit):
        main(["overhead", "points"])
    assert "--on NODE: a launch names the GPU node it runs on" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["overhead", "points", "--on", "l40s-node"])
    assert "give card 'l40s'" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="machine 'gone': .*gone.toml is unreadable"):
        main(["overhead", "points", "--on", "gone"])
    with pytest.raises(SystemExit):
        main(["overhead", "points", *ON, "--card", "h200"])
    with pytest.raises(SystemExit):
        main(["overhead", "run", "--local-only"])
    assert "--scheme S, or --record RUN" in capsys.readouterr().err


def test_llama32_1b_s_linears_are_its_pinned_config_s():
    hf = json.loads((REPO / "tests/adapters/vllm/fixtures/configs/LLAMA32_1B.config.json").read_text())
    d, q, kv = hf["hidden_size"], hf["num_attention_heads"] * hf["head_dim"], hf["num_key_value_heads"] * hf["head_dim"]
    assert O.MODELS[SMALL] == {"qkv": (q + 2 * kv, d), "o": (d, q), "gate_up": (2 * hf["intermediate_size"], d),
                               "down": (d, hf["intermediate_size"])}


def test_the_1b_points_launch_on_one_named_gpu_and_cpus_and_their_gamma_is_each_metric_s_member(tmp_path, monkeypatch,
                                                                                             capsys, scheme):
    """Card 6 of the H200 node and CPUs 72-95 (its NUMA node): the sweep and the timed run launch with gpu-lease's `--on`
    and `--cores`, which the source check accepts; a 1B run times at the 1B points of record, not the 70B ones; and its γ
    is printed under its own heading and written as each metric's `member`, the 70B reading unchanged beside it."""

    s = Store(tmp_path)
    big = stored_points(tmp_path, s, "r20261104-020000-0001")
    small = stored_points(tmp_path, s, "r20261104-020000-0003", SMALL)
    assert s.store.get_manifest(small).meta["model"] == SMALL and R.current_points(s.store, "h200") == big
    monkeypatch.setenv("RESEARCH_STORE", str(tmp_path / "producer"))
    monkeypatch.setenv("RESEARCH_STORE_CONFIG", str(s.config))
    monkeypatch.delenv("VERITY_BENCH_VENV", raising=False)
    launched = []
    monkeypatch.setattr(R, "_execute", lambda argv, root: launched.append(list(argv)) or 0)
    on = [*ON, "--gpu", "6", "--cores", "72-95", "--model", SMALL, "--local-only"]
    assert main(["overhead", "points", *on]) == 0
    assert main(["overhead", "run", "--scheme", "pearl-plus", "--cubin", s.cubin, *on]) == 0
    with pytest.raises(SystemExit):
        main(["overhead", "run", "--scheme", "pearl-plus", "--points", big, *on])
    assert f"{big} holds the points of the h200 and llama3.1-70b, not the h200 and {SMALL}" in capsys.readouterr().err
    points, run = launched
    lease = ("--on", "6", "--cores", "72-95")
    assert job(points, "150", *lease) == ["points", "--card", "h200", "--model", SMALL, "--precision", "fp8"]
    assert job(run, "60", *lease)[:8] == ["run", "--card", "h200", "--scheme", "pearl-plus", "--points", "points.json",
                                          "--points-art"] and job(run, "60", *lease)[8] == small
    for argv in (points, run):
        assert R.door_why({"argv": argv[argv.index("--") + 1:]}, "r", argv[argv.index("bash") + 2]) is None

    seventy = timed(tmp_path, s, big, "pearl-plus", "r20261104-030000-0002")
    one = timed(tmp_path, s, small, "pearl-plus", "r20261104-030000-0004")
    assert R.record_run(s.store, seventy) == [] and R.record_run(s.store, one) == []
    table = R.build(s.store, local_only=True)
    printed = R.render(table)
    head, _, tail = printed.partition(f"\n## {SMALL}\n\n")
    assert f"| {seventy} |" in head and one not in head and f"| {one} |" in tail and O.covers(SMALL) in tail
    rows = {(r["model"], r["point"]): r for r in table["rows"]}
    written = R.measurements(table, {"benchmarks/pearl-plus-gamma-c-h200": "pearl-plus/h200/C own"})
    assert [(m.get("member"), m["value"], m["inputs"]) for m in written] == [
        (None, rows["llama3.1-70b", "C"]["gamma"]["gamma"], [seventy, big]),
        (MEMBER, rows[SMALL, "C"]["gamma"]["gamma"], [one, small])]
    assert written[1]["extra"]["covers"] == O.covers(SMALL) and written[0]["extra"]["covers"] == table["covers"]


def test_a_run_that_keeps_its_reports_goes_through_the_door_and_is_never_of_record(tmp_path, monkeypatch, scheme):
    s = Store(tmp_path)
    art = stored_points(tmp_path, s, "r20261104-020000-0001")
    monkeypatch.setenv("RESEARCH_STORE", str(tmp_path / "producer"))
    monkeypatch.setenv("RESEARCH_STORE_CONFIG", str(s.config))
    monkeypatch.delenv("VERITY_BENCH_VENV", raising=False)
    launched = []
    monkeypatch.setattr(R, "_execute", lambda argv, root: launched.append(list(argv)) or 0)
    assert main(["overhead", "run", "--scheme", "pearl-plus", "--cubin", s.cubin, "--keep-reports", "--local-only", *ON]) == 0
    (run,) = launched
    assert job(run, "60")[-1] == "--keep-reports"
    assert R.door_why({"argv": run[run.index("--") + 1:]}, "r", "run") is None
    kept = timed(tmp_path, s, art, "pearl-plus", "r20261104-030000-0002", extra=["--keep-reports"])
    assert overhead_node.KEEP_REPORTS_WHY in R.of_record(s.store, kept)[1]
    with pytest.raises(ValueError, match="a profiling pass is never of record"):
        R.record_run(s.store, kept)

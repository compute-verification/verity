"""The proving benchmark: its rates, guard and refusals through fakes of its stager and prover, its prover seam against
a stand-in binary that speaks `flock-circuit`'s lines, the staged blocks' values, and one run of the real CPU prover."""
from __future__ import annotations

import json
import stat
from pathlib import Path

import numpy as np
import pytest

from benchmarks import bench as B
from benchmarks.proving import benchmark as R, blocks

STAND_IN = """#!/usr/bin/env bash
# serve: records every session at once; prove: one LIVE line a session, the first --warm of them warm
arg() { while [ $# -gt 1 ]; do [ "$1" = "$want" ] && { echo "$2"; return; }; shift; done; }
if [ "$1" = serve ]; then
  want=--out; out=$(arg "$@"); want=--sessions; n=$(arg "$@")
  for i in $(seq 0 $((n - 1))); do mkdir -p "$out/l000$i" && echo '{}' > "$out/l000$i/session.json"; done
  echo "SERVING 127.0.0.1:7"
else
  want=--warm; warm=$(arg "$@"); want=--runs; runs=$(arg "$@"); want=--verifier; echo "to $(arg "$@") $*" >&2
  for i in $(seq 0 $((warm + runs - 1))); do
    w=false; [ "$i" -lt "$warm" ] && w=true
    printf 'LIVE\\t{"accepted":true,"units":4,"e2e_s":%s,"warm":%s}\\n' "$((i + 1)).0" "$w"
  done
fi
"""


def staged(d: Path, n: int = 4, ands: int = 100) -> blocks.Staged:
    return blocks.Staged(d, n, ands, "ab" * 64)


def record(e2e_s: float, d: Path, **over: object) -> dict:
    return {"accepted": True, "units": 4, "e2e_s": e2e_s, "session": str(d), **over}


def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, proved: list[dict]) -> Path:
    flock = tmp_path / "flock-circuit"
    flock.write_bytes(b"prover")
    monkeypatch.setattr(blocks, "stage", lambda kind, k, n, out: staged(out, n))
    monkeypatch.setattr(R, "prove", lambda *a: proved)
    monkeypatch.setattr(R, "lean_verifier", lambda: None)
    return flock


def test_a_rate_is_a_sessions_blocks_and_their_gates_over_its_seconds(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    flock = fake(monkeypatch, tmp_path, [record(2.0, tmp_path), record(4.0, tmp_path)])
    r = B.run("proving", R.BENCHMARK, "cpu", {"blocks": 4, "flock": str(flock)}, tmp_path / "out")
    by = {v.name: v for v in r.numbers}
    assert r.guard.held and "its Lean verifier is not built here" in r.guard.checked
    assert by["blocks_per_second"].value == pytest.approx((4 / 2 + 4 / 4) / 2) and by["blocks_per_second"].n == 2
    assert by["and_gates_per_second"].value == pytest.approx(100 * (4 / 2 + 4 / 4) / 2)
    assert list(r.binaries) == [str(flock)]


def test_a_refused_session_writes_no_number(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flock = fake(monkeypatch, tmp_path, [record(2.0, tmp_path), record(2.0, tmp_path, accepted=False, why="bad opening")])
    r = B.run("proving", R.BENCHMARK, "cpu", {"blocks": 4, "flock": str(flock)}, tmp_path / "out")
    assert not r.guard.held and r.numbers == () and "refused 1 of 2 sessions: bad opening" in r.guard.checked


def test_the_guard_is_the_lean_verifiers_where_it_is_built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s, proved = staged(tmp_path), [record(1.0, tmp_path / "a"), record(1.0, tmp_path / "b")]
    asked = []
    monkeypatch.setattr(R, "verify", lambda lean, s, sessions: (asked.append(sessions), (True, "accepted"))[1])
    g = R.guard(s, proved, tmp_path / "verity-verify-proof")
    assert g.held and "Flock's Lean verifier accepted all 2 sessions of 4 blocks" in g.checked
    assert asked == [[str(tmp_path / "a"), str(tmp_path / "b")]]
    monkeypatch.setattr(R, "verify", lambda lean, s, sessions: (False, "refused: opening 3"))
    g = R.guard(s, proved, tmp_path / "verity-verify-proof")
    assert not g.held and "refused: opening 3" in g.checked


def test_a_session_of_fewer_blocks_than_the_statement_fails_the_guard(tmp_path: Path) -> None:
    g = R.guard(staged(tmp_path), [record(1.0, tmp_path, units=2)], None)
    assert not g.held and "proved 2 blocks, not the statement's 4" in g.checked


def test_the_lean_verifier_is_the_lakefiles_executable_once_built(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(R, "VERIFIER", tmp_path)
    (tmp_path / "lakefile.toml").write_text('[[lean_exe]]\nname = "other"\nroot = "Other"\n\n'
                                            '[[lean_exe]]\nname = "verity-verify-proof"\nroot = "FlockVerify"\n')
    assert R.lean_verifier() is None
    built = tmp_path / ".lake/build/bin/verity-verify-proof"
    built.parent.mkdir(parents=True)
    built.write_bytes(b"")
    assert R.lean_verifier() == built


def test_the_prover_seam_runs_one_prover_against_the_served_address(tmp_path: Path) -> None:
    flock = tmp_path / "flock-circuit"
    flock.write_text(STAND_IN)
    flock.chmod(flock.stat().st_mode | stat.S_IXUSR)
    proved = R.prove(flock, staged(tmp_path / "statement"), True, 1, 2, tmp_path / "proving")
    assert [x["e2e_s"] for x in proved] == [2.0, 3.0] and not any(x["warm"] for x in proved)
    assert [Path(x["session"]).name for x in proved] == ["l0001", "l0002"]
    sent = (tmp_path / "proving/prove.err").read_text()
    assert sent.startswith("to 127.0.0.1:7 prove --zk --gpu ") and "--warm 1 --runs 2" in sent


@pytest.mark.parametrize(("configuration", "parameters", "refusal"), [
    ("h100", {}, "no configuration 'h100': one of gpu, cpu"),
    ("cpu", {"block": "rope"}, "--block rope: one of fp8-coordinate, s8-coordinate"),
    ("cpu", {"k": 100}, "--k 100: a positive multiple of 32"),
    ("cpu", {"block": "fp8-coordinate", "k": 64}, "--k 64: a positive multiple of 128"),
    ("cpu", {"sessions": 0}, "--blocks and --sessions: positive integers"),
    ("cpu", {"flock": "/nowhere/flock-circuit"}, "--flock /nowhere/flock-circuit: no file there"),
])
def test_what_it_cannot_measure_is_refused_by_name(tmp_path: Path, configuration: str, parameters: dict,
                                                   refusal: str) -> None:
    with pytest.raises(B.Refused, match=refusal):
        B.run("proving", R.BENCHMARK, configuration, parameters, tmp_path / "out")
    assert not (tmp_path / "out/result.json").exists()


def test_the_gpu_configuration_needs_a_card_and_the_cuda_prover(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(R.shutil, "which", lambda _: None)
    with pytest.raises(B.Refused, match="needs a GPU visible to nvidia-smi"):
        B.run("proving", R.BENCHMARK, "gpu", {}, tmp_path / "out")
    monkeypatch.setattr(R.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    with pytest.raises(B.Refused, match="--flock: Flock's CUDA prover"):
        B.run("proving", R.BENCHMARK, "gpu", {}, tmp_path / "out")


def test_a_machine_that_cannot_build_the_cpu_prover_is_refused_with_the_builds_reason(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Exit:
        returncode, stderr = R.NOTHING_TO_BUILD_ON, "check_build.sh bin: this machine has no Flock checkout\n"

    monkeypatch.setattr(R.subprocess, "run", lambda *a, **k: Exit)
    with pytest.raises(B.Refused, match="this machine has no Flock checkout"):
        R.prover("cpu", "", tmp_path)


@pytest.mark.parametrize(("kind", "k", "row_words"), [("s8-coordinate", 32, 18), ("fp8-coordinate", 128, 66)])
def test_a_blocks_rows_are_its_operands_and_their_scales(kind: str, k: int, row_words: int) -> None:
    rows, served = blocks.KINDS[kind].values(k, 3, np.random.default_rng(1))
    assert rows["x"].shape == rows["w"].shape == (3, row_words) and rows["x"].dtype == np.uint16
    assert served.shape == (3, 1) and served.dtype == np.uint16


@pytest.mark.slow
def test_the_cpu_prover_proves_the_smallest_statement(tmp_path: Path) -> None:
    """Stages four W8A8 coordinates of 32 inputs with Flock's stager, builds Flock's CPU prover (`check_build.sh bin`,
    which fetches nothing and is refused where the machine has no checkout) and proves one session. It takes minutes,
    the build most of them: no cheaper test holds the staged files, the commands and the prover's record to the real
    binary."""
    try:
        r = B.run("proving", R.BENCHMARK, "cpu", {"k": 32, "blocks": 4, "sessions": 1, "warm": 0}, tmp_path / "out")
    except B.Refused as e:
        pytest.skip(str(e))
    assert r.guard.held, r.guard.checked
    assert [v.n for v in r.numbers] == [1, 1] and all(v.value > 0 for v in r.numbers)
    assert json.loads((tmp_path / "out/result.json").read_text())["parameters"]["blocks"] == 4

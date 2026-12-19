"""What the memory audit costs a serving node: PoUB's session harness serving a checkpoint with vLLM on the node's
cards while the prover reads the store the engines serve from in timed passes under the verifier's live coins; each
engine's steps before the audit and during each session, and each session's passes on the verifier's clock."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..bench import Benchmark, Guard, Measured, Number, Parameter, Refused, digests

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
SESSION = ROOT / "benchmarks/memory/session"
BASELINE = "plain-baseline"
NEEDS = ("an NVIDIA GPU with a card file in calibration/hardware/cards, the CUDA toolkit (nvcc), Lean's lake, and "
         "a Python with vLLM (--vllm-py)")


def session(p: Mapping[str, Parameter], out: Path) -> Path:
    """The one seam that needs the GPU: PoUB's harness with its verifier beside the prover on this node and a local
    challenger's coins (``run.sh``, ``ROLE=both SERVE=node``); the directory of its records."""
    if not (shutil.which("nvidia-smi") and shutil.which("nvcc") and shutil.which("lake")) or not p["vllm_py"]:
        raise Refused(f"memory needs {NEEDS}")
    env = {**os.environ, "RESEARCH_RUN_DIR": str(out), "ROLE": "both", "SERVE": "node", "VLLM_PY": str(p["vllm_py"]),
           "PLAN": ",".join(["honest"] * int(p["sessions"])), "GPUS": str(p["gpus"])}
    with (out / "session.log").open("w") as log:
        subprocess.run(["bash", str(SESSION / "run.sh")], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=False)
    return out / "out"


def throughput(steps: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Each phase's output tokens over the seconds its steps ran, over every engine's steps."""
    tokens: dict[str, float] = {}
    seconds: dict[str, float] = {}
    for s in steps:
        if "error" not in s:
            tokens[s["phase"]] = tokens.get(s["phase"], 0) + s["tokens"]
            seconds[s["phase"]] = seconds.get(s["phase"], 0) + s["ms"] / 1e3
    return {phase: tokens[phase] / seconds[phase] for phase in tokens if seconds[phase]}


def phase(k: int) -> str:
    """The engines' phase while the prover runs session ``k`` honestly (``node.py``)."""
    return f"session-{k}-honest"


def ratios(rates: Mapping[str, float], sessions: Sequence[Mapping[str, Any]]) -> list[float]:
    """One a session: the engines' throughput while it ran over theirs before the audit."""
    if BASELINE not in rates or any(phase(s["k"]) not in rates for s in sessions):
        raise RuntimeError(f"the engines' steps hold no {BASELINE} phase or no phase of a session: {sorted(rates)}")
    return [rates[phase(s["k"])] / rates[BASELINE] for s in sessions]


def pass_s(s: Mapping[str, Any]) -> float:
    """A session's seconds a pass on the verifier's clock: its windows' length over the passes it saw in them."""
    return s["windows"] * s["window_ns"] / 1e9 / sum(w["passes"] for w in s["windows_seen"])


def guard(sessions: Sequence[Mapping[str, Any]]) -> Guard:
    """Held where PoUB's Lean verifier accepted every session."""
    if not sessions:
        return Guard(False, "the verifier recorded no session")
    if bad := [s for s in sessions if s.get("accepted") is not True or s.get("verdict") != "lean"]:
        why = (bad[0].get("failure") or {}).get("failure") or f"verdict {bad[0].get('verdict')!r}"
        return Guard(False, f"PoUB's Lean verifier did not accept {len(bad)} of {len(sessions)} sessions: session "
                            f"{bad[0]['k']}: {why}")
    return Guard(True, f"PoUB's Lean verifier accepted all {len(sessions)} sessions")


def steps(records: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for f in sorted(records.glob("engine.*.steps.jsonl"))
            for line in f.read_text().splitlines() if line.strip()]


PARAMETERS: dict[str, Parameter] = {"vllm_py": "", "gpus": 1, "sessions": 3}


def measure(configuration: str, p: Mapping[str, Parameter], out: Path) -> Measured:
    """``sessions`` honest sessions on ``gpus`` cards; each phase's throughput in ``out``/parts.json, the harness's
    records under ``out``/out."""
    if configuration != "poub":
        raise Refused(f"--configuration {configuration}: the memory audit measured is poub")
    if int(p["gpus"]) < 1 or int(p["sessions"]) < 1:
        raise Refused("--gpus and --sessions: positive integers")
    records = session(p, out)
    sessions = json.loads((records / "verifier.json").read_text())["sessions"]
    rates = throughput(steps(records))
    (out / "parts.json").write_text(json.dumps({"tokens_per_s": rates}, indent=1, sort_keys=True) + "\n")
    g = guard(sessions)
    if not g.held:
        return Measured({"throughput_ratio": [], "pass_s": []}, g, {})
    return Measured({"throughput_ratio": ratios(rates, sessions), "pass_s": [pass_s(s) for s in sessions]}, g,
                    digests(records.parent.rglob("*.so")))


BENCHMARK = Benchmark(
    question="What does the memory audit cost a serving node, against its serving without it?",
    numbers=(Number("throughput_ratio", "output tokens a stepping second, during a session over before the audit",
                    "higher"),
             Number("pass_s", "seconds a pass over the store, on the verifier's clock", "lower")),
    baseline="the same vLLM engines on the same cards and checkpoint before the audit (their plain-baseline phase): "
             "the weights served as loaded, no pass running",
    guard="PoUB's Lean verifier accepts every session",
    parameters=PARAMETERS,
    measure=measure,
)

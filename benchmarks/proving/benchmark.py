"""What proving costs per served GPU-second: every proof block of an epoch the serving benchmark recorded, staged as
Flock statements, proved with ``--zk`` by Flock's GPU prover against its loopback verifier, and each session checked by
Flock's Lean verifier."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..bench import Benchmark, Guard, Measured, Number, Parameter, Refused, digests

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
STATEMENT = "verity/flock-circuit"


@dataclass(frozen=True)
class Statement:
    """One Flock statement as the prover and the verifier take it: its circuit, public and private instances, and the
    partition and Program the Lean verifier holds the circuit to."""

    name: str
    circuit: Path
    public: Path
    instances: Path
    partition: Path
    program: Path


@dataclass(frozen=True)
class Proved:
    """One statement proved: the prover's GPU-seconds and the session the verifier recorded."""

    gpu_s: float
    session: Path


def served_gpu_s(parts: Mapping, gpus: int) -> float:
    """The recorded epoch's GPU-seconds: the recording arm's passes' wall seconds, each on ``gpus`` GPUs."""
    return gpus * sum(p["wall_s"] for p in parts["recording"])


def stage(store: Path, out: Path) -> list[Statement]:
    """Every proof block of the epoch in ``store`` as Flock statements."""
    raise Refused("proving needs one function that does not exist: from a recorded epoch's block (`verity_vllm` "
                  "`Adapter.blocks`, its values from `Adapter.materialize_io`) to the Lowering and input set "
                  "`verity_flock.circuit.stage` takes; Flock's stager and its CUDA prover exist, the bridge does not")


def prove(s: Statement, p: Mapping[str, Parameter], out: Path) -> Proved:
    """The one seam that needs the GPU: one ``--zk`` session of ``s``, Flock's prover with ``--gpu`` against its own
    verifier on loopback, timed by the prover process's wall seconds on its one GPU."""
    flock = str(p["flock"])
    if not shutil.which("nvidia-smi") or not Path(flock).is_file():
        raise Refused("proving needs a GPU visible to nvidia-smi and Flock's CUDA prover built (--flock, the "
                      "flock-circuit binary verity/protocols/proof/flock/prover builds with GPU=1)")
    out.mkdir(parents=True, exist_ok=True)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    pin = digests([s.circuit])[str(s.circuit)]
    serve = subprocess.Popen([flock, "serve", "--zk", "--listen", f"127.0.0.1:{port}", "--out", str(out / "sessions"),
                              "--instances", str(s.public), "--circuit", str(s.circuit), "--pin", pin, "--operator",
                              "loopback", "--concurrency", "1"], stdout=(out / "serve.log").open("w"),
                             stderr=subprocess.STDOUT)
    try:
        start = time.monotonic()
        subprocess.run([flock, "prove", "--zk", "--gpu", "--verifier", f"127.0.0.1:{port}", "--instances",
                        str(s.instances), "--circuit", str(s.circuit), "--warm", "0", "--runs", "1"],
                       stdout=(out / "prove.tsv").open("w"), stderr=(out / "prove.err").open("w"), check=True)
        gpu_s = time.monotonic() - start
        deadline = time.monotonic() + 300  # the verifier records its session just after its verdict leaves
        while not (sessions := sorted((out / "sessions").glob("*/session.json"))) and time.monotonic() < deadline:
            time.sleep(1)
    finally:
        serve.terminate()
        serve.wait()
    if len(sessions) != 1:
        raise RuntimeError(f"Flock's verifier recorded {len(sessions)} sessions of {s.name}, not one ({out})")
    return Proved(gpu_s, sessions[0].parent)


def verify(s: Statement, session: Path) -> tuple[bool, str]:
    """Flock's Lean verifier on one session: whether it accepted, and its last line."""
    verity = str(Path(sys.executable).parent / "verity")
    r = subprocess.run([verity, "verify", "proof", "verify", "--zk", "--statement", STATEMENT, "--circuit",
                        str(s.circuit), "--public", str(s.public), "--partition", str(s.partition), "--program",
                        str(s.program), "--session", str(session)], capture_output=True, text=True, cwd=ROOT)
    return r.returncode == 0, (r.stdout.strip().splitlines() or [r.stderr.strip()])[-1]


def guard(verdicts: Sequence[tuple[str, bool, str]]) -> Guard:
    """Held where Flock's verifier accepted every proved statement's session."""
    if not verdicts:
        return Guard(False, "no statement was proved")
    if refused := [f"{name}: {line}" for name, ok, line in verdicts if not ok]:
        return Guard(False, f"Flock's verifier refused {len(refused)} of {len(verdicts)} sessions: {refused[0]}")
    return Guard(True, f"Flock's Lean verifier accepted all {len(verdicts)} sessions ({STATEMENT}, --zk)")


PARAMETERS: dict[str, Parameter] = {"served": "", "gpus": 8, "flock": "", "reps": 2}


def measure(configuration: str, p: Mapping[str, Parameter], out: Path) -> Measured:
    """The epoch the serving run ``--served`` recorded, proved ``reps`` times; each statement's seconds in
    ``out``/parts.json."""
    if not p["served"]:
        raise Refused("--served: a serving run's output directory (`verity bench serving --arm recording --out DIR`)")
    if int(p["gpus"]) < 1 or int(p["reps"]) < 1:
        raise Refused("--gpus and --reps: positive integers")
    served = Path(str(p["served"]))
    if not (served / "parts.json").is_file():
        raise Refused(f"--served {served}: no parts.json there, so no serving run's output")
    served_s = served_gpu_s(json.loads((served / "parts.json").read_text()), int(p["gpus"]))
    statements = stage(served / "store", out / "statements")
    parts: dict[str, list[float]] = {s.name: [] for s in statements}
    ratios, verdicts = [], []
    for r in range(int(p["reps"])):
        proved = {s.name: prove(s, p, out / f"rep{r}" / s.name) for s in statements}
        ratios.append(sum(x.gpu_s for x in proved.values()) / served_s)
        for s in statements:
            parts[s.name].append(proved[s.name].gpu_s)
            verdicts.append((f"{s.name} (repetition {r})", *verify(s, proved[s.name].session)))
    (out / "parts.json").write_text(json.dumps({"served_gpu_s": served_s, "prover_gpu_s": parts}, indent=1,
                                               sort_keys=True) + "\n")
    return Measured({"prover_per_served": ratios}, guard(verdicts),
                    digests([Path(str(p["flock"]))] if p["flock"] else []))


BENCHMARK = Benchmark(
    question="What does proving cost per served GPU-second?",
    numbers=(Number("prover_per_served", "prover GPU-seconds per served GPU-second", "lower"),),
    baseline="the served epoch's GPU-seconds: the serving benchmark's recording arm, its passes' wall seconds on the "
             "configuration's GPUs",
    guard="Flock's Lean verifier accepts every proved statement's session",
    parameters=PARAMETERS,
    measure=measure,
)

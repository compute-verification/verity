"""How fast Flock's prover proves sampled proof blocks: one staged statement of served GEMM coordinates (`blocks.py`),
proved with ``--zk`` in live sessions against Flock's own verifier on loopback, on one GPU or on the CPU, and each
session checked by Flock's Lean verifier where it is built."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..bench import Benchmark, Guard, Measured, Number, Parameter, Refused, digests
from . import blocks

ROOT = Path(__file__).resolve().parents[2]
PROVER = ROOT / "verity/protocols/proof/flock/prover"
VERIFIER = ROOT / "verity/protocols/proof/flock/verifier"
STATEMENT = "verity/flock-circuit"

CONFIGURATIONS = ("gpu", "cpu")
"""``gpu``: Flock's CUDA prover on the machine's first GPU. ``cpu``: its CPU prover, which a machine without a card
runs at a small statement."""

PARAMETERS: dict[str, Parameter] = {"block": "s8-coordinate", "k": 2048, "blocks": 64, "sessions": 3, "warm": 1,
                                    "flock": ""}

#: `check_build.sh bin`'s exit where the machine has no Flock checkout, not its Rust toolchain or not its crates
NOTHING_TO_BUILD_ON = 3


def prover(configuration: str, flock: str, out: Path) -> Path:
    """Flock's prover binary: ``flock`` where given; else, for the CPU, the one `check_build.sh bin` builds here."""
    if flock:
        if not Path(flock).is_file():
            raise Refused(f"--flock {flock}: no file there")
        return Path(flock)
    if configuration == "gpu":
        raise Refused("--flock: Flock's CUDA prover, the flock-circuit binary "
                      f"{PROVER.relative_to(ROOT)}/pod/60-circuit.sh builds with GPU=1 for the card's SM")
    built = out / "flock-circuit"
    r = subprocess.run(["bash", str(PROVER / "check_build.sh"), "bin", str(built)], capture_output=True, text=True)
    if r.returncode == NOTHING_TO_BUILD_ON:
        raise Refused(r.stderr.strip())
    if r.returncode or not built.is_file():
        raise RuntimeError(f"check_build.sh bin: exit {r.returncode}: {r.stderr[-2000:]}")
    return built


def prove(flock: Path, s: blocks.Staged, gpu: bool, warm: int, sessions: int, out: Path) -> list[dict]:
    """The one seam that runs the prover: ``warm`` + ``sessions`` ``--zk`` sessions of ``s``, one prover process
    against Flock's verifier on loopback; each timed session's record as the prover prints it (``LIVE``), with
    ``session`` the directory the verifier recorded it in."""
    out.mkdir(parents=True, exist_ok=True)
    log = out / "serve.log"
    serve = subprocess.Popen([str(flock), "serve", "--zk", "--listen", "127.0.0.1:0", "--out", str(out / "sessions"),
                              "--instances", str(s.public), "--circuit", str(s.circuit), "--pin", s.pin, "--operator",
                              "loopback", "--concurrency", "1", "--sessions", str(warm + sessions)],
                             stdout=log.open("w"), stderr=subprocess.STDOUT)
    try:
        while not (serving := [x.split()[1] for x in log.read_text().splitlines() if x.startswith("SERVING ")]):
            if serve.poll() is not None:
                raise RuntimeError(f"Flock's verifier exited {serve.returncode} before serving: {log.read_text()[-2000:]}")
            time.sleep(0.2)
        r = subprocess.run([str(flock), "prove", "--zk", *(["--gpu"] if gpu else []), "--verifier", serving[0],
                            "--instances", str(s.instances), "--circuit", str(s.circuit), "--warm", str(warm), "--runs",
                            str(sessions)], stdout=(out / "prove.tsv").open("w"), stderr=(out / "prove.err").open("w"))
        if r.returncode:
            raise RuntimeError(f"Flock's prover exited {r.returncode}: {(out / 'prove.err').read_text()[-2000:]}")
        serve.wait(timeout=600)  # it exits once its last session's record is written
    finally:
        serve.kill()
        serve.wait()
    live = [json.loads(x.split("\t", 1)[1]) for x in (out / "prove.tsv").read_text().splitlines()
            if x.startswith("LIVE\t")]
    recorded = sorted(p.parent for p in (out / "sessions").glob("*/session.json"))
    if len(live) != warm + sessions or len(recorded) != len(live):
        raise RuntimeError(f"{len(live)} sessions proved and {len(recorded)} recorded, not {warm + sessions} ({out})")
    return [{**x, "session": str(d)} for x, d in zip(live, recorded) if not x.get("warm")]


def lean_verifier() -> Path | None:
    """Flock's Lean verifier's executable, `verity verify proof`'s, where it is built."""
    exes = tomllib.loads((VERIFIER / "lakefile.toml").read_text()).get("lean_exe", [])
    (name,) = [e["name"] for e in exes if e.get("root") == "FlockVerify"]
    path = VERIFIER / ".lake/build/bin" / name
    return path if path.is_file() else None


def verify(lean: Path, s: blocks.Staged, sessions: Sequence[str]) -> tuple[bool, str]:
    """Flock's Lean verifier on the sessions: whether it accepted them all, and its last line."""
    r = subprocess.run([str(lean), "verify", "--zk", "--statement", STATEMENT, "--circuit", str(s.circuit), "--public",
                        str(s.public), "--partition", str(s.partition), "--program", str(s.program), "--session",
                        *sessions], capture_output=True, text=True)
    return r.returncode == 0, ((r.stdout.strip() or r.stderr.strip()).splitlines() or [f"exit {r.returncode}"])[-1]


def guard(s: blocks.Staged, proved: Sequence[Mapping], lean: Path | None) -> Guard:
    """Held where every timed session proved all of ``s``'s blocks and was accepted: by Flock's Lean verifier where
    ``lean`` is its executable, else by the verifier the prover's own binary served."""
    if short := [x for x in proved if x.get("units") != s.blocks]:
        return Guard(False, f"{len(short)} of {len(proved)} sessions proved {short[0].get('units')} blocks, "
                            f"not the statement's {s.blocks}")
    if refused := [x for x in proved if x.get("accepted") is not True]:
        return Guard(False, f"Flock's own verifier refused {len(refused)} of {len(proved)} sessions: "
                            f"{refused[0].get('why')}")
    if lean is None:
        return Guard(True, f"Flock's own verifier (flock-circuit serve) accepted all {len(proved)} sessions of "
                           f"{s.blocks} blocks; its Lean verifier is not built here, so it checked none")
    ok, line = verify(lean, s, [x["session"] for x in proved])
    if not ok:
        return Guard(False, f"Flock's Lean verifier refused the {len(proved)} sessions: {line}")
    return Guard(True, f"Flock's Lean verifier accepted all {len(proved)} sessions of {s.blocks} blocks "
                       f"({STATEMENT}, --zk)")


def measure(configuration: str, p: Mapping[str, Parameter], out: Path) -> Measured:
    """One statement of ``blocks`` blocks, proved in ``sessions`` timed sessions after ``warm`` untimed ones; a rate is
    a session's blocks, or their AND gates, over its seconds from the prover's first witness bit to its last proof
    (``e2e_s``, its waits for the verifier's live coins included)."""
    if configuration not in CONFIGURATIONS:
        raise Refused(f"no configuration {configuration!r}: one of {', '.join(CONFIGURATIONS)}")
    kind, k, n = str(p["block"]), int(p["k"]), int(p["blocks"])
    if kind not in blocks.KINDS:
        raise Refused(f"--block {kind}: one of {', '.join(blocks.KINDS)}")
    if k < 1 or k % blocks.KINDS[kind].multiple:
        raise Refused(f"--k {k}: a positive multiple of {blocks.KINDS[kind].multiple}, a {kind}'s inputs")
    if n < 1 or int(p["sessions"]) < 1 or int(p["warm"]) < 0:
        raise Refused("--blocks and --sessions: positive integers; --warm: zero or more")
    if configuration == "gpu" and not shutil.which("nvidia-smi"):
        raise Refused("the gpu configuration needs a GPU visible to nvidia-smi; --configuration cpu runs Flock's CPU "
                      "prover")
    flock = prover(configuration, str(p["flock"]), out)
    staged = blocks.stage(kind, k, n, out / "statement")
    proved = prove(flock, staged, configuration == "gpu", int(p["warm"]), int(p["sessions"]), out / "proving")
    return Measured({"blocks_per_second": [n / x["e2e_s"] for x in proved],
                     "and_gates_per_second": [n * staged.ands / x["e2e_s"] for x in proved]},
                    guard(staged, proved, lean_verifier()), digests([flock]))


BENCHMARK = Benchmark(
    question="How fast does Flock's prover prove sampled proof blocks on one GPU?",
    numbers=(Number("blocks_per_second", "proof blocks per second", "higher"),
             Number("and_gates_per_second", "AND gates of those blocks per second", "higher")),
    baseline="none: a rate of one prover process on one GPU (gpu) or on the machine's cores (cpu)",
    guard="Flock's Lean verifier accepts every timed session, or where it is not built the verifier of the prover's "
          "own binary does; and the staged circuit's outputs are the served kernel's",
    parameters=PARAMETERS,
    measure=measure,
)

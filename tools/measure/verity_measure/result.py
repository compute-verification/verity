"""The one record of a measurement, which a benchmark (`benchmarks/bench.py`) and a calibration probe both write:
`record(out, name, configuration, parameters, guard, numbers)` writes ``out``/result.json and returns its `Result`."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from verity_config.settings import SHARED

HERE = Path(__file__).resolve().parent
FILE = "result.json"
Parameter = int | float | str


@dataclass(frozen=True)
class Guard:
    """Whether the measured path still computed the right thing, and what was compared with what."""

    held: bool
    checked: str


@dataclass(frozen=True)
class Value:
    """A number's mean over ``n`` repetitions and its 95% interval; no interval from one repetition."""

    name: str
    unit: str
    value: float
    low: float | None = None
    high: float | None = None
    n: int = 1


@dataclass(frozen=True)
class Machine:
    cpu: str
    cpus: int
    gpus: tuple[str, ...]
    driver: str | None


@dataclass(frozen=True)
class Result:
    """``numbers`` is empty where the guard failed. ``benchmark`` names what measured, ``configuration`` what it
    measured (a registered configuration, a card, a model on a card), ``binaries`` the SHA-512 of each GPU binary the
    measured run loaded and ``dataset`` the identity of the input dataset it read, "" where it read none."""

    benchmark: str
    configuration: str
    parameters: Mapping[str, Parameter]
    commit: str
    dirty: bool
    machine: Machine
    binaries: Mapping[str, str]
    guard: Guard
    numbers: tuple[Value, ...]
    dataset: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, sort_keys=True, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Result:
        d = json.loads(text)
        return cls(**{**d, "machine": Machine(**{**d["machine"], "gpus": tuple(d["machine"]["gpus"])}),
                      "guard": Guard(**d["guard"]), "numbers": tuple(Value(**v) for v in d["numbers"])})


#: Student's t at 97.5% for 1 to 30 degrees of freedom; the normal's beyond
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def value(name: str, unit: str, samples: Sequence[float]) -> Value:
    """The mean of ``samples``, one a repetition, with its 95% interval (Student's t)."""
    n, mean = len(samples), statistics.fmean(samples)
    if n < 2:
        return Value(name, unit, mean, None, None, n)
    half = (T975[n - 2] if n <= len(T975) + 1 else 1.960) * statistics.stdev(samples) / math.sqrt(n)
    return Value(name, unit, mean, mean - half, mean + half, n)


def gpus() -> tuple[tuple[str, ...], str | None]:
    """The name nvidia-smi gives each GPU the process may use (the lease's where it holds one, else the host's), and
    the driver's version; none where the host has no nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return (), None
    leased = SHARED.GPU_LEASE_UUID
    rows = [r.split(",") for r in subprocess.run(
        ["nvidia-smi", *(["-i", leased] if leased else []), "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout.splitlines() if r.strip()]
    return tuple(r[0].strip() for r in rows), rows[0][1].strip() if rows else None


def machine() -> Machine:
    """The machine as its hardware reports it."""
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown") if Path("/proc/cpuinfo").exists() else "unknown"
    return Machine(cpu, os.cpu_count() or 0, *gpus())


def commit() -> tuple[str, bool]:
    """The tree's commit, and whether the working tree differs from it: the commit a research run shipped where it
    names one, else the checkout's."""
    if shipped := SHARED.RESEARCH_SOURCE_SHA:
        return shipped, False

    def git(*argv: str) -> str:
        return subprocess.run(["git", *argv], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))


def digests(files: Iterable[Path]) -> dict[str, str]:
    """Each file's SHA-512, keyed by its path."""
    out = {}
    for f in sorted(set(files)):
        h = hashlib.sha512()
        with f.open("rb") as r:
            while chunk := r.read(1 << 24):
                h.update(chunk)
        out[str(f)] = h.hexdigest()
    return out


def record(out: Path, name: str, configuration: str, parameters: Mapping[str, Parameter], guard: Guard,
           numbers: Iterable[Value], binaries: Mapping[str, str] | None = None, dataset: str = "") -> Result:
    """Writes the measurement's `Result` to ``out``/result.json, replacing any there, and returns it; ``numbers`` are
    dropped where ``guard`` failed."""
    sha, dirty = commit()
    result = Result(name, configuration, dict(parameters), sha, dirty, machine(), dict(binaries or {}), guard,
                    tuple(numbers) if guard.held else (), dataset)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{FILE}.tmp.{os.getpid()}"
    tmp.write_text(result.to_json())
    os.replace(tmp, out / FILE)
    return result


def report(r: Result, out: Path) -> str:
    """The lines a command prints of the result it wrote to ``out``."""
    lines = [f"{r.benchmark} at {r.configuration}: guard {'held' if r.guard.held else 'FAILED'}: {r.guard.checked}"]
    for v in r.numbers:
        interval = (f" [{v.low:.4g}, {v.high:.4g}]" if v.low is not None and v.high is not None
                    else " (no interval)")
        lines.append(f"  {v.name} = {v.value:.4g}{interval} {v.unit}, n = {v.n}")
    return "\n".join([*lines, f"  {Path(out) / FILE}"])

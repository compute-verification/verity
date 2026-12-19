"""The benchmarks' one interface: a benchmark asks one question and answers it with one or two numbers against a stock
baseline, measured only where its guard holds; `verity bench NAME --configuration C` runs one and writes its `Result`.

    verity bench                                    each benchmark: its question, numbers, baseline and guard
    verity bench NAME --configuration C [--PARAMETER V ...] [--out DIR]
                                                    one measurement; its record is DIR/result.json; exit 0 where the
                                                    guard held, 1 where it failed (no numbers), 2 where refused
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from verity_config.settings import SHARED

HERE = Path(__file__).resolve().parent
Parameter = int | float | str


class Refused(Exception):
    """A configuration or parameter the benchmark cannot measure: no record is written."""


@dataclass(frozen=True)
class Number:
    name: str
    unit: str
    better: Literal["higher", "lower"]


@dataclass(frozen=True)
class Guard:
    """Whether the measured path still computed the right thing, and what was compared with what."""

    held: bool
    checked: str


@dataclass(frozen=True)
class Measured:
    """What `Benchmark.measure` returns: each number's samples, one a repetition; the guard; and the SHA-512 of each
    GPU binary the measured run loaded (`digests`); and the identity of the input dataset it read (`workload.py`), or
    "" where it read none."""

    samples: Mapping[str, Sequence[float]]
    guard: Guard
    binaries: Mapping[str, str]
    dataset: str = ""


@dataclass(frozen=True)
class Benchmark:
    question: str
    numbers: tuple[Number, ...]
    baseline: str
    guard: str
    parameters: Mapping[str, Parameter]
    measure: Callable[[str, Mapping[str, Parameter], Path], Measured]

    def __post_init__(self) -> None:
        if not 1 <= len(self.numbers) <= 2:
            raise ValueError(f"a benchmark has one or two numbers, not {len(self.numbers)}")


@dataclass(frozen=True)
class Value:
    """A number's mean over ``n`` repetitions and its 95% interval (Student's t); no interval from one."""

    name: str
    unit: str
    value: float
    low: float | None
    high: float | None
    n: int


@dataclass(frozen=True)
class Machine:
    cpu: str
    cpus: int
    gpus: tuple[str, ...]
    driver: str | None


@dataclass(frozen=True)
class Result:
    """The one record of a measurement. ``numbers`` is empty where the guard failed."""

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
        return json.dumps(asdict(self), indent=1, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Result:
        d = json.loads(text)
        return cls(**{**d, "machine": Machine(**{**d["machine"], "gpus": tuple(d["machine"]["gpus"])}),
                      "guard": Guard(**d["guard"]), "numbers": tuple(Value(**v) for v in d["numbers"])})


#: Student's t at 97.5% for 1 to 30 degrees of freedom; the normal's beyond
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def value(number: Number, samples: Sequence[float]) -> Value:
    n, mean = len(samples), statistics.fmean(samples)
    if n < 2:
        return Value(number.name, number.unit, mean, None, None, n)
    half = (T975[n - 2] if n <= len(T975) + 1 else 1.960) * statistics.stdev(samples) / math.sqrt(n)
    return Value(number.name, number.unit, mean, mean - half, mean + half, n)


def machine() -> Machine:
    """The machine as its hardware reports it."""
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown") if Path("/proc/cpuinfo").exists() else "unknown"
    gpus: tuple[str, ...] = ()
    driver = None
    if shutil.which("nvidia-smi"):
        rows = [r.split(",") for r in subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True,
            check=True).stdout.splitlines() if r.strip()]
        gpus, driver = tuple(r[0].strip() for r in rows), rows[0][1].strip() if rows else None
    return Machine(cpu, os.cpu_count() or 0, gpus, driver)


def commit() -> tuple[str, bool]:
    """The tree's commit, and whether the working tree differs from it."""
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


def run(name: str, benchmark: Benchmark, configuration: str, parameters: Mapping[str, Parameter], out: Path) -> Result:
    """``benchmark`` measured at ``configuration`` with ``parameters`` over its defaults; its `Result` is written to
    ``out``/result.json."""
    if unknown := sorted(set(parameters) - set(benchmark.parameters)):
        raise Refused(f"{name} has no parameter {', '.join(unknown)}: its parameters are {', '.join(benchmark.parameters)}")
    chosen = {**benchmark.parameters, **parameters}
    out.mkdir(parents=True, exist_ok=True)
    measured = benchmark.measure(configuration, chosen, out)
    if set(measured.samples) != {n.name for n in benchmark.numbers}:
        raise ValueError(f"{name} measured {sorted(measured.samples)}, not its numbers {[n.name for n in benchmark.numbers]}")
    held = measured.guard.held
    sha, dirty = commit()
    result = Result(name, configuration, chosen, sha, dirty, machine(), dict(measured.binaries), measured.guard,
                    tuple(value(n, measured.samples[n.name]) for n in benchmark.numbers) if held else (),
                    measured.dataset)
    (out / "result.json").write_text(result.to_json())
    return result


def registry() -> dict[str, Benchmark]:
    """Every benchmark: each directory here with a ``benchmark.py`` that binds ``BENCHMARK``."""
    return {d.name: importlib.import_module(f"{__package__}.{d.name}.benchmark").BENCHMARK
            for d in sorted(HERE.iterdir()) if (d / "benchmark.py").is_file()}


def listing(benchmarks: Mapping[str, Benchmark]) -> str:
    return "\n".join(
        f"{name}: {b.question}\n" + "".join(f"  {n.name} ({n.unit}, {n.better} is better)\n" for n in b.numbers)
        + f"  baseline: {b.baseline}\n  guard: {b.guard}\n" for name, b in benchmarks.items())


def parser(name: str, benchmark: Benchmark) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=f"verity bench {name}", description=benchmark.question)
    ap.add_argument("--configuration", required=True)
    ap.add_argument("--out", type=Path, help="where result.json goes: by default $RESEARCH_RUN_DIR/out, else a new "
                    "temporary directory")
    for key, default in benchmark.parameters.items():
        ap.add_argument("--" + key.replace("_", "-"), dest=key, type=type(default), default=default,
                        help=f"default {default}")
    return ap


def report(r: Result, out: Path) -> str:
    lines = [f"{r.benchmark} at {r.configuration}: guard {'held' if r.guard.held else 'FAILED'}: {r.guard.checked}"]
    for v in r.numbers:
        interval = f" [{v.low:.4g}, {v.high:.4g}]" if v.low is not None else " (one repetition: no interval)"
        lines.append(f"  {v.name} = {v.value:.4g}{interval} {v.unit}, n = {v.n}")
    return "\n".join([*lines, f"  {out / 'result.json'}"])


def main(argv: Sequence[str] | None = None, benchmarks: Callable[[], Mapping[str, Benchmark]] = registry) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    found = benchmarks()
    if not args or args[0] in ("-h", "--help"):
        print(listing(found), end="")
        return 0
    name = args[0].replace("-", "_")
    if name not in found:
        print(f"verity bench: no benchmark {args[0]!r}: one of {', '.join(found)}", file=sys.stderr)
        return 2
    b = found[name]
    a = parser(name, b).parse_args(args[1:])
    out = a.out or (Path(SHARED.RESEARCH_RUN_DIR) / "out" if SHARED.RESEARCH_RUN_DIR
                    else Path(tempfile.mkdtemp(prefix=f"verity-bench-{name}-")))
    try:
        r = run(name, b, a.configuration, {k: getattr(a, k) for k in b.parameters}, out)
    except Refused as e:
        print(f"verity bench {name}: refused: {e}", file=sys.stderr)
        return 2
    print(report(r, out))
    return 0 if r.guard.held else 1


if __name__ == "__main__":  # the benchmarks import this module by its package name, so run that one, not __main__
    sys.path.insert(0, str(HERE.parents[1]))
    sys.exit(importlib.import_module("benchmarks.next.bench").main())

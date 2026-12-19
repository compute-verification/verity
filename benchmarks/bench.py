"""The benchmarks' one interface: a benchmark asks one question and answers it with one or two numbers against a stock
baseline, measured only where its guard holds; `verity bench NAME --configuration C` runs one and writes its `Result`.

    verity bench                                    each benchmark: its question, numbers, baseline and guard
    verity bench NAME --configuration C [--PARAMETER V ...] [--out DIR]
                                                    one measurement; its record is DIR/result.json; exit 0 where the
                                                    guard held, 1 where it failed (no numbers), 2 where refused
"""

from __future__ import annotations

import argparse
import importlib
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from verity_config.settings import SHARED
from verity_measure.result import Guard, Parameter, Result, commit, digests, machine, record, report, value

__all__ = ["Benchmark", "Guard", "Measured", "Number", "Parameter", "Refused", "Result", "commit", "digests", "machine"]

HERE = Path(__file__).resolve().parent


class Refused(Exception):
    """A configuration or parameter the benchmark cannot measure: no record is written."""


@dataclass(frozen=True)
class Number:
    name: str
    unit: str
    better: Literal["higher", "lower"]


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
    return record(out, name, configuration, chosen, measured.guard,
                  (value(n.name, n.unit, measured.samples[n.name]) for n in benchmark.numbers), measured.binaries,
                  measured.dataset)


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
    sys.path.insert(0, str(HERE.parent))
    sys.exit(importlib.import_module("benchmarks.bench").main())

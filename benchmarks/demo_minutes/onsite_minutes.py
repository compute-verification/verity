#!/usr/bin/env python3
"""The onsite application's minutes from its first command to its verdict, read off its two runs' records: the metric
``vllm/onsite-demo-minutes`` (`benchmarks/demo_minutes/metrics.toml`). Standard library only.

    research run --cwd source -- python3 benchmarks/demo_minutes/onsite_minutes.py PROVER_RUN AUDITOR_RUN
        [--runs-dir DIR] [--main REF]

A run of record runs the application's two commands each under
``research run``: PROVER_RUN is the prover node's, AUDITOR_RUN the auditor device's, whose log (``stdout.log``) holds
the period's ``VERDICT`` line. The minutes run from PROVER_RUN's ``started_utc`` to AUDITOR_RUN's ``ended_utc``. Finding
the runs, the served commit (the prover node's run's), what is refused and what is written are `run_minutes.py`'s,
whose code this one runs with its own verdict (`verdict`). It also refuses an AUDITOR_RUN whose
log holds no ``VERDICT`` line, a line whose ``run`` is ``local`` (a `verity run` outside any research run, whose record
holds no time), and one whose ``components`` give a verdict on fewer than the goal's checks (`checks`).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
from pathlib import Path

METRIC = "vllm/onsite-demo-minutes"
HERE = Path(__file__).resolve().parent
ONSITE = HERE.parents[1] / "benchmarks" / "runs" / "onsite_full.toml"


def _reader():
    """`run_minutes.py`, loaded by its path under a name of its own, with its directory first on the path for the
    `settings` it imports."""
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location("run_minutes", HERE / "run_minutes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _reader()


def checks() -> tuple[str, ...]:
    """The goal's checks: the subprotocols the onsite application lists (its ``protocols``), the names a ``VERDICT``
    line's ``components`` give them."""
    return tuple(tomllib.loads(ONSITE.read_text())["protocols"])


def verdict(d: Path) -> str:
    """The period's verdict in run ``d``'s ``VERDICT`` lines (`verity run`'s), accept only where every line accepts;
    `Refused` where there is none, or one is outside a research run or short of the goal's checks."""
    log = d / "stdout.log"
    lines = [json.loads(x.removeprefix("VERDICT ")) for x in (log.read_text().splitlines() if log.is_file() else ())
             if x.startswith("VERDICT {")]
    if not lines:
        raise R.Refused(f"{d.name}: no verdict line in its stdout.log")
    want = checks()
    for x in lines:
        if x.get("run") == "local":
            raise R.Refused(f"{d.name}: its verdict line's run is local, a `verity run` outside any research run")
        given = {k for k, v in (x.get("components") or {}).items() if v != "absent"}
        if gone := [c for c in want if c not in given]:
            raise R.Refused(f"{d.name}: its verdict covers {len(want) - len(gone)} of the goal's {len(want)} "
                            f"checks, not {', '.join(gone)}")
    return next((x["verdict"] for x in lines if x.get("verdict") != "accept"), "accept")


def main(argv: list[str] | None = None) -> int:
    return R.main(argv, read=verdict, metric=METRIC, checker="benchmarks/demo_minutes/onsite_minutes.py", nargs=2, doc=__doc__)


if __name__ == "__main__":
    sys.exit(main())

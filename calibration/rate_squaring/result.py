"""The run's `Result` (OUT/result.json), from the records `run.sh`'s `sq` or `ifma` left in OUT: `ifma`'s fastest timing
as metrics.toml's number, `sq`'s gates as its guard with no number.

    python result.py ifma|sq OUT
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import verity_measure.result as R

METRIC = "memory-accounting/host-squaring-rate"


def cpu_model() -> str:
    lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    return next((x.split(":", 1)[1].strip() for x in lines if x.startswith("model name")), "unknown")


def record(out: Path, cpu: str) -> int:
    log, errors = out / "time.jsonl", out / "errors.txt"
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.startswith("{")] if log.is_file() else []
    gates = sorted(out.glob("gate-*.json"))
    failed = errors.read_text(encoding="utf-8").splitlines() if errors.is_file() else []
    cores = [r["threads"] for r in rows if r["set"] == "cores"]
    if rows and not cores:
        failed.append("no timing on one thread a core")
    ok = bool(rows) and not failed
    guard = R.Guard(ok, f"sq_gate.py: {len(gates)} gates, {len(rows)} timings" + "".join(f"; {x}" for x in failed))
    if not ok:
        R.record(out, "rate_squaring", cpu, {}, guard, [])
        return 5
    best = max(rows, key=lambda r: r["sq_per_s_sum"])
    r = R.record(out, "rate_squaring", cpu, {"cores": max(cores), "threads": best["threads"], "compiler": best["cc"],
                                             "vectors": best["g"], "bits": best["bits"]},
                 guard, [R.Value(METRIC, "squarings a second", best["sq_per_s_sum"])])
    print(R.report(r, out), flush=True)
    return 0


def record_sq(out: Path) -> int:
    """`sq`'s guard: held where it timed and no form failed its gate; it writes no number, so a failed gate exits 5."""
    log, errors = out / "time.jsonl", out / "errors.txt"
    rows = [x for x in log.read_text(encoding="utf-8").splitlines() if x.startswith("{")] if log.is_file() else []
    gates = sorted(out.glob("gate-*.json"))
    noted = errors.read_text(encoding="utf-8").splitlines() if errors.is_file() else []
    if not rows:
        noted.append("no timing")
    failed = not rows or any("failed its gate" in x or x.startswith("gate ") for x in noted)
    R.record(out, "rate_squaring_sq", ", ".join(dict.fromkeys(R.gpus()[0])), {},
             R.Guard(not failed, f"sq_gate.py: {len(gates)} gates, {len(rows)} timings" + "".join(f"; {x}" for x in noted)),
             [])
    return 5 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("ifma", "sq"):
        sys.exit("usage: python result.py ifma|sq OUT")
    sys.exit(record(Path(sys.argv[2]), cpu_model()) if sys.argv[1] == "ifma" else record_sq(Path(sys.argv[2])))

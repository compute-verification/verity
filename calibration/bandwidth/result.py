"""The run's `Result` (OUT/result.json), from the records a probe of `run.sh` left: `write_host`'s fastest record as
metrics.toml's number, and `chip`'s and `write_gpu`'s guard, their device program's exit status, with no number.

    python result.py write_host OUT
    python result.py chip|write_gpu OUT RC
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import verity_measure.result as R

METRIC = "memory-accounting/host-write-rate"


def cpu_model() -> str:
    lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    return next((x.split(":", 1)[1].strip() for x in lines if x.startswith("model name")), "unknown")


def record(out: Path, cpu: str) -> int:
    log = out / "write_host.jsonl"
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.startswith("{")] if log.is_file() else []
    wrong = sum(r["wrong"] for r in rows)
    ok = bool(rows) and wrong == 0
    guard = R.Guard(ok, f"write_host.c: {len(rows)} records, {wrong} wrong of {sum(r['checked'] for r in rows)} checked")
    if not ok:
        R.record(out, "bandwidth", cpu, {}, guard, [])
        return 5
    best = max(rows, key=lambda r: r["gb_per_s"])
    r = R.record(out, "bandwidth", cpu, {"cores": max(r["threads"] for r in rows), "threads": best["threads"],
                                        "kernel": best["kernel"], "set": best["label"]},
                 guard, [R.Value(METRIC, "GB a second", best["gb_per_s"])])
    print(R.report(r, out), flush=True)
    return 0


#: each device probe's checker, its records (the first the one it must leave) and what its program checks
PROBES = {"chip": ("bwchip", ("chip.json", "ur.jsonl", "build.txt", "gpu.txt", "sass.txt", "uniform.txt"),
                   "each sweep's chains and chases against the host's"),
          "write_gpu": ("bwwrite", ("write.jsonl", "build.txt", "sass.txt", "gpu.txt", "dmon.txt", "rc.txt"),
                        "every arm on one card")}


def record_probe(probe: str, out: Path, rc: int) -> int:
    """A device probe's guard: held where its program exited 0 and left its first record, with no number. It returns 0
    either way: the probe exits with its program's status, as `run.sh` passes it on."""
    checker, files, what = PROBES[probe]
    left = (out / files[0]).is_file() and (out / files[0]).stat().st_size > 0
    R.record(out, f"bandwidth_{probe}", ", ".join(dict.fromkeys(R.gpus()[0])), {},
             R.Guard(rc == 0 and left, f"{checker} exited {rc}: {what}" + ("" if left else f"; no {files[0]}")), [])
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["write_host"] and len(args) == 2:
        sys.exit(record(Path(args[1]), cpu_model()))
    if args[:1] in (["chip"], ["write_gpu"]) and len(args) == 3 and args[2].lstrip("-").isdigit():
        sys.exit(record_probe(args[0], Path(args[1]), int(args[2])))
    sys.exit("usage: python result.py write_host OUT | python result.py chip|write_gpu OUT RC")

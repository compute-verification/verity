"""Summarize a common grid of offered rates from independently rechecked sessions."""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path

from benchmarks.serving.artifacts import write_json
from benchmarks.serving.load import Limits
from benchmarks.serving.report import report

ARMS = ("plain", "record")


def bounds(points: list[dict], arm: str) -> dict:
    """Only observed, attributable outcomes constrain the interval. Never interpolate."""
    passed = [p for p in points if p[arm]["status"] == "within limits"]
    missed = [p["rate"] for p in points if p[arm]["status"] == "missed"]
    highest = max(passed, key=lambda p: p["rate"], default=None)
    low = highest["rate"] if highest else None
    high = min(missed, default=None)
    if low is None:
        status = "no pass"
    elif high is None:
        status = "no upper miss"
    elif high < low:
        status = "nonmonotonic"
    else:
        status = "bracketed"
    return {"status": status, "highest_pass_rps": low, "first_miss_rps": high,
            "median_tokens_per_s_at_highest_pass": highest[arm]["median_tokens_per_s"] if highest else None,
            "inconclusive_rps": sorted(p["rate"] for p in points if p[arm]["status"] == "inconclusive")}


def summarize(reports: Sequence[dict]) -> dict:
    """Require one common experiment, including earlier workloads that could prime the cache."""
    if len(reports) < 2:
        raise ValueError("need at least two rates")
    reference = None
    grid = {}
    for result in reports:
        load = result["offered_load"]
        checks = load["workloads"]
        if not checks or any("excluded" in row for row in checks.values()):
            raise ValueError("missing or excluded pair, inspect the individual report")
        hashes = result["series_sha256"]
        if not hashes.get("plain") or hashes["plain"] != hashes.get("record"):
            raise ValueError("missing or mismatched request series")
        provenance = result["provenance"]["plain"]
        traffic = dict(provenance["traffic"])
        rate = traffic.pop("rate")
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0 or rate in grid:
            raise ValueError("rates must be positive, finite and distinct")
        launches = {arm: result["server_launches"][arm] for arm in ARMS}
        if (not all(launches.values()) or launches["plain"].get("arguments") != provenance["engine"]
                or launches["plain"].get("environment") != {}):
            raise ValueError("unverified stock launch")
        identity = {"provenance": provenance | {"traffic": traffic}, "launches": launches,
                    "series_sha256": hashes["plain"], "limits": load["limits"], "workloads": sorted(checks)}
        if reference is not None and identity != reference:
            raise ValueError(f"rate {rate} differs in " + ", ".join(k for k in identity if identity[k] != reference[k]))
        reference = identity
        grid[rate] = checks
    workloads = {}
    for name in reference["workloads"]:
        points = [dict(rate=rate, **grid[rate][name]) for rate in sorted(grid)]
        workloads[name] = {"points": points, "bounds": {arm: bounds(points, arm) for arm in ARMS}}
    return {"scope": "observed offered requests/s against capacity-matched stock",
            "experiment": reference, "workloads": workloads}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path, nargs="+")
    parser.add_argument("--limits", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        limits = Limits(**json.loads(args.limits.read_text()))
        result = summarize([report(root, limits) for root in args.sessions])
    except (OSError, TypeError, ValueError, KeyError) as e:
        write_json(args.out, {"excluded": str(e)})
        return 1
    write_json(args.out, result)
    return 0 if all(b["status"] == "bracketed" for w in result["workloads"].values()
                    for b in w["bounds"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

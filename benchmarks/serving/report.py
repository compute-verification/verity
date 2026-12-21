"""Read a session's published phase files on CPU. Only repeated, matched warm trials yield serving estimates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from benchmarks.serving.artifacts import write_json
from benchmarks.serving.baseline import classify
from benchmarks.serving.comparison import COMPARISONS, compare, plan_issue
from benchmarks.serving.evidence import repeat_issues, replay_evidence, trials
from benchmarks.serving.load import Limits, assess
from benchmarks.serving.startup import engines

TIMES = ("startup_s", "warmup_s", "warmup_close_s", "close_s", "verify_outputs_s")


def shared_engine_digest(doc: dict) -> str | None:
    """One isolated workload at several rates on one engine. Require identical content and outputs.

    Only the arrival schedule and per-pass isolation namespace may change. The caller still checks
    pairing and replay independently. No request bodies or token IDs leave the phase reader.
    """
    p = doc.get("provenance") or {}
    traffic = p.get("traffic") or {}
    rates, seed = traffic.get("rates"), traffic.get("timing_seed")
    rows = doc.get("workloads", [])
    if (p.get("prefix_policy") != "isolated" or type(seed) is not int or "rate" in traffic
            or not isinstance(rates, list) or not rates or len(rates) != len(rows) or plan_issue(doc)
            or any(type(n) not in (int, float) or not 0 < n < math.inf for n in rates)):
        return None
    repeats: Counter[float] = Counter()
    reference = None
    wire: set[str] = set()
    for row, rate in zip(rows, rates, strict=True):
        name = row["name"]
        suffix = f"~{float(rate)}"
        timed = f"|timed:rate,rate={float(rate)},seed={seed}"
        workload = row.get("workload")
        dataset = row.get("dataset")
        if (row["engine"] != 0 or not name.endswith(suffix) or not isinstance(dataset, str)
                or not dataset.endswith(timed) or not isinstance(workload, dict)
                or type(workload.get("offered_rate")) not in (int, float) or workload["offered_rate"] != rate
                or row.get("repeat") != repeats[rate] or not row.get("outputs")):
            return None
        for k in ("requests_sha256", "warmup_sha256", "requests_content_sha256", "warmup_content_sha256"):
            if not isinstance(row.get(k), str) or not re.fullmatch("[0-9a-f]{64}", row[k]):
                return None
        wire.update((row["requests_sha256"], row["warmup_sha256"]))
        repeats[rate] += 1
        identity = [name.removesuffix(suffix), dataset.removesuffix(timed), workload | {"offered_rate": None},
                    row["requests_content_sha256"], row["warmup_content_sha256"], row["outputs"]]
        if reference is not None and identity != reference:
            return None
        reference = identity
    if len(wire) != 2 * len(rows) or len(repeats) < 2 or len(set(repeats.values())) != 1 or min(repeats.values()) < 3:
        return None
    return hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()


def series_digest(doc: dict) -> str | None:
    """Ordered requests, cache history and outputs across an arm, independent of offered rate."""
    rows = doc.get("workloads", [])
    traffic = (doc.get("provenance") or {}).get("traffic") or {}
    if "rates" in traffic:
        return shared_engine_digest(doc)
    rate, seed = traffic.get("rate"), traffic.get("timing_seed")
    if rate is None or type(rate) not in (int, float) or type(seed) is not int:
        return None
    suffix = f"|timed:rate,rate={float(rate)},seed={seed}"
    if not rows or not all(re.fullmatch("[0-9a-f]{64}", str(row.get(key))) for row in rows
                           for key in ("bodies_sha256", "warmup_bodies_sha256")):
        return None
    keys = ("name", "engine", "workload", "dataset", "repeat", "bodies_sha256", "warmup_bodies_sha256", "outputs")
    digest = hashlib.sha256()
    for row in rows:
        if not str(row.get("dataset")).endswith(suffix):
            return None
        untimed = row | {"dataset": row["dataset"].removesuffix(suffix)}
        digest.update(json.dumps([untimed.get(k) for k in keys], sort_keys=True).encode())
    return digest.hexdigest()


def report(root: Path, limits: Limits | None = None) -> dict[str, Any]:
    """A report for one session only. Startup belongs to the engine and may be repeated across its workload rows."""
    docs = {}
    for arm in ("plain", "settings", "record"):
        path = root / arm / f"{arm}.json"
        if path.is_file():
            doc = json.loads(path.read_text())
            if doc.get("arm") != arm:
                raise ValueError(f"{path} is not the {arm} arm")
            docs[arm] = doc
    groups = {arm: trials(doc) for arm, doc in docs.items()}
    drift = {}
    for arm, workloads in groups.items():
        isolated = (docs[arm].get("provenance") or {}).get("prefix_policy") == "isolated"
        drift[arm] = {name: issues for name, rows in workloads.items()
                      if (issues := repeat_issues(rows, isolated=isolated))}
    comparisons = {}
    for base, arm in COMPARISONS:
        if base not in groups or arm not in groups:
            continue
        left, right = groups[base], groups[arm]
        comparisons[f"{arm}_over_{base}"] = {
            name: compare(docs[base], docs[arm], name, left.get(name, []), right.get(name, []))
            for name in sorted(left.keys() | right.keys())}
    raw = {arm: [{k: row[k] for k in ("name", "engine", "epoch", "boundary_tokens", "pass", "reason", *TIMES, "served") if k in row}
                 for row in doc.get("workloads", [])] for arm, doc in docs.items()}
    phases: dict[str, list[dict]] = {}
    epochs: dict[str, list[dict]] = {}
    for phase in ("close", "replay"):
        path = root / phase / f"{phase}.json"
        if path.is_file():
            phases[phase] = []
            epochs[phase] = json.loads(path.read_text()).get("epochs", [])
            for epoch in epochs[phase]:
                row = {k: epoch.get(k) for k in ("epoch", "pass", "reason", "seconds", "timings")}
                for field, keys in (("aligned", ("planned", "aligned", "steps", "steps_tokens_equal")),
                                    ("padding", ("steps", "scheduled", "launched", "extra")),
                                    ("prechecked", ("accepted", "calls"))):
                    if field in epoch:
                        row[field] = {k: epoch[field].get(k) for k in keys}
                phases[phase].append(row)
    record = docs.get("record", {})
    engine = (record.get("provenance") or {}).get("engine") or {}
    epoch_issue = replay_evidence(
        record.get("workloads", []), epochs.get("close", []), epochs.get("replay", []),
        engine.get("tensor_parallel_size", 0), store=root / "record" / "store")
    issue = ". ".join(filter(None, (plan_issue(record), epoch_issue))) or None
    baseline = None
    if "plain" in docs:
        try:
            baseline = classify(docs["plain"].get("provenance") or {}, docs["plain"].get("launch"))
        except ValueError:
            baseline = "invalid stock launch"
    result = {
        "server_launches": {k: d.get("launch") for k, d in docs.items()},
        "startup": {arm: engines(root, arm, rows) for arm, rows in raw.items()},
        "baseline": baseline, "repeat_issues": drift,
        "replay_coverage": {"complete": issue is None, "reason": issue, "published_epochs_complete": epoch_issue is None},
        "scope": "serving only", "provenance": {k: d.get("provenance") for k, d in docs.items()},
        "comparisons": comparisons, "observations": raw, "other_phases": phases,
    }
    if limits is not None:
        result["series_sha256"] = {arm: series_digest(doc) for arm, doc in docs.items()}
        checks = {}
        for name, paired_result in comparisons.get("record_over_plain", {}).items():
            if "excluded" in paired_result:
                checks[name] = {"excluded": paired_result["excluded"]}
            elif issue:
                checks[name] = {"excluded": [issue]}
            elif not record["provenance"].get("window"):
                checks[name] = {"excluded": ["requires a fixed measurement window"]}
            else:
                checks[name] = {arm: assess(groups[arm][name], limits) for arm in ("plain", "record")}
        result["offered_load"] = {"limits": asdict(limits), "workloads": checks}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limits", type=Path, help="JSON with ttft_s, tpot_s, dispatch_s and optional max_chunk_gap_s")
    args = parser.parse_args()
    try:
        limits = Limits(**json.loads(args.limits.read_text())) if args.limits else None
    except (OSError, TypeError, ValueError) as e:
        parser.error(str(e))
    result = report(args.session, limits)
    write_json(args.out, result)
    if limits is not None:
        checks = result["offered_load"]["workloads"]
        passed = checks and all(check.get(arm, {}).get("status") == "within limits"
                                for check in checks.values() for arm in ("plain", "record"))
        return 0 if passed else 1
    return 0 if any("median" in row for group in result["comparisons"].values() for row in group.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

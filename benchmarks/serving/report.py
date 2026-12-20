"""Read a session's published phase files on CPU. Only repeated, matched warm trials yield serving estimates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import Any

from benchmarks.serving.artifacts import write_json
from benchmarks.serving.baseline import classify, stock
from benchmarks.serving.evidence import Unmatched, cost, paired, repeat_issues, replay_evidence, trials
from benchmarks.serving.load import Limits, assess
from benchmarks.serving.protocol import Window
from benchmarks.serving.telemetry import DIAGNOSTICS, differences

COMPARISONS = (("plain", "record"), ("plain", "settings"), ("settings", "record"))
TIMES = ("startup_s", "warmup_s", "warmup_close_s", "close_s", "verify_outputs_s")


def plan_issue(doc: dict) -> str | None:
    """A matching prefix of two interrupted phases is not a completed experiment."""
    plan = (doc.get("provenance") or {}).get("workload_plan")
    if not isinstance(plan, list) or not plan or any(
            not isinstance(group, list) or not group or any(not isinstance(name, str) or not name for name in group)
            for group in plan):
        return "missing or invalid workload plan"
    expected = [(engine, name) for engine, group in enumerate(plan) for name in group]
    actual = [(row.get("engine"), row.get("name")) for row in doc.get("workloads", [])]
    if actual != expected or any(type(engine) is not int for engine, _ in actual):
        return f"workload plan mismatch ({len(actual)} rows, expected {len(expected)} in engine order)"
    return None


def engine_history(doc: dict, name: str) -> list[tuple]:
    """Earlier workloads on the same server may populate its prefix cache or compile new shapes."""
    history: dict[int, list] = {}
    result = []
    for row in doc["workloads"]:
        previous = history.setdefault(row.get("engine", 0), [])
        if row["name"] == name:
            result.append(tuple(previous))
        previous.append(tuple(row.get(k) for k in ("name", "dataset", "pass", "requests_sha256", "warmup_sha256")))
    return result


def stream_cost(base: dict, arm: dict) -> dict[str, float]:
    """Compare like populations. A burst in the first chunk can have zero observed decode time."""
    if base.get("tpot_requests") != arm.get("tpot_requests"):
        raise Unmatched("different decode populations")
    count = base.get("tpot_requests")
    keys = ("ttft_p95_s", "tpot_p95_s") if count else ("ttft_p95_s",)
    for row in (base, arm):
        if type(count) is not int or not 0 <= count <= row["requests"]:
            raise Unmatched("invalid decode population")
        if count > row["output_tokens"] - row["requests"] or (count == 0 and row["output_tokens"] != row["requests"]):
            raise Unmatched("decode population inconsistent with output count")
        if any(type(row.get(k)) not in (float, int) or not 0 <= row[k] <= row["wall_s"] for k in keys):
            raise Unmatched("missing or invalid streaming times")
    result = {}
    for key in keys:
        name = key.removesuffix("_s")
        result[name + "_delta_s"] = arm[key] - base[key]
        if base[key] > 0:
            result[name + "_ratio"] = arm[key] / base[key]
    return result


def window_cost(base: dict, arm: dict, window: Window) -> dict[str, float]:
    """Only compare matching arrival cohorts. Delivery includes tokens from earlier arrivals."""
    cohorts = []
    for row in (base, arm):
        w = {k.removeprefix("window_"): v for k, v in row.items() if k.startswith("window_")}
        counts = ("arrivals", "completed", "tokens", "outstanding_start", "outstanding_end", "cohort_tokens")
        if any(type(w.get(k)) is not int or w[k] < 0 for k in counts):
            raise Unmatched("missing or invalid window counters")
        if not (0 < w["arrivals"] <= row["requests"] and w["tokens"] <= row["output_tokens"]
                and w["arrivals"] <= w["cohort_tokens"] <= row["output_tokens"]
                and w["outstanding_start"] + w["arrivals"] <= row["requests"]
                and w["outstanding_start"] + w["arrivals"] - w["completed"] == w["outstanding_end"]):
            raise Unmatched("inconsistent window counters")
        if (window.end > row["last_arrival_s"] or type(w.get("tokens_per_s")) not in (float, int)
                or not math.isclose(w["tokens_per_s"] * (window.end - window.start), w["tokens"])):
            raise Unmatched("inconsistent window delivery rate")
        if any(k in w for k in ("dispatched", "waiting_start", "waiting_end")):
            if (any(type(w.get(k)) is not int or w[k] < 0 for k in ("dispatched", "waiting_start", "waiting_end"))
                    or w["waiting_start"] > w["outstanding_start"] or w["waiting_end"] > w["outstanding_end"]
                    or w["waiting_start"] + w["arrivals"] - w["dispatched"] != w["waiting_end"]):
                raise Unmatched("inconsistent client queue counters")
        cohorts.append(dict(w, requests=w["arrivals"], output_tokens=w["cohort_tokens"], wall_s=row["wall_s"]))
    left, right = cohorts
    if any(left[k] != right[k] for k in ("requests", "output_tokens")):
        raise Unmatched("different scheduled arrival cohorts")
    result = {"window_" + k: v for k, v in stream_cost(left, right).items()}
    result.update({"window_" + k: v for k, v in differences(left, right).items()})
    if left["tokens"]:
        result["window_delivery_ratio"] = right["tokens"] / left["tokens"]
    return result


def compare(base: dict, arm: dict, name: str, left: list[dict], right: list[dict]) -> dict[str, Any]:
    """Keep all repeats together. One unmatched or failed repeat disqualifies the estimate for that pair."""
    issues = [f"{doc['arm']} {issue}" for doc in (base, arm) if (issue := plan_issue(doc))]
    for doc, rows in ((base, left), (arm, right)):
        isolated = (doc.get("provenance") or {}).get("prefix_policy") == "isolated"
        issues.extend(f"{doc['arm']} {issue}" for issue in repeat_issues(rows, isolated=isolated))
    p = base.get("provenance") or {}
    if base.get("arm") == "plain":
        try:
            classify(p, base.get("launch"))
        except ValueError as e:
            issues.append(str(e))
    if "server_metrics" in p:
        mode = p["server_metrics"]
        if not isinstance(mode, str) or mode not in DIAGNOSTICS or any(
                (doc.get("launch") or {}).get("diagnostics") != DIAGNOSTICS[mode] for doc in (base, arm)):
            issues.append("server diagnostics differ from declared mode")
    if "stock_scheduler" in p:
        for doc in (base, arm):
            if doc.get("arm") in ("settings", "record"):
                arguments = (doc.get("launch") or {}).get("arguments")
                if not isinstance(arguments, dict) or stock(arguments) != p.get("engine"):
                    issues.append(f"{doc['arm']} launch differs from configured engine")
    if not p or p != arm.get("provenance") or p.get("dirty") is not False:
        issues.append("missing, dirty or different provenance")
    if not all(p.get(key) for key in ("commit", "configuration", "engine")) or "seed" not in p:
        issues.append("incomplete run identity")
    if engine_history(base, name) != engine_history(arm, name):
        issues.append("different engine history")
    inventory = p.get("inventory") or {}
    if not inventory.get("devices") or not inventory.get("driver"):
        issues.append("GPU inventory or driver unavailable")
    if not all(p.get(k) for k in ("installed", "layers", "config_sha512", "checkpoint_source")):
        issues.append("missing build or checkpoint identity")
    if p.get("warmup") is not True:
        issues.append("warmup unconfirmed")
    if len(left) != len(right) or len(left) < 2:
        issues.append("need equal numbers of repeats and at least two per arm")
    paced = bool(p.get("traffic", {}).get("rate"))
    samples = []
    for i, (a, b) in enumerate(zip(left, right)):
        label = f"{name} trial {i}"
        if not all(re.fullmatch("[0-9a-f]{64}", str(r.get(k))) for r in (a, b)
                   for k in ("requests_sha256", "warmup_sha256")):
            issues.append(f"{label} missing request digest")
        if a.get("repeat") != i or b.get("repeat") != i:
            issues.append(f"{label} missing, duplicate or reordered repeat")
        if not all(r.get("pass") is True and r.get("served") for r in (a, b)):
            issues.append(f"{label} missing or failed pass")
            continue
        if not all(isinstance(r.get("warmup_s"), (float, int)) and r["warmup_s"] >= 0 for r in (a, b)):
            issues.append(f"{label} missing warmup timing")
        if (not a.get("dataset") or a["dataset"] != left[0].get("dataset") or not a.get("workload")
                or a["workload"] != b.get("workload") or a["workload"] != left[0].get("workload")):
            issues.append(f"{label} missing or different workload")
            continue
        try:
            mismatch = paired(a, b, label)
        except Unmatched as e:
            issues.append(str(e))
            continue
        if mismatch is not None:
            issues.append(f"{label} different token IDs at request {mismatch}")
            continue
        keys = ("tokens_per_s", "output_tokens", "wall_s", "latency_p50_s", "latency_p90_s")
        if not all(isinstance(r["served"].get(k), (float, int)) and math.isfinite(r["served"][k])
                   and r["served"][k] > 0 for r in (a, b) for k in keys):
            issues.append(f"{label} invalid measurements")
            continue
        if any(not math.isclose(r["served"]["tokens_per_s"] * r["served"]["wall_s"], r["served"]["output_tokens"])
               for r in (a, b)):
            issues.append(f"{label} inconsistent throughput")
            continue
        sample = cost(a["served"], b["served"])
        try:
            sample.update(differences(a["served"], b["served"]))
        except ValueError as e:
            issues.append(f"{label} {e}")
            continue
        if p.get("response_mode") == "stream":
            try:
                sample.update(stream_cost(a["served"], b["served"]))
            except Unmatched as e:
                issues.append(f"{label} {e}")
                continue
        if paced:
            times = ("last_arrival_s", "dispatch_lag_p90_s", "dispatch_lag_max_s", "http_p90_s")
            if not all(isinstance(r["served"].get(k), (float, int)) and
                       0 <= r["served"][k] <= r["served"]["wall_s"] for r in (a, b) for k in times):
                issues.append(f"{label} invalid paced timings")
                continue
            if a["served"]["last_arrival_s"] != b["served"]["last_arrival_s"]:
                issues.append(f"{label} different arrival schedule")
                continue
            # Idle time imposed by the arrival process is not serving work.
            del sample["extra_percent"]
            sample["delivered_throughput_ratio"] = sample.pop("throughput_ratio")
        if "window" in p:
            if not paced or p.get("response_mode") != "stream":
                issues.append(f"{label} window requires scheduled streaming")
                continue
            try:
                window = Window(**p["window"])
                sample.update(window_cost(a["served"], b["served"], window))
            except (TypeError, ValueError) as e:
                issues.append(f"{label} {e}")
                continue
        samples.append(sample)
    if issues:
        return {"excluded": issues}
    common = set.intersection(*(set(sample) for sample in samples))
    return {"pairs": len(samples), "median": {k: median(s[k] for s in samples) for k in sorted(common)},
            "samples": samples}


def series_digest(doc: dict) -> str | None:
    """Ordered requests, cache history and outputs across an arm, independent of offered rate."""
    rows = doc.get("workloads", [])
    traffic = (doc.get("provenance") or {}).get("traffic") or {}
    rate, seed = traffic.get("rate"), traffic.get("timing_seed")
    if type(rate) not in (int, float) or type(seed) is not int:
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
    phases, epochs = {}, {}
    for phase in ("close", "replay"):
        path = root / phase / f"{phase}.json"
        if path.is_file():
            phases[phase] = []
            epochs[phase] = json.loads(path.read_text()).get("epochs", [])
            for epoch in epochs[phase]:
                row = {k: epoch.get(k) for k in ("epoch", "pass", "reason", "seconds", "timings")}
                for field, keys in (("aligned", ("planned", "aligned", "steps", "steps_tokens_equal")),
                                    ("prechecked", ("accepted", "calls"))):
                    if field in epoch:
                        row[field] = {k: epoch[field].get(k) for k in keys}
                phases[phase].append(row)
    record = docs.get("record", {})
    engine = (record.get("provenance") or {}).get("engine") or {}
    epoch_issue = replay_evidence(
        record.get("workloads", []), epochs.get("close", []), epochs.get("replay", []),
        engine.get("tensor_parallel_size"), store=root / "record" / "store")
    issue = ". ".join(filter(None, (plan_issue(record), epoch_issue))) or None
    baseline = None
    if "plain" in docs:
        try:
            baseline = classify(docs["plain"].get("provenance") or {}, docs["plain"].get("launch"))
        except ValueError:
            baseline = "invalid stock launch"
    result = {
        "server_launches": {k: d.get("launch") for k, d in docs.items()},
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
    parser.add_argument("--limits", type=Path, help="JSON with ttft_s, tpot_s and dispatch_s for a single load")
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

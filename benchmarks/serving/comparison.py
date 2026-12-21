"""Eligibility and paired measurements shared by session figures and offline reports."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from statistics import median
from typing import TYPE_CHECKING, Any

from benchmarks.serving.baseline import classify, stock
from benchmarks.serving.evidence import Unmatched, cost, has_request_digests, paired, repeat_audit, repeat_issues, trials
from benchmarks.serving.protocol import Window
from benchmarks.serving.telemetry import DIAGNOSTICS, differences

# Pair order and compact result keys are shared by live figures and offline reports.
COMPARISONS = {("plain", "record"): "recording", ("plain", "settings"): "settings",
               ("settings", "record"): "record_over_settings"}


if TYPE_CHECKING:
    from benchmarks.serving.traffic import Workload


def plan_issue(doc: Mapping[str, Any]) -> str | None:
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


def stock_stability(doc: dict, expected: Sequence[Workload], *, prefix_policy: str, scheduler: str) -> str | None:
    """Check exact timed repeats before scratch cleanup. No timing comparison or cross-arm claim."""
    from benchmarks.serving.traffic import engine_groups, passes
    from benchmarks.workload import SPELLED

    p = doc.get("provenance") or {}
    groups = engine_groups(expected)
    if (not groups or doc.get("arm") != "plain" or p.get("warmup") is not True
            or p.get("prefix_policy") != prefix_policy or p.get("stock_scheduler") != scheduler
            or p.get("workload_plan") != [[w.name for w in group] for group in groups.values()] or plan_issue(doc)):
        return "invalid-stock-plan"
    try:
        classify(p, doc.get("launch"))
    except ValueError:
        return "invalid-stock-launch"
    wire: set[str] = set()
    order = (entry for group in groups.values() for entry in passes(group))
    for row, (w, repeat) in zip(doc["workloads"], order, strict=True):
        served = row.get("served") or {}
        if (type(row.get("repeat")) is not int or row["repeat"] != repeat or row.get("workload") != w._asdict()
                or not row.get("dataset") or not has_request_digests(row) or not _finite(row.get("warmup_s"))
                or row["warmup_s"] < 0 or not isinstance(row.get("outputs"), list)
                or not isinstance(served, dict) or not valid_measurements(served)):
            return "invalid-stock-evidence"
        shape = SPELLED.fullmatch(w.dataset)
        if shape and (served["requests"] != int(shape[1]) or
                      (not shape[5] and served["output_tokens"] != int(shape[1]) * int(shape[4]))):
            return "invalid-stock-evidence"
        wire.update((row["requests_sha256"], row["warmup_sha256"]))
    isolated = prefix_policy == "isolated"
    if isolated and len(wire) != 2 * len(expected):
        return "reused-stock-digest"
    changed: set[int] = set()
    groups_by_name = trials(doc)
    for index, rows in enumerate(groups_by_name.values(), 1):
        audit = repeat_audit(rows, isolated=isolated)
        if len(rows) < 2 or not audit.comparable:
            return "invalid-stock-repeats"
        if audit.token_changes:
            changed.add(index)
    try:
        loads = _stock_load_changes(list(groups_by_name.values()), changed) if isolated else []
    except Unmatched:
        return "invalid-stock-input"
    reasons = []
    if changed:
        reasons.append("drift-" + "-".join(map(str, sorted(changed))))
    reasons.extend(f"load-{single}-{batch}" for single, batch in loads)
    if not reasons:
        return None
    code = "stock-" + "-".join(reasons)
    return code if len(code) <= 40 else "stock-multiple-failures"


def _stock_load_changes(conditions: Sequence[Sequence[dict]], unstable: set[int]) -> list[tuple[int, int]]:
    """Check shared first requests across isolated, unpaced synthetic trials on one engine."""
    from benchmarks.workload import SPELLED

    singles = {}
    concurrent = []
    for index, rows in enumerate(conditions, 1):
        row = rows[0]
        workload = row["workload"]
        shape = SPELLED.fullmatch(workload["dataset"])
        if not shape or shape[3] or shape[5] or workload["offered_rate"] or "last_arrival_s" in row["served"]:
            continue
        key = row["engine"], workload["prompt_profile"], shape[2], shape[4]
        digest = row.get("first_request_sha256")
        if (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                or any(r.get("first_request_sha256") != digest for r in rows)):
            raise Unmatched("invalid first request fingerprint")
        if shape[1] == "1":
            if digest != row["requests_before_isolation_sha256"]:
                raise Unmatched("invalid first request fingerprint")
            singles[key] = index, digest, row["outputs"][0]
        elif workload["concurrency"] > 1:
            concurrent.append((key, index, digest, row["outputs"][0]))
    changes = []
    for key, index, digest, output in concurrent:
        if key in singles:
            single, reference, expected = singles[key]
            if digest != reference:
                raise Unmatched("invalid first request fingerprint")
            if single not in unstable and index not in unstable and output != expected:
                changes.append((single, index))
    return changes


def pairing_failure(reference: Sequence[dict], record: Sequence[dict], *, isolated: bool, base: str = "plain") -> str | None:
    """Classify observed mismatches after a failed comparison. Never infer success from silence."""
    reference_trials = trials({"workloads": reference})
    recordings = trials({"workloads": record})
    if not reference_trials or reference_trials.keys() != recordings.keys():
        return "incomplete-pairs"
    for name, left in reference_trials.items():
        right = recordings[name]
        if len(left) != len(right) or len(left) < 2:
            return "incomplete-pairs"
        for arm, rows in (("stock" if base == "plain" else base, left), ("record", right)):
            if not all(map(has_request_digests, rows)):
                return "missing-request-digest"
            if repeat_issues(rows, isolated=isolated):
                return f"{arm}-repeat-failed"
        for a, b in zip(left, right, strict=True):
            try:
                if paired(a, b, name) is not None:
                    return "different-output-ids"
            except Unmatched:
                return "unmatched-trials"
    return None


def _shape_pattern(arms: Sequence[Sequence[dict]], *, isolated: bool) -> str:
    """Stock, pinned settings and recording, in order. Only attribute output drift on comparable inputs."""
    if len(arms[0]) < 2:
        return "short"
    if not all(has_request_digests(row) for rows in arms for row in rows):
        return "missing"
    audits = [repeat_audit(rows, isolated=isolated) for rows in arms]
    if not all(a.comparable for a in audits):
        return "invalid"
    try:
        for stock_row, settings_row, record_row in zip(*arms, strict=True):
            if not stock_row.get("workload") == settings_row.get("workload") == record_row.get("workload"):
                return "unpaired"
            paired(stock_row, settings_row, "stock and settings")
            paired(stock_row, record_row, "stock and recording")
    except Unmatched:
        return "unpaired"
    changed = "".join(tag for tag, audit in zip("spr", audits, strict=True) if audit.token_changes)
    if changed:
        return "drift" + changed
    stock_ids, pins_ids, record_ids = (rows[0]["outputs"] for rows in arms)
    if stock_ids == pins_ids:
        return "same" if stock_ids == record_ids else "record"
    if pins_ids == record_ids:
        return "pins"
    return "revert" if stock_ids == record_ids else "both"


def output_pattern(plain: Sequence[dict], settings: Sequence[dict], record: Sequence[dict], *,
                   isolated: bool) -> str | None:
    """Describe failed three-arm runs in first workload order. No code qualifies a performance estimate."""
    order = [r["name"] for r in plain]
    if not order or any([r["name"] for r in rows] != order for rows in (settings, record)):
        return None
    groups = [trials({"workloads": rows}) for rows in (plain, settings, record)]
    labels = [_shape_pattern([g[name] for g in groups], isolated=isolated) for name in groups[0]]
    code = "ids-" + "-".join(labels)
    return code if len(code) <= 40 else None


def engine_history(doc: Mapping[str, Any], name: str) -> list[tuple]:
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


def _finite(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def valid_measurements(served: Mapping[str, Any]) -> bool:
    if any(type(served.get(k)) is not int or served[k] <= 0 for k in ("requests", "output_tokens")):
        return False
    times = ("wall_s", "latency_p50_s", "latency_p90_s")
    return (all(_finite(served.get(k)) and served[k] > 0 for k in (*times, "tokens_per_s"))
            and served["latency_p50_s"] <= served["latency_p90_s"] <= served["wall_s"])


def trial_cost(base: dict, arm: dict, provenance: Mapping[str, Any]) -> dict[str, float]:
    """Compare measurements after the caller has matched the inputs and token IDs."""
    rows = base, arm
    if not all(map(valid_measurements, rows)):
        raise Unmatched("invalid measurements")
    if any(not math.isclose(r["tokens_per_s"] * r["wall_s"], r["output_tokens"]) for r in rows):
        raise Unmatched("inconsistent throughput")
    sample = cost(base, arm)
    sample.update(differences(base, arm))
    streaming = provenance.get("response_mode") == "stream"
    if streaming:
        sample.update(stream_cost(base, arm))
    traffic = provenance.get("traffic", {})
    paced = bool(traffic.get("rate") or traffic.get("rates"))
    if paced:
        times = ("last_arrival_s", "dispatch_lag_p90_s", "dispatch_lag_max_s", "http_p90_s")
        if not all(_finite(r.get(k)) and 0 <= r[k] <= r["wall_s"] for r in rows for k in times):
            raise Unmatched("invalid paced timings")
        if base["last_arrival_s"] != arm["last_arrival_s"]:
            raise Unmatched("different arrival schedule")
        # Idle time imposed by the arrival process is not serving work.
        del sample["extra_percent"]
        sample["delivered_throughput_ratio"] = sample.pop("throughput_ratio")
    elif any("last_arrival_s" in row for row in rows):
        raise Unmatched("scheduled arrivals without a declared rate")
    if "window" in provenance:
        if not paced or not streaming:
            raise Unmatched("window requires scheduled streaming")
        sample.update(window_cost(base, arm, Window(**provenance["window"])))
    return sample


def medians(samples: list[dict[str, float]]) -> dict[str, float]:
    """Report a metric only when every pair has a defined value."""
    common = set.intersection(*(set(sample) for sample in samples))
    return {k: median(s[k] for s in samples) for k in sorted(common)}


def compare(base: Mapping[str, Any], arm: Mapping[str, Any], name: str,
            left: list[dict], right: list[dict]) -> dict[str, Any]:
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
    recorder_pair = base.get("arm") == "settings" and arm.get("arm") == "record"
    if recorder_pair:
        launch = base.get("launch")
        if (not isinstance(launch, dict) or not isinstance(launch.get("environment"), dict)
                or launch != arm.get("launch")):
            issues.append("missing or different settings and recording launch parameters")
    if "server_metrics" in p:
        mode = p["server_metrics"]
        if not isinstance(mode, str) or mode not in DIAGNOSTICS or any(
                (doc.get("launch") or {}).get("diagnostics") != DIAGNOSTICS[mode] for doc in (base, arm)):
            issues.append("server diagnostics differ from declared mode")
    if recorder_pair or "stock_scheduler" in p:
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
    samples = []
    for i, (a, b) in enumerate(zip(left, right)):
        label = f"{name} trial {i}"
        if not all(map(has_request_digests, (a, b))):
            issues.append(f"{label} missing request digest")
        if any(type(r.get("repeat")) is not int or r["repeat"] != i for r in (a, b)):
            issues.append(f"{label} missing, duplicate or reordered repeat")
        if not all(r.get("pass") is True and r.get("served") for r in (a, b)):
            issues.append(f"{label} missing or failed pass")
            continue
        if not all(_finite(r.get("warmup_s")) and r["warmup_s"] >= 0 for r in (a, b)):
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
        try:
            samples.append(trial_cost(a["served"], b["served"], p))
        except (TypeError, ValueError) as e:
            issues.append(f"{label} {e}")
    if issues:
        return {"excluded": issues}
    return {"pairs": len(samples), "median": medians(samples), "samples": samples}

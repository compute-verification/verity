"""Shared trial pairing and replay checks for live guards and archived reports."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

from benchmarks.serving import emissions


class Unmatched(ValueError):
    """The two arms' files are not of one run's settings and requests, so no figure sets one against the other."""


def trials(doc: Mapping[str, Any] | None, key: str = "workloads") -> dict[str, list[dict[str, Any]]]:
    """A phase's rows by workload, each workload's repeats in the order served."""
    out: dict[str, list[dict[str, Any]]] = {}
    for r in (doc or {}).get(key, ()):
        out.setdefault(r["name"], []).append(r)
    return out


def has_request_digests(row: Mapping[str, Any]) -> bool:
    """Missing fingerprints on both arms cannot establish request equality."""
    return all(isinstance(row.get(k), str) and re.fullmatch("[0-9a-f]{64}", row[k])
               for k in ("requests_sha256", "warmup_sha256"))


_BEFORE_ISOLATION = ("requests_before_isolation_sha256", "warmup_before_isolation_sha256")


def paired(plain: Mapping[str, Any], other: Mapping[str, Any], what: str) -> int | None:
    """The first request whose output differs between two served rows of one trial, None where none does. `Unmatched`
    where the rows served other requests or another number of output tokens: ``what`` names them."""
    apart = [k for k in ("dataset", "requests_sha256", "warmup_sha256", *_BEFORE_ISOLATION)
              if plain.get(k) != other.get(k)]
    if apart:
        raise Unmatched(f"{what} differ in {', '.join(apart)}")
    return _output_mismatch(plain, other, what)


def _output_mismatch(plain: Mapping[str, Any], other: Mapping[str, Any], what: str) -> int | None:
    """Compare ordered token vectors even when isolated repeats use different salts."""
    if plain["served"]["output_tokens"] != other["served"]["output_tokens"]:
        raise Unmatched(f"{what} differ in output_tokens")
    for row in (plain, other):
        outputs = row.get("outputs")
        if (not outputs or len(outputs) != row["served"]["requests"] or
                any(not isinstance(x, str) or not re.fullmatch(r"tokens:[0-9a-f]{64}", x) for x in outputs)):
            raise Unmatched(f"{what} lack per-request token evidence")
    if len(plain["outputs"]) != len(other["outputs"]):
        raise Unmatched(f"{what} differ in request count")
    return next((k for k, (a, b) in enumerate(zip(plain["outputs"], other["outputs"], strict=True))
                 if a != b), None)


class RepeatAudit(NamedTuple):
    issues: list[str]
    token_changes: int

    @property
    def comparable(self) -> bool:
        """Every issue, if any, is a change in observed token IDs on otherwise matched repeats."""
        return len(self.issues) == self.token_changes


def repeat_issues(rows: Sequence[Mapping[str, Any]], *, isolated: bool) -> list[str]:
    """Strict comparison rejects every issue, including a single output change."""
    return repeat_audit(rows, isolated=isolated).issues


def repeat_audit(rows: Sequence[Mapping[str, Any]], *, isolated: bool) -> RepeatAudit:
    """Diagnose within-arm drift, including archives that predate request fingerprints.

    Isolated trials salt cache keys per repeat. Their wire hashes can change, but the
    protocol still fixes prompt order and expects the same generated token IDs.
    """
    issues: list[str] = []
    changes = 0
    if len(rows) < 2:
        return RepeatAudit(issues, changes)
    first = rows[0]
    if isolated:
        if any(not isinstance(r.get(k), str) or not re.fullmatch("[0-9a-f]{64}", r[k])
               for r in rows for k in _BEFORE_ISOLATION):
            issues.append("missing request digest before isolation")
        elif any(r[k] != first[k] for r in rows for k in _BEFORE_ISOLATION):
            issues.append("changed timed or warmup requests before isolation")
        if all(map(has_request_digests, rows)):
            wire = {r[k] for r in rows for k in ("requests_sha256", "warmup_sha256")}
            if len(wire) != 2 * len(rows):
                issues.append("reused isolated request digest")
    for i, row in enumerate(rows[1:], 1):
        if not all(r.get("pass") is True and r.get("served") for r in (first, row)):
            issues.append(f"repeat {i} or reference failed")
            continue
        if not isolated and any(row.get(k) != first.get(k) for k in ("requests_sha256", "warmup_sha256")):
            issues.append(f"repeat {i} changed timed or warmup requests")
        if first.get("dataset") != row.get("dataset") or first.get("workload") != row.get("workload"):
            issues.append(f"repeat {i} changed workload")
            continue
        try:
            mismatch = _output_mismatch(first, row, f"repeat 0 and {i}")
        except Unmatched as e:
            issues.append(str(e))
        else:
            if mismatch is not None:
                changes += 1
                issues.append(f"repeat {i} changed token IDs at request {mismatch}")
    return RepeatAudit(issues, changes)


def cost(plain: Mapping[str, float], recorded: Mapping[str, float]) -> dict[str, float]:
    """The recording arm over the plain one: its throughput and latencies as ratios, and the extra serving time a
    token in percent."""
    return {"throughput_ratio": recorded["tokens_per_s"] / plain["tokens_per_s"],
            "latency_p50_ratio": recorded["latency_p50_s"] / plain["latency_p50_s"],
            "latency_p90_ratio": recorded["latency_p90_s"] / plain["latency_p90_s"],
            "extra_percent": 100.0 * (plain["tokens_per_s"] / recorded["tokens_per_s"] - 1.0)}


def unshown(rows: Sequence[Any], world: int) -> str | None:
    """What ``rows`` (`verity_vllm.adapter.Aligned`) leave unshown of a replay on ``world`` ranks, None where every
    step has each rank's row and each row a planned launch."""
    if not rows:
        return "the replay aligned no step"
    by: dict[tuple[int, int], set[int]] = {}
    launches: dict[tuple[int, int], int] = {}
    for r in rows:
        ranks = by.setdefault((r.replay_block, r.step), set())
        if not 0 <= r.rank < world or r.rank in ranks:
            return f"block {r.replay_block} step {r.step} unexpected or repeated rank {r.rank}"
        ranks.add(r.rank)
        if r.aligned != r.planned:
            return f"block {r.replay_block} step {r.step} rank {r.rank} aligned {r.aligned} of {r.planned}"
        if r.planned < 1:
            return f"block {r.replay_block} step {r.step} rank {r.rank} planned no launch"
        # The compiler rejects rank-dependent launch counts within a step.
        if launches.setdefault((r.replay_block, r.step), r.planned) != r.planned:
            return f"block {r.replay_block} step {r.step} planned launch count differs across ranks"
    for (block, step), ranks in by.items():
        if missing := sorted(set(range(world)) - ranks):
            return f"block {block} step {step} has no row of ranks {missing}"
    if {r.rank for r in rows if r.served_tokens > 0} != set(range(world)):
        return "the replay checked no emitted tokens on one or more ranks"
    return None


def replay_gap(rows: Sequence[Any], world: int, plan: Any, *, resume_every: int | None = None) -> str | None:
    """Check live or archived rows against every step of the independent close plan."""
    if issue := unshown(rows, world):
        return issue
    steps = {r.step for r in rows}
    if steps != set(range(len(steps))) or len(rows) != world * len(steps):
        return "missing or repeated step"
    if not isinstance(plan, list) or len(plan) != len(steps):
        return "missing close plan or different number of planned steps"
    for step, expected in enumerate(plan):
        if (not isinstance(expected, dict) or type(expected.get("step")) is not int or expected["step"] != step
                or type(expected.get("replay_block")) is not int or not isinstance(expected.get("by_rank"), list)
                or len(expected["by_rank"]) != world or any(type(n) is not int or n < 1 for n in expected["by_rank"])):
            return f"invalid close plan for step {step}"
        if resume_every is not None and expected["replay_block"] != step // resume_every:
            return f"unexpected replay block for step {step}"
    counts: dict[int, int] = {}
    for r in rows:
        expected = plan[r.step]
        if r.replay_block != expected["replay_block"] or r.planned != expected["by_rank"][r.rank]:
            return f"step {r.step} rank {r.rank} differs from close plan"
        if counts.setdefault(r.step, r.served_tokens) != r.served_tokens:
            return "emitted token count differs across ranks"
    return None


class ReplayTotals(NamedTuple):
    planned: int
    aligned: int
    steps: int
    equal: int


def replay_totals(figure: Any) -> ReplayTotals | None:
    """Read published counts without numeric coercions such as True == 1."""
    if not isinstance(figure, Mapping):
        return None
    values: list[int] = []
    for key in ("planned", "aligned", "steps", "steps_tokens_equal"):
        n = figure.get(key)
        if type(n) is not int or n < 0:
            return None
        values.append(n)
    return ReplayTotals(*values)


def replay_evidence(records: Sequence[Mapping[str, Any]], closed: Sequence[Mapping[str, Any]],
                    replays: Sequence[Mapping[str, Any]], world: int, *, store: Path | None = None,
                    resume_every: int | None = None) -> str | None:
    """Recheck published rows against the measured epochs, rank count and HTTP output totals.

    The replay checks IDs against recorded emissions. This audit checks coverage
    independently of aggregate pass flags. Pass the store to check HTTP outputs against
    emitted sequences as well. Without it the result covers rank rows and counts only.
    With resume_every, require the exact block schedule and each measured completion
    to span a boundary. Circuit precheck is a separate result.
    """
    if type(world) is not int or world < 1:
        return "missing tensor parallel size"
    if resume_every is not None and (type(resume_every) is not int or resume_every < 1 or store is None):
        return "resume audit needs a positive step interval and the recording store"
    epochs = [r.get("epoch") for r in records]
    if not epochs or any(type(n) is not int or n < 0 for n in epochs) or len(set(epochs)) != len(epochs):
        return "missing or duplicate measured epoch"
    if any(any(type(r.get("epoch")) is not int for r in rows) or [r.get("epoch") for r in rows] != epochs
           for rows in (closed, replays)):
        return "closed or replayed epochs differ from measured epochs"
    for record, close, replay in zip(records, closed, replays, strict=True):
        label = f"epoch {record['epoch']}"
        if any(r.get("pass") is not True for r in (record, close, replay)) or replay.get("plans_only"):
            return f"{label} needs successful recording, close and replay"
        total = (record.get("served") or {}).get("output_tokens")
        if type(total) is not int or total < 1:
            return f"{label} missing measured output count"
        figure = replay.get("aligned") or {}
        if (not isinstance(figure, Mapping) or figure.get("incomplete", False) is not False
                or figure.get("first_divergence") is not None or not isinstance(figure.get("rows"), list)):
            return f"{label} invalid alignment evidence"
        rows = []
        for item in figure["rows"]:
            if (not isinstance(item, Mapping) or any(type(item.get(k)) is not int or item[k] < 0
                    for k in ("replay_block", "step", "rank", "planned", "aligned", "served_tokens"))
                    or item.get("tokens") is not True or item.get("reason") is not None
                    or item.get("token_reason") is not None or item.get("divergence_kind") is not None):
                return f"{label} missing or failed rank evidence"
            rows.append(SimpleNamespace(**item))
        if issue := replay_gap(rows, world, close.get("launch_plan"), resume_every=resume_every):
            return f"{label} {issue}"
        counts = {r.step: r.served_tokens for r in rows}
        controls = record.get("boundary_tokens", 0)
        if type(controls) is not int or controls < 0 or any(counts.get(i) != 1 for i in range(controls)):
            return f"{label} invalid boundary token evidence"
        if sum(counts.values()) != total + controls:
            return f"{label} emitted token count differs from serving"
        if store is not None:
            try:
                directory = store / str(record["epoch"])
                with (directory / "advice").open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                if close.get("advice_sha256") != digest or replay.get("advice_sha256") != digest:
                    return f"{label} close or replay does not match posted advice"
                emissions.verify(directory, record, counts, resume_every=resume_every)
            except (OSError, ValueError) as e:
                return f"{label} {e}"
        launches = sum(r.planned for r in rows)
        if replay_totals(figure) != ReplayTotals(launches, launches, len(counts), len(counts)):
            return f"{label} aggregate differs from rank evidence"
    return None

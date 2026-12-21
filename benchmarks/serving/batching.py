"""Measure scheduled MTP verification width from closed advice, outside serving."""
from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.serving.traffic import Workload


def padding(positions: Iterable[tuple[int, int]]) -> dict[str, Any]:
    """Summarize a closed schedule without request identifiers or individual step timings."""
    steps = scheduled = launched = 0
    padded: Counter[tuple[int, int]] = Counter()
    for active, width in positions:
        steps += 1
        scheduled += active
        launched += width
        if width > active:
            padded[active, width] += 1
    return {"steps": steps, "scheduled": scheduled, "launched": launched, "extra": launched - scheduled,
            "padded": [{"scheduled": a, "launched": b, "steps": n} for (a, b), n in sorted(padded.items())]}


def coverage(directory: Path, row: Mapping[str, Any], workload: Workload) -> dict[str, Any]:
    """How often the requested number of measured requests verified drafts together.

    Count each request that checked actual proposals, including a rejection
    of every draft. Exclude newly added rows with placeholder proposals.
    """
    from verity_vllm import advice as A

    requests = row["recorded_requests"]
    if (row["name"] != workload.name or not requests or any(type(r) is not int for r in requests)
            or len(set(requests)) != len(requests) or len(requests) != row["served"]["requests"]):
        raise ValueError("unexpected workload or request mapping")
    target = workload.concurrency
    measured = set(requests)
    widths: Counter[int] = Counter()
    blocks = set()
    digest = hashlib.sha256()
    boundary = -1
    step = 0
    closed = False
    with (directory / "advice").open("rb") as f:
        for line in f:
            digest.update(line)
            rec = A.parse(line)
            if closed:
                raise ValueError("trailing advice")
            if isinstance(rec, A.Boundary):
                if rec.boundary != boundary + 1 or rec.before_step != step:
                    raise ValueError("wrong boundary")
                boundary = rec.boundary
            elif isinstance(rec, A.Step):
                if rec.step != step or boundary != step // workload.every_steps:
                    raise ValueError("wrong step or replay block")
                step += 1
                spans = {s.request: s.length for s in rec.spans}
                if len(spans) != len(rec.spans) or any(
                        spans.get(r, 0) < 2 or not 0 <= k < spans[r] for r, k in rec.accepted.items()):
                    raise ValueError("invalid draft verification")
                width = sum(1 for s in rec.spans if s.request in measured
                            and s.request in rec.accepted and not rec.padded_draft(s))
                if width:
                    widths[width] += 1
                    if width >= target:
                        blocks.add(boundary)
            elif isinstance(rec, A.Close):
                if rec.before_step != step:
                    raise ValueError("wrong close")
                closed = True
    if not closed or not step or digest.hexdigest() != row["advice_sha256"]:
        raise ValueError("missing or mismatched closed advice")
    return {"name": workload.name, "target": target, "peak": max(widths, default=0),
            "verification_steps_by_width": dict(sorted(widths.items())), "blocks_at_target": len(blocks)}


def audit(store: Path, records: Sequence[dict], closed: Sequence[dict],
          workloads: Sequence[Workload]) -> list[dict[str, Any]]:
    """After replay evidence binds each measured epoch to its close plan and stored advice."""
    return [coverage(store / str(record["epoch"]), {**record, "advice_sha256": close["advice_sha256"]}, w)
            for record, close, w in zip(records, closed, workloads, strict=True)]

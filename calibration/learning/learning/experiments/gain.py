"""Fit and lock a continuation experiment using the fitted frontier."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .. import frontier as grade
from .. import require
from .continuation import unpack


def compute(row, steps):
    # Dense pretraining MAC proxy including both full attention products.
    d, t = row["width"], row["context"]
    return (
        3
        * steps
        * row["batch"]
        * t
        * (row["depth"] * (12 * d * d + 2 * t * d) + 256 * d)
    )


def fit(rows):
    points = defaultdict(list)
    seen = set()
    for r in rows:
        key = r["width"], r["seed"]
        require(
            r["phase"] == "reference" and key not in seen, "duplicate or nonreference"
        )
        seen.add(key)
        for step, y in zip(r["steps"], r["bpb"], strict=True):
            if step not in (2253, 281):
                points[compute(r, step)].append(y)
    require(
        len(points) > 0 and all(len(v) == 4 for v in points.values()),
        "need four seeds per compute",
    )
    curve = grade.fit([(x, mean(vals)) for x, vals in points.items()])
    require(curve and not curve["provisional"], "insufficient reference")
    return curve


def select(rows, curve, gain=1.1):
    hits = defaultdict(dict)
    seeds = set()
    for r in rows:
        require(r["phase"] == "search", "search only")
        target = grade.target(curve, r["bpb"][0], gain)
        require(
            target
            and curve["C_lo"]
            <= (curve["A"] / (target - curve["E"])) ** (1 / curve["gamma"])
            <= curve["C_hi"],
            "target outside reference",
        )
        seeds.add(r["seed"])
        for n, y in zip(r["checkpoints"], r["loss"], strict=True):
            trial = hits[r["arm"], r["lr"], n]
            require(r["seed"] not in trial, "duplicate seed")
            trial[r["seed"]] = y <= target
    require(
        len(seeds) == 4 and all(set(x) == seeds for x in hits.values()),
        "incomplete starts",
    )
    locked = {}
    for (arm, lr, n), results in sorted(
        hits.items(), key=lambda p: (p[0][2], -sum(p[1].values()), p[0][1])
    ):
        if sum(results.values()) >= 3:
            locked.setdefault(
                arm, {"lr": lr, "steps": n, "hits": sum(results.values())}
            )
    return locked


def read(path):
    return [
        r
        for line in Path(path).read_text().splitlines()
        for r in unpack(json.loads(line))
    ]


def confirm(rows, curve, locked):
    outcomes = defaultdict(dict)
    for r in rows:
        arm, seed = r["arm"], r["seed"]
        require(
            r["phase"] == "confirm" and arm in locked and seed not in outcomes[arm],
            "unexpected confirmation",
        )
        choice = locked[arm]
        require(
            r["lr"] == choice["lr"]
            and r["checkpoints"] == [choice["steps"]]
            and len(r["loss"]) == 1,
            "program changed",
        )
        start = r["bpb"][0]
        target = grade.target(curve, start, 1.1)
        require(target is not None, "unreachable target")
        outcomes[arm][seed] = (r["loss"][0] <= target, start - r["loss"][0])
    seeds = {r["seed"] for r in rows}
    require(
        len(seeds) == 8 and all(set(outcomes[a]) == seeds for a in locked),
        "incomplete confirmation",
    )
    return {
        a: {
            "hits": sum(x[0] for x in v.values()),
            "mean_improvement": mean(x[1] for x in v.values()),
        }
        for a, v in outcomes.items()
    }


def main(argv):
    parser = argparse.ArgumentParser(prog="verity calibrate learning grade")
    parser.add_argument(
        "files",
        nargs="+",
        metavar="JSONL",
        help="reference, optional search and confirmation",
    )
    argv = parser.parse_args(argv).files
    if len(argv) > 3:
        parser.error("expected at most three files")
    reference = read(argv[0])
    curve = fit(reference)
    profile = lambda r: (
        r["device"],
        r["context"],
        r["batch"],
        r["depth"],
        r.get("update_batch", r["batch"]),
        r.get("cooldown", 0),
    )
    require(len(set(map(profile, reference))) == 1, "mixed reference profiles")
    record = {"fit": curve, "pricing": "dense MAC proxy"}
    if len(argv) > 1:
        search = read(argv[1])
        require(
            {r["seed"] for r in search}.isdisjoint(r["seed"] for r in reference),
            "calibration seed reused",
        )
        require(
            all(
                profile(r) == profile(reference[0])
                and r["width"] == max(x["width"] for x in reference)
                for r in search
            ),
            "search profile mismatch",
        )
        record["locked"] = select(search, curve)
        if len(argv) > 2:
            rows = read(argv[2])
            require(
                all(
                    profile(r) == profile(search[0])
                    and r["width"] == search[0]["width"]
                    for r in rows
                ),
                "confirmation profile mismatch",
            )
            require(
                {r["seed"] for r in rows}.isdisjoint(
                    r["seed"] for r in search + read(argv[0])
                ),
                "reused seed",
            )
            record["confirmation"] = confirm(rows, curve, record["locked"])
    print(json.dumps(record))


if __name__ == "__main__":
    main(sys.argv[1:])

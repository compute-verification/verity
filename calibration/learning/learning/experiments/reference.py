"""Panel-specific effective compute with explicit interpolation support."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .. import require
from ..frontier import Curve, assess
from ..matrices import pretraining_macs
from .continuation import read
from .frontier import CHECK, RECIPES, VERSION, schedule


def validate(rows):
    seen = set()
    for r in rows:
        i = r["recipe"]
        key = i, r["seed"]
        require(key not in seen and r["task"] == VERSION, "duplicate or wrong task")
        seen.add(key)
        require(
            (r["width"], r["depth"], r["optimizer"], r["lr"], r["schedule"])
            == RECIPES[i]
            and (r["batch"], r["context"]) == (64, 256),
            "profile changed",
        )
        require(list(map(tuple, r["profile"])) == schedule(i), "grid changed")
        require(
            len(r["scores"]) == len(schedule(i))
            and all(
                len(pair) == 2 and all(math.isfinite(v) for v in pair)
                for pair in r["scores"]
            ),
            "incomplete panels",
        )


def rank(rows):
    validate(rows)
    require(
        sorted(r["recipe"] for r in rows) == list(range(8))
        and {r["seed"] for r in rows} == {12101},
        "incomplete screen",
    )
    return sorted(
        (
            mean(
                y[0]
                for (b, _), y in zip(r["profile"], r["scores"])
                if b in (1536, 2048, 3072, 4096, 6144)
            ),
            r["recipe"],
        )
        for r in rows
    )


def envelope(rows, panel):
    groups = defaultdict(list)
    for r in rows:
        for (u, n), y in zip(r["profile"], r["scores"], strict=True):
            if u not in CHECK:
                groups[u, r["recipe"], pretraining_macs(r, n)].append(y[panel])
    best = {}
    for (u, i, c), values in groups.items():
        best[u] = min(best.get(u, (math.inf,)), (mean(values), c, i))
    pts = []
    for u, (y, c, i) in sorted(best.items()):
        if not pts or y < pts[-1][1]:
            pts.append((c, y, i))
    return pts


def analyze(rows, observations):
    validate(rows)
    seeds = {r["seed"] for r in rows}
    recipes = {r["recipe"] for r in rows}
    require(
        len(seeds) >= 4
        and 12101 not in seeds
        and len(rows) == len(seeds) * len(recipes),
        "unpaired replication",
    )
    out = {
        "task": VERSION,
        "recipes": sorted(recipes),
        "seeds": sorted(seeds),
        "panels": {},
        "results": [],
    }
    for panel in range(2):
        curves = [
            Curve(envelope([r for r in rows if r["seed"] != drop], panel))
            for drop in [None, *sorted(seeds)]
        ]
        main = curves[0]
        checks = []
        for u in CHECK:
            values = []
            for i in recipes:
                losses = [
                    y[panel]
                    for r in rows
                    if r["recipe"] == i
                    for (budget, n), y in zip(r["profile"], r["scores"])
                    if budget == u
                ]
                values.append(mean(losses))
            x = pretraining_macs(
                {"width": 256, "depth": 6, "context": 256, "batch": 64}, u
            )
            checks.append(
                (
                    u,
                    min(values),
                    main.loss(x),
                    main.fit["E"] + main.fit["A"] * x ** (-main.fit["gamma"]),
                )
            )
        out["panels"][panel] = {
            "points": main.points,
            "fit": main.fit,
            "checks": checks,
        }
        groups = defaultdict(dict)
        for r in observations:
            require(r.get("task") == VERSION, "wrong continuation task")
            require(
                r["phase"] in ("search", "resolution", "confirm")
                and r["device"] == "rocm"
                and (r["width"], r["depth"], r["context"], r["batch"])
                == (256, 6, 256, 64),
                "incompatible evaluation",
            )
            if int(r["phase"] != "search") != panel:
                continue
            batch = r.get("update_batch", r["batch"])
            require(
                type(batch) is int and 1 <= batch <= r["batch"],
                "invalid continuation batch",
            )
            cooldown = r.get("cooldown", 0)
            require(type(cooldown) is int and 0 <= cooldown <= 2048, "invalid cooldown")
            for n, end in zip(r["checkpoints"], r["loss"], strict=True):
                group = groups[r["phase"], r["arm"], r["lr"], n, batch, cooldown]
                require(r["seed"] not in group, "duplicate observation")
                group[r["seed"]] = (r["bpb"][0], end)
        for key, data in groups.items():
            size = 8 if panel else 4
            require(len(data) == size, "incomplete evaluation")
            for g in (1.1, 1.25, 1.5, 2, 11):
                out["results"].append(
                    dict(
                        phase=key[0],
                        arm=key[1],
                        lr=key[2],
                        step=key[3],
                        update_batch=key[4],
                        cooldown=key[5],
                        gain=g,
                        **assess(curves, list(data.values()), g, size - 1),
                    )
                )
    return out


def main(argv):
    p = argparse.ArgumentParser(
        prog="verity calibrate learning regrade",
        description="Rank the eight pre-training recipes, or grade saved continuations against the two replicated recipes.",
    )
    p.add_argument(
        "reference",
        type=Path,
        help="screen JSONL for ranking or replicated reference JSONL for grading",
    )
    p.add_argument(
        "observations",
        nargs="*",
        type=Path,
        help="continuation JSONL files to score without retraining",
    )
    a = p.parse_args(argv)
    rows = read(a.reference)
    result = (
        analyze(rows, [r for file in a.observations for r in read(file)])
        if a.observations
        else rank(rows)
    )
    print(json.dumps(result, allow_nan=False))

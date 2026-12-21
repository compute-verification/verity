"""One exploratory population for cost/loss comparisons and offline dot witnesses."""

import argparse
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev

from . import corpus, require


def curve(
    root,
    *,
    profile,
    program,
    seed,
    fixed,
    update,
    observations,
    cohort="open",
    offset=0,
):
    """Store two shape histograms once per curve. Each observation is (panel, steps, bpb)."""

    def save(shapes):
        for (m, d, n), count in shapes.items():
            require(
                all(type(x) is int and x > 0 for x in (m, d, n, count)),
                "invalid product",
            )
        return corpus.store(
            root, "products", [(*shape, n) for shape, n in sorted(shapes.items())]
        )

    require(update and type(seed) is int, "missing update or seed")
    common = dict(
        profile=profile,
        cohort=cohort,
        program=program,
        seed=seed,
        fixed=save(fixed),
        update=save(update),
    )
    if offset:
        common["offset"] = offset
    last = {}
    for panel, n, y in observations:
        require(
            type(n) is int
            and n > last.get(panel, offset)
            and math.isfinite(y)
            and y > 0,
            "invalid checkpoint",
        )
        last[panel] = n
        yield dict(common, panel=panel, steps=n, bpb=y)
    require(last, "empty curve")


def collect(root, paths):
    """Publish only a complete import. A failed import cannot look like a smaller sweep."""
    from tempfile import TemporaryDirectory

    from .experiments.continuation import unpack
    from .experiments.curves import products, records

    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    products.cache_clear()
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        seen = set()
        failures = 0
        for path in paths:
            with path.open() as file:
                for line in file:
                    raw = json.loads(line)
                    source = corpus.store(stage, "sources", raw)
                    if "error" in raw or raw.get("ok") is False:
                        failures += 1
                        corpus.append(stage, dict(source=source, ok=False))
                        continue
                    for r in unpack(raw):
                        for item in records(stage, r):
                            key = tuple(
                                item[k]
                                for k in (
                                    "profile",
                                    "cohort",
                                    "panel",
                                    "program",
                                    "seed",
                                    "steps",
                                )
                            )
                            require(key not in seen, "duplicate observation")
                            seen.add(key)
                            corpus.append(stage, dict(item, source=source))
        require(seen or failures, "empty input")
        stage.rename(root)
    return dict(observations=len(seen), failures=failures)


def priced(root, price):
    """Pay the pretraining prefix and one final readout, plus repeated updates."""

    @lru_cache(None)
    def total(key):
        return sum(
            count * price((m, d, n))
            for m, d, n, count in corpus.read(root, "products", key)
        )

    with (root / "evaluations.jsonl").open() as file:
        for line in file:
            row = json.loads(line)
            if row.get("ok") is False:
                continue
            yield (
                row,
                total(row["fixed"])
                + (row["steps"] - row.get("offset", 0)) * total(row["update"]),
            )


def envelope(rows):
    """Pair by exact seed set. Different cohorts never compete for the same frontier."""
    curves = defaultdict(dict)
    for r, cost in rows:
        key = (
            r["profile"],
            r.get("cohort", "open"),
            r["panel"],
            r["program"],
            r["steps"],
            cost,
        )
        require(r["seed"] not in curves[key], "duplicate seed")
        curves[key][r["seed"]] = r["bpb"]
    groups = defaultdict(list)
    for (profile, cohort, panel, program, n, cost), values in curves.items():
        groups[profile, cohort, panel, tuple(sorted(values))].append(
            (cost, mean(values.values()), program, n, values)
        )
    for (profile, cohort, panel, seeds), points in sorted(groups.items()):
        best = math.inf
        for cost, y, program, n, values in sorted(points):
            if y < best:
                best = y
                yield dict(
                    profile=profile,
                    cohort=cohort,
                    panel=panel,
                    seeds=seeds,
                    program=program,
                    steps=n,
                    macs=cost,
                    bpb=y,
                    seed_sd=stdev(values.values()) if len(values) > 1 else None,
                )


def main(argv):
    p = argparse.ArgumentParser(prog="verity calibrate learning")
    sub = p.add_subparsers(dest="command", required=True)
    add = sub.add_parser("collect")
    add.add_argument("run", type=Path)
    add.add_argument("files", nargs="+", type=Path)
    sub.add_parser("envelope").add_argument("run", type=Path)
    dots = sub.add_parser("dot-bounds")
    dots.add_argument("run", type=Path)
    for name in ("c", "fma", "qw", "qa"):
        dots.add_argument("--" + name, type=int, required=True)
    args = p.parse_args(argv)
    if args.command == "collect":
        print(json.dumps(collect(args.run, args.files)))
    elif args.command == "envelope":
        for point in envelope(priced(args.run, math.prod)):
            print(json.dumps(point))
    else:
        from .witnesses.dots import cuts

        def price(shape):
            return cuts(shape, args.c, args.fma, args.qw, args.qa)

        for row, cap in priced(args.run, price):
            print(
                json.dumps(
                    dict(
                        row,
                        cap_gates=cap,
                        c=args.c,
                        fma=args.fma,
                        qw=args.qw,
                        qa=args.qa,
                    )
                )
            )

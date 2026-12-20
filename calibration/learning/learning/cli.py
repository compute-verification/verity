"""Evaluate learning attacks locally on finite regression tasks."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
import tempfile
import tomllib
from itertools import product
from pathlib import Path
from shutil import copyfile

from . import require


def attack(path):
    data = tomllib.loads(path.read_text())
    measures = data.pop("measures", ["phi1", "phi2", "phi3", "phi4"])
    require(
        isinstance(measures, list)
        and measures
        and all(isinstance(m, str) for m in measures)
        and len(set(measures)) == len(measures)
        and set(measures) <= {"phi1", "phi2", "phi3", "phi4"},
        "invalid measures",
    )
    require(
        set(data)
        == {"dimensions", "updates", "rates", "designs", "targets", "budgets"},
        "unexpected or missing attack fields",
    )
    for name, values in data.items():
        require(
            isinstance(values, list)
            and values
            and all(type(v) in (str, int, float) for v in values)
            and len(values) == len(set(values)),
            f"empty or duplicate {name}",
        )
        if name == "designs":
            require(
                set(values) <= {"orthogonal", "triangular"},
                "unsupported regression design",
            )
        else:
            require(
                all(type(v) in (int, float) and math.isfinite(v) for v in values),
                f"invalid {name}",
            )
    for name in ("dimensions", "updates", "budgets"):
        require(all(type(v) is int for v in data[name]), f"{name} must be integers")
    require(
        set(data["dimensions"]) <= {2, 4} and min(data["updates"]) > 0,
        "invalid regression shape",
    )
    require(set(data["budgets"]) <= {0, 1}, "only c=0,1 are exact")
    require(
        min(data["rates"]) > 0 and min(data["targets"]) >= 0,
        "invalid rate or loss threshold",
    )
    for name in ("rates", "targets"):
        data[name] = list(map(float, data[name]))
    return dict(data, measures=measures)


def grid(spec):
    return list(product(spec["updates"], spec["dimensions"], spec["rates"]))


def write_json(path, obj):
    raw = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(raw, mtime=0))


def read_json(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def write_csv(path, rows):
    with path.open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def descriptor(root, key):
    require(
        len(key) == 64 and all(x in "0123456789abcdef" for x in key), "bad circuit ID"
    )
    raw = gzip.decompress((root / (key + ".json.gz")).read_bytes())
    require(hashlib.sha256(raw).hexdigest() == key, "circuit digest mismatch")
    return raw


def imports():
    root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(root / p) for p in (".", "adapters/torch", "adapters/vllm")]


def trace():
    imports()
    import torch

    torch.set_num_threads(1)
    from .capture import experiment

    return experiment


def capture(root, spec):
    experiment = trace()
    records = []
    for n, d, lr in grid(spec):
        row, raw = experiment(n, d, lr, spec["designs"])
        (root / (row["id"] + ".json.gz")).write_bytes(gzip.compress(raw, mtime=0))
        records.append(row)
        print(f"width {d}, {n} updates, rate {lr}, {row['boolean']} gates", flush=True)
    write_json(root / "observations.json.gz", records)


def load(root, spec, replay=False):
    records = read_json(root / "observations.json.gz")
    require(len({r["id"] for r in records}) == len(records), "duplicate circuit")
    run = trace() if replay else None
    for r, settings in zip(records, grid(spec), strict=True):
        require(
            (r["n"], r["d"], r["lr"]) == settings
            and list(r["trials"]) == spec["designs"],
            "observations disagree with attack",
        )
        require(
            r["weights"] == sorted({m[2] for m in r["macs"]}),
            "weight and MAC wiring disagree",
        )
        for cases in r["trials"].values():
            require(len(cases) == 16, "incomplete regression domain")
            for case in cases:
                require(
                    len(case["words"]) == len(r["free"]) + len(r["weights"])
                    and len(case["output"]) == r["d"]
                    and math.isfinite(case["ratio"])
                    and case["ratio"] >= 0,
                    "malformed regression observation",
                )
        raw = descriptor(root, r["id"])
        if replay:
            actual, _ = run(*settings, spec["designs"], raw)
            require(actual == r, "saved observations disagree with replay")
    return records


def tables(records, spec, certificates=None):
    from .measure import probe

    rows = []
    certs = {}
    for r in records:
        for design, c in product(spec["designs"], spec["budgets"]):
            key = f"{r['id']}/{design}/{c}"
            saved = None if certificates is None else certificates[key]
            require(
                certificates is None or isinstance(saved, dict),
                "missing subset witness",
            )
            row, cert = probe(r, design, c, saved)
            certs[key] = cert
            row = {
                k: v
                for k, v in row.items()
                if not k.startswith("phi") or k.split("_")[0] in spec["measures"]
            }
            for target in spec["targets"]:
                rows.append(
                    dict(
                        task=f"{design}-{r['d']}-{target}",
                        target=target,
                        success=int(row["worst_ratio"] <= target),
                        witness=key,
                        **row,
                    )
                )
    return rows, certs


def check(root, replay=False):
    spec = attack(root / "attack.toml")
    records = load(root, spec, replay)
    saved = read_json(root / "witnesses.json.gz")
    rows, certs = tables(records, spec, saved)
    require(saved.keys() == certs.keys(), "unexpected witnesses")
    with (root / "dataset.csv").open() as f:
        actual = csv.DictReader(f)
        require(actual.fieldnames == list(rows[0]), "unexpected columns")
        for i, (row, want) in enumerate(zip(actual, rows, strict=True)):
            require(
                row == {k: str(v) for k, v in want.items()},
                f"dataset mismatch at row {i + 1}",
            )
    level = "Replayed" if replay else "Checked tables for"
    print(
        f"{level} {len(records)} circuits, {len(rows)} rows, {sum(len(t['k']) for t in certs.values())} subsets"
    )


def build(args, root, spec):
    (root / "attack.toml").write_bytes(args.attack.read_bytes())
    if args.reuse:
        records = load(args.reuse, spec)
        for filename in [
            "observations.json.gz",
            *(r["id"] + ".json.gz" for r in records),
        ]:
            copyfile(args.reuse / filename, root / filename)
    else:
        capture(root, spec)
        records = load(root, spec)
    rows, certs = tables(records, spec)
    write_csv(root / "dataset.csv", rows)
    write_json(root / "witnesses.json.gz", certs)
    check(root)
    if args.expand:
        imports()
        from .expand import export

        for r in records:
            export(root, r, descriptor(root, r["id"]))
    print(
        f"{sum(r['success'] for r in rows)} of {len(rows)} rows meet the target (includes repeated decoder budgets)"
    )


def main(argv=None):
    cli = argparse.ArgumentParser(prog="verity calibrate learning", description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("attack", nargs="?", type=Path, metavar="ATTACK.toml")
    source.add_argument(
        "--check",
        type=Path,
        metavar="RUN",
        help="check tables and witnesses in an existing run",
    )
    cli.add_argument(
        "--output",
        type=Path,
        help="new directory (default runs/learning/<attack stem>)",
    )
    cli.add_argument(
        "--reuse",
        type=Path,
        metavar="RUN",
        help="reuse captured circuits when changing targets, measures or budgets",
    )
    cli.add_argument(
        "--replay",
        action="store_true",
        help="with --check, compare saved circuits with eager PyTorch",
    )
    cli.add_argument(
        "--expand",
        action="store_true",
        help="also export and evaluate one-bit AND/XOR wiring for small circuits",
    )
    cli.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the attack and show sweep size without training",
    )
    args = cli.parse_args(argv)
    try:
        if args.check:
            if args.output or args.reuse or args.expand or args.dry_run:
                cli.error("--check accepts only --replay")
            return check(args.check, args.replay)
        if args.replay:
            cli.error("--replay requires --check")
        spec = attack(args.attack)
        dest = args.output or Path("runs/learning") / args.attack.stem
        if args.dry_run:
            if args.reuse:
                load(args.reuse, spec)
            n = len(grid(spec))
            print(
                f"{n} circuits, {n * len(spec['designs']) * len(spec['targets']) * len(spec['budgets'])} rows, output {dest}"
            )
            return
        require(not dest.exists(), f"output already exists: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            build(args, Path(tmp), spec)
            Path(tmp).rename(dest)
        print(dest / "dataset.csv")
    except (ValueError, OSError, KeyError, ImportError) as exc:
        cli.error(str(exc))

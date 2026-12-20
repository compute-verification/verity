"""Run the attack grid. Each circuit is built once and each probe serves every target."""

import csv
import gzip
import hashlib
import json
import math
import sys
import tomllib
from itertools import product
from pathlib import Path
from shutil import copyfile

from . import regression, require
from .learners import LEARNERS
from .measure import MEASURES, probe
from .witness import WITNESSES, reconstruct


def attack(path):
    return parse(path.read_bytes())


def parse(raw):
    return validate(tomllib.loads(raw.decode()))


def validate(data):
    data = data.copy()

    learners = data.pop("learners", ["sgd"])
    witnesses = data.pop("witnesses", [])
    for names, known in ((learners, LEARNERS), (witnesses, WITNESSES)):
        require(
            isinstance(names, list)
            and all(isinstance(n, str) and n in known for n in names)
            and len(names) == len(set(names)),
            f"expected distinct names from {list(known)}",
        )
    require(learners, "empty learner list")
    measures = data.pop("measures", list(MEASURES))
    require(
        isinstance(measures, list)
        and measures
        and all(isinstance(m, str) for m in measures)
        and len(set(measures)) == len(measures)
        and set(measures) <= MEASURES.keys(),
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
                set(values) <= regression.DESIGNS.keys(),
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
        set(data["dimensions"]) <= regression.LABELS.keys()
        and min(data["updates"]) > 0,
        "invalid regression shape",
    )
    require(set(data["budgets"]) <= {0, 1}, "only c=0,1 are exact")
    require(
        min(data["rates"]) > 0 and min(data["targets"]) >= 0,
        "invalid rate or loss threshold",
    )
    for name in ("rates", "targets"):
        data[name] = list(map(float, data[name]))
    return dict(data, measures=measures, learners=learners, witnesses=witnesses)


def grid(spec):
    return list(
        product(spec["updates"], spec["dimensions"], spec["rates"], spec["learners"])
    )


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
    paths = [str(root / p) for p in (".", "adapters/torch", "adapters/vllm")]
    sys.path[:0] = [p for p in paths if p not in sys.path]


def trace():
    imports()
    from .capture import experiment

    return experiment


def capture(root, spec):
    experiment = trace()
    records = []
    for n, d, lr, name in grid(spec):
        row, raw = experiment(n, d, lr, LEARNERS[name], spec["designs"])
        row["learner"] = name
        (root / (row["id"] + ".json.gz")).write_bytes(gzip.compress(raw, mtime=0))
        records.append(row)

    require(len({r["id"] for r in records}) == len(records), "duplicate circuit")
    write_json(root / "observations.json.gz", records)
    return records


def load(root, spec, replay=False):
    records = read_json(root / "observations.json.gz")
    require(len({r["id"] for r in records}) == len(records), "duplicate circuit")
    run = trace() if replay else None
    for r, settings in zip(records, grid(spec), strict=True):
        require(
            (r["n"], r["d"], r["lr"], r.get("learner", "sgd")) == settings
            and list(r["trials"]) == spec["designs"],
            "observations disagree with attack",
        )
        require(
            r["weights"] == sorted({m[2] for m in r["macs"]}),
            "weight and MAC wiring disagree",
        )
        for cases in r["trials"].values():
            require(
                len(cases) == len(regression.LABELS[r["d"]]) ** r["d"],
                "incomplete regression domain",
            )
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
            n, d, lr, name = settings
            actual, _ = run(n, d, lr, LEARNERS[name], spec["designs"], raw)
            if "learner" in r:
                actual["learner"] = name
            require(actual == r, "saved observations disagree with replay")
    return records


def tables(records, spec, certificates=None):
    """Success depends on the task and circuit alone. Probe each budget once."""
    rows, certs = [], {}
    for r in records:
        n = len(r["macs"])
        circuit = dict(
            d=r["d"],
            updates=r["n"],
            lr=r["lr"],
            gates=r["boolean"],
            ands=r["ands"],
            fmas=n,
            mac_gates=n * r["fma_gates"],
        )
        if spec["learners"] != ["sgd"]:
            circuit["learner"] = r["learner"]
        for design in spec["designs"]:
            outcome = regression.outcomes(r["trials"][design])
            for c in spec["budgets"]:
                key = f"{r['id']}/{design}/{c}"
                saved = None if certificates is None else certificates[key]
                require(
                    certificates is None or isinstance(saved, dict),
                    "missing subset witness",
                )
                scores, certs[key] = probe(
                    r, design, c, saved, measures=spec["measures"]
                )
                for target in spec["targets"]:
                    rows.append(
                        dict(
                            task=f"{design}-{r['d']}-{target}",
                            target=target,
                            success=int(outcome["worst_ratio"] <= target),
                            witness=key,
                            circuit=r["id"],
                            design=design,
                            **circuit,
                            **outcome,
                            c=c,
                            **scores,
                        )
                    )
    return rows, certs


def manual(root, records, spec, checking=False):
    if not spec["witnesses"]:
        return
    imports()
    evidence = {}
    for r, name in product(records, spec["witnesses"]):
        report, raw = reconstruct(r, WITNESSES[name])
        evidence[f"{r['id']}/{name}"] = report
        key = report["decoder"]
        if checking:
            require(descriptor(root, key) == raw, "decoder descriptor mismatch")
        else:
            (root / (key + ".json.gz")).write_bytes(gzip.compress(raw, mtime=0))
            print(
                f"{r.get('learner', 'sgd')} / {name}: {report['gates']} gates, {report['advice_bits']} advice bits"
            )
    path = root / "reconstructions.json.gz"
    if checking:
        require(read_json(path) == evidence, "reconstruction evidence mismatch")
    else:
        write_json(path, evidence)


def check(root, replay=False):
    spec = attack(root / "attack.toml")
    records = load(root, spec, replay)
    manual(root, records, spec, checking=True)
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


def build(root, spec, reuse=None, expand=False):
    """Capture or reuse the learner, score its tasks, then write the evidence."""
    if reuse:
        records = load(reuse, spec)
        for name in ["observations.json.gz", *(r["id"] + ".json.gz" for r in records)]:
            copyfile(reuse / name, root / name)
    else:
        records = capture(root, spec)

    manual(root, records, spec)
    rows, certs = tables(records, spec)
    write_csv(root / "dataset.csv", rows)
    write_json(root / "witnesses.json.gz", certs)
    if expand:
        imports()
        from .expand import export

        for r in records:
            export(root, r, descriptor(root, r["id"]))
    return rows

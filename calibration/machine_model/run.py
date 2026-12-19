"""The machine model's Dither design ε on the Metrics tab: each GPU family's design of record at each reading.

    research run --on auto --cwd source -- bash -lc 'uv sync -q --all-packages --extra torch-cpu && .venv/bin/python calibration/machine_model/run.py --out "$OUT"'

Computes `headline.record` from the data directory, prints its tables and writes it to OUT/machine_model.json, and the
run's `Result` to OUT/result.json: each family's core ε at each reading as `METRIC`/CARD-READING (`h200-measured`),
and `POINT`'s as `METRIC` itself. It reads no GPU and measures nothing on the machine: the numbers are the model's.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from verity_measure import result as R
from verity_machine_model import headline as H

METRIC = "compute-accounting/machine-model-design-epsilon"
#: the row written with no member: the H200's design at the data sheet's reading, the card the other entries run on
POINT = ("sm_90", "sheet")


def numbers(rec: dict) -> list[R.Value]:
    rows = {(x["family"], r): x for r, v in rec["readings"].items() for x in v["rows"]}

    def one(x: dict, name: str) -> R.Value:
        return R.Value(name, "percent", round(100 * x["core"], 6))

    slug = {k: f"{re.sub(r'[^a-z0-9]+', '-', x['gpu'].lower()).strip('-')}-{k[1]}" for k, x in rows.items()}
    return [one(x, f"{METRIC}/{slug[k]}") for k, x in rows.items()] + [one(rows[POINT], METRIC)]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out")
    a = p.parse_args(argv)
    rec = H.record()
    print(H.text())
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "machine_model.json").write_text(json.dumps(rec) + "\n")
        R.record(out, "machine_model", "-".join(POINT), {},
                 R.Guard(True, "computed from the model's data alone: no run measured it"), numbers(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

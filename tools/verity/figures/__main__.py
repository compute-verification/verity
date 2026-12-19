"""`verity figures [NAME] [--json]`: each figure over a window and each monitoring period, for the census's reference
datacenter and the world's compute; with NAME, that figure alone and every parameter it read, with its source."""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction

from . import spot
from .figure import Figure, table

FIGURES: dict[str, Figure] = {f.name: f for f in (spot.ERROR, spot.SHARE)}


def _shown(x: Fraction) -> str:
    n, d = x.numerator, x.denominator
    if n == 1 and d & (d - 1) == 0:
        return f"2^-{d.bit_length() - 1}"
    if d == 1 and n & (n - 1) == 0 and n > 1024:
        return f"2^{n.bit_length() - 1}"
    return str(x) if d == 1 else f"{float(x):.6g}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="verity figures", description=__doc__.splitlines()[0])
    ap.add_argument("name", nargs="?", choices=sorted(FIGURES), metavar="NAME", help=", ".join(sorted(FIGURES)))
    ap.add_argument("--json", action="store_true", help="the rows as JSON")
    a = ap.parse_args(argv)
    chosen = [FIGURES[a.name]] if a.name else list(FIGURES.values())
    rows = [r for f in chosen for r in table(f)]
    if a.json:
        print(json.dumps(rows, indent=1))
        return 0
    for f in chosen:
        print(f"{f.name}: {f.unit}, of {f.guarantee}")
        for r in rows:
            if r["figure"] == f.name:
                print(f"  {r['scope']:10s} {r['span']:6s} {r['value']:10.2f}")
        if a.name:
            for k, p in f.params().items():
                print(f"  {k} = {_shown(p.value)}: {p.source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

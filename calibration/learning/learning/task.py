"""Minimize input to communicating copies of F on all 512 nine-label datasets."""

import argparse
from itertools import product
from pathlib import Path

from .lean import checked


def main(argv):
    parser = argparse.ArgumentParser(
        prog="verity calibrate learning task", description=__doc__
    )
    parser.add_argument(
        "--program",
        nargs="+",
        choices=["choice", "whole"],
        default=["choice", "whole"],
        help="fixed description F",
    )
    parser.add_argument(
        "--c", nargs="+", type=int, default=[26, 28, 29], help="maximum work per copy"
    )
    parser.add_argument(
        "--t",
        nargs="+",
        type=int,
        default=[512],
        help="required number of successes out of 512",
    )
    parser.add_argument(
        "--max-input",
        type=int,
        default=21,
        help="search through this total input budget (exponential)",
    )
    args = parser.parse_args(argv)
    if min(*args.c, args.max_input) < 0 or any(t < 0 or t > 512 for t in args.t):
        parser.error("c and max-input must be nonnegative and t must be in 0..512")
    rows = [
        f"{name},{c},{t},{args.max_input}"
        for name, c, t in product(args.program, args.c, args.t)
    ]
    with checked("security.Proofs.InputComplexity.Search") as lean:
        lean("--run", str(Path(__file__).resolve().parents[1] / "Task.lean"), *rows)

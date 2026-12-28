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
        choices=["choice", "whole", "triple"],
        default=["choice", "whole"],
        help="fixed description F",
    )
    parser.add_argument(
        "--c",
        "--c-loc",
        nargs="+",
        type=int,
        default=[26, 28, 29],
        help="maximum work per copy",
    )
    parser.add_argument("--k-loc", type=int, help="maximum input bits per copy")
    parser.add_argument("--c-tot", type=int, help="maximum work across all copies")
    parser.add_argument(
        "--t",
        nargs="+",
        type=int,
        default=[512],
        help="required number of successes out of 512",
    )
    parser.add_argument(
        "--max-input",
        "--k-tot",
        type=int,
        default=21,
        help="search through this total input budget (exponential)",
    )
    args = parser.parse_args(argv)
    limits = [args.max_input, *args.c, args.k_loc, args.c_tot]
    if any(n is not None and n < 0 for n in limits) or any(
        t < 0 or t > 512 for t in args.t
    ):
        parser.error("cost limits must be nonnegative and t must be in 0..512")
    k_loc = args.max_input if args.k_loc is None else args.k_loc
    rows = [
        f"{name},{c},{t},{args.max_input},{k_loc},"
        f"{c * args.max_input if args.c_tot is None else args.c_tot}"
        for name, c, t in product(args.program, args.c, args.t)
    ]
    with checked("security.Proofs.InputComplexity.Search") as lean:
        lean("--run", str(Path(__file__).resolve().parents[1] / "Task.lean"), *rows)

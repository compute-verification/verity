"""Cross CPU starting models with continuation orders at equal rate-search budgets."""

import argparse
import json
from itertools import product
from pathlib import Path

from train import run

STARTS = range(5100, 5106)
ORDERS = range(6100, 6104)
RATES = (0.0003, 0.001, 0.003)
EXTENSION = (0.0001, 0.006, 0.012)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    rates = EXTENSION if args.extension else RATES
    args.device = "cpu"
    args.calibrate = False
    for trial, seed, order, rate in product((2, 6), STARTS, ORDERS, rates):
        args.trial = trial
        row = {"order": order, "rate": rate}
        run(
            args,
            row,
            seed_base=seed,
            vocab_control=True,
            continuation_seed=order,
            continuation_lr=rate,
        )
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

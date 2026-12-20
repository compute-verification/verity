"""Paired CPU ablation with independent seeds and the original validation windows."""

import argparse
import json
from pathlib import Path

from train import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    args.device = "cpu"
    args.calibrate = False
    for seed in range(4100, 4112, 2):
        for trial in range(8):
            args.trial = trial
            record = {"trial": trial}
            run(args, record, seed_base=seed, vocab_control=True)
            print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

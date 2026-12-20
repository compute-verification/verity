"""Measure enwik8 loss at fixed exposure under different weight sharing rules."""

import argparse
import os
import sys
from pathlib import Path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and (argv[0] in ("fixtures", "--check") or argv[0].endswith(".toml")):
        from .fixtures import cli as fixtures

        return fixtures.main(argv[1:] if argv[0] == "fixtures" else argv)
    p = argparse.ArgumentParser(
        prog="verity calibrate learning",
        description=__doc__,
        epilog="Use fixtures --list for finite circuit tests.",
    )
    p.add_argument("experiment", choices=["weight-sharing"], nargs="?")
    p.add_argument("--list", action="store_true")
    p.add_argument("--device", choices=["cpu", "rocm"], default="cpu")
    p.add_argument("--data", type=Path, default=os.environ.get("REPO_RUN_DATA") or None)
    p.add_argument("--seed", type=int, default=7101)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if not a.experiment or a.list:
        print("weight-sharing    enwik8 pretraining with shared and independent layers")
        return
    import torch

    from . import task
    from .experiments import weight_sharing as study
    from .shared.device import setup

    if a.dry_run:
        print(a.device, a.seed, *study.ARMS)
        return
    if not a.data:
        p.error("provide --data or REPO_RUN_DATA")
    root = a.output
    if a.device == "cpu" and root is None:
        from .corpus import destination

        root = destination(a.experiment)
    if root:
        root.mkdir(parents=True, exist_ok=False)
    meta = dict(experiment=a.experiment, device=a.device, torch=torch.__version__)
    device = setup(a.device == "rocm", meta)
    train, valid = task.data(a.data, device)
    result = study.run(train, valid, a.seed, root, meta)
    task.emit(result)
    if root:
        print(root)
    if not result["ok"]:
        raise SystemExit(1)

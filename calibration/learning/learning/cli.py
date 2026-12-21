"""Usage: verity calibrate learning COMMAND [ARGS]

Measure learning on enwik8
  fit                Train a JAX learner on enwik8 and measure development perplexity
  frontier           Measure one unrestricted pre-training recipe
  continuation       Search or confirm a program on fresh starts
  regrade            Rank recipes or score continuations against the frontier

Inspect a program without training data
  structure          Inspect a functional update and its tensor dependencies
  build              Compile compact matrix circuits for one or more programs
  replay-bound       Bound jointly hard work using a small forward state
  projection-cover   Cover forward weights, activations and running sums

Analyze saved runs
  collect            Import reference and continuation measurements
  envelope           Find the best observed loss at each matrix budget
  dot-bounds         Price cuts through the saved matrix products

Additional experiments and earlier diagnostics
  compare-cost       Compare LoRA and full AdamW at shared operation prices
  weight-sharing     Compare tied and independent layers
  byte-update        Compile one small next-byte update
  inspect            Read one column of the saved byte update
  transformer-update Compile a reference Transformer update
  operand-bounds     Test its forward operands, optionally by replay
  fixtures           Run finite circuit checks
  grade              Reproduce the earlier single-curve analysis

Use COMMAND --help for arguments. See calibration/learning/README.md for a first run.
"""

import argparse
import os
import sys
from pathlib import Path

EXAMPLES = ("weight-sharing", "byte-update", "transformer-update")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "--list"):
        print(__doc__.rstrip())
        return
    command, *args = argv
    if command in ("fixtures", "--check") or command.endswith(".toml"):
        from .fixtures import cli

        return cli.main(args if command == "fixtures" else argv)
    if command in ("collect", "envelope", "dot-bounds"):
        from . import population

        return population.main(argv)
    if command == "fit":
        from .experiments.jax_training import fit

        return fit(args)
    if command == "operand-bounds":
        return bounds(args)
    if command == "inspect":
        return inspect_column(args)
    # Import the selected experiment only. Help and fixture discovery need no GPU.
    if command == "frontier":
        from .experiments import frontier as action
    elif command == "continuation":
        from .experiments import continuation as action
    elif command == "regrade":
        from .experiments import reference as action
    elif command == "replay-bound":
        from .conjectures import joint as action
    elif command == "structure":
        select = argparse.ArgumentParser(add_help=False)
        select.add_argument("--frontend", choices=("torch", "jax"))
        options, args = select.parse_known_args(args)
        if options.frontend == "torch" or (
            options.frontend is None and any(a in args for a in ("--dots", "--survey"))
        ):
            from .experiments import atlas as action
        else:
            from .experiments import jax_training as action
    elif command == "build":
        from . import build as action
    elif command == "compare-cost":
        from .conjectures import comparison as action
    elif command == "projection-cover":
        from .witnesses import blocks as action
    elif command == "grade":
        from .experiments import gain as action
    elif command in EXAMPLES or command.startswith("-"):
        if "--list" in argv:
            print(__doc__.rstrip())
            return
        return experiment(argv)
    else:
        raise SystemExit(
            f"verity calibrate learning: invalid choice {command!r}. Use --help to list commands."
        )
    return action.main(args)


def bounds(argv):
    from .conjectures import operands, replay

    query = argparse.ArgumentParser(prog="verity calibrate learning operand-bounds")
    query.add_argument("run", type=Path)
    query.add_argument(
        "--replay",
        action="store_true",
        help="measure exact readout replay on feedforward pairs",
    )
    args = query.parse_args(argv)
    return (replay if args.replay else operands).analyze(args.run)


def inspect_column(argv):
    import json

    from . import corpus
    from .experiments.byte_update import inspect

    query = argparse.ArgumentParser(prog="verity calibrate learning inspect")
    query.add_argument("run", type=Path)
    query.add_argument("--column", type=int, default=0)
    a = query.parse_args(argv)
    if not 0 <= a.column < 256:
        query.error("column must be in 0..255")
    with (a.run / "evaluations.jsonl").open() as file:
        record = json.loads(next(file))
    if record["experiment"] != "byte-update":
        query.error("expected a byte-update run")
    key = record["circuit"]
    print(
        json.dumps(
            dict(
                circuit=key,
                **inspect(corpus.read_bytes(a.run, "circuits", key), a.column),
            )
        )
    )


def experiment(argv):
    if argv[0] in EXAMPLES:
        name, *argv = argv
        p = argparse.ArgumentParser(prog=f"verity calibrate learning {name}")
        p.set_defaults(experiment=name)
    else:
        # Retain the original flag-first form for existing experiment scripts.
        p = argparse.ArgumentParser(prog="verity calibrate learning")
        p.add_argument("experiment", choices=EXAMPLES)
    p.add_argument("--device", choices=["cpu", "rocm"], default="cpu")
    p.add_argument("--data", type=Path, default=os.environ.get("REPO_RUN_DATA") or None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    import torch

    from .device import setup
    from .tasks import enwik8 as task

    if a.experiment == "transformer-update":
        from .experiments import transformer

        if a.device != "cpu":
            p.error("strict reference updates require CPU")
        seeds = transformer.SEEDS if a.seed is None else [a.seed]
        if a.dry_run:
            print(f"Two six-layer CPU reference circuits, {len(seeds)} starts each")
            return
    elif a.experiment == "byte-update":
        if a.device != "cpu" or a.seed is not None:
            p.error("byte-update uses a fixed CPU example")
        if a.dry_run:
            print("CPU reference, 4 next-byte examples, SGD, 8 x 256 weights")
            return
    else:
        from .experiments import weight_sharing as study

        if a.seed is None:
            a.seed = 7101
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
    if a.experiment == "transformer-update":
        transformer.run(train, valid, root, seeds=seeds)
        print(root)
        return
    if a.experiment == "byte-update":
        from .experiments import byte_update

        try:
            task.emit(byte_update.run(train, valid, root))
        except Exception as error:
            from .corpus import append

            append(root, dict(meta, ok=False, error=type(error).__name__))
            raise
        print(root)
        return
    result = study.run(train, valid, a.seed, root, meta)
    task.emit(result)
    if root:
        print(root)
    if not result["ok"]:
        raise SystemExit(1)

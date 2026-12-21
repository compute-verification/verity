"""Run text learning experiments and inspect compact circuits."""

import argparse
import os
import sys
from pathlib import Path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("collect", "envelope", "dot-bounds"):
        from . import population

        return population.main(argv)
    if argv and argv[0] == "projection-cover":
        from .witnesses import blocks

        return blocks.main(argv[1:])
    if argv and argv[0] == "build":
        from . import build

        return build.main(argv[1:])
    if argv and argv[0] == "compare-cost":
        from .conjectures import comparison

        return comparison.main(argv[1:])
    if argv and argv[0] == "coverage":
        from .conjectures import coverage

        return coverage.main(argv[1:])
    if argv and argv[0] == "regrade":
        from .experiments import reference

        return reference.main(argv[1:])
    if argv and argv[0] == "frontier":
        from .experiments import frontier

        return frontier.main(argv[1:])
    if argv and argv[0] == "grade":
        from .experiments import gain

        return gain.main(argv[1:])
    if argv and argv[0] == "continuation":
        from .experiments import continuation

        return continuation.main(argv[1:])
    if argv and (argv[0] in ("fixtures", "--check") or argv[0].endswith(".toml")):
        from .fixtures import cli as fixtures

        return fixtures.main(argv[1:] if argv[0] == "fixtures" else argv)
    if argv and argv[0] in ("weight-bounds", "operand-bounds"):
        from .conjectures import operands, replay
        from .witnesses import tiles

        analyze = tiles.analyze

        query = argparse.ArgumentParser(prog=f"verity calibrate learning {argv[0]}")
        query.add_argument("run", type=Path)
        if argv[0] == "operand-bounds":
            analyze = operands.analyze
            query.add_argument(
                "--replay",
                dest="analyze",
                action="store_const",
                const=replay.analyze,
                help="measure exact readout replay on feedforward pairs",
            )
        query.set_defaults(analyze=analyze)
        args = query.parse_args(argv[1:])
        return args.analyze(args.run)
    if argv and argv[0] == "inspect":
        import json

        from . import corpus
        from .experiments.byte_update import inspect

        query = argparse.ArgumentParser(prog="verity calibrate learning inspect")
        query.add_argument("run", type=Path)
        query.add_argument("--column", type=int, default=0)
        a = query.parse_args(argv[1:])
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
        return
    p = argparse.ArgumentParser(
        prog="verity calibrate learning",
        description=__doc__,
        epilog="Use fixtures --list for finite circuit tests.",
    )
    p.add_argument(
        "experiment",
        choices=["weight-sharing", "byte-update", "transformer-update"],
        nargs="?",
    )
    p.add_argument("--list", action="store_true")
    p.add_argument("--device", choices=["cpu", "rocm"], default="cpu")
    p.add_argument("--data", type=Path, default=os.environ.get("REPO_RUN_DATA") or None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if not a.experiment or a.list:
        print("transformer-update    compile and evaluate causal Transformer updates")
        print(
            "operand-bounds RUN    compare joint operand witnesses on saved updates\n"
            "weight-bounds RUN     search for joint weight witnesses on saved updates"
        )
        print("byte-update       compile one enwik8 SGD update and count Boolean gates")
        print("inspect RUN       query a saved byte-update witness by column")
        print("collect RUN FILE...   index enwik8 curves and matrix shapes")
        print("envelope RUN          compare saved programs by total matrix MACs")
        print("dot-bounds RUN        price literal covers of saved matrix products")
        print(
            "build             compile continuation matrix circuits and witnesses offline"
        )
        print("projection-cover RUN  cover forward projection FMAs from a saved build")
        print("compare-cost RUN  compare additive LoRA and reference costs")
        print("coverage GRADE    screen enwik8 weight coverage and padding")
        print("regrade           score against measured reference curves")
        print("frontier          measure matched pretraining curves")
        print("grade             fit reference curves and score locked continuations")
        print("continuation      calibrate and test continued pretraining")
        print("weight-sharing    enwik8 pretraining with shared and independent layers")
        return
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

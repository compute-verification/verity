"""Run a named learning attack or a custom TOML file locally."""

import argparse
import tempfile
from pathlib import Path

from . import require, sweep

HERE = Path(__file__).resolve().parents[1]


def resolve(name):
    if name.endswith(".toml"):
        return Path(name)
    presets = {p.stem: p for p in HERE.glob("*.toml")}
    require(
        name in presets, f"unknown attack {name!r}. Use --list or supply a .toml file"
    )
    return presets[name]


def destination(stem):
    base = Path("runs/learning") / stem
    path = base
    number = 1
    while path.exists():
        number += 1
        path = base.with_name(f"{stem}-{number}")
    return path


def describe(spec):
    circuits = len(sweep.grid(spec))
    tasks = len(spec["designs"]) * len(spec["dimensions"]) * len(spec["targets"])
    pairs = circuits * len(spec["designs"]) * len(spec["targets"])
    counts = [
        ("circuits", circuits),
        ("tasks", tasks),
        ("compatible pairs", pairs),
        ("rows", pairs * len(spec["budgets"])),
    ]
    return ", ".join(f"{n} {label if n != 1 else label[:-1]}" for label, n in counts)


def run(args):
    path = resolve(args.attack)
    raw = path.read_bytes()
    spec = sweep.parse(raw)
    dest = args.output or destination(path.stem)
    require(not dest.exists(), f"output already exists: {dest}")
    print(f"{path.stem}  {describe(spec)}", flush=True)
    if args.dry_run:
        if args.reuse:
            sweep.load(args.reuse, spec)
        print(f"Would write {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        (root / "attack.toml").write_bytes(raw)
        rows = sweep.build(root, spec, args.reuse, args.expand)
        root.rename(dest)
    passed = {(r["task"], r["circuit"]) for r in rows if r["success"]}
    print(
        f"Passing pairs: {len(passed)}  Tasks solved: {len({task for task, _ in passed})}"
    )
    print(dest / "dataset.csv")


def main(argv=None):
    cli = argparse.ArgumentParser(
        prog="verity calibrate learning",
        description=__doc__,
        epilog="Example: verity calibrate learning breadth",
    )
    source = cli.add_mutually_exclusive_group()
    source.add_argument("attack", nargs="?", metavar="NAME|FILE.toml")
    source.add_argument("--list", action="store_true", help="show available attacks")
    source.add_argument(
        "--check", type=Path, metavar="RUN", help="check saved scores and witnesses"
    )
    cli.add_argument(
        "--replay",
        action="store_true",
        help="also compare --check circuits with PyTorch",
    )
    cli.add_argument(
        "--output",
        type=Path,
        help="new directory (default runs/learning/NAME, numbered on repeat)",
    )
    cli.add_argument(
        "--reuse", type=Path, metavar="RUN", help="rescore a saved capture"
    )
    cli.add_argument(
        "--expand", action="store_true", help="export and evaluate one-bit wiring"
    )
    cli.add_argument(
        "--dry-run", action="store_true", help="show sweep size without training"
    )
    args = cli.parse_args(argv)
    try:
        if args.replay and not args.check:
            cli.error("--replay requires --check")
        if args.attack:
            return run(args)
        if args.output or args.reuse or args.expand or args.dry_run:
            cli.error("supply an attack name or .toml file")
        if args.check:
            return sweep.check(args.check, args.replay)
        for path in sorted(HERE.glob("*.toml")):
            print(f"{path.stem:12} {describe(sweep.attack(path))}")
        print("Run with verity calibrate learning NAME")
    except (ValueError, OSError, KeyError, ImportError) as exc:
        cli.error(str(exc))

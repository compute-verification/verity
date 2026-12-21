"""Paired enwik8 continuation experiments. One independent start per run."""

import argparse
import base64
import json
import os
from pathlib import Path

import torch

from .. import corpus, require
from ..device import setup
from ..programs.transformer import Decoder
from ..programs.updates import (
    ARMS,
    PROGRAMS,
    adapt,
    parse_lock,
    run_program,
    validate_trial,
)
from ..programs.updates import predictor as predictor
from ..tasks import enwik8 as task
from ..train import loss, train

RATES = (0.0003, 0.001, 0.003)
REFERENCE = (128, 256, 512, 1024, 1536, 2048, 2253, 2560, 3072, 4096)


def run(
    text, valid, seed, width, phase, trials, meta, *, terminal_only=False, replay=None
):
    gpu = text.is_cuda
    batch, ctx, depth, scale = (64, 256, 6, 1) if gpu else (4, 32, 6, 8)
    update_batch = meta.get("update_batch", batch)
    split = len(valid) // 2
    valid = (
        valid[split:]
        if phase in ("confirm", "resolution", "control")
        else valid[:split]
    )
    count = 8 if gpu else 4
    panel = task.panel(valid, count, batch, ctx)

    def score(model):
        return task.evaluate(loss, model, panel)

    def batches(n, pretrain):
        return task.batches(
            text,
            seed,
            n,
            batch if pretrain else update_batch,
            ctx,
            continuation=not pretrain,
        )

    torch.manual_seed(seed)
    start = Decoder(width, depth, ctx).to(text.device)
    checks = (
        [s // scale for s in REFERENCE] if phase == "reference" else [2048 // scale]
    )
    initial = score(start)
    losses = train(
        start,
        batches(checks[-1], True),
        0.001,
        checks,
        score,
        cosine_steps=meta.get("cooldown"),
    )
    require(losses[-1] < initial, "pretraining failed to improve")
    row = dict(
        meta,
        phase=phase,
        seed=seed,
        width=width,
        batch=batch,
        context=ctx,
        depth=depth,
        initial=initial,
        steps=checks,
        bpb=losses,
    )
    if phase == "reference":
        yield row
        return

    def evaluate(arm, lr, limit, steps, stream):
        if replay:
            from ..witnesses.replay import check_last_batch

            torch.manual_seed(seed + 300)
            fresh = adapt(start, arm)
        torch.manual_seed(seed + 300)
        model = adapt(start, arm)
        if replay:
            stream = check_last_batch(
                stream, limit, model, fresh, arm, replay, observations
            )
        values = run_program(model, arm, stream, lr, limit, steps, score)
        size = sum(
            p.numel()
            for p in model.parameters()
            if PROGRAMS[arm].dense or p.requires_grad
        )
        return values, size

    observations = []
    for arm, lr, limit in trials:
        steps = (
            list(range(16 // scale, limit + 1, 16 // scale))
            if phase == "search"
            and not terminal_only
            and not PROGRAMS[arm].terminal
            and limit % (16 // scale) == 0
            else [limit]
        )
        if phase == "resolution":
            steps = list(range(1, limit + 1))
        values, size = evaluate(arm, lr, limit, steps, batches(limit, False))
        result = dict(
            row, arm=arm, lr=lr, checkpoints=steps, loss=values, trainable=size
        )
        if phase == "control":
            stream = task.matched_prefix(text, seed, limit, update_batch, ctx)
            result["prefix_loss"], _ = evaluate(arm, lr, limit, steps, stream)
        if replay:
            result["replay"] = observations.pop()
        yield result


def pack(rows):
    """Keep the complete search grid inside one worker result."""
    first = rows[0]
    require(all(r["checkpoints"] == first["checkpoints"] for r in rows), "mixed grid")
    common = {
        k: v
        for k, v in first.items()
        if k not in ("arm", "lr", "checkpoints", "loss", "trainable")
    }
    values = b"".join(
        round(v * 1e6).to_bytes(3, "little") for row in rows for v in row["loss"]
    )
    return dict(
        common,
        grid=[[r["arm"], r["lr"]] for r in rows],
        stride=first["checkpoints"][0],
        micro_bpb=base64.b64encode(values).decode(),
    )


def unpack(row):
    if "locked" in row:
        rows = [
            dict(row, arm=a, lr=lr, checkpoints=[n], loss=[v])
            for a, lr, n, v in row["locked"]
        ]
        if "replay" in row:
            for r, audit in zip(rows, row["replay"], strict=True):
                r["replay"] = audit
        if row.get("phase") == "control":
            for r, y in zip(rows, row["prefix_loss"], strict=True):
                r["prefix_loss"] = [y]
        return rows
    if "micro_bpb" not in row:
        return [row]
    data = base64.b64decode(row["micro_bpb"], validate=True)
    n, rem = divmod(len(data), 3 * len(row["grid"]))
    require(n and not rem, "incomplete grid")
    costs = [
        int.from_bytes(data[i : i + 3], "little") / 1e6 for i in range(0, len(data), 3)
    ]
    return [
        dict(
            row,
            arm=arm,
            lr=lr,
            checkpoints=[row["stride"] * (j + 1) for j in range(n)],
            loss=costs[i * n : (i + 1) * n],
        )
        for i, (arm, lr) in enumerate(row["grid"])
    ]


def read(path):
    return [
        r
        for line in Path(path).read_text().splitlines()
        for r in unpack(json.loads(line))
    ]


def main(argv):
    p = argparse.ArgumentParser(
        prog="verity calibrate learning continuation",
        description="Run paired enwik8 programs from one starting checkpoint. CPU uses a smaller test profile.",
    )
    p.add_argument(
        "phase",
        choices=("reference", "search", "confirm", "resolution", "control"),
        help="search settings, confirm locked programs on fresh starts, inspect short prefixes (resolution), compare text pools (control) or reproduce the initial reference",
    )
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--device", choices=("cpu", "rocm"), default="cpu")
    p.add_argument(
        "--data",
        type=Path,
        default=os.getenv("REPO_RUN_DATA"),
        help="development data directory (default REPO_RUN_DATA)",
    )
    p.add_argument("--output", type=Path, help="new directory for the evaluation rows")
    p.add_argument("--width", type=int)
    p.add_argument(
        "--cooldown",
        type=int,
        default=0,
        help="decay the rate over the last N pre-training updates (separate sensitivity study)",
    )
    p.add_argument(
        "--update-batch", type=int, help="sequences per continuation update only"
    )
    p.add_argument(
        "--arm",
        choices=PROGRAMS,
        metavar="PROGRAM",
        help="restrict the default grid to one program",
    )
    p.add_argument("--lr", type=float)
    p.add_argument("--steps", type=int)
    p.add_argument(
        "--lock",
        action="append",
        type=parse_lock,
        metavar="PROGRAM,LR,STEPS",
        help="repeat for paired programs, e.g. full,0.0003,16",
    )
    p.add_argument(
        "--replay",
        type=int,
        metavar="SEQUENCES",
        help="compare coded forward projections in groups before the final update",
    )
    a = p.parse_args(argv)
    gpu = a.device == "rocm"
    widths = (128, 256) if gpu else (16, 32)
    width = a.width or widths[-1]
    if a.phase == "reference" and any(v is not None for v in (a.arm, a.lr, a.steps)):
        p.error("reference schedule is fixed")
    if (
        a.phase in ("confirm", "control")
        and not a.lock
        and not (a.arm and a.lr and a.steps)
    ):
        p.error("confirmation requires a locked arm, lr and steps")
    if width not in widths or not a.data:
        p.error(f"provide data and one width from {widths}")
    limit = a.steps if a.steps is not None else (512 if gpu else 64)
    trials = [
        (arm, lr, limit)
        for arm in ([a.arm] if a.arm else ARMS)
        for lr in ([a.lr] if a.lr is not None else RATES)
    ]
    if a.lock:
        require(
            a.phase in ("search", "confirm", "resolution", "control")
            and all(v is None for v in (a.lr, a.arm, a.steps)),
            "use locks alone for search, confirmation or resolution",
        )
        trials = a.lock
        if a.phase == "search":
            require(len(set(trials)) == len(trials), "duplicate search setting")
        else:
            require(len({x[0] for x in trials}) == len(trials), "duplicate arm")
    for trial in trials:
        validate_trial(*trial, limit=1024 if gpu else 128)
    if a.replay is not None:
        batch = a.update_batch or (64 if gpu else 4)
        require(
            a.lock
            and a.phase in ("search", "confirm")
            and 0 < a.replay <= batch
            and batch % a.replay == 0
            and all(PROGRAMS[arm].bits for arm, _, _ in trials),
            "replay requires locked coded programs and a group size dividing the batch",
        )
    if a.phase == "resolution":
        require(
            a.lock
            and all(not PROGRAMS[arm].terminal for arm, _, _ in trials)
            and len({n for _, _, n in trials}) == 1
            and trials[0][2] <= 32,
            "resolution requires common locked length up to 32",
        )
    if gpu and a.phase == "search" and not a.lock:
        require(len(trials) * limit // 16 <= 480, "split large grids by method")
    root = a.output
    if not gpu and root is None:
        root = corpus.destination("continuation")
    if root:
        root.mkdir(parents=True, exist_ok=False)
    meta = {
        "experiment": "continuation",
        "device": a.device,
        "torch": torch.__version__,
    }
    if a.cooldown:
        require(
            a.phase != "reference" and 1 <= a.cooldown <= (2048 if gpu else 256),
            "invalid cooldown",
        )
        meta["cooldown"] = a.cooldown
    if a.update_batch is not None:
        require(
            a.phase != "reference" and 1 <= a.update_batch <= (64 if gpu else 4),
            "invalid continuation batch",
        )
        meta["update_batch"] = a.update_batch
    device = setup(gpu, meta)
    try:
        packed = []
        for row in run(
            *task.data(a.data, device),
            a.seed,
            width,
            a.phase,
            trials,
            meta,
            terminal_only=bool(a.lock),
            replay=a.replay,
        ):
            if root:
                corpus.append(root, row)
            if gpu and a.phase != "reference":
                packed.append(row)
            else:
                task.emit(row)
        if packed:
            if a.phase in ("confirm", "control") or (a.phase == "search" and a.lock):
                result = dict(packed[0])
                for key in ("arm", "lr", "checkpoints", "loss", "trainable"):
                    result.pop(key)
                result["locked"] = [
                    [r["arm"], r["lr"], r["checkpoints"][0], r["loss"][0]]
                    for r in packed
                ]
                if a.replay:
                    result["replay"] = [r["replay"] for r in packed]
                if a.phase == "control":
                    result["prefix_loss"] = [r["prefix_loss"][0] for r in packed]
                task.emit(result)
            else:
                task.emit(pack(packed))
    except Exception as exc:
        if root:
            corpus.append(
                root, dict(meta, phase=a.phase, seed=a.seed, error=type(exc).__name__)
            )
        raise

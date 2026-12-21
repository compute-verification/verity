"""Paired enwik8 continuation experiments. One independent start per run."""

import argparse
import base64
import copy
import os
from pathlib import Path

import torch
from torch import nn

from .. import corpus, require, task
from ..shared.decoder import Decoder
from ..shared.device import setup

ARMS = ("full", "last", "vocab", "local", "spread")
RATES = (0.0003, 0.001, 0.003)
REFERENCE = (128, 256, 512, 1024, 1536, 2048, 2253, 2560, 3072, 4096)


class Adapter(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.a = nn.Linear(
            base.in_features, rank, bias=False, device=base.weight.device
        )
        self.b = nn.Linear(
            rank, base.out_features, bias=False, device=base.weight.device
        )
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))


def adapt(start, arm):
    require(arm in ARMS, "unknown method")
    model = copy.deepcopy(start).requires_grad_(arm == "full")
    if arm == "last":
        model.blocks[-1].requires_grad_(True)
    if arm == "vocab":
        model.vocab.requires_grad_(True)
    if arm in ("local", "spread"):
        blocks = [model.blocks[-1]] if arm == "local" else model.blocks
        for b in blocks:
            for owner, key in [(b, "qkv"), (b, "out"), (b.ff, "0"), (b.ff, "2")]:
                setattr(owner, key, Adapter(getattr(owner, key), 24 // len(blocks)))
    return model


@torch.no_grad()
def predictor(model):
    if not any(isinstance(m, Adapter) for m in model.modules()):
        return model
    merged = copy.deepcopy(model)
    for name, m in list(merged.named_modules()):
        if isinstance(m, Adapter):
            m.base.weight.add_(m.b.weight @ m.a.weight)
            merged.set_submodule(name, m.base)
    return merged


def train(model, batches, rate, checkpoints, score):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=rate, betas=(0.9, 0.95), weight_decay=0.01)
    curve = []
    for step, x in enumerate(batches, 1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            loss = model(x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step in checkpoints:
            curve.append(score(predictor(model)))
    require(len(curve) == len(checkpoints), "missing checkpoint")
    return curve


def run(text, valid, seed, width, phase, trials, meta):
    gpu = text.is_cuda
    batch, ctx, depth, scale = (64, 256, 6, 1) if gpu else (4, 32, 6, 8)
    split = len(valid) // 2
    valid = valid[split:] if phase in ("confirm", "resolution") else valid[:split]
    count = 8 if gpu else 4
    idx = torch.linspace(
        0, len(valid) - ctx - 1, count * batch, dtype=torch.float64
    ).long()
    panel = task.windows(valid, idx.view(count, batch).to(valid.device), ctx)

    def score(model):
        def loss(m, x):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
                return m(x)

        return task.evaluate(loss, model, panel)

    def batches(n, pretrain):
        lo, hi = (0, 72000000) if pretrain else (72000000, len(text))
        gen = torch.Generator().manual_seed(seed + (100 if pretrain else 200))
        starts = torch.randint(lo, hi - ctx, (n, batch), generator=gen).to(text.device)
        return (task.windows(text, i, ctx) for i in starts)

    torch.manual_seed(seed)
    start = Decoder(width, depth, ctx).to(text.device)
    checks = (
        [s // scale for s in REFERENCE] if phase == "reference" else [2048 // scale]
    )
    initial = score(start)
    losses = train(start, batches(checks[-1], True), 0.001, checks, score)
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
    for arm, lr, limit in trials:
        steps = (
            list(range(16 // scale, limit + 1, 16 // scale))
            if phase == "search"
            else [limit]
        )
        if phase == "resolution":
            steps = list(range(1, limit + 1))
        torch.manual_seed(seed + 300)
        model = adapt(start, arm)
        values = train(model, batches(limit, False), lr, steps, score)
        yield dict(
            row,
            arm=arm,
            lr=lr,
            checkpoints=steps,
            loss=values,
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        )


def pack(rows):
    """Keep the complete search grid inside one worker result."""
    first = rows[0]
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
        return [
            dict(row, arm=a, lr=lr, checkpoints=[n], loss=[v])
            for a, lr, n, v in row["locked"]
        ]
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


def main(argv):
    p = argparse.ArgumentParser(prog="verity calibrate learning continuation")
    p.add_argument("phase", choices=("reference", "search", "confirm", "resolution"))
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--device", choices=("cpu", "rocm"), default="cpu")
    p.add_argument("--data", type=Path, default=os.getenv("REPO_RUN_DATA"))
    p.add_argument("--output", type=Path)
    p.add_argument("--width", type=int)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--lr", type=float, choices=RATES)
    p.add_argument("--steps", type=int)
    p.add_argument(
        "--lock", action="append", help="arm,lr,steps for paired confirmation"
    )
    a = p.parse_args(argv)
    gpu = a.device == "rocm"
    widths = (128, 256) if gpu else (16, 32)
    width = a.width or widths[-1]
    if a.phase == "reference" and any((a.arm, a.lr, a.steps)):
        p.error("reference schedule is fixed")
    if a.phase == "confirm" and not a.lock and not (a.arm and a.lr and a.steps):
        p.error("confirmation requires a locked arm, lr and steps")
    if width not in widths or not a.data:
        p.error(f"provide data and one width from {widths}")
    limit = a.steps or (512 if gpu else 64)
    trials = [
        (arm, lr, limit)
        for arm in ([a.arm] if a.arm else ARMS)
        for lr in ([a.lr] if a.lr else RATES)
    ]
    if a.lock:
        require(
            a.phase in ("confirm", "resolution") and not any((a.lr, a.arm, a.steps)),
            "use locked settings for confirmation or resolution",
        )
        trials = [
            (arm, float(lr), int(n)) for arm, lr, n in (v.split(",") for v in a.lock)
        ]
        require(len({x[0] for x in trials}) == len(trials), "duplicate arm")
    for arm, lr, n in trials:
        require(
            arm in ARMS
            and lr in RATES
            and 0 < n <= (1024 if gpu else 128)
            and n % (16 if gpu else 2) == 0,
            "invalid trial",
        )
    if a.phase == "resolution":
        require(
            a.lock and len({n for _, _, n in trials}) == 1 and trials[0][2] <= 32,
            "resolution requires common locked length up to 32",
        )
    if gpu and a.phase == "search":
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
        ):
            if root:
                corpus.append(root, row)
            if gpu and a.phase != "reference":
                packed.append(row)
            else:
                task.emit(row)
        if packed:
            if a.phase == "confirm":
                result = dict(packed[0])
                for key in ("arm", "lr", "checkpoints", "loss", "trainable"):
                    result.pop(key)
                result["locked"] = [
                    [r["arm"], r["lr"], r["checkpoints"][0], r["loss"][0]]
                    for r in packed
                ]
                task.emit(result)
            else:
                task.emit(pack(packed))
    except Exception as exc:
        if root:
            corpus.append(
                root, dict(meta, phase=a.phase, seed=a.seed, error=type(exc).__name__)
            )
        raise

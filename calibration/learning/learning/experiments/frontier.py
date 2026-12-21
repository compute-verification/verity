"""Frozen enwik8-v1 reference sweeps at matched dense MAC budgets."""

import argparse
import math
import os
from pathlib import Path

import torch

from .. import require, task
from ..shared.decoder import Decoder
from ..shared.device import setup
from .gain import compute

VERSION = "enwik8-v1"
# Budgets in updates of the original width-256 six-layer reference.
GRID = (
    64,
    128,
    256,
    512,
    768,
    1024,
    1280,
    1536,
    1792,
    2048,
    2304,
    2560,
    3072,
    3584,
    4096,
    5120,
    6144,
)
CHECK = (1408, 1920, 2253, 2816, 3840)
RECIPES = (
    (256, 6, "adamw", 0.001, "flat"),
    (256, 6, "adamw", 0.002, "flat"),
    (256, 6, "adamw", 0.002, "cosine"),
    (256, 6, "radam", 0.002, "cosine"),
    (192, 6, "adamw", 0.002, "cosine"),
    (256, 4, "adamw", 0.002, "cosine"),
    (256, 8, "adamw", 0.002, "cosine"),
    (384, 6, "adamw", 0.002, "cosine"),
)


def schedule(index):
    d, h, *_ = RECIPES[index]

    def price(w, l):
        return compute({"width": w, "depth": l, "batch": 64, "context": 256}, 1)

    return [(u, round(u * price(256, 6) / price(d, h))) for u in sorted(GRID + CHECK)]


def sweep(index, seed, train, valid, smoke):
    d, h, algorithm, rate, policy = RECIPES[index]
    profile = schedule(index)
    batch, ctx = 64, 256
    if smoke:
        batch, ctx, d, h, profile = 2, 16, 32, 2, [(1, 1), (2, 2), (3, 3)]
    device = train.device
    torch.manual_seed(seed)
    model = Decoder(d, h, ctx).to(device)
    opt = (torch.optim.AdamW if algorithm == "adamw" else torch.optim.RAdam)(
        model.parameters(), lr=rate, betas=(0.9, 0.95), weight_decay=0.01
    )
    length = profile[-1][1]
    starts = torch.randint(
        0,
        72000000 - ctx,
        (length, batch),
        generator=torch.Generator().manual_seed(seed + 100),
    ).to(device)
    panels = []
    for part in valid.chunk(2):
        idx = torch.linspace(
            0, len(part) - ctx - 1, (1 if smoke else 8) * batch, dtype=torch.float64
        )
        panels.append(task.windows(part, idx.long().view(-1, batch).to(device), ctx))

    def loss(m, x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            return m(x)

    def score():
        return [task.evaluate(loss, model, p) for p in panels]

    initial = score()
    scores = []
    checks = {n for _, n in profile}
    for step, indices in enumerate(starts, 1):
        if policy == "cosine":
            opt.param_groups[0]["lr"] = rate * (
                0.55 + 0.45 * math.cos(math.pi * (step - 1) / length)
            )
        opt.zero_grad(set_to_none=True)
        loss(model, task.windows(train, indices, ctx)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in checks:
            scores.append(score())
    require(len(scores) == len(profile), "missing samples")
    return {
        "task": "smoke" if smoke else VERSION,
        "recipe": index,
        "seed": seed,
        "width": d,
        "depth": h,
        "batch": batch,
        "context": ctx,
        "optimizer": algorithm,
        "lr": rate,
        "schedule": policy,
        "profile": profile,
        "initial": initial,
        "scores": scores,
    }


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--recipe", type=int, choices=range(len(RECIPES)), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    meta = {}
    device = setup(not a.smoke, meta)
    task.emit(
        dict(
            meta,
            **sweep(
                a.recipe,
                a.seed,
                *task.data(Path(os.environ["REPO_RUN_DATA"]), device),
                a.smoke,
            ),
        )
    )

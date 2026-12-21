"""Frozen enwik8-v1 reference sweeps at matched dense MAC budgets."""

import argparse
import os
from pathlib import Path

import torch

from .. import require
from ..device import setup
from ..programs.transformer import Decoder
from ..tasks import enwik8 as task
from ..train import loss
from ..train import train as fit_model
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
LONG_GRID = (7168, 8192, 10240, 12288, 14336, 16384, 18432, 20480, 22528, 24576)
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


def schedule(index, *, extended=False):
    d, h, *_ = RECIPES[index]

    def price(w, l):
        return compute({"width": w, "depth": l, "batch": 64, "context": 256}, 1)

    grid = GRID + CHECK + (LONG_GRID if extended else ())
    return [(u, round(u * price(256, 6) / price(d, h))) for u in sorted(grid)]


def sweep(index, seed, train, valid, smoke, *, extended=False):
    d, h, algorithm, rate, policy = RECIPES[index]
    profile = schedule(index, extended=extended)
    batch, ctx = 64, 256
    if smoke:
        batch, ctx, d, h, profile = 2, 16, 32, 2, [(1, 1), (2, 2), (3, 3)]
    device = train.device
    torch.manual_seed(seed)
    model = Decoder(d, h, ctx).to(device)
    length = profile[-1][1]
    panels = [
        task.panel(part, 1 if smoke else 8, batch, ctx) for part in valid.chunk(2)
    ]

    def score(model):
        return [task.evaluate(loss, model, p) for p in panels]

    initial = score(model)
    require(policy in ("flat", "cosine"), "unknown schedule")
    scores = fit_model(
        model,
        task.batches(train, seed, length, batch, ctx),
        rate,
        [n for _, n in profile],
        score,
        optimizer=algorithm,
        cosine_steps=length if policy == "cosine" else None,
    )
    version = VERSION + "-long" if extended else VERSION
    return {
        "task": "smoke" if smoke else version,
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
    p.add_argument(
        "--extended",
        action="store_true",
        help="separate 4x schedule for long-horizon sensitivity",
    )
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
                extended=a.extended,
            ),
        )
    )

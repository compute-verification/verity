"""Frozen enwik8-jax-v2 reference sweeps at matched dense MAC budgets."""

import argparse
import os
from pathlib import Path

import numpy as np

from .. import require
from ..device import setup
from ..matrices import pretraining_macs
from ..programs.decoder import Decoder
from ..tasks import enwik8 as task
from ..train import scorer
from ..train import train as fit_model

VERSION = "enwik8-jax-v2"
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
        return pretraining_macs(
            {"width": w, "depth": l, "batch": 64, "context": 256}, 1
        )

    grid = GRID + CHECK + (LONG_GRID if extended else ())
    return [(u, round(u * price(256, 6) / price(d, h))) for u in sorted(grid)]


def sweep(index, seed, train, valid, smoke, *, extended=False, horizons=None):
    d, h, algorithm, rate, policy = RECIPES[index]
    profile = schedule(index, extended=extended)
    batch, ctx = 64, 256
    if smoke:
        batch, ctx, d, h, profile = 2, 16, 32, 2, [(1, 1), (2, 2), (3, 3)]
    if horizons is not None:
        require(
            not extended and horizons and len(set(horizons)) == len(horizons),
            "invalid horizons",
        )
        profile = [(u, n) for u, n in profile if u in horizons]
        require(len(profile) == len(horizons), "unknown budget")
    decoder = Decoder(d, h, ctx)
    model = decoder.init(seed)
    panels = [
        scorer(decoder, task.panel(part, 1 if smoke else 8, batch, ctx))
        for part in np.split(valid, 2)
    ]

    def score(p):
        return [evaluate(p) for evaluate in panels]

    initial = score(model)
    require(policy in ("flat", "cosine"), "unknown schedule")

    def run(start, checks):
        length = checks[-1]
        return fit_model(
            decoder,
            start,
            task.batches(train, seed, length, batch, ctx),
            rate,
            checks,
            score,
            arm="full" if algorithm == "adamw" else algorithm,
            cooldown=length if policy == "cosine" else 0,
        )[1]

    if horizons is None:
        scores = run(model, [n for _, n in profile])
        version = VERSION + "-long" if extended else VERSION
    else:
        # Share initialization and the text stream. Fit each schedule to its own budget.
        scores = [run(model, [n])[0] for _, n in profile]
        version = VERSION + "-endpoints"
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
    p = argparse.ArgumentParser(
        prog="verity calibrate learning frontier",
        description="Measure one enwik8 pre-training recipe at matched compute budgets. Emit one JSON row.",
    )
    p.add_argument("--recipe", type=int, choices=range(len(RECIPES)), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="run the small CPU check instead of the ROCm study",
    )
    p.add_argument(
        "--data",
        type=Path,
        default=os.getenv("REPO_RUN_DATA"),
        help="development data directory (default REPO_RUN_DATA)",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        help="refit the schedule independently to end at each listed budget",
    )
    mode.add_argument(
        "--extended",
        action="store_true",
        help="separate 4x schedule for long-horizon sensitivity",
    )
    a = p.parse_args(argv)
    if not a.data:
        p.error("provide --data or REPO_RUN_DATA")
    meta = {}
    device = setup(not a.smoke, meta)
    task.emit(
        dict(
            meta,
            **sweep(
                a.recipe,
                a.seed,
                *task.data(a.data, device),
                a.smoke,
                extended=a.extended,
                horizons=a.horizons,
            ),
        )
    )

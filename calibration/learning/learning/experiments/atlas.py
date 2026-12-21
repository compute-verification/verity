"""Generate structural observations with synthetic inputs and no training data."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch import nn

from .. import corpus
from ..programs.layers import Experts, Recurrent, SwiGLU
from ..programs.objectives import Distill, Rollout
from ..programs.steps import SGD, AdamW, Muon, training_step
from ..programs.transformer import Block, Decoder
from ..programs.updates import adapt
from ..structure import analyze

RECIPES = (
    "full",
    "scale",
    "scale-norm-4bit",
    "spread",
    "gqa",
    "experts",
    "gru",
    "distill",
    "rollout",
)
OPTIMIZERS = {"adamw": AdamW, "sgd": SGD, "muon": Muon}


def example(recipe, *, width, depth, context, batch):
    def decoder(**kwargs):
        return Decoder(width, depth, context, **kwargs)

    tokens = torch.randint(256, (batch, context + 1))
    if recipe == "gqa":
        block = partial(
            Block, heads=4, kv_heads=2, rope=True, norm=nn.RMSNorm, ff=SwiGLU
        )
        return decoder(block=block, norm=nn.RMSNorm, positions=False), tokens
    if recipe == "experts":
        return decoder(block=partial(Block, heads=2, ff=Experts)), tokens
    if recipe == "gru":
        return decoder(block=Recurrent, positions=False), tokens
    if recipe == "distill":
        return Distill(decoder(), decoder()), tokens[:, :-1]
    if recipe == "rollout":
        horizon = min(context, 4)
        noise = -torch.empty(batch, horizon, 256).exponential_().log()
        return Rollout(decoder()), (tokens[:, :-horizon], tokens[:, -horizon:], noise)
    return adapt(decoder(), recipe), tokens


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipes", nargs="+", choices=RECIPES)
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="adamw")
    for name, default in dict(width=32, depth=6, context=16, batch=2).items():
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument(
        "--output", type=Path, help="store the tensor graphs and an index"
    )
    parser.add_argument(
        "--dots", action="store_true", help="compile and count reference dot circuits"
    )
    parser.add_argument(
        "--survey",
        action="store_true",
        help="count covered arithmetic and record compiler refusals",
    )
    args = parser.parse_args(argv)
    if args.dots and not args.output:
        parser.error("--dots requires --output")
    shape = {k: getattr(args, k) for k in ("width", "depth", "context", "batch")}
    if min(shape.values()) < 1:
        parser.error("all dimensions must be positive")
    for name in args.recipes:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model, batch = example(name, **shape)
            step, inputs = training_step(model, batch, OPTIMIZERS[args.optimizer]())
            report = analyze(
                step,
                *inputs,
                circuits=args.output if args.dots else None,
                survey=args.survey,
            )
        summary = report["summary"].copy()
        summary.pop("operations")
        row = dict(
            recipe=name,
            optimizer=args.optimizer,
            torch=torch.__version__,
            **shape,
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            **summary,
        )
        if args.output:
            row["graph"] = corpus.store(args.output, "structures", report)
            corpus.append(args.output, row)
        print(json.dumps(row), flush=True)

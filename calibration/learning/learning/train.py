"""Ordinary PyTorch training. A program provides a scalar loss and an optional readout."""

import math

import torch

from . import require


def loss(model, x):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        return model(x)


def train(
    model,
    batches,
    rate,
    checkpoints,
    score,
    *,
    optimizer="adamw",
    cosine_steps=None,
    readout=None,
):
    checkpoints = tuple(checkpoints)
    require(
        checkpoints
        and tuple(sorted(set(checkpoints))) == checkpoints
        and checkpoints[0] > 0,
        "expected increasing checkpoints",
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optim = {"adamw": torch.optim.AdamW, "radam": torch.optim.RAdam}[optimizer]
    opt = optim(params, lr=rate, betas=(0.9, 0.95), weight_decay=0.01)
    curve = []
    for step, x in enumerate(batches, 1):
        if cosine_steps is not None:
            require(step <= cosine_steps, "schedule exhausted")
            opt.param_groups[0]["lr"] = rate * (
                0.55 + 0.45 * math.cos(math.pi * (step - 1) / cosine_steps)
            )
        opt.zero_grad(set_to_none=True)
        loss(model, x).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step == checkpoints[len(curve)]:
            curve.append(score(readout(model) if readout else model))
            if step == checkpoints[-1]:
                return curve
    raise ValueError("missing checkpoint")

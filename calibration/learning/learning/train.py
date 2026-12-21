"""Ordinary PyTorch training. A program provides a scalar loss and an optional readout."""

import math

import torch

from . import require


def loss(model, x):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        return model(x)


def cosine_multiplier(step, total, length):
    """One-based update. Decay only over the last length steps."""
    require(0 < step <= total and 0 <= length <= total, "invalid decay schedule")
    offset = step - 1 - (total - length)
    if offset < 0:
        return 1.0
    return 0.55 + 0.45 * math.cos(math.pi * offset / length)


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
    accumulation=1,
):
    checkpoints = tuple(checkpoints)
    require(
        checkpoints
        and tuple(sorted(set(checkpoints))) == checkpoints
        and checkpoints[0] > 0,
        "expected increasing checkpoints",
    )
    params = [p for p in model.parameters() if p.requires_grad]
    require(
        accumulation > 0 and all(n % accumulation == 0 for n in checkpoints),
        "partial accumulation",
    )
    # Readout AdamW optimizes private copies of matrices. Only the vectors
    # affect subsequent forward passes. Commit the copies once, at the end.
    delayed = {}
    groups = params
    if optimizer == "readout":
        require(len(checkpoints) == 1 and accumulation == 1, "terminal readout only")
        delayed = {p: p.detach().clone() for p in params if p.ndim == 2}
        groups = [{"params": list(delayed.values())}]
        live = [p for p in params if p not in delayed]
        if live:
            groups.append({"params": live, "lr": 0.003})
        optimizer = "adamw"
    optim = {
        "adamw": torch.optim.AdamW,
        "radam": torch.optim.RAdam,
        "sgd": torch.optim.SGD,
    }[optimizer]
    options = (
        dict(momentum=0.9, nesterov=True)
        if optimizer == "sgd"
        else dict(betas=(0.9, 0.95))
    )
    opt = optim(groups, lr=rate, weight_decay=0.01, **options)
    curve = []
    for step, x in enumerate(batches, 1):
        if cosine_steps is not None:
            opt.param_groups[0]["lr"] = rate * cosine_multiplier(
                step, checkpoints[-1], cosine_steps
            )
        if (step - 1) % accumulation == 0:
            model.zero_grad(set_to_none=True)
        value = loss(model, x)
        (value if accumulation == 1 else value / accumulation).backward()
        if step % accumulation:
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for p, copy in delayed.items():
            copy.grad = p.grad
        opt.step()
        if step == checkpoints[len(curve)]:
            if delayed:
                with torch.no_grad():
                    for p, copy in delayed.items():
                        p.copy_(copy)
            curve.append(score(readout(model) if readout else model))
            if step == checkpoints[-1]:
                return curve
    raise ValueError("missing checkpoint")

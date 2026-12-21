"""Trainable subsets, low-rank updates and their dense readout."""

import copy

import torch
from torch import nn

from .. import require

ARMS = ("full", "last", "vocab", "local", "spread")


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

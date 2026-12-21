"""One forward pass from the initial checkpoint and packed four-bit offsets."""

import torch

from .. import require
from ..programs.updates import FourBit


def vectors(model):
    """The decoder may use only the initial model and the coded offsets."""
    layers = [m for m in model.modules() if isinstance(m, FourBit)]
    require(
        layers
        and {m.offset for m in layers}
        == {p for p in model.parameters() if p.requires_grad},
        "expected only coded updates",
    )
    return layers


def encode(model):
    words = torch.cat([m.code().flatten() for m in vectors(model)])
    require(
        words.numel() % 2 == 0 and torch.isfinite(words).all().item(), "invalid code"
    )
    nibbles = (words + 8).to(torch.uint8)
    return nibbles[0::2] | (nibbles[1::2] << 4)


@torch.no_grad()
def restore(model, payload):
    """Load only the forward state into a fresh adaptation of the same checkpoint."""
    layers = vectors(model)
    require(
        payload.ndim == 1
        and payload.dtype == torch.uint8
        and payload.numel() * 2 == sum(m.offset.numel() for m in layers),
        "invalid payload",
    )
    words = torch.stack((payload & 15, payload >> 4), dim=1).flatten().float() - 8
    for layer, code in zip(
        layers, words.split([m.offset.numel() for m in layers]), strict=True
    ):
        layer.offset.copy_(code.reshape_as(layer.offset) / 64)
    return model

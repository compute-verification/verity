"""One forward pass from the initial checkpoint, fixed seed and packed offsets."""

import torch

from .. import require
from ..programs.updates import CodedFactor, FourBit


def vectors(model, *, deferred=False):
    """The decoder may use only the initial model and the coded offsets."""
    layers = [m for m in model.modules() if isinstance(m, (FourBit, CodedFactor))]
    require(
        layers
        and {m.offset for m in layers}
        == {
            p
            for p in model.parameters()
            if p.requires_grad and not (deferred and p.ndim == 2)
        }
        and len({m.bits for m in layers}) == 1,
        "expected only coded updates with one bit width",
    )
    return layers


def encode(model, *, deferred=False):
    layers = vectors(model, deferred=deferred)
    words = torch.cat([m.code().flatten() for m in layers])
    bits = layers[0].bits
    per_byte = 8 // bits
    require(
        words.numel() % per_byte == 0 and torch.isfinite(words).all().item(),
        "invalid code",
    )
    digits = (words + (1 << (bits - 1))).to(torch.uint8).reshape(-1, per_byte)
    shifts = torch.arange(per_byte, device=words.device) * bits
    return (digits << shifts).sum(1).byte()


@torch.no_grad()
def restore(model, payload, *, deferred=False):
    """Load only the forward state into a fresh adaptation of the same checkpoint."""
    layers = vectors(model, deferred=deferred)
    bits = layers[0].bits
    per_byte = 8 // bits
    require(
        payload.ndim == 1
        and payload.dtype == torch.uint8
        and payload.numel() * per_byte == sum(m.offset.numel() for m in layers),
        "invalid payload",
    )
    shifts = torch.arange(per_byte, device=payload.device) * bits
    digits = (payload[:, None] >> shifts) & ((1 << bits) - 1)
    words = digits.flatten().float() - (1 << (bits - 1))
    for layer, code in zip(
        layers, words.split([m.offset.numel() for m in layers]), strict=True
    ):
        layer.offset.copy_(code.reshape_as(layer.offset) / layer.scale)
    return model

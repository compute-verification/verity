"""Continuation programs. Steps count consumed batches, including a final dense step."""

import copy
import math
from dataclasses import dataclass
from itertools import islice

import torch
from torch import nn
from torch.nn import functional as F

from .. import require
from ..train import train

# Keep the original search grid fixed. Additional programs are opt-in.
ARMS = ("full", "last", "vocab", "local", "spread")


@dataclass(frozen=True)
class Update:
    mask: str = ""
    layers: int = 1
    rank: int = 0
    fixed: bool = False
    dense: str = ""
    optimizer: str = "adamw"
    accumulate: bool = False
    ternary: bool = False
    scale: bool = False
    bits: int = 0

    @property
    def terminal(self):
        return bool(self.dense) or self.accumulate or self.optimizer == "readout"


PROGRAMS = {
    name: Update(mask=name)
    for name in (
        "full",
        "last",
        "vocab",
        "down",
        "qkv",
        "attn-out",
        "shift",
        "norm",
        "norm-last",
        "norm-vocab",
        "norm-last-vocab",
        "attn-out-norm-last",
        "down-vocab",
    )
}
PROGRAMS.update(
    {
        "readout": Update(optimizer="readout"),
        "readout-4bit": Update(
            optimizer="readout", mask="norm", scale=True, layers=6, bits=4
        ),
        "scale": Update(scale=True, layers=6),
        "scale-norm": Update(mask="norm", scale=True, layers=6),
        "scale-norm-4bit": Update(mask="norm", scale=True, layers=6, bits=4),
        "scale-norm-last": Update(mask="norm-last", scale=True),
        "local": Update(rank=24),
        "spread": Update(layers=6, rank=4),
        "rank16_vocab": Update(mask="vocab", rank=16),
        "accumulate": Update(mask="full", accumulate=True),
        "radam": Update(mask="full", optimizer="radam"),
        "sgd": Update(mask="full", optimizer="sgd"),
        "ternary": Update(ternary=True),
        "ternary-top4": Update(ternary=True, layers=4),
        **{f"rank{r}": Update(rank=r) for r in (1, 4, 16, 64)},
    }
)
for layers, rank in ((1, 24), (2, 12), (3, 8), (4, 6), (5, 4), (6, 4), (6, 8)):
    for fixed in (False, True):
        if (layers, rank) in ((1, 24), (6, 4)) and not fixed:
            continue
        name = ("fixed" if fixed else "lora") + f"-{layers}x{rank}"
        PROGRAMS[name] = Update(layers=layers, rank=rank, fixed=fixed)
for rank in (1, 2, 4, 8, 16, 32, 64):
    for bits in (0, 2, 4):
        if bits == 0 and rank in (4, 8):
            continue  # Already in the original grid as spread and lora-6x8.
        suffix = f"-{bits}bit" if bits else ""
        PROGRAMS[f"lora-6x{rank}{suffix}"] = Update(layers=6, rank=rank, bits=bits)
for name in ("local", "spread"):
    for when in ("first", "last"):
        PROGRAMS[f"{name}-dense-{when}"] = Update(
            layers=PROGRAMS[name].layers, rank=PROGRAMS[name].rank, dense=when
        )


def parse_lock(value):
    """A continuation and its offline circuit share the same arm, rate and batch count."""
    arm, lr, n = value.split(",")
    return arm, float(lr), int(n)


def validate_trial(arm, rate, steps, *, limit=1024):
    require(arm in PROGRAMS, f"unknown program {arm!r}")
    require(
        math.isfinite(rate) and rate > 0, "learning rate must be positive and finite"
    )
    minimum = 2 if PROGRAMS[arm].dense else 1
    require(minimum <= steps <= limit, f"{arm} requires {minimum} to {limit} batches")


def quantize(offset, bits, scale):
    """Round a latent offset into a fixed signed integer code."""
    radius = 1 << (bits - 1)
    return (offset.detach() * scale).round().clamp(-radius, radius - 1)


def straight_through(layer):
    forward = layer.initial + layer.code() / layer.scale
    return forward + (layer.offset - layer.offset.detach())


class CodedFactor(nn.Linear):
    """Keep an initial factor fixed and learn a low-precision offset from it."""

    def __init__(self, *args, bits, zero=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.bits = bits
        self.scale = 64 if bits == 2 else 128
        base = torch.zeros_like(self.weight) if zero else self.weight.detach().clone()
        self.initial = nn.Parameter(base, requires_grad=False)
        nn.init.zeros_(self.weight)

    @property
    def offset(self):
        return self.weight

    def code(self):
        return quantize(self.offset, self.bits, self.scale)

    def value(self):
        return straight_through(self)

    def forward(self, x):
        return F.linear(x, self.value())


class Adapter(nn.Module):
    def __init__(self, base, rank, fixed=False, bits=0):
        super().__init__()
        self.base = base
        if bits:
            self.a = CodedFactor(
                base.in_features, rank, bias=False, device=base.weight.device, bits=bits
            )
            self.b = CodedFactor(
                rank,
                base.out_features,
                bias=False,
                device=base.weight.device,
                bits=bits,
                zero=True,
            )
            return
        self.a = nn.Linear(
            base.in_features, rank, bias=False, device=base.weight.device
        )
        self.b = nn.Linear(
            rank, base.out_features, bias=False, device=base.weight.device
        )
        self.a.requires_grad_(not fixed)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))

    def delta(self):
        if isinstance(self.a, CodedFactor):
            return self.b.value() @ self.a.value()
        return self.b.weight @ self.a.weight


class FourBit(nn.Module):
    """Change a frozen vector by signed multiples of 1/64. Use a straight-through gradient."""

    bits = 4
    scale = 64

    def __init__(self, initial):
        super().__init__()
        self.initial = nn.Parameter(initial.detach(), requires_grad=False)
        self.offset = nn.Parameter(torch.zeros_like(initial))

    def code(self):
        return quantize(self.offset, self.bits, self.scale)

    def decode(self, code):
        return self.initial + code / 64

    def forward(self):
        return straight_through(self)


class CodedNorm(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.shape, self.eps = base.normalized_shape, base.eps
        self.weight = FourBit(base.weight)
        self.bias = FourBit(base.bias)

    def forward(self, x):
        return F.layer_norm(x, self.shape, self.weight(), self.bias(), self.eps)

    def merge(self):
        layer = nn.LayerNorm(self.shape, eps=self.eps, device="meta")
        layer.weight = nn.Parameter(self.weight())
        layer.bias = nn.Parameter(self.bias())
        return layer


class ChannelScale(nn.Module):
    """Change the input channels of a frozen projection, folding once for readout."""

    def __init__(self, base, *, coded=False):
        super().__init__()
        self.base = base
        ones = base.weight.new_ones(base.in_features)
        self.gain = FourBit(ones) if coded else nn.Parameter(ones)

    def vector(self):
        return self.gain() if isinstance(self.gain, FourBit) else self.gain

    def forward(self, x):
        return self.base(x * self.vector().to(x.dtype))


class Ternary(nn.Module):
    """Top 15% absolute latent entries, one magnitude per matrix, straight-through gradient."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.latent = nn.Parameter(torch.zeros_like(base.weight))

    def code(self):
        v = self.latent.detach().flatten()
        k = max(1, 3 * v.numel() // 20)
        values, idx = v.abs().topk(k)
        signs = torch.zeros_like(v).scatter_(0, idx, v[idx].sign())
        return signs.view_as(self.latent), values.mean()

    def delta(self):
        signs, scale = self.code()
        return signs * scale + (self.latent - self.latent.detach())

    def forward(self, x):
        return F.linear(x, self.base.weight + self.delta())


def adapt(start, arm):
    require(arm in PROGRAMS, "unknown method")
    rule = PROGRAMS[arm]
    model = copy.deepcopy(start).requires_grad_(rule.mask == "full")
    last = model.blocks[-1]
    mask = rule.mask
    if mask == "last":
        last.requires_grad_(True)
    if "vocab" in mask:
        model.vocab.requires_grad_(True)
    if "down" in mask:
        last.ff[2].requires_grad_(True)
    if "attn-out" in mask:
        last.out.requires_grad_(True)
    if mask == "qkv":
        last.qkv.requires_grad_(True)
    if rule.bits and rule.scale:
        for name, layer in list(model.named_modules()):
            if isinstance(layer, nn.LayerNorm):
                model.set_submodule(name, CodedNorm(layer))
    elif "norm" in mask or mask == "shift":
        for layer in (last if "norm-last" in mask else model).modules():
            if isinstance(layer, nn.LayerNorm):
                layer.bias.requires_grad_(True)
                layer.weight.requires_grad_(mask != "shift")
        if "norm-last" in mask:
            model.norm.requires_grad_(True)
    if rule.scale:
        require(rule.layers <= len(model.blocks), "insufficient depth")
        for b in model.blocks[-rule.layers :]:
            b.ff[2] = ChannelScale(b.ff[2], coded=bool(rule.bits))
            b.out = ChannelScale(b.out, coded=bool(rule.bits))
    if rule.rank or rule.ternary:
        require(rule.layers <= len(model.blocks), "insufficient depth")
        for b in model.blocks[-rule.layers :]:
            for owner, key in [(b, "qkv"), (b, "out"), (b.ff, "0"), (b.ff, "2")]:
                base = getattr(owner, key)
                wrapped = (
                    Ternary(base)
                    if rule.ternary
                    else Adapter(base, rule.rank, rule.fixed, rule.bits)
                )
                setattr(owner, key, wrapped)
    if rule.optimizer == "readout":
        # Compute gradients of the original matrices but never feed updates back.
        for p in model.parameters():
            if p.ndim == 2:
                p.requires_grad_(True)
    return model


@torch.no_grad()
def predictor(model):
    if not any(
        isinstance(m, (Adapter, Ternary, ChannelScale)) for m in model.modules()
    ):
        return model
    merged = copy.deepcopy(model)
    for name, m in list(merged.named_modules()):
        if isinstance(m, CodedNorm):
            merged.set_submodule(name, m.merge())
        elif isinstance(m, (Adapter, Ternary, ChannelScale)):
            if isinstance(m, ChannelScale):
                m.base.weight.mul_(m.vector())
            else:
                m.base.weight.add_(m.delta())
            merged.set_submodule(name, m.base)
    return merged


def phases(model, arm, steps, rate):
    """Yield the same model in execution order. Each phase gets fresh optimizer state."""
    rule = PROGRAMS[arm]
    require(steps >= 1 and (not rule.dense or steps >= 2), "too few batches")
    if not rule.dense:
        yield steps, rate, rule.optimizer, rule.accumulate
        return
    for dense in (rule.dense == "first", rule.dense == "last"):
        model.requires_grad_(dense)
        for layer in model.modules():
            if isinstance(layer, Adapter):
                layer.a.requires_grad_(not dense)
                layer.b.requires_grad_(not dense)
        yield (
            (1, 0.0003, "adamw", False) if dense else (steps - 1, rate, "adamw", False)
        )


def run_program(model, arm, batches, rate, steps, checks, score):
    require(
        not PROGRAMS[arm].terminal or checks == [steps], "requires one terminal score"
    )
    stream = iter(batches)
    result = []
    done = 0
    for count, lr, optimizer, accumulate in phases(model, arm, steps, rate):
        local = [n - done for n in checks if done < n <= done + count]
        # An intermediate phase does not score or materialize a merged model.
        values = train(
            model,
            islice(stream, count),
            lr,
            local or [count],
            score if local else lambda _: None,
            optimizer=optimizer,
            readout=predictor if local else None,
            accumulation=count if accumulate else 1,
        )
        if local:
            result.extend(values)
        done += count
    require(len(result) == len(checks), "missing scores")
    return result

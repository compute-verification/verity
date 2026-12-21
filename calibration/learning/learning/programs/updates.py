"""Continuation settings shared by training and circuit accounting."""

import math
from dataclasses import dataclass

from .. import require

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


def phases(arm, steps, rate):
    rule = PROGRAMS[arm]
    validate_trial(arm, rate, steps, limit=max(steps, 1024))
    if not rule.dense:
        yield steps, rate, rule.optimizer, rule.accumulate
        return
    for dense in (rule.dense == "first", rule.dense == "last"):
        yield (
            (1, 0.0003, "adamw", False) if dense else (steps - 1, rate, "adamw", False)
        )

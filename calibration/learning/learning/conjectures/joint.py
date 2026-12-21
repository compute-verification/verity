"""Bound jointly hard projection work by replaying one group of sequences at a time.

Conditional on exact forward replay, independent source words and the stated
reuse bound. Charge dot products here. Other operations must fit the remainder.
"""

import argparse
import json
from fractions import Fraction
from math import prod
from pathlib import Path

import torch

from .. import corpus, require
from ..programs.transformer import Decoder
from ..programs.updates import PROGRAMS, adapt
from ..witnesses.projections import WORD
from .coverage import BATCH, CONTEXT, DEPTH, WIDTH, profile

BUDGET = 536_700_000_000_000
FMA = 12_615
REFERENCE = 16 * BATCH * CONTEXT * (12 * DEPTH * WIDTH**2 + 256 * WIDTH) * FMA
FLOOR = (REFERENCE + 99) // 100


def touched(tokens, extra, reuse, bits, beta):
    """Maximize tokens*w + reuse*a over w ≤ extra and 16β(w+a) ≤ bits."""
    require(0 < beta <= 1, "rate must be in (0,1]")
    words = bits // (WORD * beta)
    return reuse * words + max(tokens - reuse, 0) * min(extra, words)


def forward_dots(root, row, groups):
    """Partition the stored forward products through the output head by sequence."""
    (phase,) = row["phases"]
    require(phase["batches"] == row["steps"], "expected one repeating phase")
    ops = corpus.read(root, "graphs", phase["graph"])["products"]
    gates = macs = 0
    for op in ops:
        m, d, n = op["shape"]
        outputs = m * n * op["copies"]
        require(outputs % groups == 0, "nonuniform replay groups")
        gates += outputs // groups * op["gates"]
        if "projection" in op:
            macs += prod(op["shape"]) * op["copies"]
        if op.get("projection") == "vocab":
            require(
                macs * row["steps"] == row["projection_macs"], "incomplete forward pass"
            )
            return gates
    raise ValueError("missing output projection")


def analyze(root, row, sequences=16, beta=Fraction(1, 2), budget=BUDGET):
    arm = row["arm"]
    rule = PROGRAMS[arm]
    require(
        (rule.rank and not rule.mask and not rule.terminal) or rule.scale or rule.optimizer == "readout",
        "use a build of plain LoRA, channel scaling or deferred readout",
    )
    batch = row["update_batch"]
    require(
        sequences > 0 and batch % sequences == 0,
        "group size must divide the update batch",
    )
    groups = batch // sequences
    dots = forward_dots(root, row, groups)
    total, _, extra, _, _ = profile(arm, batch)
    tokens = sequences * CONTEXT
    if rule.scale or rule.optimizer == "readout":
        # The frozen checkpoint supplies everything except the gains and
        # any trainable normalization parameters. No optimizer state is read.
        with torch.device("meta"):
            model = adapt(Decoder(WIDTH, DEPTH, CONTEXT), arm)
        scalars = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad and (rule.optimizer != "readout" or p.ndim != 2)
        )
        bits = scalars * (rule.bits or 32)
    else:
        bits = (rule.bits or WORD) * extra
        # A single factor entry can be decoded using just its own offset.
        # When that is strictly cheaper than the conjectured price, no
        # such word may belong to a jointly hard collection.
        if rule.bits and rule.bits < WORD * beta:
            extra = 0
    reuse = 4 * WIDTH + rule.rank
    cap = min(tokens * total, touched(tokens, extra, reuse, bits, beta))
    gates = groups * row["steps"] * cap * FMA
    return dict(
        arm=arm,
        steps=row["steps"],
        lr=row["lr"],
        sequences=sequences,
        beta=str(beta),
        budget=budget,
        advice_bits=bits,
        max_other_reuse=reuse,
        dot_gates=dots,
        remaining_gates=budget - dots,
        conditional_gate_cap=gates if dots <= budget else None,
        reference_gates=REFERENCE,
        trial_floor=FLOOR,
    )


def main(argv):
    p = argparse.ArgumentParser(
        prog="verity calibrate learning replay-bound", description=__doc__
    )
    p.add_argument(
        "run", type=Path, help="build of plain LoRA, channel scaling or deferred readout programs"
    )
    p.add_argument(
        "--sequences",
        type=int,
        default=16,
        help="sequences per replay group (default 16)",
    )
    p.add_argument(
        "--beta",
        type=Fraction,
        default=Fraction(1, 2),
        help="bits per distinct source bit (default 1/2)",
    )
    p.add_argument("--c", type=int, default=BUDGET, help="gate budget for each decoder")
    a = p.parse_args(argv)
    if a.c < 0 or not 0 < a.beta <= 1:
        p.error("require c ≥ 0 and 0 < beta ≤ 1")
    with (a.run / "evaluations.jsonl").open() as file:
        for line in file:
            try:
                result = analyze(a.run, json.loads(line), a.sequences, a.beta, a.c)
            except ValueError as error:
                p.error(str(error))
            print(json.dumps(result))

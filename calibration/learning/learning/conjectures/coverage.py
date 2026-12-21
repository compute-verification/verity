"""Screen existing enwik8-v1 grades with forward projection weight witnesses.

Costs here count matrix MACs. Logical initial BF16 weight views are free.
No circuit compilation or inference of a lower bound from failed searches.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import torch

from .. import require
from ..experiments.frontier import VERSION
from ..matrices import layout, macs
from ..programs.transformer import Decoder
from ..programs.updates import ARMS, Adapter, adapt

WIDTH, DEPTH, BATCH, CONTEXT = 256, 6, 64, 256
TOKENS = BATCH * CONTEXT
ADVICE = 2**20
WORD = 16
PAD = TOKENS * WIDTH**2  # One frozen square projection on the whole batch.


@lru_cache(None)
def profile(arm):
    """Each forward projection matrix is applied once per token in this family."""
    with torch.device("meta"):
        model = adapt(Decoder(WIDTH, DEPTH, CONTEXT), arm)
    weights = [m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)]
    weights.append(model.vocab.weight)  # Tied output projection only, excluding gather.
    # Conservatively supply all adapter words, including their initial values.
    extra = sum(
        m.a.weight.numel() + m.b.weight.numel()
        for m in model.modules()
        if isinstance(m, Adapter)
    )
    total = sum(w.numel() for w in weights)
    trained = sum(w.numel() for w in weights if w.requires_grad)
    forward, backward, merge = map(macs, layout(arm, WIDTH, DEPTH, BATCH, CONTEXT))
    attention = 2 * DEPTH * TOKENS * CONTEXT * WIDTH
    require(total * TOKENS + attention == forward, "review projection coverage")
    return total, trained, extra, forward + backward, merge


def witness(arm, steps, advice=ADVICE):
    """Project free initial words, then supply whole weight words once per use in time."""
    require(steps > 0 and advice >= 0, "invalid witness budget")
    total, trained, extra, update, merge = profile(arm)
    unknown = (steps - 1) * trained + extra
    sent = min(unknown, advice // WORD)
    residual = (unknown - sent) * TOKENS
    mass = steps * total * TOKENS
    # For 90% coverage, 10 * residual <= mass + padding.
    padding = (max(0, 10 * residual - mass) + PAD - 1) // PAD * PAD
    return dict(
        macs=steps * update + merge,
        projection_macs=mass,
        advice_bits=sent * WORD,
        uncovered_macs=residual,
        pad_macs=padding,
    )


def screen(grade):
    require(
        grade["task"] == VERSION
        and grade["recipes"] == [4, 5]
        and grade["seeds"] == list(range(12201, 12205)),
        "expected frozen enwik8-v1 replication",
    )
    h = profile("full")[0] * TOKENS
    floor = 20 * profile("full")[3]
    rows = []
    for r in grade["results"]:
        if r["gain"] != 1.1:
            continue
        require(
            r["arm"] in ARMS and r["phase"] in ("search", "confirm", "resolution"),
            "unexpected trial",
        )
        w = witness(r["arm"], r["step"])
        hit = r["decision"] == "pass"
        rows.append(
            dict(
                **r,
                **w,
                padded_share_hit=hit and w["macs"] + w["pad_macs"] < floor,
                absolute_hit=hit and w["macs"] < floor and w["uncovered_macs"] <= h,
            )
        )
    return dict(unit="matrix MAC proxy", floor=floor, allowance=h, results=rows)


def main(argv):
    p = argparse.ArgumentParser(prog="verity calibrate learning coverage")
    p.add_argument(
        "grade", type=Path, help="JSON emitted by regrade with the frozen replicas"
    )
    print(json.dumps(screen(json.loads(p.parse_args(argv).grade.read_text()))))

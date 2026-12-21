"""Screen existing enwik8-v1 grades with forward projection weight witnesses.

Costs here count matrix MACs. Logical initial BF16 weight views are free.
No circuit compilation or inference of a lower bound from failed searches.
"""

import argparse
import json
from fractions import Fraction
from functools import lru_cache
from math import prod
from pathlib import Path

from .. import require
from ..experiments.frontier import VERSION
from ..matrices import macs, products
from ..programs.updates import PROGRAMS
from ..witnesses.projections import WORD as WORD
from ..witnesses.projections import coverage, schedule

WIDTH, DEPTH, BATCH, CONTEXT = 256, 6, 64, 256
TOKENS = BATCH * CONTEXT
ADVICE = 2**20
PAD = TOKENS * WIDTH**2  # One frozen square projection on the whole batch.


@lru_cache(None)
def profile(arm, batch=BATCH):
    """Each forward projection matrix is applied once per token in this family."""
    matrices = schedule(arm, 3)["matrices"].values()
    total = sum(prod(m["shape"]) for m in matrices)
    extra = sum(prod(m["shape"]) for m in matrices if m["extra"])
    trained = sum(prod(m["shape"]) for m in matrices if m["changes"])
    step, once, _ = products(arm, batch=batch)
    return total, trained, extra, macs(step), macs(once)


def allowance():
    """One reference batch of forward projection MACs, fixed for all candidates."""
    return profile("full")[0] * TOKENS


def witness(arm, steps, advice=ADVICE, *, batch=BATCH):
    """Project free initial words, then supply whole weight words once per use in time."""
    require(steps > 0 and advice >= 0, "invalid witness budget")
    require(type(batch) is int and 1 <= batch <= BATCH, "invalid continuation batch")
    total, _, _, update, fixed = profile(arm, batch)
    offset = products(arm, batch=batch)[2]
    sent, missing = coverage(schedule(arm, steps), advice)
    tokens = batch * CONTEXT
    residual = missing * tokens
    mass = steps * total * tokens
    # For 90% coverage, 10 * residual <= mass + padding.
    padding = (max(0, 10 * residual - mass) + PAD - 1) // PAD * PAD
    return dict(
        macs=(steps - offset) * update + fixed,
        projection_macs=mass,
        advice_bits=sent,
        uncovered_macs=residual,
        uncovered_over_allowance=str(Fraction(residual, allowance())),
        pad_macs=padding,
    )


def screen(grade):
    require(
        grade["task"] == VERSION
        and grade["recipes"] == [4, 5]
        and grade["seeds"] == list(range(12201, 12205)),
        "expected frozen enwik8-v1 replication",
    )
    h = allowance()
    floor = 20 * profile("full")[3]
    rows = []
    for r in grade["results"]:
        if r["gain"] != 1.1:
            continue
        require(
            r["arm"] in PROGRAMS and r["phase"] in ("search", "confirm", "resolution"),
            "unexpected trial",
        )
        w = witness(r["arm"], r["step"], batch=r.get("update_batch", BATCH))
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

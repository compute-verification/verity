"""circuit-check's bindings of `operations.moe.router`, at the smallest statics that run each score and routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.moe import router as R

    softmax = [bind(R.ExpertRouter, E=8, TOPK=2, SCORE="softmax", RENORM=renorm, SCALE=None, ROUTINE="warp", VPT=4)
               for renorm in (False, True)]
    sigmoid = [bind(R.ExpertRouter, E=8, TOPK=2, SCORE="sigmoid_bias", RENORM=True, SCALE=2.5, ROUTINE=routine, VPT=None)
               for routine in R.ROUTINES["sigmoid_bias"]]
    return [*softmax, *sigmoid]

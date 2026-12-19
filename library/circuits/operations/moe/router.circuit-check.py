"""circuit-check's bindings of `operations.moe.router`, at the smallest statics that run each score and routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.moe import router as R

    softmax = [bind(R.ExpertRouter, experts=8, k=2, score="softmax", renormalize=renormalize, scale=None, routine="vllm",
                    values_per_thread=4) for renormalize in (False, True)]
    sigmoid = [bind(R.ExpertRouter, experts=8, k=2, score="sigmoid_bias", renormalize=True, scale=2.5, routine=routine,
                    values_per_thread=None) for routine in R.ROUTINES["sigmoid_bias"]]
    return [*softmax, *sigmoid]

"""circuit-check's bindings of `verity_vllm.definitions.registry.torch_sampler`'s Definitions, in `circuit_check.targets`'
forms (`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    """torch's f32 softmax at the least row the block kernel runs at, V = 12,256 (two loads a thread and a tail of 4064: four
    elements for threads below 992, three for the rest), reaching the lanes' at KL = 2, T = 4 and 3; a row with a tail of one
    group, V = 13,312 (T = 1); and two such rows. The rows are checked by their cut (`torch_sampler.CUTS`), so the lanes those
    rows reach are bound here too."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import torch_sampler as TS

    return [
        *(bind(d, KL=KL, T=T) for d in (TS.SoftmaxF32LaneMax, TS.SoftmaxF32LaneSum) for KL, T in ((2, 4), (2, 3), (3, 1))),
        bind(TS.SoftmaxF32Row, V=12256),
        bind(TS.SoftmaxF32Row, V=13312),
        bind(TS.SoftmaxF32Rows, R=2, V=13312),
    ]

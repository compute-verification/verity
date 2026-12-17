"""circuit-check's bindings of `verity_vllm.definitions.registry.rejection_sampler`'s Definitions, in `circuit_check.targets`'
forms (`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any


def _rejection_roots() -> list[Any]:
    """vLLM V1's rejection sampler on rows of 200 (three full groups of 64 and a remainder of 8): a recovered token, a word at
    an index, a request of three drafts and the loop alone at one and three; with the groups' leaves and the xor of four."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import rejection_sampler as RS

    return [bind(RS.RecoveredToken, V=200), bind(RS.F32AtIndex, V=200), bind(RS.RejectionRandomSample, K=3, V=200),
            *(bind(RS.RejectionRandomLoop, K=k) for k in (1, 3)), *(bind(d, G=g) for d in (RS.RecoveredScoreLeaf, RS.F32PickLeaf)
                                                                  for g in (8, 64)),
            bind(RS.XorWords, N=4)]

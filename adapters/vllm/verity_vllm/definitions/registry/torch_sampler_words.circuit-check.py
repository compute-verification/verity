"""circuit-check's bindings of `verity_vllm.definitions.registry.torch_sampler_words`'s Definitions, in `circuit_check.targets`'
forms (`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any


def _word_roots() -> list[Any]:
    """The word views at the bindings above: a softmax row at the least V, the exponential row and the offset at N = 1100 on
    one multiprocessor of 256, the argmax at 200; the three row divisions at 200; and the two selects of a mixed step."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import torch_sampler_words as TW

    return [bind(TW.SoftmaxF32RowWords, V=12256), bind(TW.CurandExponentialRowWords, N=1100, SMS=1, TPS=256),
            bind(TW.CurandOffsetAfterWords, N=1100, SMS=1, TPS=256), bind(TW.F32ArgmaxNanFirstWords, V=200),
            *(bind(d, V=200) for d in (TW.F32RowDiv, TW.F32RowDivBy, TW.F32RowReciprocal)), bind(TW.TemperatureOrOne),
            bind(TW.TokenWhere)]


def _rejection_word_roots() -> list[Any]:
    """The word views of the float64 row and its offset at N = 1100 on one multiprocessor of 256, and of the recovered token
    and the request of three drafts at 200."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import torch_sampler_words as TW

    return [bind(TW.CurandUniformDoubleRowWords, N=1100, SMS=1, TPS=256), bind(TW.CurandOffsetAfterDoubleWords, N=1100, SMS=1, TPS=256),
            bind(TW.RecoveredTokenWords, V=200), bind(TW.RejectionRandomSampleWords, K=3, V=200)]

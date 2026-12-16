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


def _curand_roots() -> list[Any]:
    """torch's curand rows on one multiprocessor of 256 threads: N = 600 (the grid capped at one block, threads below 88 with
    three elements and the rest two) and N = 1100 (a second call of curand_uniform4, by threads below 76); and N = 300 on four
    of 512 (the grid at ceil(N / 256) = 2 blocks, one element a thread); with the counters, the offset and the four
    Philox widths they reach."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import torch_sampler as TS

    shapes = ((600, 1, 256), (1100, 1, 256), (300, 4, 512))
    return [
        *(bind(d, N=n, SMS=s, TPS=t) for d in (TS.CurandRandRow, TS.CurandExponentialRow, TS.CurandOffsetAfter)
          for n, s, t in shapes),
        bind(TS.CurandCounters, K=1),
        bind(TS.CurandCounters, K=2),
        *(bind(TS.CurandPhilox, W=w) for w in range(1, 5)),
    ]


def _argmax_roots() -> list[Any]:
    """torch's argmax and vLLM's p / q then argmax: one word (a lone final leaf), a final leaf of 64, three levels (4100: 64
    full groups and a remainder, then 65 candidates in a full group and one alone, then the final merge of two), and the
    division before it at 200 (three full groups and a remainder of 8, then a final merge of four); with the leaves they reach
    (the merges are `sampling_boolean`'s)."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import torch_sampler as TS

    return ([bind(TS.F32ArgmaxNanFirst, V=V) for V in (1, 64, 4100)] + [bind(TS.F32DivArgmax, V=200)]
            + [bind(TS.F32ArgmaxNanFirstLeaf, G=g, FINAL=f) for g, f in ((1, 1), (64, 1), (64, 0), (4, 0), (8, 0))])


def _word_roots() -> list[Any]:
    """The word views at the bindings above: a softmax row at the least V, the exponential row and the offset at N = 1100 on
    one multiprocessor of 256, the argmax at 200; and the three row divisions at 200."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import torch_sampler as TS

    return [bind(TS.SoftmaxF32RowWords, V=12256), bind(TS.CurandExponentialRowWords, N=1100, SMS=1, TPS=256),
            bind(TS.CurandOffsetAfterWords, N=1100, SMS=1, TPS=256), bind(TS.F32ArgmaxNanFirstWords, V=200),
            *(bind(d, V=200) for d in (TS.F32RowDiv, TS.F32RowDivBy, TS.F32RowReciprocal))]

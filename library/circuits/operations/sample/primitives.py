"""The sampler's functions on words under the ids the evaluator knows them by.

    GumbelStreamKey_v1         (seed, pos: u64) -> ``tl.randint(seed, pos)``
    GumbelNoiseLane_v1, _v2    (key, v) -> the Gumbel noise of vocabulary index v; one function, the logs' NaN never reached
    TopPNumkeep_v1             (numdup, q) -> the combine's ``min(max(numdup - u32(q), 1), numdup)``
"""
from __future__ import annotations

from verity.circuits.types import Value

from operations.math.words import F32, I32
from operations.sample.nucleus_words import keep_count
from operations.sample.random_reference import lane, stream_key
from operations.unregistered import PrimitiveDefinition

__all__ = ["GumbelNoiseLane", "GumbelNoiseLaneV2", "GumbelStreamKey", "TopPNumkeep"]

_SEED, _LANE = (("seed", Value(64)), ("pos", Value(64))), (("key", Value(32)), ("v", I32))

GumbelStreamKey = PrimitiveDefinition("GumbelStreamKey", 1, _SEED, Value(32), stream_key, conformance="exact-model-tested")
GumbelNoiseLane = PrimitiveDefinition("GumbelNoiseLane", 1, _LANE, F32, lane, conformance="exact-model-tested")
GumbelNoiseLaneV2 = PrimitiveDefinition("GumbelNoiseLane", 2, _LANE, F32, lane, conformance="exact-model-tested")
TopPNumkeep = PrimitiveDefinition("TopPNumkeep", 1, (("numdup", I32), ("q", F32)), I32, keep_count,
                                  conformance="exact-model-tested")

"""The token selects whose every gate is read, on words: the versions a dead-free program calls.

    TokenSelect_v4{V}                (logits: V bf16) -> i32     `TokenSelect_v1{V}` from chunks of 64 logits
    TopPKeepWord_v1{V,S}             (logits: V f32, top_p) -> V bits     the split top-p pipeline at the split count S
    TopPKeepWord_v2{V,S}                                         its gates that the keep bits read
    TopPMask_v4{V,S}                 (logits: V f32, top_p, splits) -> V f32     -inf outside the nucleus, and everywhere unless splits is S
    GumbelSelectF32_v3{V}            (logits: V f32, seed, pos: i64, temp) -> i32     the last lane tested for its index alone
    GumbelTopPTokenSelect_v3{V,S}    (logits: V bf16, top_p, seed, pos, temp, splits) -> i32
"""
from __future__ import annotations

from verity.circuits.defs import bind
from verity.circuits.ops.fp32 import F32AddFtz
from verity.circuits.ops.prims import const
from verity.circuits.ops.scalar import BitAnd, BitNot, F32Eq, I32Eq, SelectF32, SelectI32
from verity.circuits.refs import Coll, concat, tuple_of
from verity.circuits.types import Array, Value

from operations.math.primitives import F32GtStrict
from operations.math.words import BF16, BIT, F32, I32
from operations.sample.argmax_words import TokenSelectChunkV2, TokenSelectCombineV2, chunks
from operations.sample.nucleus_body import BodyEngine, live
from operations.sample.nucleus_keep import SPLIT_COUNTS, keep_word
from operations.sample.primitives import GumbelNoiseLane, GumbelStreamKey
from operations.sample.stochastic_words import NEG_INF, GumbelSelectStep, TemperatureScale
from operations.unregistered import composite

__all__ = ["CHUNK", "GumbelSelectF32V3", "GumbelTopPTokenSelectV3", "TokenSelectV4", "TopPKeepWord", "TopPKeepWordV2", "TopPMaskV4"]

I64 = Value(64)
#: the logits a chunk of `TokenSelect_v4` holds
CHUNK = 64


@composite("TokenSelect", 4, ["V"], lambda S: ((("logits", Array(S.V, BF16)),), I32), conformance="model-untested")
def TokenSelectV4(B, S, logits):
    """Each chunk's partial by `TokenSelectChunk_v2`, then `TokenSelectCombine_v2` from logits[0] and the partials."""
    if S.V == 1:
        return B.call(const(32, 0))
    C = min(CHUNK, S.V)
    parts = [B.call(bind(TokenSelectChunkV2, C=hi - lo), logits[lo:hi]) for lo, hi in chunks(S.V, C)]
    best = Coll(Array(len(parts), BF16), concat([p[0].refs for p in parts]))
    idx = Coll(Array(len(parts), I32), concat([p[1].refs for p in parts]))
    return B.call(bind(TokenSelectCombineV2, V=S.V, C=C), logits[0], best, idx)


def _keep_signature(S):
    return (("logits", Array(S.V, F32)), ("top_p", F32)), Array(S.V, BIT)


@composite("TopPKeepWord", 1, ["V", "S"], _keep_signature, conformance="exact-model-tested")
def TopPKeepWord(B, S, logits, top_p):
    """`nucleus_keep.keep_word` at the constant split count S, each operation a batch of its word gate over the lanes it
    touches."""
    if int(S.S) not in SPLIT_COUNTS:
        raise ValueError(f"TopPKeepWord: S = {S.S} is not a launched split count ({SPLIT_COUNTS})")
    E = BodyEngine(B)
    return E.result(keep_word(E, E.param(logits, 32), E.param(top_p, 32), E.const([int(S.S)])), 1)


@composite("TopPKeepWord", 2, ["V", "S"], _keep_signature, conformance="exact-model-tested")
def TopPKeepWordV2(B, S, logits, top_p):
    return live(B, bind(TopPKeepWord, V=S.V, S=S.S), (logits, top_p))


@composite("TopPMask", 4, ["V", "S"],
           lambda S: ((("logits", Array(S.V, F32)), ("top_p", F32), ("splits", I32)), Array(S.V, F32)),
           conformance="exact-model-tested")
def TopPMaskV4(B, S, logits, top_p, splits):
    keep = B.call(bind(TopPKeepWordV2, V=S.V, S=S.S), logits, top_p)
    ok = B.call(I32Eq, splits, B.call(const(32, int(S.S))))
    keep = B.batch(BitAnd, keep, ok, axes=(0, None))
    return B.batch(SelectF32, keep, logits, B.call(const(32, NEG_INF)), axes=(0, 0, None))


@composite("GumbelSelectF32", 3, ["V"], lambda S: ((("logits", Array(S.V, F32)), ("seed", I64), ("pos", I64), ("temp", F32)), I32),
           conformance="exact-model-tested")
def GumbelSelectF32V3(B, S, logits, seed, pos, temp):
    """`GumbelSelectStep_v1`'s scan to logits[V - 2], then the last lane's y = x + noise (x at temp 0): its index iff y > best."""
    if S.V == 1:
        return B.call(const(32, 0))
    key = B.call(GumbelStreamKey, seed, pos)
    noisy = B.call(BitNot, B.call(F32Eq, temp, B.call(const(32, 0))))
    zero = B.call(const(32, 0))
    y0 = B.call(SelectF32, noisy, B.call(F32AddFtz, logits[0], B.call(GumbelNoiseLane, key, zero)), logits[0])
    init = tuple_of(y0, zero, B.call(const(32, 1)))
    c = B.scan(GumbelSelectStep, init, xs=(logits[1:S.V - 1],), shared=(key, noisy))[0] if S.V > 2 else init
    x = logits[S.V - 1]
    y = B.call(SelectF32, noisy, B.call(F32AddFtz, x, B.call(GumbelNoiseLane, key, c[2])), x)
    return B.call(SelectI32, B.call(F32GtStrict, y, c[0]), c[2], c[1])


@composite("GumbelTopPTokenSelect", 3, ["V", "S"],
           lambda S: ((("logits", Array(S.V, BF16)), ("top_p", F32), ("seed", I64), ("pos", I64), ("temp", F32), ("splits", I32)), I32),
           conformance="exact-model-tested")
def GumbelTopPTokenSelectV3(B, S, logits, top_p, seed, pos, temp, splits):
    """Temperature, `TopPMask_v4{V,S}` and `GumbelSelectF32_v3{V}` in turn."""
    if S.V == 1:
        return B.call(const(32, 0))
    scaled = B.call(bind(TemperatureScale, V=S.V), logits, temp)
    masked = B.call(bind(TopPMaskV4, V=S.V, S=S.S), scaled, top_p, splits)
    return B.call(bind(GumbelSelectF32V3, V=S.V), masked, seed, pos, temp)

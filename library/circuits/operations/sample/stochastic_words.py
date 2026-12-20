"""vLLM's sampler on words: temperature, the top-p nucleus and the Gumbel select of one row of bf16 logits.

    TemperatureLane_v1          (x: bf16, temp, rcp: f32, skip: bit) -> f32     f32(x) / temp by `div.full.f32`; f32(x) at skip
    TemperatureScale_v1{V}      (logits: V bf16, temp) -> V f32                 skip at temp 0 or 1, the kernel's early return
    TopPMaskWordx{V}_v1         (logits: V f32, top_p: f32, splits: i32) -> V bits     the split top-p pipeline's keep bits
    TopPMaskStep_v1{V}          (i, x, keep) -> (i + 1, x where bit i of keep, else -inf)
    TopPMask_v1{V}              (logits: V f32, top_p, splits) -> V f32         the row, -inf outside the nucleus
    GumbelSelectStep_v1         ((best, best_index, i), x, key, noisy) -> the carry after lane i, and its best index
    GumbelSelectF32_v1{V}       (logits: V f32, seed, pos: i64, temp) -> i32    the first maximum of logits + noise
    GumbelTopPTokenSelect_v1{V} (logits: V bf16, top_p, seed, pos, temp, splits) -> i32     the three in turn

The keep bits are `nucleus_keep.keep_word`'s at the split count ``splits`` names, and no lane at any other value. The noise
of lane i is `GumbelNoiseLane_v1` at the stream key of (seed, pos), added with flush to zero; at temp 0 there is none.
"""
from __future__ import annotations

from functools import cache
from types import SimpleNamespace

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.codec import register_lazy_family
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.defs import PrimitiveDefinition as Primitive
from verity.circuits.ops.boolean.versions import lift_body
from verity.circuits.ops.fp32 import F32AddFtz, F32Mul
from verity.circuits.ops.mufu import DivFullRcp, DivFullScaleA
from verity.circuits.ops.prims import Bf16ToF32, const
from verity.circuits.ops.scalar import BitNot, BitOr, F32Eq, I32Add, SelectF32, SelectI32
from verity.circuits.refs import tuple_of
from verity.circuits.types import Array, Tuple, Value

from operations.math.primitives import F32GtStrict
from operations.math.words import BF16, BIT, F32, I32
from operations.sample.nucleus_body import BodyEngine, live
from operations.sample.nucleus_keep import Engine, keep_word
from operations.sample.primitives import GumbelNoiseLane, GumbelStreamKey
from operations.select.gather_words import bit_at
from operations.unregistered import PrimitiveDefinition, composite

__all__ = ["GumbelSelectF32", "GumbelSelectStep", "GumbelTopPTokenSelect", "TemperatureLane", "TemperatureScale", "TopPMask",
           "TopPMaskStep", "topp_mask_word", "topp_mask_word_on_bits"]

I64 = Value(64)
ONE, NEG_INF = 0x3F800000, 0xFF800000
_CARRY = Tuple(F32, I32, I32)


@composite("TemperatureLane", 1, [], lambda S: ((("x", BF16), ("temp", F32), ("rcp", F32), ("skip", BIT)), F32),
           conformance="exact-model-tested")
def TemperatureLane(B, S, x, temp, rcp, skip):
    xf = B.call(Bf16ToF32, x)
    return B.call(SelectF32, skip, xf, B.call(F32Mul, B.call(DivFullScaleA, xf, temp), rcp))


@composite("TemperatureScale", 1, ["V"], lambda S: ((("logits", Array(S.V, BF16)), ("temp", F32)), Array(S.V, F32)),
           conformance="exact-model-tested")
def TemperatureScale(B, S, logits, temp):
    rcp = B.call(DivFullRcp, temp)
    skip = B.call(BitOr, B.call(F32Eq, temp, B.call(const(32, 0))), B.call(F32Eq, temp, B.call(const(32, ONE))))
    return B.batch(TemperatureLane, logits, temp, rcp, skip, axes=(0, None, None, None))


@cache
def topp_mask_word(width: int) -> Primitive:
    """`TopPMaskWordx{V}`: bit v is lane v's keep bit."""
    def evaluate(*operands: int) -> int:
        E = Engine(1)
        row, top_p, splits = (np.array([x], np.uint64) for x in (operands[:width], operands[width:width + 1], operands[width + 1:]))
        keep = keep_word(E, E.free(width, 32, row), E.free(1, 32, top_p), E.free(1, 32, splits)).d.astype(bool).reshape(-1)
        return int.from_bytes(np.packbits(keep, bitorder="little").tobytes(), "little")

    return PrimitiveDefinition(f"TopPMaskWordx{width}", 1, (("logits", Array(width, F32)), ("top_p", F32), ("splits", I32)),
                               Value(width), evaluate, doc=topp_mask_word.__doc__, conformance="exact-model-tested")


def _keep_bits(B, S, logits, top_p, splits):
    E = BodyEngine(B)
    return E.result(keep_word(E, E.param(logits, 32), E.param(top_p, 32), E.param(splits, 32)), 1)


def _keep_signature(S):
    return (("logits", Array(S.V, F32)), ("top_p", F32), ("splits", I32)), Array(S.V, BIT)


_KeepOperations = CompositeDefinition("TopPKeepOperations", 1, ("V",), _keep_signature, _keep_bits, register=False)
_KeepLive = CompositeDefinition("TopPKeepLive", 1, ("V",), _keep_signature,
                                lambda B, S, *a: live(B, bind(_KeepOperations, V=S.V), a), register=False)


@cache
def topp_mask_word_on_bits(width: int) -> CompositeDefinition:
    """`TopPMaskWordx{V}_v2`, `TopPMaskWordx{V}_v1` on bits: the pipeline's word gates that the keep bits read, each its
    Boolean Definition."""
    params, ret = _keep_signature(SimpleNamespace(V=width))
    signature = tuple((n, BL.bit_type(t)) for n, t in params), BL.bit_type(ret)
    return CompositeDefinition(f"TopPMaskWordx{width}", 2, (), lambda S: signature,
                               lambda B, S, *a: lift_body(bind(_KeepLive, V=width))(B, S, *a), conformance="exact-model-tested",
                               register=False)


register_lazy_family(r"^TopPMaskWordx(\d+)_v1$", lambda m: topp_mask_word(int(m[1])))


@composite("TopPMaskStep", 1, ["V"], lambda S: ((("i", I32), ("x", F32), ("keep", Value(S.V))), Tuple(I32, F32)),
           conformance="exact-model-tested")
def TopPMaskStep(B, S, i, x, keep):
    y = B.call(SelectF32, B.call(bit_at(S.V), keep, i), x, B.call(const(32, NEG_INF)))
    return tuple_of(B.call(I32Add, i, B.call(const(32, 1))), y)


@composite("TopPMask", 1, ["V"], lambda S: ((("logits", Array(S.V, F32)), ("top_p", F32), ("splits", I32)), Array(S.V, F32)),
           conformance="exact-model-tested")
def TopPMask(B, S, logits, top_p, splits):
    keep = B.call(topp_mask_word(S.V), logits, top_p, splits)
    return B.scan(bind(TopPMaskStep, V=S.V), B.call(const(32, 0)), xs=(logits,), shared=(keep,))[1]


@composite("GumbelSelectStep", 1, [], lambda S: ((("carry", _CARRY), ("x", F32), ("key", Value(32)), ("noisy", BIT)), Tuple(_CARRY, I32)),
           conformance="exact-model-tested")
def GumbelSelectStep(B, S, carry, x, key, noisy):
    best, best_index, i = carry[0], carry[1], carry[2]
    y = B.call(SelectF32, noisy, B.call(F32AddFtz, x, B.call(GumbelNoiseLane, key, i)), x)
    greater = B.call(F32GtStrict, y, best)
    value = B.call(SelectF32, greater, y, best)
    index = B.call(SelectI32, greater, i, best_index)
    return tuple_of(tuple_of(value, index, B.call(I32Add, i, B.call(const(32, 1)))), index)


@composite("GumbelSelectF32", 1, ["V"], lambda S: ((("logits", Array(S.V, F32)), ("seed", I64), ("pos", I64), ("temp", F32)), I32),
           conformance="exact-model-tested")
def GumbelSelectF32(B, S, logits, seed, pos, temp):
    key = B.call(GumbelStreamKey, seed, pos)
    noisy = B.call(BitNot, B.call(F32Eq, temp, B.call(const(32, 0))))
    zero = B.call(const(32, 0))
    first = B.call(SelectF32, noisy, B.call(F32AddFtz, logits[0], B.call(GumbelNoiseLane, key, zero)), logits[0])
    return B.scan(GumbelSelectStep, tuple_of(first, zero, B.call(const(32, 1))), xs=(logits[1:S.V],), shared=(key, noisy))[0][1]


@composite("GumbelTopPTokenSelect", 1, ["V"],
           lambda S: ((("logits", Array(S.V, BF16)), ("top_p", F32), ("seed", I64), ("pos", I64), ("temp", F32), ("splits", I32)), I32),
           conformance="exact-model-tested")
def GumbelTopPTokenSelect(B, S, logits, top_p, seed, pos, temp, splits):
    scaled = B.call(bind(TemperatureScale, V=S.V), logits, temp)
    masked = B.call(bind(TopPMask, V=S.V), scaled, top_p, splits)
    return B.call(bind(GumbelSelectF32, V=S.V), masked, seed, pos, temp)

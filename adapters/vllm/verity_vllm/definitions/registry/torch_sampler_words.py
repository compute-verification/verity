"""`torch_sampler`'s and `rejection_sampler`'s functions on words, for a circuit whose values are words (a fold's): each the
Boolean Definition between `WordBits` and `BitsWord`, which only wire, and the division as `F32Div_v2` on each element:

    SoftmaxF32RowWords_v1{V}           (x: Array<V, W32>) -> Array<V, W32>
    CurandExponentialRowWords_v1{N,SMS,TPS} (seed: W64, offset: W64) -> Array<N, W32>
    CurandOffsetAfterWords_v1{N,SMS,TPS}    (offset: W64) -> W64
    F32ArgmaxNanFirstWords_v1{V}       (x: Array<V, W32>) -> W32
    F32RowDiv_v1{V}                    (a: Array<V, W32>, b: Array<V, W32>) -> Array<V, W32>      ``a / b``
    F32RowDivBy_v1{V}                  (a: Array<V, W32>, t: W32) -> Array<V, W32>                ``a / t``, t a CUDA tensor's word
    F32RowReciprocal_v1{V}             (a: Array<V, W32>) -> Array<V, W32>                        ``a.reciprocal()`` = 1 / a
    TemperatureOrOne_v1                (greedy: BIT, t: W32) -> W32                               ``where(greedy, 1, t)``
    TokenWhere_v1                      (greedy: BIT, argmax: W64, sample: W64) -> W64            ``where(greedy, argmax, sample)``
    CurandUniformDoubleRowWords_v1{N,SMS,TPS}, CurandOffsetAfterDoubleWords_v1{N,SMS,TPS}, RecoveredTokenWords_v1{V},
    RejectionRandomSampleWords_v1{K,V}     the Definitions above on words
"""
from __future__ import annotations

from typing import Any

from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.fp32 import F32DivV2
from verity.circuits.ops.prims import const
from verity.circuits.ops.scalar import SelectF32
from verity.circuits.population import BitsWord, WordBits
from verity.circuits.refs import Coll
from verity.circuits.types import Array, Value

from .rejection_sampler import RecoveredToken, RejectionRandomSample, rejection_cut
from .torch_words import SelectI64
from .torch_sampler import (
    _ARGMAX_RANGES,
    BIT,
    CurandExponentialRow,
    CurandOffsetAfter,
    CurandOffsetAfterDouble,
    CurandUniformDoubleRow,
    F32ArgmaxNanFirst,
    SoftmaxF32Row,
    _refuse,
    _statics,
    argmax_cut,
    curand_cut,
    cut,
    double_cut,
)

__all__ = ["CurandExponentialRowWords", "CurandOffsetAfterDoubleWords", "CurandOffsetAfterWords", "CurandUniformDoubleRowWords",
           "F32ArgmaxNanFirstWords", "F32RowDiv", "F32RowDivBy", "F32RowReciprocal", "RecoveredTokenWords",
           "RejectionRandomSampleWords", "SoftmaxF32RowWords", "TemperatureOrOne", "TokenWhere", "words"]




def _leaf_width(t: Any) -> int:
    while not isinstance(t, Value):
        t = t.elem if isinstance(t, Array) else t.fields[0]
    return t.w


def _bits(B, x: Coll, t: Any) -> Coll:
    """The words ``x`` as the Boolean type ``t`` holds them, each word's bits least significant first."""
    w = _leaf_width(BL.word_type(t))
    out = B.batch(bind(WordBits, W=w), Coll(Array(t.leaves // w, Value(w)), x.refs), axes=(0,))
    return Coll(t, out.refs)


def _words(B, y: Coll, t: Any) -> Coll:
    """The bits ``y`` of Boolean type ``t`` as its words."""
    wt = BL.word_type(t)
    w = _leaf_width(wt)
    out = B.batch(bind(BitsWord, W=w), Coll(Array(t.leaves // w, Array(w, BIT)), y.refs), axes=(0,))
    return Coll(wt, out.refs)


def words(defn: CompositeDefinition) -> CompositeDefinition:
    """``defn``'s function on words: each operand's words as bits (`WordBits`), ``defn``, each result word (`BitsWord`)."""
    def at(S):
        return bind(defn, **{k: getattr(S, k) for k in defn.statics})

    def signature(S):
        params, ret = at(S).signature()
        return tuple((k, BL.word_type(t)) for k, t in params), BL.word_type(ret)

    def body(B, S, *xs):
        d = at(S)
        params, ret = d.signature()
        return _words(B, B.call(d, *(_bits(B, x, t) for x, (_, t) in zip(xs, params))), ret)
    return CompositeDefinition(f"{defn.name}Words", 1, defn.statics, signature, body,
                               doc=f"{defn.id} on words: its operands' bits (WordBits), {defn.id}, its result's words (BitsWord)",
                               refuse=defn.refuse, conformance=defn.conformance)


SoftmaxF32RowWords = words(SoftmaxF32Row)
CurandExponentialRowWords = words(CurandExponentialRow)
CurandOffsetAfterWords = words(CurandOffsetAfter)
F32ArgmaxNanFirstWords = words(F32ArgmaxNanFirst)
CurandUniformDoubleRowWords = words(CurandUniformDoubleRow)
CurandOffsetAfterDoubleWords = words(CurandOffsetAfterDouble)
RecoveredTokenWords = words(RecoveredToken)
RejectionRandomSampleWords = words(RejectionRandomSample)

W32 = Value(32)
_ONE = 0x3F800000
_DIV = "read from torch v2.15.0's BinaryDivTrueKernel.cu and UnaryFractionKernels.cu (div_true_kernel_cuda, reciprocal_kernel_cuda)"
_DIV_CONF = f"model-untested: {_DIV}; its tests hold it to F32Div_v2 on each element"


def _word_row(S) -> Array:
    return Array(_statics(S, "V", ranges=_ARGMAX_RANGES).V, W32)


F32RowDiv = CompositeDefinition(
    "F32RowDiv", 1, ("V",), lambda S: ((("a", _word_row(S)), ("b", _word_row(S))), _word_row(S)),
    lambda B, S, a, b: B.batch(F32DivV2, a, b, axes=(0, 0)),
    doc="a / b of two f32 CUDA tensors of V elements: F32Div_v2 (div.rn.f32, subnormals kept, every NaN 0x7FFFFFFF) on each",
    refuse=_refuse("V", ranges=_ARGMAX_RANGES), conformance=_DIV_CONF)
F32RowDivBy = CompositeDefinition(
    "F32RowDivBy", 1, ("V",), lambda S: ((("a", _word_row(S)), ("t", W32)), _word_row(S)),
    lambda B, S, a, t: B.batch(F32DivV2, a, t, axes=(0, None)),
    doc="a / t of an f32 CUDA tensor of V elements by an f32 CUDA tensor's one element broadcast: F32Div_v2 on each (a CPU "
        "scalar t is a multiply by its reciprocal instead, which this is not)",
    refuse=_refuse("V", ranges=_ARGMAX_RANGES), conformance=_DIV_CONF)
F32RowReciprocal = CompositeDefinition(
    "F32RowReciprocal", 1, ("V",), lambda S: ((("a", _word_row(S)),), _word_row(S)),
    lambda B, S, a: B.batch(F32DivV2, B.call(const(32, _ONE)), a, axes=(None, 0)),
    doc="a.reciprocal() of an f32 CUDA tensor of V elements: 1 / a, F32Div_v2 on each",
    refuse=_refuse("V", ranges=_ARGMAX_RANGES), conformance=_DIV_CONF)

_WHERE = ("model-untested: read from vLLM d9105ea80's `Sampler` (`apply_temperature`, `sample`: torch.where on "
          "temperature < _SAMPLING_EPS); a mixed step's recorded values hold it")
TemperatureOrOne = CompositeDefinition(
    "TemperatureOrOne", 1, (), lambda S: ((("greedy", BIT), ("t", W32)), W32),
    lambda B, S, c, t: B.call(SelectF32, c, B.call(const(32, _ONE)), t),
    doc="a request's divisor in a step that samples some requests: 1 for a greedy request, else its temperature t (vLLM's "
        "where(temperature < eps, 1, T), and expand_kernel's replace of 0 by 1 at a temperature of 0)",
    conformance=_WHERE)
TokenWhere = CompositeDefinition(
    "TokenWhere", 1, (), lambda S: ((("greedy", BIT), ("argmax", Value(64)), ("sample", Value(64))), Value(64)),
    lambda B, S, c, a, b: B.call(SelectI64, c, a, b),
    doc="a row's token id in a step that samples some requests: its argmax for a greedy request, else its sample (vLLM's "
        "where(temperature < eps, greedy, random))",
    conformance=_WHERE)


def _words_cut(cut_of, inner: CompositeDefinition):
    def cut_words(t: Any) -> list[tuple[Any, int]]:
        """The calls of the Boolean Definition's body a words binding wraps (its wiring has no gates)."""
        return cut_of(bind(inner, **t.bindings))
    return cut_words


def div_cut(t: Any) -> list[tuple[Any, int]]:
    """The calls of a row division's body: F32Div_v2 on each element."""
    return [(F32DivV2, int(t.bindings["V"]))]


#: the rows' units, by family: circuit-check holds each to the Flock block in the Call's place
CUTS = {"SoftmaxF32RowWords_v1": _words_cut(cut, SoftmaxF32Row), "CurandExponentialRowWords_v1": _words_cut(curand_cut, CurandExponentialRow),
        "F32ArgmaxNanFirstWords_v1": _words_cut(argmax_cut, F32ArgmaxNanFirst),
        "CurandUniformDoubleRowWords_v1": _words_cut(double_cut, CurandUniformDoubleRow),
        "RecoveredTokenWords_v1": _words_cut(rejection_cut, RecoveredToken),
        "RejectionRandomSampleWords_v1": _words_cut(rejection_cut, RejectionRandomSample),
        "F32RowDiv_v1": div_cut, "F32RowDivBy_v1": div_cut, "F32RowReciprocal_v1": div_cut}

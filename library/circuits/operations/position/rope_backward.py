"""The gradient of `RotaryEmbedding_v1{routine="aten"}` with respect to x, through torch's autograd of
``x * cos + rotate_half(x) * sin``.

    RotaryEmbeddingBackward_v1{heads, width}   (gradient: heads x width bf16, cos_sin: width bf16) -> heads x width bf16

Each head is one `RotaryEmbeddingHeadBackward_v1`, the cache row shared: the two bf16 products ``a = bf16(gradient * cos)`` and
``b = bf16(gradient * sin)``, then the bf16 sum of ``a`` and rotate_half's transpose of ``b`` (``b[j + width/2]`` below the
middle, ``-b[j - width/2]`` above). Autograd adds a third term, an exact +0, so a -0 sum is +0. Every NaN is 0x7FFF. The
reference is `rope_backward_reference`.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import or_reduce
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.types import Array

from operations.position.rope import bf16_add, bf16_mul, negate

__all__ = ["RotaryEmbeddingBackward", "RotaryEmbeddingHeadBackward"]

BF16 = Array(16, BL.BIT)


def _head_signature(S):
    if not isinstance(S.width, int) or S.width < 2 or S.width % 2:
        raise ValueError(f"RotaryEmbeddingBackward: the head width {S.width} is even and positive")
    row = Array(S.width, BF16)
    return (("gradient", row), ("cos_sin", row)), row


def _head(C, gradient, cos_sin):
    R = len(gradient) // 2
    cos, sin = cos_sin[:R], cos_sin[R:]
    a = [bf16_mul(C, g, cos[j % R]) for j, g in enumerate(gradient)]
    b = [bf16_mul(C, g, sin[j % R]) for j, g in enumerate(gradient)]
    sums = [bf16_add(C, a[j], b[j + R] if j < R else negate(b[j - R])) for j in range(len(gradient))]
    return [list(w[:15]) + [C.AND(w[15], or_reduce(C, w[:15]))] for w in sums]


RotaryEmbeddingHeadBackward = specialized(
    "RotaryEmbeddingHeadBackward", 1, ("width",), lambda S: lambda C, *w: _head(C, w[:S.width], w[S.width:]),
    _head_signature, doc="bf16(gradient * cos) plus rotate_half's transpose of bf16(gradient * sin), -0 as +0")


def _signature(S):
    if not isinstance(S.heads, int) or S.heads < 1:
        raise ValueError(f"RotaryEmbeddingBackward: {S.heads} heads")
    (_, row), (_, cs) = _head_signature(S)[0]
    return (("gradient", Array(S.heads, row)), ("cos_sin", cs)), Array(S.heads, row)


def _body(B, S, gradient, cos_sin):
    """`RotaryEmbeddingHeadBackward_v1` on each head, the cache row shared."""
    return B.batch(bind(RotaryEmbeddingHeadBackward, width=S.width), gradient, cos_sin, axes=(0, None))


RotaryEmbeddingBackward = CompositeDefinition("RotaryEmbeddingBackward", 1, ("heads", "width"), _signature, _body,
                                              doc=_body.__doc__, conformance="exact-model-tested")

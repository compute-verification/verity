"""`matmul.Matmul_v1`'s tiled and split-K routines on words: the Definition a word program calls for one row of a linear.

    MatmulWords_v1{depth, width, step, routine, output}
        (x: Array<depth, E>, weight: Array<width, Array<depth, E>>) -> Array<width, output>
    MatmulChainWords_v1{depth, step}    (x, weight: Array<depth, E>) -> f32    the step chain from +0 over whole steps

The statics are `Matmul_v1`'s (one member, no bias), ``step`` its Definition on bits, whose word primitive each chain step
calls; ``E`` is the step's operand word, bf16 or f32 for the TF32 step. `words` binds it from `Matmul_v1`'s statics.

    HopperTf32WgmmaDot8_v1   (acc: f32, a, b: 8 f32) -> f32    `matmul.HopperTf32WgmmaDot8` on words
"""
from __future__ import annotations

import numpy as np
from verity.circuits.boolean.trace import word_of
from verity.circuits.codec import descriptor_id
from verity.circuits.defs import CompositeDefinition, SpecializedDefinition, bind
from verity.circuits.ops.fp32 import F32Add
from verity.circuits.ops.prims import ZERO32, Bf16ToF32, F2fpBf16, const
from verity.circuits.refs import Coll, array_of, broadcast, concat
from verity.circuits.types import Array

from operations.linear import matmul as M
from operations.linear import matmul_reference
from operations.math.words import BF16, F32
from operations.unregistered import primitive

__all__ = ["HopperTf32WgmmaDot8", "MatmulChainWords", "MatmulWords", "on_bits", "words"]

CONFORMANCE = "exact-model-tested: the words of `Matmul_v1` at the same statics"


@primitive("HopperTf32WgmmaDot8", 1, [("acc", F32), ("a", Array(8, F32)), ("b", Array(8, F32))], F32,
           conformance="exact-model-tested: `matmul.TF32_STEP`'s grouped sum")
def HopperTf32WgmmaDot8(acc: int, *ab: int) -> int:
    """One accumulator coordinate of the k8 TF32 step: each operand rounded to TF32, the eight products and acc in one group."""
    a, b = (np.array(v, np.uint32) for v in (ab[:8], ab[8:]))
    return int(matmul_reference.step(M.HopperTf32WgmmaDot8, np.uint32(acc), a, b))


def _word_step(step):
    return HopperTf32WgmmaDot8 if step is M.HopperTf32WgmmaDot8 else word_of(step)


def _element(step):
    return F32 if step is M.HopperTf32WgmmaDot8 else BF16


def _step_width(step) -> int:
    return 8 if step is M.HopperTf32WgmmaDot8 else 16


def _chain_refuse(b: dict) -> str | None:
    depth, step = b.get("depth"), b.get("step")
    if depth is not None and step is not None and (depth < 1 or depth % _step_width(step)):
        return f"depth={depth} is not whole steps of {_step_width(step)}"
    return None


def _chain(B, S, x, weight):
    n = _step_width(S.step)
    step, acc = _word_step(S.step), B.call(ZERO32)
    for s in range(0, S.depth, n):
        acc = B.call(step, acc, x[s:s + n], weight[s:s + n])
    return acc


MatmulChainWords = CompositeDefinition(
    "MatmulChainWords", 1, ("depth", "step"),
    lambda S: ((("x", Array(S.depth, _element(S.step))), ("weight", Array(S.depth, _element(S.step)))), F32), _chain,
    doc="one weight row's accumulator: the step chain from +0 in ascending k", conformance=CONFORMANCE, refuse=_chain_refuse)


def _padded(B, S, x, w, lo: int, r: int, hi: int, z: int, zero: list):
    """Columns lo .. hi of x and of each weight row with z +0 words after the first r; ``zero`` holds the body's one +0 word."""
    if not z:
        return hi - lo, x[lo:hi], array_of([w[n][lo:hi] for n in range(S.width)])
    e, k = _element(S.step), hi - lo + z
    if not zero:
        zero.append(B.call(const(e.w, 0)).refs[0])
    zeros = broadcast(*zero[0], z)
    return (k, Coll(Array(k, e), concat([x[lo:lo + r].refs, zeros, x[lo + r:hi].refs])),
            Coll(Array(S.width, Array(k, e)),
                 concat([p for n in range(S.width) for p in (w[n][lo:lo + r].refs, zeros, w[n][lo + r:hi].refs)])))


def _chunks(B, S, x, w):
    zero: list = []
    if S.routine == "tiled":
        yield _padded(B, S, x, w, 0, S.depth, S.depth, -S.depth % _step_width(S.step), zero)
    elif len(S.routine) == 3:
        for lo, hi in M.split_bounds(S.depth, S.routine[1]):
            yield _padded(B, S, x, w, lo, hi - lo, hi, 0, zero)
    else:
        for lo, hi in M.aligned_bounds(S.depth, S.routine[1], S.routine[3]):
            r, z = M.residue_first(lo, hi, S.routine[4])
            yield _padded(B, S, x, w, lo, r, hi, z, zero)


def _refuse(b: dict) -> str | None:
    if any(k not in b for k in ("depth", "width", "step", "routine", "output")):
        return None
    if b["routine"] != "tiled" and b["routine"][0] != "split_k":
        return f"routine={b['routine']!r} has no word form (tiled, split_k)"
    try:
        bind(M.Matmul, batch=None, bias=False, **b)
    except ValueError as e:
        return str(e)
    return None


def _body(B, S, x, weight):
    """Each chunk's chains, then `Matmul_v1`'s meeting of the partials by workspace and its one rounding."""
    workspace = "f32" if S.routine == "tiled" else S.routine[2]
    acc = None
    for k, xs, ws in _chunks(B, S, x, weight):
        p = B.batch(bind(MatmulChainWords, depth=k, step=S.step), xs, ws, axes=(None, 0))
        if workspace == "bf16":
            p = B.batch(Bf16ToF32, B.batch(F2fpBf16, p, axes=(0,)), axes=(0,))
        if acc is not None:
            p = B.batch(F32Add, *((acc, p) if workspace else (p, B.batch(Bf16ToF32, acc, axes=(0,)))), axes=(0, 0))
        acc = p if workspace else B.batch(F2fpBf16, p, axes=(0,))
    return B.batch(F2fpBf16, acc, axes=(0,)) if workspace and S.output == "bf16" else acc


def _signature(S):
    e = _element(S.step)
    return ((("x", Array(S.depth, e)), ("weight", Array(S.width, Array(S.depth, e)))),
            Array(S.width, BF16 if S.output == "bf16" else F32))


MatmulWords = CompositeDefinition("MatmulWords", 1, ("depth", "width", "step", "routine", "output"), _signature, _body,
                                  doc=_body.__doc__, conformance=CONFORMANCE, refuse=_refuse)


#: `MatmulWords_v1`'s descriptor id at each binding `words` made -> `Matmul_v1` at the same statics
_ON_BITS: dict[str, SpecializedDefinition] = {}


def words(statics: dict):
    """`MatmulWords_v1` at `Matmul_v1`'s ``statics`` (`matmul.launch_statics`): one member, no bias."""
    if statics.get("batch") is not None or statics.get("bias"):
        raise ValueError("MatmulWords: one member without a bias")
    w = bind(MatmulWords, **{k: statics[k] for k in MatmulWords.statics})
    _ON_BITS[descriptor_id(w)] = bind(M.Matmul, batch=None, bias=False, **w.bindings)
    return w


def on_bits(word_id: str) -> SpecializedDefinition | None:
    """The Boolean version of the `MatmulWords_v1` binding ``word_id`` names, one `words` made."""
    return _ON_BITS.get(word_id)

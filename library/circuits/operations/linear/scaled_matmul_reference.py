"""`scaled_matmul.ScaledMatmul`'s reference on words in numpy: each output word from the word Definitions of its steps and its
epilogue's roundings, one column at a time."""
from __future__ import annotations

import numpy as np
from verity.circuits.ops import fp32 as W
from verity.circuits.ops import prims as P

from operations.linear.scaled_matmul import LAYOUTS, weight_blocks


def _word(d):
    """The word Definition's evaluator of a Boolean step bound as ``DOT``."""
    return d.word.evaluate


def _f2fp(a: int) -> int:
    return P.F2fpBf16.evaluate(a)


def _chain(dot, acc: int, x, w, k: int, lo: int, hi: int, scales=None) -> int:
    for s in range(lo, hi, k):
        acc = dot(acc, *map(int, x[s:s + k]), *map(int, w[s:s + k]), *(scales(s) if scales else ()))
    return acc


def _column(S, x, sx, w, sw, extra) -> int:
    dot = _word(S["step"])
    K, G = S["depth"], S["group_size"]
    if S["scales"] == "tensor":
        acc = _chain(dot, 0, x, w, 32, 0, K)
        inner, outer = (sx, sw) if S["scale_order"] == "activation_first" else (sw, sx)
        t = W.F32Mul.evaluate(int(inner), acc)
        y = W.F32Fma.evaluate(int(outer), t, W.bf16_to_f32_bits(int(extra))) if S["bias"] else W.F32Mul.evaluate(int(outer), t)
        return _f2fp(y)
    if S["scales"] == "channel":
        acc = P.S32ToF32Rn.evaluate(_chain(dot, 0, x, w, 32, 0, K))
        return _f2fp(W.F32MulV2.evaluate(W.F32MulV2.evaluate(acc, int(sx)), int(sw)))
    if S["format"] == "e4m3":
        acc = 0
        for kb in range(K // G):
            temp = _chain(dot, 0, x, w, 32, kb * G, (kb + 1) * G)
            acc = W.F32Fma.evaluate(temp, W.F32Mul.evaluate(int(sx[kb]), int(sw[kb])), acc)
        return _f2fp(acc)
    if S["format"] == "mxf8":
        return _f2fp(_chain(dot, 0, x, w, 32, 0, K, lambda s: (int(sx[s // G]), int(sw[s // G]))))
    per = 64 // G
    acc = _chain(dot, 0, x, w, 64, 0, K, lambda s: (*map(int, sx[s // G:s // G + per]), *map(int, sw[s // G:s // G + per])))
    return _f2fp(W.F32Mul.evaluate(int(extra), acc))


def scaled_matmul(S: dict, x, x_scale, weight, weight_scale, extra=None) -> np.ndarray:
    """``ScaledMatmul_v1`` at the statics ``S`` (groups None) on one row: ``weight`` [width, depth] words, ``weight_scale`` as the Definition
    lays it out, ``extra`` the bias [N] (tensor) or out_scale; returns the width bf16 words."""
    if (S["format"], S["scales"]) not in LAYOUTS:
        raise ValueError(f"scaled_matmul: no layout {S['scales']!r} of {S['format']!r}")
    K, N, G = S["depth"], S["width"], S["group_size"]
    out = np.zeros(N, dtype=np.uint16)
    for n in range(N):
        sw = weight_scale
        if S["scales"] == "channel":
            sw = weight_scale[n]
        elif S["scales"] == "block":
            sw = weight_scale[n // G]
            assert len(weight_scale) == weight_blocks(N, G)
        elif S["scales"] == "rows":
            sw = weight_scale[n][:K // G]
        e = extra[n] if S["scales"] == "tensor" and S["bias"] else extra
        out[n] = _column(S, x, x_scale, weight[n], sw, e)
    return out

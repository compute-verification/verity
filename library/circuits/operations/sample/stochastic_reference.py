"""`stochastic`'s functions on f32 words (numpy uint32)."""
from __future__ import annotations

import numpy as np

from operations.sample import random_reference as R
from operations.softmax_reference import softmax

U32 = np.uint32


def gumbel(logits, seed: int, position: int, temperature: int) -> int:
    """The first index of the maximum of ``logits[v] + g[v]`` (add.ftz), or of the logits at temperature +-0, by the strict
    ``>``: a NaN never wins, and lane 0 is kept while it is one."""
    from op_circuits.registry.sampling import add_ftz

    key = R.stream_key(seed, position)
    noisy = temperature & 0x7FFFFFFF != 0
    y = [add_ftz(int(x), R.lane(key, v)) if noisy else int(x) for v, x in enumerate(np.asarray(logits, U32))]
    f = np.asarray(y, U32).view(np.float32)
    best = 0
    for v in range(1, len(f)):
        if f[v] > f[best]:
            best = v
    return best


def exponential(logits, noise) -> int:
    """``softmax(logits).div_(noise).argmax()``: the first NaN, else the first maximum (+0 and -0 equal)."""
    from op_circuits.numerics import torch_kernels as TK

    q = TK.as_f32(TK.div(softmax(logits)[0], np.asarray(noise, U32)))
    nan = np.isnan(q)
    return int(nan.argmax()) if nan.any() else int(np.argmax(q))

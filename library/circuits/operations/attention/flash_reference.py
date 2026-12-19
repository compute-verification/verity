"""`flash.FlashAttention`'s reference on bf16 and f32 words in numpy: each tile's steps on the word operations, row by row."""
from __future__ import annotations

import numpy as np

from verity.circuits.ops import fp32 as W
from verity.circuits.ops import mufu as M
from verity.circuits.ops import prims as P

_DOT = {"ampere_mma": P.AmpereBF16TcDot16.evaluate, "hopper_wgmma": P.HopperBF16WgmmaDot16.evaluate}
mul, sub, add = W.F32MulFtz.evaluate, W.F32SubFtz.evaluate, W.F32AddFtz.evaluate
fma, fma_sub = W.F32FmaFtz.evaluate, W.F32FmaSubFtz.evaluate
fmax, guard = W.F32Max.evaluate, W.GuardNegInfZero.evaluate
ex2, rcp, tanh, bf16 = M.MufuEx2Ftz.evaluate, M.MufuRcpFtz.evaluate, M.MufuTanh.evaluate, P.F2fpBf16.evaluate


def _fa3_inverse(s: int) -> int:
    return 0 if s & 0x7FFFFFFF == 0 or W.f32_is_nan(s) else rcp(s)


INVERSES = {"fa2": M.Fa2InvSum.evaluate, "fa3": _fa3_inverse}


def _dot(step, acc: int, a: list[int], b: list[int]) -> int:
    return step(acc, *(a + [0] * (16 - len(a))), *b)


def row(q, k, v, scale: int, *, tile: int, instruction: str, routine: str, masked_from: int, softcap: int | None = None):
    """One head's output words: q (D bf16), k and v (T x D bf16) as int lists."""
    T, D = len(k), len(q)
    step = _DOT[instruction]
    zero_row = [0] * D
    nb = -(-T // tile)
    m, lanes, o = 0, [0] * 4, [0] * D
    for b in range(nb - 1, -1, -1):
        lo, hi = b * tile, min(T, (b + 1) * tile)
        nvis, first = hi - lo, b == nb - 1
        checked = first or b >= masked_from
        guard_max = checked or routine == "fa2" or softcap is not None
        kb = list(k[lo:hi]) + [zero_row] * (tile - nvis)
        vb = list(v[lo:hi]) + [zero_row] * (tile - nvis)
        s = []
        for j in range(nvis):
            acc = 0
            for t in range(0, D, 16):
                acc = _dot(step, acc, q[t:t + 16], kb[j][t:t + 16])
            s.append(acc if softcap is None else tanh(mul(acc, softcap)))
        bmax = s[0]
        for x in s[1:]:
            bmax = fmax(bmax, x)
        m_new = bmax if first else fmax(m, bmax)
        m_use = guard(m_new) if checked or guard_max else m_new
        p = [ex2(fma_sub(x, scale, mul(m_use if guard_max else m_new, scale))) for x in s]
        cols = [[j for j in range(nvis) if (j % 8) // 2 == ln] for ln in range(4)]
        new = [p[c[0]] if c else 0 for c in cols]
        if not first:
            rescale = ex2(mul(sub(m, m_use if checked else m_new), scale))
            new = [fma(rescale, lp, x) for lp, x in zip(lanes, new)]
            o = [mul(x, rescale) for x in o]
        for ln, c in enumerate(cols):
            for j in c[1:]:
                new[ln] = add(new[ln], p[j])
        pb = [bf16(x) for x in p]
        for k0 in range(0, min(tile, nvis), 16):
            prow = pb[k0:k0 + 16]
            o = [_dot(step, o[d], prow, [vb[k0 + j][d] for j in range(16)]) for d in range(D)]
        m, lanes = m_new, new
    inverse = INVERSES[routine](add(add(lanes[0], lanes[2]), add(lanes[1], lanes[3])))
    return [bf16(mul(x, inverse)) for x in o]


def flash_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: int, *, tile: int, instruction: str, routine: str,
                    masked_from: int, softcap: int | None = None) -> np.ndarray:
    """q: heads x D, k and v: T x kv_heads x D bf16 words; scale (and softcap) f32 words. Returns heads x D bf16 words."""
    H, KVH = q.shape[0], k.shape[1]
    G = H // KVH
    out = [row([int(x) for x in q[h]], k[:, h // G].astype(int).tolist(), v[:, h // G].astype(int).tolist(), int(scale),
               tile=tile, instruction=instruction, routine=routine, masked_from=masked_from,
               softcap=None if softcap is None else int(softcap)) for h in range(H)]
    return np.array(out, dtype=np.uint16)

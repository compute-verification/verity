"""`registry.sparse_mla_trtllm` (the TRT-LLM-gen sparse MLA decode kernel a B300 runs for GLM-5.3) against a model of the kernel
written from its SASS: per thread lane, every key of every tile a CTA visits (masked ones and tiles past the row included), the
merge's pads; the launch's CTA bound; and softmax attention within bf16 rounding."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate
from verity.circuits.ops.prims import HopperBF16WgmmaDot16 as DOT

from tests.program.test_fp8_moe import _ffma, _fmul, _q, _rn
from verity_vllm.definitions.registry import prims as P
from verity_vllm.definitions.registry import sparse_mla as M
from verity_vllm.definitions.registry import sparse_mla_trtllm as X

GLM = X.SPARSE_MLA_BLACKWELL_GLM53
SIGN, NEG_MAX = 1 << 31, 0xFF7FFFFF


# --- the model -------------------------------------------------------------------------------------------------------------------

def _ftz(w: int) -> int:
    return w & SIGN if (w >> 23) & 0xFF == 0 else w


def _fadd(a: int, b: int) -> int:
    return _rn(_q(a) + _q(b), a & b & SIGN)


def _fmax_ftz(a: int, b: int) -> int:
    a, b = _ftz(a), _ftz(b)
    return a if _q(a) > _q(b) else b


def _ex2(x: int) -> int:
    return P.MufuEx2Ftz.evaluate(x)


def _bf16(w: int) -> int:
    return ((w + 0x7FFF + ((w >> 16) & 1)) >> 16) & 0xFFFF


def _dot(acc: int, a: list[int], b: list[int]) -> int:
    for k in range(0, len(a), 16):
        acc = DOT.evaluate(acc, *a[k:k + 16], *b[k:k + 16])
    return acc


def _cta(q, kv, n: int, t0: int, t1: int, scale: int, DV: int, BN: int = 128):
    """One CTA's tiles [t0, t1) as its threads run them: (m, l, o) at its end, l the sum of its 32 lanes."""
    m, lanes, o = NEG_MAX, [0] * (BN // 4), [0] * DV
    neg = scale ^ SIGN
    for t in range(t0, t1):
        keys = range(t * BN, (t + 1) * BN)
        s = [_dot(0, kv[k], q) if k < n else NEG_MAX for k in keys]
        m_new = m
        for x in s:
            m_new = _fmax_ftz(m_new, x)
        neg_ms = _fmul(0 if m_new == NEG_MAX else m_new, neg)
        p = [_ex2((lambda a, b, c: _ftz(_ffma(_ftz(a), _ftz(b), _ftz(c))) if (j % 32) < 8 else _ffma(a, b, c))(x, scale, neg_ms))
             for j, x in enumerate(s)]
        corr = _ex2(_fmul(_fadd(m, _ftz(m_new) ^ SIGN), scale))
        for w in range(BN // 32):
            for r in range(8):
                L = 8 * w + r
                acc = _ffma(corr, lanes[L], p[32 * w + r])
                for j in (1, 2, 3):
                    acc = _fadd(acc, p[32 * w + 8 * j + r])
                lanes[L] = acc
        o = [_fmul(x, corr) for x in o]
        pb = [_bf16(x) for x in p]
        for k0 in range(0, BN, 16):
            for d in range(DV):
                col = [kv[t * BN + k0 + j][d] if t * BN + k0 + j < n else 0 for j in range(16)]
                o[d] = DOT.evaluate(o[d], *pb[k0:k0 + 16], *col)
        m = m_new
    tot = None
    for w in range(BN // 32):
        v = lanes[8 * w:8 * w + 8]
        x = _fadd(_fadd(_fadd(v[0], v[4]), _fadd(v[2], v[6])), _fadd(_fadd(v[1], v[5]), _fadd(v[3], v[7])))
        tot = x if tot is None else _fadd(tot, x)
    return m, tot, o


def kernel_model(qn, qr, kv, NS: int, scale_f: float = 0.0625, BN: int = 128) -> list[int]:
    """The kernel on one head's row of n = len(kv) keys under a launch's CTA bound NS."""
    q, n, DV = list(qn) + list(qr), len(kv), len(qn)
    scale = M.scale_log2_bits(scale_f)
    tiles = -(-n // BN)
    nctas = min(tiles, NS)
    per = -(-n // (BN * nctas))
    if NS == 1:
        _, l, o = _cta(q, kv, n, 0, tiles, scale, DV, BN)
        inv = _ftz(P.MufuRcpFtz.evaluate(_ftz(l)))
        return [_bf16(_fmul(x, inv)) for x in o]
    parts = [_cta(q, kv, n, c * per, (c + 1) * per, scale, DV, BN) for c in range(nctas)]
    parts = [(m, l, [_bf16(x) for x in o]) for m, l, o in parts]
    m, l, acc = NEG_MAX, 0, [0] * DV
    for i in range(-(-nctas // 4) * 4):
        mi, li, oi = parts[min(i, nctas - 1)]
        if i < nctas:
            m_new = _fmax_ftz(mi, m)
            a = _ex2(_ftz(_fmul(_ftz(_fadd(m, _ftz(m_new) ^ SIGN)), scale)))
            b = _ex2(_ftz(_fmul(_ftz(_fadd(mi, _ftz(m_new) ^ SIGN)), scale)))
        else:
            m_new, a, b = m, 0x3F800000, 0
        l = _ftz(_ffma(a, l, _ftz(_fmul(li, b))))
        acc = [_ffma(x << 16, b, _fmul(y, a)) for x, y in zip(oi, acc)]
        m = m_new
    inv = P.MufuRcpFtz.evaluate(l)
    return [_bf16(_fmul(x, inv)) for x in acc]


# --- inputs ----------------------------------------------------------------------------------------------------------------------

def _rows(rng, shape, scale: float = 1.0) -> np.ndarray:
    return ((rng.standard_normal(shape).astype(np.float32) * np.float32(scale)).view(np.uint32) >> 16).astype(np.uint16)


def _case(seed: int, T: int, DR: int, DV: int, q_scale: float = 1.0):
    rng = np.random.default_rng(seed)
    return _rows(rng, DV, q_scale), _rows(rng, DR, q_scale), _rows(rng, (T, DV + DR))


def _head(T: int, NS: int, DR: int, DV: int, qn, qr, kv) -> list[int]:
    fn = bind(X.SparseMlaBlackwellHead, T=T, NS=NS, DR=DR, DV=DV, BN=128, DOT=DOT, SCALE=GLM["SCALE"])
    return list(evaluate(fn, qn.tolist(), qr.tolist(), kv.reshape(-1).tolist()))


# --- tests -----------------------------------------------------------------------------------------------------------------------

def test_the_launch_bound_follows_the_host_heuristic() -> None:
    """`computeCtaAndClusterConfig` at 148 SMs, eight heads, top-k 2048: 8 CTAs a row up to 18 rows (HV128 or HV256 kernels at
    1 to 8 rows), then 148 // rows, and the persistent kernel from 75 rows."""
    assert [X.ctas_kv(b) for b in (1, 4, 8, 9, 18, 19, 32, 37, 38, 74, 75, 128)] == [8, 8, 8, 8, 8, 7, 4, 4, 3, 2, 1, 1]
    assert X.ctas_kv(1, max_seq_len=128) == 1


def test_a_rows_ctas_cover_its_tiles_in_order() -> None:
    assert X.cta_tiles(1100, 8, 128) == [(0, 2), (2, 4), (4, 6), (6, 8), (8, 9), (9, 9), (9, 9), (9, 9)]
    assert X.cta_tiles(77, 8, 128) == [(0, 1)]
    assert X.cta_tiles(2048, 1, 128) == [(0, 16)]


@pytest.mark.parametrize("T,NS", [(1, 1), (1, 8), (37, 1), (128, 8), (129, 1), (129, 8), (300, 2), (300, 8), (1100, 8)])
def test_the_head_is_the_kernel_model(T: int, NS: int) -> None:
    """Word for word at small widths: one CTA or several, a partial last tile, empty CTAs and the merge's pads."""
    DR, DV = 16, 16
    qn, qr, kv = _case(T * 10 + NS, T, DR, DV, q_scale=4.0)
    rows = [[int(x) for x in r] for r in kv]
    assert _head(T, NS, DR, DV, qn, qr, kv) == kernel_model(qn.tolist(), qr.tolist(), rows, NS)


@pytest.mark.parametrize("T,NS", [(129, 8), (130, 1)])
def test_the_head_at_the_served_widths_is_the_kernel_model(T: int, NS: int) -> None:
    qn, qr, kv = _case(T + NS, T, GLM["DR"], GLM["DV"])
    rows = [[int(x) for x in r] for r in kv]
    assert _head(T, NS, GLM["DR"], GLM["DV"], qn, qr, kv) == kernel_model(qn.tolist(), qr.tolist(), rows, NS)


def test_a_token_is_its_heads() -> None:
    T, NS, NH, DR, DV = 40, 8, 2, 16, 32
    rng = np.random.default_rng(3)
    qn, qr, kv = _rows(rng, (NH, DV)), _rows(rng, (NH, DR)), _rows(rng, (T, DV + DR))
    tok = bind(X.SparseMlaBlackwell, T=T, NS=NS, NH=NH, DR=DR, DV=DV, BN=128, DOT=DOT, SCALE=GLM["SCALE"])
    got = evaluate(tok, qn.reshape(-1).tolist(), qr.reshape(-1).tolist(), kv.reshape(-1).tolist())
    assert list(got) == [w for h in range(NH) for w in _head(T, NS, DR, DV, qn[h], qr[h], kv)]


@pytest.mark.parametrize("NS", [1, 8])
def test_the_head_is_softmax_attention_within_bf16_rounding(NS: int) -> None:
    T, DR, DV = 300, GLM["DR"], GLM["DV"]
    qn, qr, kv = _case(NS, T, DR, DV)
    got = (np.asarray(_head(T, NS, DR, DV, qn, qr, kv), np.uint32) << 16).view(np.float32).astype(np.float64)
    f = (kv.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    q = (np.concatenate([qn, qr]).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    s = f @ q * GLM["SCALE"]
    w = np.exp(s - s.max())
    want = (w / w.sum()) @ f[:, :DV]
    assert np.max(np.abs(got - want)) < 2e-2 * np.max(np.abs(want))

"""`dsa_e4m3`'s Definitions and the FP8 cache's latent row `dsa_ds_mla.DsaLatentRowFp8_v1` against models written here from the
kernels' sources (`test_dsa`'s exact-rational model): the row, whose bf16 half is `DsaLatentRowDsMla_v1`'s, and `fused_q_cutedsl`'s
MQA and indexer heads, at the served scale 1.0 and at a power of two."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate

from tests.program.test_dsa import SIGN, _bf16, _cs, _e4m3, _flat, _fmax, _rope
from tests.program.test_fp8_moe import _fmul, _q, _rn
from verity_vllm.definitions.registry import dsa as D
from verity_vllm.definitions.registry import dsa_ds_mla, dsa_norm
from verity_vllm.definitions.registry import dsa_e4m3 as E


def _over(v: int, scale: float) -> int:
    """v / scale for a power-of-two scale, rounded once."""
    return _rn(_q(v) / Fraction(scale), v & SIGN)


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_the_latent_rows_bf16_half_is_ds_mlas_and_its_cache_is_e4m3_of_the_norm_and_the_rotation_over_the_scale(scale):
    rng = np.random.default_rng(11)
    kv, w, cs = _bf16(rng, 576, 3.0), _bf16(rng, 512), _cs(rng)
    got = _flat(evaluate(bind(dsa_ds_mla.DsaLatentRowFp8, KVL=512, R=64, EPS=1e-5), kv, w, cs, D.f32_bits(scale)))
    ds = _flat(evaluate(bind(dsa_ds_mla.DsaLatentRowDsMla, KVL=512, R=64, TILE=128, EPS=1e-5), kv, w, cs))
    assert got[:576] == ds[:576]
    r = evaluate(bind(dsa_norm.DsaRMSNormSumSq, N=512, EPS=1e-5), kv[:512])[0]
    y = [_fmul(_fmul(r, kv[i] << 16), w[i] << 16) for i in range(512)]
    assert got[576:] == [_e4m3(_over(v, scale)) for v in y + _rope([v << 16 for v in kv[512:]], cs, 64)]


def mqa_head(x: list[int], pe: list[int], cs: list[int], scale: float) -> list[int]:
    inv = D.f32_bits(1.0 / scale)
    return [_e4m3(_fmul(v, inv)) for v in [v << 16 for v in x] + _rope([v << 16 for v in pe], cs, len(pe))]


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_the_mqa_head_is_e4m3_of_the_nope_and_the_rotation_times_the_inverse_scale(scale):
    rng = np.random.default_rng(12)
    for mag in (0.01, 1.0, 300.0):
        x, pe, cs = _bf16(rng, 512, mag), _bf16(rng, 64, mag), _cs(rng)
        got = _flat(evaluate(bind(E.DsaMqaQCuteDslHead, NOPE=512, R=64, SCALE=scale), x, pe, cs))
        assert got == mqa_head(x, pe, cs, scale)


def test_the_mqa_token_is_its_heads_over_one_rotary_row():
    rng = np.random.default_rng(13)
    x, pe, cs = [_bf16(rng, 512) for _ in range(2)], [_bf16(rng, 64) for _ in range(2)], _cs(rng)
    got = _flat(evaluate(bind(E.DsaMqaQCuteDsl, NH=2, NOPE=512, R=64, SCALE=1.0), x[0] + x[1], pe[0] + pe[1], cs))
    assert got == mqa_head(x[0], pe[0], cs, 1.0) + mqa_head(x[1], pe[1], cs, 1.0)


def indexer_head(q: list[int], cs: list[int], w: int, nh: int) -> tuple[list[int], int]:
    x = _rope([v << 16 for v in q], cs, 64)
    amax = E.F_1EM4
    for v in x:
        amax = _fmax(amax, v & 0x7FFFFFFF)
    e = (_fmul(amax, E.F_INV448) + E.MANT) & E.EXP
    inv = E.INV_EXP - e
    return [_e4m3(_fmul(v, inv)) for v in x], _fmul(_fmul(w << 16, e), D.f32_bits(len(q) ** -0.5 * nh ** -0.5))


def test_the_indexer_head_scales_by_the_power_of_two_at_or_above_amax_over_448_and_its_weight_by_it():
    rng = np.random.default_rng(14)
    for mag in (1e-6, 0.01, 1.0, 50.0, 3000.0):
        q, cs, w = _bf16(rng, 128, mag), _cs(rng), _bf16(rng, 1)[0]
        qb, weight = indexer_head(q, cs, w, 32)
        assert _flat(evaluate(bind(E.DsaIndexerQCuteDslHead, D=128, ROPE=64, NH=32), q, cs, w)) == qb + [weight]


def test_the_indexer_token_is_its_heads():
    rng = np.random.default_rng(15)
    H = 8
    q, cs, w = [_bf16(rng, 128) for _ in range(H)], _cs(rng), _bf16(rng, H)
    got = _flat(evaluate(bind(E.DsaIndexerQCuteDsl, H=H, D=128, ROPE=64), [v for r in q for v in r], cs, w))
    heads = [indexer_head(q[h], cs, w[h], H) for h in range(H)]
    assert got == [v for qb, _ in heads for v in qb] + [wt for _, wt in heads]

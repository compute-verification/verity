"""`registry.fp8_static`: the decode query's static FP8 quantisation and the standard fp8 cache row's read-back, on every word
against their element functions, and their numpy kernels against the Definitions."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate, self_check
from verity.circuits.silicon.cast import f32_to_e4m3_sat_word

from verity_vllm.definitions.registry import fp8_ds_mla_upconvert as U
from verity_vllm.definitions.registry import fp8_static as M
from verity_vllm.definitions.registry.prims import bits_of

#: scale words: the served q_scale (1.0), exact and inexact reciprocals, one that takes finite words past 448, and zero
SCALES = (bits_of(1.0), bits_of(0.8125), bits_of(3.0), bits_of(2.0 ** 7), bits_of(2.0 ** -100), bits_of(0.0))


def test_quant_on_every_bf16_word() -> None:
    """Every bf16 word at each scale, through the numpy kernel, against `F32ToE4m3Sat` of the f32 product with the
    ``div.full.f32`` reciprocal; NaN words 0x7F, infinities ±448."""
    x: np.ndarray = np.arange(1 << 16, dtype=np.uint16)
    xf = (x.astype(np.uint32) << 16).view(np.float32)
    for s in SCALES:
        got, _ = M.quant_rows(x, s)
        with np.errstate(all="ignore"):
            r = M.reciprocal_words(np.array([s], np.uint32)).view(np.float32)
            y = (xf * r).astype(np.float32)
        sample = np.random.default_rng(s).choice(len(x), 4096, replace=False)
        assert all(int(got[i]) == f32_to_e4m3_sat_word(int(y.view(np.uint32)[i])) for i in sample), hex(s)
        assert set(got[(x & 0x7FFF) > 0x7F80].tolist()) == {0x7F}
        assert got[0x7F80] == 0x7E and got[0xFF80] == 0xFE


def test_dequant_on_every_byte_against_the_exact_reference() -> None:
    """All 256 bytes at each of `fp8_ds_mla_upconvert`'s edge scales: the numpy kernel and the Definition equal its exact
    one-value reference."""
    F = bind(M.Fp8KvDequantRow, N=256)
    b: np.ndarray = np.arange(256, dtype=np.uint8)
    for s in U.EDGE_SCALES:
        want = [U.reference_word(int(v), s) for v in b]
        assert M.dequant_rows(b, s)[0].tolist() == want, hex(s)
        assert list(evaluate(F, [int(v) for v in b], s)) == want, hex(s)


def test_quant_definition_on_specials() -> None:
    F = bind(M.Fp8StaticQuantRow, N=8)
    x = [0x0000, 0x8000, 0x3F80, 0xC3E0, 0x43E8, 0x7F80, 0xFFC1, 0x0001]
    for s in SCALES:
        assert list(evaluate(F, x, s)) == M.quant_rows(np.array(x, np.uint16), s)[0].tolist(), hex(s)


def test_the_cuda_forward_on_every_bf16_word() -> None:
    """Every bf16 word at each scale, through the numpy kernel, against `F32ToE4m3Sat` of the clamped f32 product with the IEEE
    reciprocal; a NaN word is 0x7E, where the compiled forward's is 0x7F, and at the served scale no other word differs."""
    x: np.ndarray = np.arange(1 << 16, dtype=np.uint16)
    xf = (x.astype(np.uint32) << 16).view(np.float32)
    nan = (x & 0x7FFF) > 0x7F80
    for s in SCALES:
        got, _ = M.quant_cuda_rows(x, s)
        with np.errstate(all="ignore"):
            y = (xf * (np.float32(1.0) / np.array([s], np.uint32).view(np.float32))).astype(np.float32)
        sample = np.random.default_rng(s).choice(np.flatnonzero(~np.isnan(y)), 4096, replace=False)
        assert all(int(got[i]) == f32_to_e4m3_sat_word(int(np.clip(y[i], -448.0, 448.0).view(np.uint32))) for i in sample), hex(s)
        assert set(got[np.isnan(y)].tolist()) == {0x7E}, hex(s)
    served, _ = M.quant_cuda_rows(x, SCALES[0])
    assert np.array_equal(served[~nan], M.quant_rows(x, SCALES[0])[0][~nan]) and nan.any()


def test_the_cuda_forward_definition_on_specials() -> None:
    F = bind(M.Fp8StaticQuantCudaRow, N=8)
    x = [0x0000, 0x8000, 0x3F80, 0xC3E0, 0x43E8, 0x7F80, 0xFFC1, 0x0001]
    for s in SCALES:
        assert list(evaluate(F, x, s)) == M.quant_cuda_rows(np.array(x, np.uint16), s)[0].tolist(), hex(s)


@pytest.mark.parametrize("definition, n", [(M.Fp8StaticQuantRow, 16), (M.Fp8StaticQuantRow, M.GLM53_QUERY_N),
                                           (M.Fp8StaticQuantCudaRow, 16), (M.Fp8StaticQuantCudaRow, M.GLM53_QUERY_N),
                                           (M.Fp8KvDequantRow, 16), (M.Fp8KvDequantRow, M.GLM53_CACHE_N)])
def test_numpy_kernel_is_the_definition(definition, n) -> None:
    assert self_check(bind(definition, N=n), n=24).ok


def test_reciprocal_is_div_full() -> None:
    """At every scale here and at a divisor past 2^126 (which `div.full.f32` scales by 0.25), r is the rounded reciprocal
    within one ulp, and exact where 1/s is a power of two."""
    for s in (*SCALES[:-1], bits_of(2.0 ** 127), bits_of(3.0 * 2.0 ** 126)):
        r = float(M.reciprocal_words(np.array([s], np.uint32)).view(np.float32)[0])
        want = np.float32(1.0) / np.array([s], np.uint32).view(np.float32)[0]
        assert abs(int(np.float32(r).view(np.uint32)) - int(want.view(np.uint32))) <= 1, hex(s)
    assert M.reciprocal_words(np.array([bits_of(2.0 ** 7)], np.uint32))[0] == bits_of(2.0 ** -7)


def test_refuses_an_empty_row() -> None:
    with pytest.raises(Exception, match="N=0"):
        bind(M.Fp8KvDequantRow, N=0)

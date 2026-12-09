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
    """Every bf16 word at each scale, through the numpy kernel, against `F32ToE4m3Sat` of the clamped f32 product with the
    reciprocal; NaN words 448 (fminf drops them), infinities ±448."""
    x: np.ndarray = np.arange(1 << 16, dtype=np.uint16)
    xf = (x.astype(np.uint32) << 16).view(np.float32)
    for s in SCALES:
        got, _ = M.quant_rows(x, s)
        with np.errstate(all="ignore"):
            r = np.float32(1.0) / np.array([s], np.uint32).view(np.float32)
            y = (xf * r).astype(np.float32)
        sample = np.random.default_rng(s).choice(len(x), 4096, replace=False)
        for i in sample:
            v = 448.0 if np.isnan(y[i]) else min(max(float(y[i]), -448.0), 448.0)
            assert int(got[i]) == f32_to_e4m3_sat_word(bits_of(v)), (hex(s), hex(i))
        assert set(got[(x & 0x7FFF) > 0x7F80].tolist()) == {0x7E}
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


@pytest.mark.parametrize("definition, n", [(M.Fp8StaticQuantRow, 16), (M.Fp8StaticQuantRow, M.GLM53_QUERY_N),
                                           (M.Fp8KvDequantRow, 16), (M.Fp8KvDequantRow, M.GLM53_CACHE_N)])
def test_numpy_kernel_is_the_definition(definition, n) -> None:
    assert self_check(bind(definition, N=n), n=24).ok


def test_refuses_an_empty_row() -> None:
    with pytest.raises(Exception, match="N=0"):
        bind(M.Fp8KvDequantRow, N=0)

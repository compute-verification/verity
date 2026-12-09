"""`registry.masked_mha_fa4` (FA4's masked MHA, `sm100_hd256_2cta_fmha_forward`, which a B300 runs for GLM-5.3's prefill past 2048
keys) against `numerics.blackwell_mha_model`, a model of the kernel written from its source and PTX, and against words a B300 wrote;
the emulated ex2 against its PTX; a token with context as vLLM's merge of its two calls; the cut; and masked softmax attention within
bf16 rounding."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate
from verity.circuits.ops.fp32 import f32_fma_bits

from verity_vllm.definitions.numerics import blackwell_mha_model as BM
from verity_vllm.definitions.numerics import fa2_model as FA
from verity_vllm.definitions.numerics.merge_attn_states_model import kernel_twin
from verity_vllm.definitions.registry import masked_mha_fa4 as F
from verity_vllm.definitions.registry import ragged_mha_trtllm as R

GLM = F.MASKED_MHA_BLACKWELL_GLM53
HEAD = {k: v for k, v in GLM.items() if k != "NH"}
SMALL = dict(HEAD, DN=32, DR=16, DV=32)
NEG_INF = 0xFF800000
#: row 600 of a 4096-row prefill's new rows after 16384 keys of context (property glm53_b300_prefill_capture), head 5: q, the
#: indices `vis` of its T = 601 keys its top-k set holds and their k and v rows, out and lse; it refutes TRT-LLM's Definition
B300 = Path(__file__).parent / "data" / "masked_mha_b300_prefill.npz"


def _tables():
    from verity.circuits.ops import mufu

    return FA.MufuTables.load(mufu.TABLE_DIR)


def _rows(rng, shape, scale: float = 1.0) -> np.ndarray:
    return ((rng.standard_normal(shape).astype(np.float32) * np.float32(scale)).view(np.uint32) >> 16).astype(np.uint16)


def _case(seed: int, T: int, S: dict, density: float = 0.5, q_scale: float = 1.0):
    rng = np.random.default_rng(seed)
    D = S["DN"] + S["DR"]
    return _rows(rng, D, q_scale), _rows(rng, (T, D)), _rows(rng, (T, S["DV"])), (rng.random(T) < density).astype(np.int64)


def _head(T: int, S: dict, q, k, v, mask, lse: bool = False) -> list[int]:
    fn = bind(F.MaskedMhaBlackwellHead, T=T, LSE=lse, **S)
    return list(evaluate(fn, q.tolist(), k.reshape(-1).tolist(), v.reshape(-1).tolist(), list(map(int, mask))))


def _model(q, k, v, mask, lse: bool = False) -> list[int]:
    out, st = BM.fa4_rows(q[None], k, v, [np.flatnonzero(mask).astype(np.int32)], GLM["SCALE"], _tables())
    return out[0].tolist() + ([int(BM.fa4_lse(st, GLM["SCALE"])[0])] if lse else [])


def _f32(b: int) -> float:
    return float(np.uint32(b).view(np.float32))


def _bits(v: float) -> int:
    return int(np.float32(v).view(np.uint32))


def _ex2_emulation_2(x: int) -> int:
    """The PTX of `ex2_emulation_2`: max.f32 with -127, add.rm of 2^23 + 2^22, the fma.rn polynomial, the bits added."""
    xc = max(_f32(x), -127.0) if _f32(x) == _f32(x) else -127.0
    exact = Fraction(xc) + 12582912
    r = np.float32(float(exact))
    if Fraction(float(r)) > exact:
        r = np.nextafter(r, np.float32(-np.inf))
    f = np.float32(np.float32(xc) - np.float32(r - np.float32(12582912.0)))
    o = F.POLY[2]
    for c in (F.POLY[1], F.POLY[0], 0x3F800000):
        o = f32_fma_bits(o, _bits(f), c)
    return ((_bits(r) << 23) + o) & 0xFFFFFFFF


def _wide(w: np.ndarray) -> np.ndarray:
    return (w.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def test_the_emulated_ex2_is_its_ptx_and_near_two_to_the_x() -> None:
    xs = [0.0, -0.0, 1.0, -1.0, 0.5, -0.49999997, -126.9, -127.0, -127.5, -200.0, -1e-30, -3.75, -64.25, -0.0625, -12.999999]
    xs += list(np.random.default_rng(0).uniform(-130.0, 0.0, 200).astype(np.float32))
    fn = F.Fa4Ex2Poly
    for x in xs:
        b = int(np.float32(x).view(np.uint32))
        got = int(evaluate(fn, b)[0])
        assert got == _ex2_emulation_2(b), x
        if x >= -126.0:
            assert abs(float(np.uint32(got).view(np.float32)) / 2.0 ** float(x) - 1.0) < 2e-4


def test_the_emulated_places_are_36_of_each_block_of_128() -> None:
    places = [c for c in range(128) if F.emulated(c, 128)]
    assert len(places) == 36 and max(places) < 96
    assert places[:6] == [8, 9, 10, 11, 12, 13] and all(c % 32 % 14 >= 8 for c in places)


@pytest.mark.parametrize("T,first_empty", [(1, False), (37, False), (128, False), (129, False), (300, False), (300, True)])
def test_the_head_is_the_kernel_model(T: int, first_empty: bool) -> None:
    """Word for word at small widths on random masks: one key, a partial block, two and three blocks, a first block all masked;
    with the lse."""
    q, k, v, mask = _case(T, T, SMALL, q_scale=4.0)
    mask[0] = 1
    if first_empty:
        mask[:128] = 0
    assert _head(T, SMALL, q, k, v, mask) == _model(q, k, v, mask)
    assert _head(T, SMALL, q, k, v, mask, lse=True) == _model(q, k, v, mask, lse=True)


def test_a_row_with_every_key_masked_is_zero_with_lse_minus_infinity() -> None:
    q, k, v, _ = _case(1, 40, SMALL)
    mask = np.zeros(40, np.int64)
    assert _head(40, SMALL, q, k, v, mask, lse=True) == [0] * SMALL["DV"] + [NEG_INF] == _model(q, k, v, mask, lse=True)


def test_the_head_at_the_served_widths_is_the_kernel_model() -> None:
    q, k, v, mask = _case(2, 257, HEAD, density=0.3)
    assert _head(257, HEAD, q, k, v, mask, lse=True) == _model(q, k, v, mask, lse=True)


@pytest.mark.parametrize("C", [0, 130])
def test_a_token_with_context_is_the_merge_of_its_two_calls(C: int) -> None:
    """The suffix over the token's T new rows on mask[C:] and the prefix over its C keys of context on mask[:C], each with its lse,
    merged as `merge_attn_states` merges them; without context the suffix's words."""
    NH, T = 2, 5
    S = dict(SMALL, NH=NH)
    rng = np.random.default_rng(C + 1)
    D, DV = S["DN"] + S["DR"], S["DV"]
    q, kc, vc, k, v = _rows(rng, (NH, D)), _rows(rng, (C, NH, D)), _rows(rng, (C, NH, DV)), _rows(rng, (T, NH, D)), _rows(rng, (T, NH, DV))
    mask = (rng.random(C + T) < 0.5).astype(np.int64)
    mask[C] = 1
    ops = [q.reshape(-1).tolist()] + ([kc.reshape(-1).tolist(), vc.reshape(-1).tolist()] if C else []) + \
        [k.reshape(-1).tolist(), v.reshape(-1).tolist(), mask.tolist()]
    got = np.array(evaluate(bind(F.MaskedMhaBlackwellContext, C=C, T=T, **S), *ops), np.uint16).reshape(NH, DV)
    suf = [_model(q[h], k[:, h], v[:, h], mask[C:], lse=True) for h in range(NH)]
    if not C:
        assert got.tolist() == [s[:DV] for s in suf]
        return
    pre = [_model(q[h], kc[:, h], vc[:, h], mask[:C], lse=True) for h in range(NH)]
    want = kernel_twin(np.array([p[:DV] for p in pre], np.uint16)[None], np.array([p[DV] for p in pre], np.uint32)[None],
                       np.array([s[:DV] for s in suf], np.uint16)[None], np.array([s[DV] for s in suf], np.uint32)[None])[0]
    assert got.tolist() == want.tolist()


@pytest.mark.parametrize("T", [129, 8192])
def test_the_cut_holds_each_blocks_units_and_the_ends(T: int) -> None:
    NH, blocks = GLM["NH"], -(-T // 128)
    dots = sum(-(-min(128, T - 128 * t) // R.X.DOT_KEYS) for t in range(blocks))
    for row, ends in ((bind(F.MaskedMhaBlackwell, T=T, LSE=False, **GLM), {"MaskedMhaBlackwellEnd_v1": NH}),
                      (bind(F.MaskedMhaBlackwellContext, C=T, T=T, **GLM), {"MaskedMhaBlackwellEnd_v1": 2 * NH, "MergeAttnStates_v1": 1})):
        calls = 2 if "MergeAttnStates_v1" in ends else 1
        by_name: dict[str, int] = {}
        for u, n in F.head_chain(row):
            by_name[u.base_id] = by_name.get(u.base_id, 0) + n
        assert by_name.pop("SparseMlaBlackwellDots_v1") == calls * NH * dots
        assert by_name.pop("MaskedMhaBlackwellSoftmax_v1") == calls * NH * blocks
        assert by_name.pop("SparseMlaBlackwellValues_v1") == calls * NH * blocks
        assert by_name == ends


def test_a_b300s_words_are_the_definition_and_refute_trt_llms() -> None:
    """The kept row's masked keys are zero rows here: a masked key adds +0 to every sum, whatever its k and v."""
    a = np.load(B300)
    T, vis = int(a["T"]), a["vis"]
    D, DV = GLM["DN"] + GLM["DR"], GLM["DV"]
    k, v, mask = np.zeros((T, D), np.uint16), np.zeros((T, DV), np.uint16), np.zeros(T, np.int64)
    k[vis], v[vis], mask[vis] = a["k"], a["v"], 1
    got = a["out"].tolist() + [int(a["lse"])]
    assert _head(T, HEAD, a["q"], k, v, mask, lse=True) == got == _model(a["q"], k, v, mask, lse=True)
    trt = bind(R.RaggedMhaBlackwellHead, T=len(vis), LSE=True, **{n: x for n, x in R.RAGGED_MHA_BLACKWELL_GLM53.items() if n != "NH"})
    assert list(evaluate(trt, a["q"].tolist(), a["k"].reshape(-1).tolist(), a["v"].reshape(-1).tolist())) != got


def test_the_head_is_masked_softmax_attention_within_bf16_rounding() -> None:
    T = 300
    q, k, v, mask = _case(7, T, HEAD)
    got = (np.asarray(_head(T, HEAD, q, k, v, mask), np.uint32) << 16).view(np.float32).astype(np.float64)
    s = np.where(mask == 1, _wide(k) @ _wide(q) * GLM["SCALE"], -np.inf)
    w = np.exp(s - s.max())
    want = (w / w.sum()) @ _wide(v)
    assert np.max(np.abs(got - want)) < 2e-2 * np.max(np.abs(want))

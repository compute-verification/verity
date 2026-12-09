"""`registry.ragged_mha_trtllm` (the TRT-LLM-gen context kernels a B300 runs for GLM-5.3's dense prefill) against
`numerics.blackwell_mha_model`, a model of the kernel written from its SASS, and against words a B300 wrote; a token with context
as vLLM's merge of its two calls; the cut; and softmax attention within bf16 rounding."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate

from verity_vllm.definitions.numerics import blackwell_mha_model as BM
from verity_vllm.definitions.numerics import fa2_model as FA
from verity_vllm.definitions.numerics.merge_attn_states_model import kernel_twin
from verity_vllm.definitions.registry import masked_mha_fa4 as F
from verity_vllm.definitions.registry import ragged_mha_trtllm as R

GLM = R.RAGGED_MHA_BLACKWELL_GLM53
HEAD = {k: v for k, v in GLM.items() if k != "NH"}
SMALL = dict(HEAD, DN=32, DR=16, DV=32)
#: two (row, head) outputs of a B300's dense prefill (property glm53_b300_prefill_capture): row 128 of a 129-row prefill (two
#: tiles) and row 30 of a prefill's new rows with context (its lse), each refuting FA4's Definition: q, k, v and out bf16 words, lse1
B300 = Path(__file__).parent / "data" / "ragged_mha_b300_prefill.npz"


def _tables():
    from verity.circuits.ops import mufu

    return FA.MufuTables.load(mufu.TABLE_DIR)


def _rows(rng, shape, scale: float = 1.0) -> np.ndarray:
    return ((rng.standard_normal(shape).astype(np.float32) * np.float32(scale)).view(np.uint32) >> 16).astype(np.uint16)


def _case(seed: int, T: int, S: dict, q_scale: float = 1.0):
    rng = np.random.default_rng(seed)
    D = S["DN"] + S["DR"]
    return _rows(rng, D, q_scale), _rows(rng, (T, D)), _rows(rng, (T, S["DV"]))


def _head(T: int, S: dict, q, k, v, lse: bool = False) -> list[int]:
    return list(evaluate(bind(R.RaggedMhaBlackwellHead, T=T, LSE=lse, **S), q.tolist(), k.reshape(-1).tolist(), v.reshape(-1).tolist()))


def _model(q, k, v, lse: bool = False) -> list[int]:
    out, st = BM.trt_rows(q[None], k, v, [len(k)], GLM["SCALE"], _tables())
    if not lse:
        return out[0].tolist()
    return out[0].tolist() + [int((BM.trt_lse(st).view(np.float32) * np.float32(np.log(2.0))).view(np.uint32)[0])]


def _wide(w: np.ndarray) -> np.ndarray:
    return (w.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


@pytest.mark.parametrize("T", [1, 2, 3, 37, 128, 129, 300])
def test_the_head_is_the_kernel_model(T: int) -> None:
    """Word for word at small widths: one key (the first two keys' FTZ exps), a partial tile, two and three tiles; with the lse."""
    q, k, v = _case(T, T, SMALL, q_scale=4.0)
    assert _head(T, SMALL, q, k, v) == _model(q, k, v)
    assert _head(T, SMALL, q, k, v, lse=True) == _model(q, k, v, lse=True)


@pytest.mark.parametrize("T", [129, 257])
def test_the_head_at_the_served_widths_is_the_kernel_model(T: int) -> None:
    q, k, v = _case(T + 1, T, HEAD)
    assert _head(T, HEAD, q, k, v, lse=True) == _model(q, k, v, lse=True)


@pytest.mark.parametrize("C", [0, 3, 130])
def test_a_token_with_context_is_the_merge_of_its_two_calls(C: int) -> None:
    """The suffix over the token's T new rows and the prefix over its C keys of context, each with its lse, merged as
    `merge_attn_states` merges them; without context the suffix's words."""
    NH, T = 2, 5
    S = dict(SMALL, NH=NH)
    rng = np.random.default_rng(C)
    D, DV = S["DN"] + S["DR"], S["DV"]
    q, kc, vc, k, v = _rows(rng, (NH, D)), _rows(rng, (C, NH, D)), _rows(rng, (C, NH, DV)), _rows(rng, (T, NH, D)), _rows(rng, (T, NH, DV))
    ops = [q.reshape(-1).tolist()] + ([kc.reshape(-1).tolist(), vc.reshape(-1).tolist()] if C else []) + \
        [k.reshape(-1).tolist(), v.reshape(-1).tolist()]
    got = np.array(evaluate(bind(R.RaggedMhaBlackwellContext, C=C, T=T, **S), *ops), np.uint16).reshape(NH, DV)
    suf = [_model(q[h], k[:, h], v[:, h], lse=True) for h in range(NH)]
    if not C:
        assert got.tolist() == [s[:DV] for s in suf]
        return
    pre = [_model(q[h], kc[:, h], vc[:, h], lse=True) for h in range(NH)]
    want = kernel_twin(np.array([p[:DV] for p in pre], np.uint16)[None], np.array([p[DV] for p in pre], np.uint32)[None],
                       np.array([s[:DV] for s in suf], np.uint16)[None], np.array([s[DV] for s in suf], np.uint32)[None])[0]
    assert got.tolist() == want.tolist()


@pytest.mark.parametrize("T", [129, 2048])
def test_the_cut_holds_each_tiles_units_and_the_ends(T: int) -> None:
    NH, tiles = GLM["NH"], -(-T // 128)
    dots = sum(-(-min(128, T - 128 * t) // R.X.DOT_KEYS) for t in range(tiles))
    for row, ends in ((bind(R.RaggedMhaBlackwell, T=T, LSE=False, **GLM), {"SparseMlaBlackwellEnd_v1": NH}),
                      (bind(R.RaggedMhaBlackwellContext, C=T, T=T, **{k: v for k, v in GLM.items()}),
                       {"RaggedMhaBlackwellLseEnd_v1": 2 * NH, "MergeAttnStates_v1": 1})):
        calls = 2 if "MergeAttnStates_v1" in ends else 1
        by_name: dict[str, int] = {}
        for u, n in R.head_chain(row):
            by_name[u.base_id] = by_name.get(u.base_id, 0) + n
        assert by_name.pop("SparseMlaBlackwellDots_v1") == calls * NH * dots
        assert by_name.pop("RaggedMhaBlackwellSoftmax_v1") == calls * NH * tiles
        assert by_name.pop("SparseMlaBlackwellValues_v1") == calls * NH * tiles
        assert by_name == ends


def test_a_b300s_words_are_the_definitions_and_refute_fa4s() -> None:
    a = np.load(B300)
    for j, lse in ((0, False), (1, True)):
        q, k, v = a[f"q{j}"], a[f"k{j}"], a[f"v{j}"]
        T, got = len(k), a[f"out{j}"].tolist() + ([int(a["lse1"])] if lse else [])
        assert _head(T, HEAD, q, k, v, lse=lse) == got == _model(q, k, v, lse=lse)
        fa4 = bind(F.MaskedMhaBlackwellHead, T=T, LSE=lse, **{n: x for n, x in F.MASKED_MHA_BLACKWELL_GLM53.items() if n != "NH"})
        assert list(evaluate(fa4, q.tolist(), k.reshape(-1).tolist(), v.reshape(-1).tolist(), [1] * T)) != got


def test_the_head_is_softmax_attention_within_bf16_rounding() -> None:
    T = 300
    q, k, v = _case(7, T, HEAD)
    got = (np.asarray(_head(T, HEAD, q, k, v), np.uint32) << 16).view(np.float32).astype(np.float64)
    s = _wide(k) @ _wide(q) * GLM["SCALE"]
    w = np.exp(s - s.max())
    want = (w / w.sum()) @ _wide(v)
    assert np.max(np.abs(got - want)) < 2e-2 * np.max(np.abs(want))

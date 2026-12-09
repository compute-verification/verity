"""`registry.sparse_mla_trtllm` (the TRT-LLM-gen sparse MLA decode kernel a B300 runs for GLM-5.3) against `trtllm_mla_model`, a
model of the kernel written from its SASS, and against words a B300 wrote; the launch's CTA bound; the cut; and softmax attention
within bf16 rounding."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate
from verity.circuits.ops.prims import HopperBF16WgmmaDot16 as DOT

from tests.program.trtllm_mla_model import kernel_model
from verity_vllm.definitions.registry import sparse_mla as M
from verity_vllm.definitions.registry import sparse_mla_trtllm as X

GLM = X.SPARSE_MLA_BLACKWELL_GLM53
#: two (row, head) outputs of a B300's sparse decode (property glm53_dsa_capture, case attn): a 77-key row of a 4-row launch
#: (8 CTAs a row) and a 64-key row of a 128-row launch (the persistent kernel), each refuting FA3's Definition, the other CTA
#: bound and FA3's score order: qn (2, 512), qr (2, 64) and out (2, 512) bf16, kv0 and kv1 each row's [kv_c | k_pe] rows, ns, T
B300 = Path(__file__).parent / "data" / "sparse_mla_b300_decode.npz"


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


@pytest.mark.parametrize("T,NS", [(129, 8), (1100, 8), (2048, 1)])
def test_the_cut_holds_each_tiles_units_and_each_column_blocks_ends(T: int, NS: int) -> None:
    row = bind(X.SparseMlaBlackwell, T=T, NS=NS, **GLM)
    by_name: dict[str, int] = {}
    for u, n in X.head_chain(row):
        by_name[u.base_id] = by_name.get(u.base_id, 0) + n
    tiles, nb, NH = -(-T // 128), GLM["DV"] // X.cols(GLM["DV"]), GLM["NH"]
    ctas = sum(t0 < t1 for t0, t1 in X.cta_tiles(T, NS, 128))
    assert by_name.pop("SparseMlaBlackwellDots_v1") == NH * sum(-(-min(128, T - 128 * t) // X.DOT_KEYS) for t in range(tiles))
    assert by_name.pop("SparseMlaBlackwellSoftmax_v1") == NH * tiles
    assert by_name.pop("SparseMlaBlackwellValues_v1") == NH * tiles * nb
    if NS == 1:
        assert by_name == {"SparseMlaBlackwellEnd_v1": NH * nb}
    else:
        assert by_name == {"SparseMlaBlackwellSplitEnd_v1": NH * nb * ctas, "SparseMlaBlackwellMerge_v1": NH * nb}


def test_a_b300s_words_are_the_definitions_and_refute_the_alternatives() -> None:
    a = np.load(B300)
    bw, fa3 = {k: v for k, v in GLM.items() if k != "NH"}, {k: v for k, v in M.SPARSE_MLA_GLM53.items() if k != "NH"}
    for j in range(2):
        T, NS, kv, got = int(a["T"][j]), int(a["ns"][j]), a[f"kv{j}"], a["out"][j].tolist()
        qn, qr, flat, rows = a["qn"][j].tolist(), a["qr"][j].tolist(), kv.reshape(-1).tolist(), kv.astype(np.int64).tolist()
        assert list(evaluate(bind(X.SparseMlaBlackwellHead, T=T, NS=NS, **bw), qn, qr, flat)) == got == kernel_model(qn, qr, rows, NS)
        assert list(evaluate(bind(M.SparseMlaHead, T=T, **fa3), qn, qr, flat)) != got
        assert list(evaluate(bind(X.SparseMlaBlackwellHead, T=T, NS=8 if NS == 1 else 1, **bw), qn, qr, flat)) != got
        assert kernel_model(qn, qr, rows, NS, order="rope_nope") != got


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

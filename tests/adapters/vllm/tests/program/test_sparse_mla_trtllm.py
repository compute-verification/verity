"""`registry.sparse_mla_trtllm` (the TRT-LLM-gen sparse MLA decode kernel a B300 runs for GLM-5.3, on the bf16 and the FP8 cache)
against `trtllm_mla_model`, a model of the kernel written from its SASS, and against words a B300 wrote; the launch's CTA bound;
the cut; and softmax attention within bf16 (e4m3) rounding."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate
from verity.circuits.ops.prims import BlackwellE4m3QmmaDot32 as DOT8
from verity.circuits.ops.prims import E4m3ToF32, F32ToE4m3Sat
from verity.circuits.ops.prims import HopperBF16WgmmaDot16 as DOT

from tests.program.trtllm_mla_model import kernel_model
from verity_vllm.definitions.registry import sparse_mla as M
from verity_vllm.definitions.registry import sparse_mla_trtllm as X

GLM = X.SPARSE_MLA_BLACKWELL_GLM53
GLM8 = X.SPARSE_MLA_BLACKWELL_E4M3_GLM53
#: bmm1 and bmm2 at q_scale 0.625 and k_scale 1.75, exact in f32
SCALE8, OSCALE8 = 0.0625 * 0.625 * 1.75, 1.75
#: two (row, head) outputs of a B300's sparse decode (property glm53_dsa_capture, case attn): a 77-key row of a 4-row launch
#: (8 CTAs a row) and a 64-key row of a 128-row launch (the persistent kernel), each refuting FA3's Definition, the other CTA
#: bound and FA3's score order: qn (2, 512), qr (2, 64) and out (2, 512) bf16, kv0 and kv1 each row's [kv_c | k_pe] rows, ns, T
B300 = Path(__file__).parent / "data" / "sparse_mla_b300_decode.npz"
#: three (row, head) outputs of a B300's sparse decode on the FP8 cache (`glm53_b300_fp8_decode_dump_gpu`): per case j, qn{j}
#: (512) and qr{j} (64) e4m3, kv{j} its row's e4m3 [kv_c | k_pe] rows, out{j} (512) bf16, and its NS, bmm1 and bmm2
B300_FP8 = Path(__file__).parent / "data" / "sparse_mla_b300_fp8_decode.npz"


# --- inputs ----------------------------------------------------------------------------------------------------------------------

def _rows(rng, shape, scale: float = 1.0) -> np.ndarray:
    return ((rng.standard_normal(shape).astype(np.float32) * np.float32(scale)).view(np.uint32) >> 16).astype(np.uint16)


def _case(seed: int, T: int, DR: int, DV: int, q_scale: float = 1.0):
    rng = np.random.default_rng(seed)
    return _rows(rng, DV, q_scale), _rows(rng, DR, q_scale), _rows(rng, (T, DV + DR))


def _e4m3(rng, shape, scale: float = 1.0) -> np.ndarray:
    x = (rng.standard_normal(shape).astype(np.float32) * np.float32(scale)).view(np.uint32)
    return np.vectorize(F32ToE4m3Sat.evaluate, otypes=[np.uint8])(x)


def _case8(seed: int, T: int, DR: int, DV: int, q_scale: float = 1.0):
    rng = np.random.default_rng(seed)
    return _e4m3(rng, DV, q_scale), _e4m3(rng, DR, q_scale), _e4m3(rng, (T, DV + DR), 8.0)


def _head8(T: int, NS: int, DR: int, DV: int, qn, qr, kv, scale: float = SCALE8, oscale: float = OSCALE8) -> list[int]:
    fn = bind(X.SparseMlaBlackwellE4m3Head, T=T, NS=NS, DR=DR, DV=DV, BN=128, DOT=DOT8, SCALE=scale, OSCALE=oscale)
    return list(evaluate(fn, qn.tolist(), qr.tolist(), kv.reshape(-1).tolist()))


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


@pytest.mark.parametrize("fam", ["", "E4m3"])
@pytest.mark.parametrize("T,NS", [(129, 8), (1100, 8), (2048, 1)])
def test_the_cut_holds_each_tiles_units_and_each_column_blocks_ends(T: int, NS: int, fam: str) -> None:
    row = bind(X.SparseMlaBlackwellE4m3, T=T, NS=NS, **GLM8) if fam else bind(X.SparseMlaBlackwell, T=T, NS=NS, **GLM)
    by_name: dict[str, int] = {}
    for u, n in X.head_chain(row):
        by_name[u.base_id] = by_name.get(u.base_id, 0) + n
    tiles, nb, NH = -(-T // 128), GLM["DV"] // X.cols(GLM["DV"]), GLM["NH"]
    ctas = sum(t0 < t1 for t0, t1 in X.cta_tiles(T, NS, 128))
    name = f"SparseMlaBlackwell{fam}"
    assert by_name.pop(f"{name}Dots_v1") == NH * sum(-(-min(128, T - 128 * t) // X.DOT_KEYS) for t in range(tiles))
    assert by_name.pop(f"{name}Softmax_v1") == NH * tiles
    assert by_name.pop(f"{name}Values_v1") == NH * tiles * nb
    if NS == 1:
        assert by_name == {f"{name}End_v1": NH * nb}
    else:
        assert by_name == {f"{name}SplitEnd_v1": NH * nb * ctas, f"{name}Merge_v1": NH * nb}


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


# --- the FP8 cache -----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("T,NS", [(1, 1), (1, 8), (37, 1), (128, 8), (129, 1), (300, 2), (300, 8), (1100, 8)])
def test_the_e4m3_head_is_the_kernel_model(T: int, NS: int) -> None:
    """Word for word at small widths and q_scale, k_scale away from 1: one CTA or several, empty CTAs and the merge's pads."""
    DR, DV = 16, 16
    qn, qr, kv = _case8(T * 10 + NS, T, DR, DV)
    rows = [[int(x) for x in r] for r in kv]
    want = kernel_model(qn.tolist(), qr.tolist(), rows, NS, SCALE8, e4m3=True, oscale_f=OSCALE8)
    assert _head8(T, NS, DR, DV, qn, qr, kv) == want


@pytest.mark.parametrize("T,NS", [(129, 8), (130, 1)])
def test_the_e4m3_head_at_the_served_widths_is_the_kernel_model(T: int, NS: int) -> None:
    qn, qr, kv = _case8(T + NS, T, GLM8["DR"], GLM8["DV"])
    rows = [[int(x) for x in r] for r in kv]
    got = _head8(T, NS, GLM8["DR"], GLM8["DV"], qn, qr, kv, GLM8["SCALE"], GLM8["OSCALE"])
    assert got == kernel_model(qn.tolist(), qr.tolist(), rows, NS, GLM8["SCALE"], e4m3=True)


def test_a_b300s_fp8_words_are_the_definitions_and_refute_the_alternatives() -> None:
    """The kept heads: a multi-CTA row at the served scales, and a multi-CTA row and a persistent one at q_scale 0.625 and
    k_scale 1.75; the other CTA bound, outputScale 1, and the bf16 kernel on the cache and q widened to bf16 (dequantized), each
    miss them."""
    a = np.load(B300_FP8)
    bw = {k: v for k, v in GLM8.items() if k not in ("NH", "SCALE", "OSCALE")}
    for j in range(len(a["ns"])):
        T, NS, kv, got = len(a[f"kv{j}"]), int(a["ns"][j]), a[f"kv{j}"], a[f"out{j}"].tolist()
        sc, osc = float(a["bmm1"][j]), float(a["bmm2"][j])
        qn, qr, flat, rows = a[f"qn{j}"].tolist(), a[f"qr{j}"].tolist(), kv.reshape(-1).tolist(), kv.astype(np.int64).tolist()
        head = bind(X.SparseMlaBlackwellE4m3Head, T=T, NS=NS, SCALE=sc, OSCALE=osc, **bw)
        assert list(evaluate(head, qn, qr, flat)) == got == kernel_model(qn, qr, rows, NS, sc, e4m3=True, oscale_f=osc)
        other = bind(X.SparseMlaBlackwellE4m3Head, T=T, NS=8 if NS == 1 else 1, SCALE=sc, OSCALE=osc, **bw)
        assert list(evaluate(other, qn, qr, flat)) != got
        if osc != 1.0:
            assert list(evaluate(bind(X.SparseMlaBlackwellE4m3Head, T=T, NS=NS, SCALE=sc, OSCALE=1.0, **bw), qn, qr, flat)) != got
    one = int(np.argmax(a["bmm2"] == 1.0))
    T, NS, widen = len(a[f"kv{one}"]), int(a["ns"][one]), np.vectorize(lambda x: E4m3ToF32.evaluate(int(x)) >> 16)
    dequant = bind(X.SparseMlaBlackwellHead, T=T, NS=NS, **{k: v for k, v in GLM.items() if k != "NH"})
    assert list(evaluate(dequant, *(widen(a[k]).reshape(-1).tolist() for k in (f"qn{one}", f"qr{one}", f"kv{one}")))) != \
        a[f"out{one}"].tolist()


@pytest.mark.parametrize("NS", [1, 8])
def test_the_e4m3_head_is_softmax_attention_within_e4m3_rounding(NS: int) -> None:
    T, DR, DV = 300, GLM8["DR"], GLM8["DV"]
    qn, qr, kv = _case8(NS, T, DR, DV)
    got = (np.asarray(_head8(T, NS, DR, DV, qn, qr, kv), np.uint32) << 16).view(np.float32).astype(np.float64)
    f32 = np.vectorize(E4m3ToF32.evaluate, otypes=[np.uint32])
    f = f32(kv).view(np.float32).astype(np.float64) * OSCALE8
    q = f32(np.concatenate([qn, qr])).view(np.float32).astype(np.float64) * 0.625
    s = f @ q * 0.0625
    w = np.exp(s - s.max())
    want = (w / w.sum()) @ f[:, :DV]
    assert np.max(np.abs(got - want)) < 8e-2 * np.max(np.abs(want))

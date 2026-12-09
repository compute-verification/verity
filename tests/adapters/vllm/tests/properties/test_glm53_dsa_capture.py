import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate

from tests.properties import glm53_dsa_capture_gpu as G
from verity_vllm.definitions.registry import sparse_mla_trtllm as TR


def doc(phases, attention_ok, q_ok=True, topk_ok=True):
    words = {"words": 1, "mismatch": 0, "unresolved": 0, "reference": 1, "twin_mismatch": 0}
    return {"phases": list(phases), "gate": {"ok": True}, "served": {"ok": True}, "errors": {}, "ptx": {"ok": True},
            "bind": {"ok": True}, "rope": {"ok": None}, "topk": {"ok": topk_ok}, "totals": words,
            "selection": {"attention_ok": attention_ok, "q_ok": q_ok, "ok": attention_ok and q_ok},
            "launches": [{"phase": "logits", "case": c, "checks": {"x": True}} for c in ("prefill", "decode")],
            "comparisons": [{"phase": "logits", "case": c, **words} for c in ("prefill", "decode")]}


def test_a_run_without_attn_reads_no_attention_backend_and_a_no_go_names_its_checks():
    """A B300's backends put no FA3 first: a logits,topk run is GO on its own phases, a run with attn is not, and a
    failing topk or q kernel is named."""
    assert G._verdict(doc(("logits", "topk"), attention_ok=False))
    assert [k for k, ok in G.checks(doc(("logits", "topk"), attention_ok=False, topk_ok=False)).items() if not ok] == ["topk"]
    assert [k for k, ok in G.checks(doc(("logits", "topk"), attention_ok=True, q_ok=False)).items() if not ok] == ["selection"]
    assert not G._verdict(doc(("logits", "topk", "attn"), attention_ok=False))


def _bf16(rng: np.random.Generator, *shape: int, scale: float = 1.0) -> np.ndarray:
    return ((rng.standard_normal(shape).astype(np.float32) * np.float32(scale)).view(np.uint32) >> 16).astype(np.uint16)


def test_the_blackwell_attn_jobs_take_the_kernel_words_and_score_the_alternatives(tmp_path) -> None:
    """A row's head against `SparseMlaBlackwellHead_v1` (the kernel's words the Definition's, but one flipped word): one
    mismatch; on head 0 the kernel model agrees with the Definition and each alternative is scored."""
    rng = np.random.default_rng(11)
    rows, n, NS = _bf16(rng, 300, G.DV + G.DR, scale=0.3), 130, 8
    idx = np.full((1, G.TOPK), -1, dtype=np.int32)
    idx[0, :n] = rng.choice(300, n, replace=False)
    qn, qr = _bf16(rng, 1, G.NH, G.DV), _bf16(rng, 1, G.NH, G.DR)
    bw = {k: v for k, v in TR.SPARSE_MLA_BLACKWELL_GLM53.items() if k != "NH"}
    out = np.zeros((1, G.NH, G.DV), dtype=np.uint16)
    out[0, 0] = evaluate(bind(TR.SparseMlaBlackwellHead, T=n, NS=NS, **bw), qn[0, 0].tolist(), qr[0, 0].tolist(),
                         rows[idx[0, :n]].reshape(-1).tolist())
    out[0, 0, 7] ^= 1
    paths = {**G._save(tmp_path / "b1", idx=idx, n=np.array([n], dtype=np.int32), qn=qn, qr=qr, out=out),
             "rows": G._save(tmp_path, rows=rows)["rows"]}
    r = G.compare({"phase": "attn", "case": "b1", "kind": "attn_bw", "paths": paths, "row": 0, "head": 0, "NS": NS, "alternatives": True})
    assert r["mismatch"] == 1 and r["first_mismatch"]["word"] == 7 and r["twin_mismatch"] == 0 and r["words"] == G.DV
    assert set(r["refuted"]) == set(G.ATTN_BW_ALTERNATIVES) and r["refuted"]["fa3"] > 1


def test_on_cc10_attention_reads_no_topk(tmp_path, monkeypatch) -> None:
    seen = {}
    monkeypatch.setattr(G, "run", lambda *a, **k: seen.update(phases=a[8]) or {"phases_ok": True})
    assert G.main(["--out", str(tmp_path), "--want-cc", "10.3", "--phases", "k,q,attn"]) == 0 and seen["phases"] == ("k", "q", "attn")
    with pytest.raises(SystemExit):
        G.main(["--out", str(tmp_path), "--phases", "k,q,attn"])


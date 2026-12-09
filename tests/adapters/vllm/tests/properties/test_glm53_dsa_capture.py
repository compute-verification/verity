from tests.properties import glm53_dsa_capture_gpu as G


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

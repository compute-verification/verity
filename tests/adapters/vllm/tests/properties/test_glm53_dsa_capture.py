import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate

from tests.properties import glm53_dsa_capture_gpu as G
from verity_vllm.definitions.registry import sparse_mla_trtllm as TR


import contextlib
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate

from tests import fake_vllm
from verity_vllm.definitions.numerics import derived_rows as DR
from verity_vllm.definitions.numerics import sparse_mla_split_twins as TW
from verity_vllm.definitions.numerics.fp8_twins import np_f32_to_e4m3_sat
from verity_vllm.definitions.registry import dsa
from verity_vllm.definitions.registry import ref_prims as RP
from verity_vllm.definitions.registry import sparse_mla as M
from verity_vllm.engine.env import SERVED_DEFAULTS
from verity_vllm.records.property_record import REGISTRY, digest_of, seal

PAIRS = [(a, b) for fs in (G.L_FORMS, G.H_FORMS) for i, a in enumerate(fs) for b in fs[i + 1:]]


def _bf16(rng: np.random.Generator, *shape: int, scale: float = 1.0) -> np.ndarray:
    return ((rng.standard_normal(shape).astype(np.float32) * np.float32(scale)).view(np.uint32) >> 16).astype(np.uint16)


def _e4m3(rng: np.random.Generator, *shape: int) -> np.ndarray:
    b = rng.integers(0, 256, shape).astype(np.uint8)
    return np.where((b & 0x7F) == 0x7F, b ^ 1, b).astype(np.uint8)


def _total(results: list[dict]) -> dict:
    assert not [r for r in results if "error" in r], results
    return {k: sum(r[k] for r in results) for k in G.TOTALS}


# ------------------------------------------------------------------------------------------------------------------- RoPE
def _quads() -> np.ndarray:
    return np.array(G.rope_probe_quads(), dtype=np.uint16)


def test_the_rope_probe_separates_every_pair_of_forms() -> None:
    q = _quads()
    f = G.rope_forms(q[:, 0], q[:, 1], q[:, 2], q[:, 3])
    exact = [G.rope_forms_exact(*map(int, r)) for r in q]
    for k in G.L_FORMS + G.H_FORMS:
        assert np.array_equal(f[k], np.array([e[k] for e in exact], dtype=np.uint16)), k
        assert (f[k] != f[k + "_ftz"]).any(), k
    assert all(int((f[a] != f[b]).sum()) >= 16 for a, b in PAIRS)


@pytest.mark.parametrize("L", G.L_FORMS + tuple(f + "_ftz" for f in G.L_FORMS))
def test_each_pair_of_forms_is_named_by_the_probe_alone(L: str) -> None:
    q = _quads()
    f = G.rope_forms(q[:, 0], q[:, 1], q[:, 2], q[:, 3])
    for Hf in G.H_FORMS:
        m = G.rope_matches(q[:, 0], q[:, 1], q[:, 2], q[:, 3], f[L], f[Hf])
        assert G.rope_settled(m) and Hf in m["H"] and L in m["L"]
        if not L.endswith("_ftz"):
            assert (m["L"], m["H"]) == ([L], [Hf])
    assert G.rope_name({"L": ["L_a"], "H": ["H_a"]}) == "RoPEHeadGptJ_v1"
    assert G.rope_name({"L": ["L_a"], "H": ["H_b"]}).startswith("RoPEHeadGptJ_v2")
    assert G.rope_name({"L": ["L_n"], "H": ["H_a"]}).startswith("no Definition")
    assert not G.rope_settled({"L": ["L_a", "L_b"], "H": ["H_a"]}) and not G.rope_settled({"L": [], "H": ["H_a"]})


def test_the_registered_rope_is_the_l_a_h_a_pair() -> None:
    """`RoPEHeadGptJ_v1` (the map's `fused-rope-triton`) on probe rows is (L_a, H_a): the name `rope_name` gives those words."""
    x, cs = G.rope_probe_inputs(G.PROBE_TOKENS)
    fn = bind(RP.RoPEHeadGptJ, D=G.ROPE)
    f = G.rope_forms(x[:, 0::2], x[:, 1::2], cs[:, :32], cs[:, 32:])
    for t in range(x.shape[0]):
        y = np.array(evaluate(fn, x[t].tolist(), cs[t].tolist()), dtype=np.uint16)
        assert np.array_equal(y[0::2], f["L_a"][t]) and np.array_equal(y[1::2], f["H_a"][t])


def _rope_state(rng: np.random.Generator, L: str, Hf: str, flip: bool = False):
    """The served tokens' and the probes' k_pe and q_pe as `phase_rope` reads them, the kernel's words the (L, H) pair."""
    n = 5

    def out(x, cs):
        f = G.rope_forms(x[:, 0::2], x[:, 1::2], cs[:, :32], cs[:, 32:])
        y = np.empty_like(x)
        y[:, 0::2], y[:, 1::2] = f[L], f[Hf]
        return y

    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(torch.bfloat16)

    cs = _bf16(rng, n, G.ROPE, scale=0.5)
    k_pe, q_pe = _bf16(rng, n, G.ROPE), _bf16(rng, n * G.NH, G.ROPE)
    px, pcs = G.rope_probe_inputs(G.PROBE_TOKENS)
    kprobe = out(px, pcs)
    if flip:
        kprobe[1, 6] ^= 1
    qx, qcs = np.repeat(px, G.NH, axis=0), np.repeat(pcs, G.NH, axis=0)
    o = {"pos": torch.arange(n), "cs": t(cs), "k_pe": t(k_pe), "q_pe": t(q_pe.reshape(n, G.NH, G.ROPE))}
    kst = {"k_pe_out": t(out(k_pe, cs)), "k_pe_probe": {"x": px, "cs": pcs, "out": kprobe}}
    qst = {"q_pe_out": t(out(q_pe, np.repeat(cs, G.NH, axis=0)).reshape(n, G.NH, G.ROPE)),
           "q_pe_probe": {"x": px, "cs": pcs, "out": out(qx, qcs).reshape(-1, G.NH, G.ROPE)}}
    return o, kst, qst


@pytest.mark.parametrize("L,Hf,name", [("L_a", "H_a", "RoPEHeadGptJ_v1"), ("L_a", "H_b", "RoPEHeadGptJ_v2"),
                                       ("L_b", "H_n", "no Definition")])
def test_the_rope_phase_names_the_contraction(L: str, Hf: str, name: str) -> None:
    got = G.phase_rope(*_rope_state(np.random.default_rng(4), L, Hf))
    assert got["ok"]
    for k in ("k_pe", "q_pe"):
        assert (got[k]["L"], got[k]["H"]) == ([L], [Hf]) and got[k]["definition"].startswith(name)
        assert got[k]["reference_rows"] > 2 and got[k]["twin_mismatch"] == 0 and got[k]["probe_rows"] > 0
    assert (got["k_pe"]["mismatch_v1"] == 0) == (name == "RoPEHeadGptJ_v1")


def test_a_word_no_form_gives_leaves_the_rope_unsettled() -> None:
    got = G.phase_rope(*_rope_state(np.random.default_rng(4), "L_a", "H_a", flip=True))
    assert not got["ok"] and not got["k_pe"]["settled"] and got["q_pe"]["settled"]


# --------------------------------------------------------------------------------------------------------------- index K
def _index_k_probe():
    fn = bind(dsa.DsaIndexerKRow, D=G.D, ROPE=G.ROPE, EPS=G.K_EPS)
    bs, css, ys = [], [], []
    for j in range(G.PROBE_LAUNCHES):
        b, cs = G.index_k_probe(j)
        bs.append(b)
        css.append(cs)
        ys.append(evaluate(fn, [0] * G.D, [0] * G.D, b, cs))
    y = np.array(ys, dtype=np.int64)
    return np.array(bs, dtype=np.uint32), np.array(css, dtype=np.uint16), y[:, :G.D].astype(np.uint8), y[:, G.D].astype(np.uint32)


def test_the_index_k_probe_is_the_definitions_form_and_tells_the_others_apart() -> None:
    b, cs, q, s = _index_k_probe()
    assert (s == 0x3F800000).all()
    got = G.index_k_forms(b, cs, q)
    assert (got["L"], got["H"]) == (["L_A"], ["H_A"])
    assert all(got["separating"][k] >= 32 for k in ("L_B", "L_N", "H_B", "H_N"))
    x = b[:, :G.ROPE]
    cos, sin = DR.bf16_to_f32_words(cs[:, :32]), DR.bf16_to_f32_words(cs[:, 32:])
    other = q.copy()
    other[:, 0:G.ROPE:2] = np_f32_to_e4m3_sat(DR.as_f32(DR.add_rn(DR.mul_rn(x[:, 0::2], cos),
                                                                   DR.mul_rn(x[:, 1::2] ^ G.NEG, sin)))).reshape(16, 32)
    other[:, 1:G.ROPE:2] = np_f32_to_e4m3_sat(DR.as_f32(DR.fma_rn(x[:, 0::2], sin, DR.mul_rn(x[:, 1::2], cos)))).reshape(16, 32)
    got = G.index_k_forms(b, cs, other)
    assert (got["L"], got["H"]) == (["L_N"], ["H_B"])


def _kslots_job(tmp_path, *, flip: bool = False) -> dict:
    """The index-K probe's slots and three served-like rows (one zero, one of bf16 subnormals), their bytes the reference's."""
    rng = np.random.default_rng(6)
    b, cs, q, s = _index_k_probe()
    n = 3
    k = _bf16(rng, n, G.D, scale=2.0)
    k[1] = 0
    k[2] = _bf16(rng, G.D, scale=2.0 ** -130)
    w = (1 + 0.1 * rng.standard_normal((n, G.D))).astype(np.float32).view(np.uint32)
    bb = (0.1 * rng.standard_normal((n, G.D))).astype(np.float32).view(np.uint32)
    css = _bf16(rng, n, G.ROPE, scale=0.5)
    fn = bind(dsa.DsaIndexerKRow, D=G.D, ROPE=G.ROPE, EPS=G.K_EPS)
    y = np.array([evaluate(fn, k[r].tolist(), w[r].tolist(), bb[r].tolist(), css[r].tolist()) for r in range(n)], dtype=np.int64)
    K = np.concatenate([np.zeros((16, G.D), np.uint16), k])
    Q = np.concatenate([q, y[:, :G.D].astype(np.uint8)])
    if flip:
        Q[17, 40] ^= 1
    paths = G._save(tmp_path / "k", k=K, w=np.concatenate([np.zeros((16, G.D), np.uint32), w]), b=np.concatenate([b, bb]),
                    cs=np.concatenate([cs, css]), q=Q, s=np.concatenate([s, y[:, G.D].astype(np.uint32)]), tokens=np.arange(19) + 100)
    return {"phase": "k", "case": "served", "kind": "kslots", "paths": paths}


def test_the_kslot_jobs_take_the_kernel_bytes(tmp_path) -> None:
    job = _kslots_job(tmp_path)
    t = _total([G.compare({**job, "rows": [a, b]}) for a, b in G._chunks(19, 8)])
    assert t == {"words": 19 * (G.D + 1), "mismatch": 0, "unresolved": 0, "reference": 19, "twin_mismatch": 0}
    job = _kslots_job(tmp_path, flip=True)
    r = G.compare({**job, "rows": [0, 19]})
    assert r["mismatch"] == 1 and r["first_mismatch"]["token"] == 117 and r["first_mismatch"]["word"] == 40


# --------------------------------------------------------------------------------------------------------------- index Q
def test_the_qtok_jobs_take_the_kernel_words(tmp_path) -> None:
    rng = np.random.default_rng(7)
    n = 2
    q = _bf16(rng, n, G.H, G.D, scale=3.0)
    q[1, 0] = 0
    q[1, 3] = _bf16(rng, G.D, scale=2.0 ** -130)
    cs, w = _bf16(rng, n, G.ROPE, scale=0.5), _bf16(rng, n, G.H)
    fn = bind(dsa.DsaIndexerQ, H=G.H, D=G.D, ROPE=G.ROPE)
    y = np.array([evaluate(fn, q[r].reshape(-1).tolist(), cs[r].tolist(), w[r].tolist()) for r in range(n)], dtype=np.int64)
    outq, outw = y[:, :G.H * G.D].astype(np.uint8).reshape(n, G.H, G.D), y[:, G.H * G.D:].astype(np.uint32)
    for flip in (False, True):
        if flip:
            outw[1, 5] ^= 1
        paths = G._save(tmp_path / f"q{flip}", q=q, cs=cs, w=w, outq=outq, outw=outw, tokens=np.array([3, 9]))
        r = G.compare({"phase": "q", "case": "served", "kind": "qtok", "paths": paths, "rows": [0, n]})
        assert (r["words"], r["reference"], r["mismatch"]) == (n * (G.H * G.D + G.H), n, int(flip))
    assert r["first_mismatch"] == {"token": 9, "word": G.H * G.D + 5, "want": int(y[1, G.H * G.D + 5]), "kernel": int(outw[1, 5])}


# ---------------------------------------------------------------------------------------------------------------- logits
def _logit_operands(rng: np.random.Generator, n: int):
    q, k = _e4m3(rng, n, G.H, G.D), _e4m3(rng, n, G.D)
    w = (rng.standard_normal((n, G.H)).astype(np.float32) * 0.1).view(np.uint32)
    ks = np.exp2(rng.integers(-8, 0, n)).astype(np.float32).view(np.uint32)
    q[0] = 0
    k[1] = 0
    return q, w, k, ks


@pytest.mark.parametrize("major", sorted(G.LOGIT))
def test_the_logits_twin_is_the_reference(major: int) -> None:
    q, w, k, ks = _logit_operands(np.random.default_rng(8), 12)
    want, nonfin = G.logit_rows(q, w, k, ks, major)
    fn = bind(G.LOGIT[major][0], H=G.H, D=G.D)
    assert not nonfin.any() and want[0] == want[1] == 0 and len(set(want.tolist())) > 8
    assert want.tolist() == [evaluate(fn, q[i].reshape(-1).tolist(), w[i].tolist(), k[i].tolist(), int(ks[i]))[0] for i in range(12)]
    k[3, 17] = 0x7F
    assert G.logit_rows(q, w, k, ks, major)[1].tolist() == [i == 3 for i in range(12)]


def test_the_two_kernels_logits_differ() -> None:
    q, w, k, ks = _logit_operands(np.random.default_rng(8), 12)
    assert (G.logit_rows(q, w, k, ks, 9)[0] != G.logit_rows(q, w, k, ks, 10)[0]).sum() > 6


def _logits_job(tmp_path, *, flip: bool = False, nan: bool = False, major: int = 9) -> list[dict]:
    """A 6-token prefill (every key i <= r) and a decode of 3 keys of the last two tokens' queries, as `phase_logits` saves them
    on a device of compute capability ``major``.x."""
    rng = np.random.default_rng(9)
    T = 6
    q, w, _, _ = _logit_operands(rng, T)
    k = _e4m3(rng, T, G.D)
    ks = np.exp2(rng.integers(-8, 0, T)).astype(np.float32).view(np.uint32)
    if nan:
        k[2, 0] = 0xFF
    r = np.concatenate([np.full(i + 1, i) for i in range(T)])
    c = np.concatenate([np.arange(i + 1) for i in range(T)])
    got = G.logit_rows(q[r], w[r], k[c], ks[c], major)[0]
    rd, cd = np.array([4, 4, 4, 5, 5, 5]), np.array([0, 1, 2, 0, 1, 2])
    gotd = G.logit_rows(q[rd], w[rd], k[cd], ks[cd], major)[0]
    if flip:
        got[7] ^= 1
    paths = G._save(tmp_path / "logits", q=q, w=w, k=k, ks=ks, r=r, c=c, got=got, rd=rd, cd=cd, gotd=gotd)
    jobs = [{"phase": "logits", "case": "prefill", "kind": "logits", "paths": paths, "keys": ["r", "c", "got"], "range": [a, b],
             "major": major} for a, b in G._chunks(r.size, 8)]
    return jobs + [{"phase": "logits", "case": "decode", "kind": "logits", "paths": paths, "keys": ["rd", "cd", "gotd"],
                    "range": [0, rd.size], "major": major}]


@pytest.mark.parametrize("major", sorted(G.LOGIT))
def test_the_logits_jobs_take_the_kernel_words(tmp_path, major: int) -> None:
    res = [G.compare(j) for j in _logits_job(tmp_path, major=major)]
    assert _total(res) == {"words": 21 + 6, "mismatch": 0, "unresolved": 0, "reference": 2 * len(res), "twin_mismatch": 0}
    res = [G.compare(j) for j in _logits_job(tmp_path, flip=True, major=major)]
    assert _total(res)["mismatch"] == 1 and res[0]["first_mismatch"]["row"] == 3 and res[0]["first_mismatch"]["key"] == 1
    res = [G.compare(j) for j in _logits_job(tmp_path, nan=True, major=major)]
    assert _total(res)["unresolved"] == 4 + 2 and _total(res)["mismatch"] == 0


def test_a_logits_job_on_a_device_with_no_definition_is_an_error(tmp_path) -> None:
    jobs = _logits_job(tmp_path)
    res = G.compare({**jobs[0], "major": 12})
    assert "no MQA logits Definition for compute capability 12.x" in res["error"] and "words" not in res


def test_the_logits_rerun_compares_the_words_each_row_writes() -> None:
    """With clean_logits=False the words past row r's window [0, r] are whatever the buffer held: they differ between reruns
    without making the kernel nondeterministic, and a differing word inside a window does."""
    a = torch.randn(5, 7)
    b = a.clone()
    b[1, 2], b[0, 6] = float("nan"), 3.0
    assert G.logits_rerun(a, b) == (True, 2)
    b[3, 3] = torch.nextafter(a[3, 3], torch.tensor(float("inf")))
    assert G.logits_rerun(a, b) == (False, 2)
    ks, ke = torch.tensor([0, 3, 0, 0, 0], dtype=torch.int32), torch.arange(3, 8, dtype=torch.int32)
    assert G.logits_rerun(a, b, ks, ke) == (False, 2)
    b[3, 3] = a[3, 3]
    assert G.logits_rerun(a, b, ks, ke) == (True, 2)


def _split(seq_lens, query_lens, workspace, max_logits_bytes):
    """`split_indexer_prefill_chunks` for one request (indexer.py:180-224): rows in sub-chunks of max(1, budget // keys)."""
    m, n = int(query_lens[0]), int(seq_lens[0])
    step = max(1, max_logits_bytes // 4 // n)
    return [(slice(0, 1), slice(q, min(q + step, m))) for q in range(0, m, step)]


def test_the_sizes_are_the_constants_at_seq_and_reach_131072() -> None:
    s = G.sizes()
    assert s.full_rows[-1] == G.SEQ - 1 and s == (G.SEQ, G.NB, G.MAX_MODEL_LEN, G.FULL_ROWS, G.DECODE_LENS)
    s = G.sizes(131_072)
    assert (s.seq, s.nb, s.max_model_len) == (131_072, 2048 + G.NB - G.SEQ // G.BLOCK, 131_072)
    assert {2047, 65_535, 131_071} <= set(s.full_rows) and set(G.FULL_ROWS) <= set(s.full_rows) and s.full_rows[-1] == 131_071
    assert s.decode_lens == G.DECODE_LENS + (65_536, 131_072)
    assert G.sizes(32_768).decode_lens == G.DECODE_LENS + (32_768,) and 16_383 in G.sizes(32_768).full_rows
    for bad in (G.SEQ - G.BLOCK, G.SEQ + 1):
        with pytest.raises(ValueError, match="a multiple of 64"):
            G.sizes(bad)


def test_the_prefill_calls_are_the_served_steps_and_sub_chunks() -> None:
    """One call at SEQ keys (the square `phase_topk` reads); at 131,072 keys the steps of PREFILL_CHUNK rows, each split to at
    most budget // keys rows against the keys up to the step's end (1,024 rows of 131,072 keys in the last step), tiling the rows."""
    mb = 512 * 1024 * 1024
    assert G.prefill_calls(G.SEQ, G.PREFILL_CHUNK, mb, 40 * G.MAX_MODEL_LEN, _split) == [(G.SEQ, 0, G.SEQ)]
    calls = G.prefill_calls(131_072, G.PREFILL_CHUNK, mb, 40 * 131_072, _split)
    assert [c[1] for c in calls] == [0] + [c[2] for c in calls[:-1]] and calls[-1][2] == 131_072
    assert all(c[0] % G.PREFILL_CHUNK == 0 and c[0] - G.PREFILL_CHUNK <= c[1] < c[2] <= c[0] for c in calls)
    assert all((c[2] - c[1]) * c[0] * 4 <= mb for c in calls) and len(calls) == 76
    assert calls[-8:] == [(131_072, 122_880 + 1024 * i, 122_880 + 1024 * (i + 1)) for i in range(8)]


# ------------------------------------------------------------------------------------------------------------- attention
def test_the_attn_jobs_take_the_kernel_words(tmp_path) -> None:
    """A token in one split against `SparseMlaHead_v1`, one in two against `SparseMlaHeadSplit_v1` (the kernel's words the
    twin's): a flipped word is one mismatch, and a head whose words two splits change (none at T = 65 to 100 here), read as one
    split, mismatches by exactly the words the twins differ in."""
    rng = np.random.default_rng(10)
    res, differ = {}, {}
    for T, NS in ((130, 2), (3, 1)):
        qn, qr = _bf16(rng, G.NH, G.DV), _bf16(rng, G.NH, G.DR)
        kv = _bf16(rng, T, G.DV + G.DR, scale=0.3)
        out = TW.head_split_rows(qn, qr, kv, T=T, NS=NS, scale=G.SCALE)[0]
        one = TW.head_split_rows(qn, qr, kv, T=T, NS=1, scale=G.SCALE)[0]
        h1 = int(np.flatnonzero((one != out).any(axis=1))[0]) if NS > 1 else 0
        differ[T] = int((one[h1] != out[h1]).sum())
        out[1, 300] ^= 1
        paths = G._save(tmp_path / f"attn{T}", qn=qn, qr=qr, kv=kv, out=out)
        res[T] = [G.compare({"phase": "attn", "case": "token7", "kind": "attn", "paths": paths, "T": T, "NS": ns, "head": h})
                  for ns, h in ((NS, 1), (1, h1))]
    for T, NS in ((130, 2), (3, 1)):
        assert res[T][0]["mismatch"] == 1 and res[T][0]["first_mismatch"]["word"] == 300 and res[T][0]["first_mismatch"]["NS"] == NS
        assert res[T][1]["mismatch"] == differ[T] and _total(res[T])["words"] == _total(res[T])["reference"] * G.DV == 2 * G.DV
    assert differ[3] == 0 and differ[130] > 0


def test_the_split_counts_are_the_launchs() -> None:
    """ATTN_TOKENS' valid counts min(t + 1, 2048) in one launch at 132 SMs: vLLM's call (no num_splits) splits the 130-key rows
    in 2, the 1001-key row in 8 and the 2048-key rows in 16 (the H200's first disagreement was token 129's); a given count of 1
    leaves every row whole."""
    valid = [min(t + 1, G.TOPK) for t in G.ATTN_TOKENS]
    assert G.split_counts(valid, 132) == [1, 1, 1, 1, 1, 1, 1, 2, 2, 8, 16, 16, 16, 16]
    assert G.split_counts(valid, 132, 1) == [1] * len(valid)
    assert G.split_counts([min(t + 1, G.TOPK) for t in G.QUICK_ATTN_TOKENS], 132) == [1, 2, 28]


def test_the_index_conversion_compacts_valid_entries_in_order() -> None:
    bt = np.array([5, 2, 7, 0], dtype=np.int32)
    topk = np.array([[0, 63, 64, -1, 130, 255, 256, 300, -1, 1], [-1] * 10], dtype=np.int32)
    out, n = G.convert_rows(topk, bt, 64)
    assert out[0].tolist() == [320, 383, 128, 450, 63, 321, -1, -1, -1, -1] and out[1].tolist() == [-1] * 10
    assert n.tolist() == [6, 0]
    out, _ = G.convert_rows(topk, bt, 100)
    assert out[0, :3].tolist() == [500, 563, 200]


# ------------------------------------------------------------------------------------------------------------------ top-k
def test_the_short_rows_reference_is_the_closed_form() -> None:
    """`DsaTopKShortRow_v1{2048}` on the lengths `phase_topk` evaluates (a negative length the kernels clamp to 0) is `topk_short`."""
    fn = bind(dsa.DsaTopKShortRow, TOPK=G.TOPK)
    for n in (0, 1, 2, G.TOPK - 1, G.TOPK, -3):
        want = G.topk_short(np.array([max(n, 0)]))[0]
        assert list(evaluate(fn, n & 0xFFFFFFFF)) == (want.astype(np.int64) & 0xFFFFFFFF).tolist(), n


def test_the_topk_checks() -> None:
    vals, lens, names = G._topk_rows(11)
    assert names[-1] == "negative" and lens[-1] == -3 and np.isinf(vals[0]).all()
    out = G.topk_short(np.maximum(lens, 0))
    for i in np.flatnonzero(lens > G.TOPK):
        out[i] = np.sort(np.argsort(-vals[i, :lens[i]], kind="stable")[:G.TOPK])
    got = G._check_topk(vals, lens, out)
    assert (got["short_rows"], got["short_mismatch"], got["long_rows"], got["long_valid"]) == (6, 0, 4, 4)
    assert got["long_ascending"] == 4 and got["long_with_ties"] == 2
    bad = out.copy()
    bad[2, 1] = -1
    bad[lens.tolist().index(4096), 7] = bad[lens.tolist().index(4096), 8]
    got = G._check_topk(vals, lens, bad)
    assert got["short_mismatch"] == 1 and got["long_valid"] == 3
    ones = lens.tolist().index(2100)
    sel = out[ones]
    worse = sel.copy()
    worse[np.flatnonzero(vals[ones, sel] == 1)[0]] = np.setdiff1d(np.flatnonzero(vals[ones, :2100] == 0), sel)[0]
    assert G.topk_valid(vals[ones], 2100, sel)["valid"] and G.topk_valid(vals[ones], 2100, worse)["valid"] is False


# ------------------------------------------------------------------------------------------------------------ slots, ptx
def test_the_slot_layout_reads_the_block_rows_then_the_scales() -> None:
    nb = 2
    cache: np.ndarray = np.zeros((nb, G.BLOCK, G.STRIDE), dtype=np.uint8)
    flat = cache.reshape(-1)
    for slot in (0, 70, 127):
        blk, off = divmod(slot, G.BLOCK)
        base = blk * G.BLOCK * G.STRIDE
        flat[base + off * G.D: base + off * G.D + G.D] = (np.arange(G.D) + slot) % 256
        flat[base + G.BLOCK * G.D + off * 4: base + G.BLOCK * G.D + off * 4 + 4] = np.array([slot + 1], np.uint32).view(np.uint8)
    for slot in (0, 70, 127):
        q, s = G.slot_bytes(cache, slot)
        assert q.tolist() == ((np.arange(G.D) + slot) % 256).tolist() and s == slot + 1
    m = G.slot_mask(nb, [0, 70, 127])
    assert m.sum() == 3 * (G.D + 4) and (flat[~m] == 0).all()


def test_the_ptx_scan_wants_one_specialization_per_kernel(tmp_path) -> None:
    body = "fma.rn.f32 %f1, %f2, %f3, %f4;\nmul.rn.f32 %f5, %f2, %f3;\ncvt.rn.bf16.f32 %rs1, %f1;\n.maxntid 128, 1, 1\n"
    for i, k in enumerate(G.KERNELS):
        (tmp_path / "c" / str(i)).mkdir(parents=True)
        (tmp_path / "c" / str(i) / f"{k}.ptx").write_text(body)
    got = G.ptx(tmp_path / "c", tmp_path / "out")
    assert got["ok"] and got["kernels"]["_fused_q_kernel"][0]["counts"] == {"fma.rn.f32": 1, "mul.rn.f32": 1, "cvt.rn.bf16.f32": 1}
    assert len(list((tmp_path / "out" / "ptx").glob("*.ptx"))) == 2
    (tmp_path / "c" / "2").mkdir()
    (tmp_path / "c" / "2" / "_fused_q_kernel.ptx").write_text(body + "add.f32 %f9, %f1, %f2;\n")
    assert G.ptx(tmp_path / "c", tmp_path / "out")["ok"] is False


def test_the_programs_bind_at_glm53s_statics() -> None:
    got = G.bind_check()
    assert got["ok"] and "SparseMla_v1{T=2048,NH=8,...}" in got["bindings"] and "RoPEHeadGptJ_v2{D=64}" in got["bindings"]
    assert "DsaMqaLogits_v3{N=64,H=32,D=128}" in got["bindings"] and "DsaMqaLogitsBlackwell_v1{N=64,H=32,D=128}" in got["bindings"]


def test_the_statics_are_glm53s() -> None:
    cfg = json.loads((Path(__file__).parents[1] / "check" / "fixtures" / "glm_moe_dsa" / "config.json").read_text())
    assert (cfg["index_n_heads"], cfg["index_head_dim"], cfg["index_topk"], cfg["qk_rope_head_dim"]) == (G.H, G.D, G.TOPK, G.ROPE)
    assert cfg["indexer_rope_interleave"] and cfg["rope_interleave"]
    assert (cfg["num_attention_heads"] // 8, cfg["kv_lora_rank"], cfg["qk_nope_head_dim"], cfg["q_lora_rank"]) == (G.NH, G.DV, G.NOPE, G.Q_LORA)
    assert cfg["rope_parameters"] == {"rope_theta": G.THETA, "rope_type": "default"} and cfg["max_position_embeddings"] == G.MAXPOS
    assert cfg["rms_norm_eps"] == G.RMS_EPS and M.SPARSE_MLA_GLM53["SCALE"] == G.SCALE and M.SPARSE_MLA_GLM53["NH"] == G.NH


# ----------------------------------------------------------------------------------------------------------------- verdict
TOT = {"words": 10, "mismatch": 0, "unresolved": 0, "reference": 1, "twin_mismatch": 0}
SELECTION = {"attention_ok": True, "q_ok": True, "ok": True}
LAUNCHES = [{"phase": "k", "case": "served", "checks": {"deterministic": True, "topk_cleared": True}},
            {"phase": "k", "case": "probe", "checks": {"scale_one": True}},
            {"phase": "q", "case": "served", "checks": {"deterministic": True}},
            {"phase": "logits", "case": "prefill", "checks": {"gather": True}},
            {"phase": "logits", "case": "decode", "checks": {"shape": True}},
            {"phase": "attn", "case": "fa3_sparse", "checks": {"conversion": True}}]
COMPS = [("k", "served"), ("k", "probe"), ("q", "served"), ("logits", "prefill"), ("logits", "decode"), ("attn", "token0"),
         ("attn", "token65")]


def _doc() -> dict:
    return {"schema": G.SCHEMA, "gate": {"ok": True}, "served": {"ok": True}, "errors": {}, "selection": dict(SELECTION), "ptx": {"ok": True},
            "bind": {"ok": True}, "rope": {"ok": True}, "topk": {"ok": True}, "launches": copy.deepcopy(LAUNCHES),
            "comparisons": [{"phase": p, "case": c, **TOT} for p, c in COMPS], "totals": {k: v * len(COMPS) for k, v in TOT.items()}}


@pytest.mark.parametrize("path,value", [(("gate", "ok"), False), (("served", "ok"), False), (("errors", "logits"), "boom"),
                                        (("selection", "ok"), False),
                                        (("ptx", "ok"), None), (("bind", "ok"), False), (("rope", "ok"), False), (("topk", "ok"), False),
                                        (("totals", "mismatch"), 1), (("totals", "unresolved"), 1), (("totals", "reference"), 0),
                                        (("totals", "twin_mismatch"), 1), (("totals", "words"), 0),
                                        (("launches", 0, "checks", "topk_cleared"), False), (("launches", 5, "checks"), {}),
                                        (("comparisons", 5, "mismatch"), 1), (("comparisons", 1, "reference"), 0),
                                        (("errors", "compare/attn/token65"), "boom")])
def test_the_verdict_needs_every_check(path: tuple, value) -> None:
    assert G._verdict(_doc())
    doc = _doc()
    node = doc
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    assert not G._verdict(doc)


def test_each_case_has_its_own_verdict() -> None:
    assert all(c["ok"] for c in G.cases(_doc()).values()) and list(G.cases(_doc())) == ["k/served", "k/probe", "q/served",
                                                                                         "logits/prefill", "logits/decode", "attn"]
    for drop in ("launches", "comparisons"):
        doc = _doc()
        doc[drop] = [x for x in doc[drop] if x["phase"] != "attn" and x["case"] != "probe"]
        assert {k for k, c in G.cases(doc).items() if not c["ok"]} == {"attn", "k/probe"}, drop
    doc = _doc()
    doc["errors"]["compare/k/probe"] = "boom"
    doc["comparisons"][3]["mismatch"] = 1
    assert {k for k, c in G.cases(doc).items() if not c["ok"]} == {"k/probe", "logits/prefill"}


def test_a_run_of_fewer_phases_is_judged_on_them() -> None:
    """With `phases` logits only, the k, q and attn cases, rope and topk are not judged (they did not run), and the logits still are."""
    doc = _doc()
    doc.update(phases=["logits"], rope={"ok": None}, topk={"ok": None})
    doc["launches"] = [x for x in doc["launches"] if x["phase"] == "logits"]
    doc["comparisons"] = [x for x in doc["comparisons"] if x["phase"] == "logits"]
    assert G._verdict(doc) and list(G.cases(doc)) == ["logits/prefill", "logits/decode"]
    doc["comparisons"][1]["mismatch"] = 1
    assert not G._verdict(doc)
    doc["comparisons"][1]["mismatch"] = 0
    assert not G._verdict({**doc, "phases": list(G.PHASES)})


@pytest.mark.parametrize("args,message", [(["--keys", "131072"], "topk and attn read"), (["--keys", "3000"], "a multiple of 64"),
                                          (["--prefill-chunk", "1024"], "topk and attn read"), (["--phases", "topk"], "topk needs logits"),
                                          (["--phases", "logits,bogus"], "unknown"), (["--phases", "logits", "--prefill-chunk", "0"],
                                                                                       "at least 1")])
def test_main_refuses_a_run_it_cannot_make(tmp_path, capsys, args: list[str], message: str) -> None:
    with pytest.raises(SystemExit) as e:
        G.main(["--out", str(tmp_path), *args])
    assert e.value.code == 2 and message in capsys.readouterr().err


def _stub_main(tmp_path, monkeypatch) -> tuple[list[dict], dict, list[dict]]:
    """`main`'s surroundings stood in for (vLLM's config module, the gate, the PTX scan, the bindings): what `served` saw of the
    environment, a k-slots job and the logits jobs."""
    fake = fake_vllm.install(monkeypatch, extra=["vllm.config:CompilationConfig", "vllm.config:VllmConfig"])
    fake.set("vllm.config:CompilationConfig", lambda **kw: kw)
    fake.set("vllm.config:VllmConfig", lambda **kw: kw)
    fake.set("vllm.config:set_current_vllm_config", lambda cfg: contextlib.nullcontext())
    for k in SERVED_DEFAULTS:
        monkeypatch.setenv(k, "0")
    for k in ("VLLM_ENABLE_V1_MULTIPROCESSING", "TRITON_CACHE_DIR", "DG_JIT_CACHE_DIR"):
        monkeypatch.setenv(k, "")
    monkeypatch.setenv("PATH", G.os.environ.get("PATH", ""))
    monkeypatch.setenv("CUDA_HOME", "/a/toolkit")
    seen: list[dict] = []

    def served() -> dict:
        seen.append({k: G.os.environ.get(k) for k in SERVED_DEFAULTS})
        return {"ok": True}

    monkeypatch.setattr(G, "served", served)
    monkeypatch.setattr(G.C, "gate", lambda *a: {"ok": True})
    monkeypatch.setattr(G.G, "_environment", lambda: {})
    monkeypatch.setattr(G, "ptx", lambda cache, outdir: {"kernels": {}, "ok": True})
    monkeypatch.setattr(G, "bind_check", lambda: {"bindings": {}, "ok": True})
    return seen, _kslots_job(tmp_path / "k"), _logits_job(tmp_path / "l")


def test_main_end_to_end_on_stubbed_launches(tmp_path, monkeypatch, capsys) -> None:
    """`main` with the GPU's phases stood in for (the comparison jobs of the tests above, one word flipped in the decode logits)
    and vLLM's config module stubbed: the jobs through the spawned worker pool, the per-case verdicts, the sealed record, the
    ROPE line and the exit status, so a slip in the orchestration shows here and not in the H200's first hour."""
    seen, k, logits = _stub_main(tmp_path, monkeypatch)
    gotd = np.array(G._load(logits[-1]["paths"])["gotd"])
    gotd[1] ^= 4
    logits[-1] = {**logits[-1], "paths": {**logits[-1]["paths"], **G._save(tmp_path / "l2", gotd=gotd)}}

    def gpu(work, outdir, quick, doc):
        doc["selection"] = dict(SELECTION)
        doc["rope"] = {"ok": True, "k_pe": {"definition": "RoPEHeadGptJ_v1", "L": ["L_a"], "H": ["H_a"]},
                       "q_pe": {"definition": "RoPEHeadGptJ_v1", "L": ["L_a"], "H": ["H_a"]}}
        doc["topk"] = {"ok": True, "cases": {}}
        doc["launches"] += [x for x in copy.deepcopy(LAUNCHES) if x["phase"] in ("k", "logits") and x["case"] != "probe"]
        return [{**k, "rows": [16, 19]}] + logits

    monkeypatch.setattr(G, "gpu", gpu)
    out = tmp_path / "out"
    assert G.main(["--out", str(out), "--scratch", str(tmp_path), "--workers", "1"]) == 1
    doc = json.loads((out / G.RECORD).read_text())
    assert doc["digest"] == digest_of(doc) and doc["ok"] is False and not doc["errors"]
    assert {c: v["ok"] for c, v in doc["cases"].items()} == {"k/served": True, "k/probe": False, "q/served": False,
                                                             "logits/prefill": True, "logits/decode": False, "attn": False}
    assert doc["totals"]["mismatch"] == 1 and doc["totals"]["words"] == 3 * (G.D + 1) + 21 + 6
    assert doc["env_cleared"] == {k: "0" for k in SERVED_DEFAULTS} and seen == [{k: None for k in SERVED_DEFAULTS}]
    assert not set(SERVED_DEFAULTS) & set(doc["env"]) and doc["env"]["DG_JIT_CACHE_DIR"].endswith("deep_gemm")
    assert doc["env"]["CUDA_HOME"] == "/a/toolkit" and doc["env"]["PATH"].split(":")[1] == "/a/toolkit/bin"
    printed = capsys.readouterr().out
    assert "ROPE k_pe=RoPEHeadGptJ_v1 q_pe=RoPEHeadGptJ_v1" in printed and "GLM53-DSA NO-GO" in printed
    assert "no-go checks=['words', 'case/k/probe', 'case/q/served', 'case/logits/decode', 'case/attn']" in printed
    assert doc["phases"] == list(G.PHASES) and doc["keys"] == G.SEQ and doc["phases_ok"] is False and "PARTIAL" not in printed


def test_main_on_the_logits_alone_at_131072_keys(tmp_path, monkeypatch, capsys) -> None:
    """`--keys 131072 --phases logits` (the served logits at the raised limit): `gpu` gets the size and the phases, the logits
    cases alone are judged, the exit status is theirs, kept words land under <out>/logits/, and the record's `ok` stays false
    (the property needs every phase), so it is never a capture of record."""
    _, _, logits = _stub_main(tmp_path, monkeypatch)
    got: dict = {}

    def gpu(work, outdir, quick, doc):
        got.update(keys=doc["keys"], phases=doc["phases"], chunk=doc["prefill_chunk"])
        doc["selection"], doc["rope"], doc["topk"] = dict(SELECTION), {"ok": None}, {"ok": None}
        doc["launches"] += [x for x in copy.deepcopy(LAUNCHES) if x["phase"] == "logits"]
        (work / "logits").mkdir()
        (work / "logits" / "r.npy").write_bytes(b"x")
        return logits

    monkeypatch.setattr(G, "gpu", gpu)
    out = tmp_path / "out"
    assert G.main(["--out", str(out), "--scratch", str(tmp_path), "--workers", "1", "--keys", "131072", "--phases", "logits",
                   "--keep-logits"]) == 0
    doc = json.loads((out / G.RECORD).read_text())
    assert got == {"keys": 131_072, "phases": ["logits"], "chunk": G.PREFILL_CHUNK}
    assert doc["phases_ok"] is True and doc["ok"] is False and doc["digest"] == digest_of(doc) and list(doc["cases"]) == [
        "logits/prefill", "logits/decode"]
    assert doc["kept"] == ["logits"] and (out / "logits" / "r.npy").read_bytes() == b"x"
    assert "GLM53-DSA PARTIAL GO" in capsys.readouterr().out


def test_the_record_is_a_registered_property() -> None:
    doc = seal(_doc(), G._verdict(_doc()))
    assert REGISTRY["glm53_dsa_capture"].schema == G.SCHEMA and doc["ok"] and doc["digest"] == digest_of(doc)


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


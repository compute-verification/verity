"""GLM-5.3's prefill attention on a cc 10.x card against its Programs: the B300's go/no-go for binding
`ragged_mha_trtllm.RaggedMhaBlackwell_v1` and `RaggedMhaBlackwellContext_v1` (`TRTLLM_RAGGED`'s `trtllm_ragged_attention_deepseek`, a
step whose prefills are each at most `TOPK` keys) and `masked_mha_fa4.MaskedMhaBlackwell_v1` and `MaskedMhaBlackwellContext_v1` (FA4's
masked MHA, `sm100_hd256_2cta_fmha_forward`, a longer prefill `_use_masked_mha` admits) at GLM-5.3's statics on one TP8 rank.

One GPU process runs `glm53_b300_prefill_dump_gpu` over `glm53_b300_prefill_cases`'s shapes into <out>/dump/, then compares its words
on the node's CPUs, writes <out>/glm53_b300_prefill_capture.json, the property record `glm53_b300_prefill_capture`
(`records.property_record`), and prints one line per case, then `GLM53-PREFILL GO` or `NO-GO`.
`--dump DIR` compares a kept dump without a GPU.

  route      vLLM's `_use_masked_mha` (FLASHINFER_MLA_SPARSE, TP 8, qk 256, v 256; max query length, max sequence length) and
             `_masked_mha_workspace_fits` admit every masked case, and `ROUTE_PROBES`, the shapes just past its ranges at 8192-token
             chunks, go to sparse MQA (the decode kernel).
  rows       every (row, head) of every call against the twin (`numerics.blackwell_mha_model`): a dense call's output words and,
             with context, its lse (the raw words `ComputeLSEFromMD` writes and their ln, `log2_lse_to_ln`); a masked call's output
             and lse words, each row over its top-k keys in the call's range; with context the merged words against
             `merge_attn_states`' SASS twin (`numerics.merge_attn_states_model`).
  reference  rows of each call (`sample_rows`, head row % 8) against `RaggedMhaBlackwellHead_v1` or `MaskedMhaBlackwellHead_v1` by the
             reference evaluator, and one token of each context case of at most CONTEXT_REF_KEYS keys against the Context Definition.
  refuted    the other kernel's twin on the sampled rows (FA4's over every key for a dense call, TRT-LLM's over the visible keys
             for a masked one): the rows where it differs from the words, which each path needs at least one of.
  again      each call run twice wrote the same words, and the two TRT-LLM context cubins are the ones loaded.

    $PY tests/properties/glm53_b300_prefill_capture_gpu.py --out DIR [--scratch DIR] [--dump DIR] [--only NAME ...]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from tests.properties import glm53_b300_prefill_cases as K
from verity_vllm.records.property_record import seal

SCHEMA = "verity-vllm/glm53-b300-prefill-capture/v1"
RECORD = "glm53_b300_prefill_capture.json"

#: (max query length, max sequence length, has context) past `_MASKED_MHA_THRESHOLDS[(256, 256)]["FLASHINFER_MLA_SPARSE"][8]`'s
#: context ranges at 8192-token chunks, past its pure-prefill range, and one pure prefill whose mask outgrows the workspace: each
#: goes to sparse MQA
ROUTE_PROBES = ((4095, 20 * 1024, True), (8191, 24 * 1024, True), (8192, 24 * 1024 + 1, True), (1, 20 * 1024 + 1, True),
                (8192, 64 * 1024 + 1, False), (32769, 32769, False))
CONTEXT_REF_KEYS = 6144
CUBINS = ("H256SeparateQkvCausalVarSeqQ128Kv128PersistentContext", "H256SeparateQkvDenseVarSeqQ128Kv128PersistentContext")


def sample_rows(n: int) -> list[int]:
    return sorted({i for i in (0, 1, 128, n // 2, n - 1) if 0 <= i < n})


def visible(tk: np.ndarray, lo: int, hi: int) -> list[np.ndarray]:
    """Each row's top-k keys in [lo, hi), ascending, relative to lo."""
    return [np.sort(r[(r >= lo) & (r < hi)] - lo).astype(np.int32) for r in tk]


def _tables():
    from verity.circuits.ops import mufu
    from verity_vllm.definitions.numerics import fa2_model as FA

    return FA.MufuTables.load(mufu.TABLE_DIR)


def _tally(rec: dict[str, Any], key: str, want: np.ndarray, got: np.ndarray, where: dict[str, Any]) -> None:
    bad = np.flatnonzero(np.asarray(want).reshape(-1) != np.asarray(got).reshape(-1))
    t = rec["calls"].setdefault(key, {"words": 0, "mismatch": 0})
    t["words"] += int(np.asarray(want).size)
    t["mismatch"] += int(bad.size)
    if bad.size and rec["first_mismatch"] is None:
        rec["first_mismatch"] = {"call": key, **where, "word": int(bad[0]), "want": int(np.asarray(want).reshape(-1)[bad[0]]),
                                 "kernel": int(np.asarray(got).reshape(-1)[bad[0]])}


def _calls(c, r):
    n, ctx = r["n"], r["ctx"]
    return [("new", ctx, ctx + n)] + ([("ctx", 0, ctx)] if any(c["ctx"]) else [])


def compare_rows(d: Path, c: dict[str, Any]) -> dict[str, Any]:
    """Every (row, head) of every call of case ``c`` (dump ``d``) against the twin, the merged words against the merge's twin, and
    each sampled row against the other kernel's twin (`refuted`: rows where it differs)."""
    from verity_vllm.definitions.numerics import blackwell_mha_model as BM

    tables, dense = _tables(), c["path"] == "dense"
    w = {p.stem: np.load(p) for p in d.glob("*.npy")}
    rec: dict[str, Any] = {"case": c["name"], "calls": {}, "first_mismatch": None, "refuted": 0, "alternative_rows": 0}
    tks = None if dense else K.topk(c)
    off = 0
    for ri, r in enumerate(K.operands(c)["reqs"]):
        k, v = K.keys(r)
        n = r["n"]
        rows = np.arange(n)
        for call, lo, hi in _calls(c, r):
            vis = None if dense else visible(tks[ri], lo, hi)
            for h in range(K.NH):
                args = (r["q"][:, h], k[lo:hi, h], v[lo:hi, h])
                if dense:
                    nvis = rows + 1 if call == "new" else np.full(n, hi - lo)
                    out, st = BM.trt_rows(*args, nvis, K.SCALE, tables)
                else:
                    out, st = BM.fa4_rows(*args, vis, K.SCALE, tables)
                where = {"request": ri, "head": h}
                _tally(rec, f"{call}_out", out, w[f"{call}_out"].view(np.uint16)[off:off + n, h], where)
                if f"{call}_lse" in w:
                    if dense:
                        raw = BM.trt_lse(st)
                        _tally(rec, f"{call}_lse_raw", raw, w[f"{call}_lse_raw"].view(np.uint32)[off:off + n, h], where)
                        lse = (raw.view(np.float32) * np.float32(np.log(2.0))).view(np.uint32)
                    else:
                        lse = BM.fa4_lse(st, K.SCALE)
                    _tally(rec, f"{call}_lse", lse, w[f"{call}_lse"].view(np.uint32)[h, off:off + n], where)
                for i in sample_rows(n):
                    if i % K.NH != h:
                        continue
                    if dense:
                        keys = [np.arange(int(nvis[i]), dtype=np.int32)]
                        alt, _ = BM.fa4_rows(r["q"][i:i + 1, h], *args[1:], keys, K.SCALE, tables)
                    else:
                        g = vis[i]
                        alt, _ = BM.trt_rows(r["q"][i:i + 1, h], args[1][g], args[2][g], [len(g)], K.SCALE, tables)
                    rec["alternative_rows"] += 1
                    rec["refuted"] += int((alt[0] != w[f"{call}_out"].view(np.uint16)[off + i, h]).any())
        off += n
    if "merged_out" in w:
        from verity_vllm.definitions.numerics.merge_attn_states_model import kernel_twin

        twin = kernel_twin(w["ctx_out"].view(np.uint16), w["ctx_lse"].view(np.uint32).T, w["new_out"].view(np.uint16),
                             w["new_lse"].view(np.uint32).T)
        _tally(rec, "merged_out", twin, w["merged_out"].view(np.uint16), {})
    return rec


def _mask(tk_row: np.ndarray, lo: int, hi: int) -> list[int]:
    m = np.zeros(hi - lo, np.int64)
    sel = tk_row[(tk_row >= lo) & (tk_row < hi)] - lo
    m[sel] = 1
    return m.tolist()


def reference_row(job: tuple[str, int, str, int]) -> dict[str, Any]:
    """Row ``i`` of call ``call`` of request ``ri`` of case ``name``, head i % 8, against the Head Definition (dump ``DUMP``)."""
    from verity.circuits.defs import bind
    from verity.circuits.evaluation import evaluate
    from verity_vllm.definitions.registry import masked_mha_fa4 as F
    from verity_vllm.definitions.registry import ragged_mha_trtllm as R

    name, ri, call, i = job
    c = next(x for x in K.case_list() if x["name"] == name)
    d = Path(os.environ["GLM53_PREFILL_DUMP"]) / name
    reqs = K.operands(c)["reqs"]
    r, off, h = reqs[ri], sum(x["n"] for x in reqs[:ri]), i % K.NH
    k, v = K.keys(r)
    lo, hi = next((lo, hi) for cl, lo, hi in _calls(c, r) if cl == call)
    T = hi - lo if call == "ctx" else i + 1
    lse = f"{call}_lse.npy" in os.listdir(d)
    ops = [r["q"][i, h].tolist(), k[lo:lo + T, h].reshape(-1).tolist(), v[lo:lo + T, h].reshape(-1).tolist()]
    if c["path"] == "dense":
        fn = bind(R.RaggedMhaBlackwellHead, T=T, LSE=lse, **{a: b for a, b in R.RAGGED_MHA_BLACKWELL_GLM53.items() if a != "NH"})
    else:
        fn = bind(F.MaskedMhaBlackwellHead, T=T, LSE=lse, **{a: b for a, b in F.MASKED_MHA_BLACKWELL_GLM53.items() if a != "NH"})
        ops.append(_mask(K.topk(c)[ri][i], lo, lo + T))
    got = np.array(evaluate(fn, *ops), np.int64)
    want = np.load(d / f"{call}_out.npy").view(np.uint16)[off + i, h].astype(np.int64)
    if lse:
        want = np.concatenate([want, [int(np.load(d / f"{call}_lse.npy").view(np.uint32)[h, off + i])]])
    return {"case": name, "request": ri, "call": call, "row": i, "head": h, "keys": T, "words": int(want.size),
            "mismatch": int((got != want).sum())}


def reference_token(job: tuple[str, int]) -> dict[str, Any]:
    """The last row of case ``name``'s first request against its Context Definition: all heads, the merge included."""
    from verity.circuits.defs import bind
    from verity.circuits.evaluation import evaluate
    from verity_vllm.definitions.registry import masked_mha_fa4 as F
    from verity_vllm.definitions.registry import ragged_mha_trtllm as R

    name, i = job
    c = next(x for x in K.case_list() if x["name"] == name)
    d = Path(os.environ["GLM53_PREFILL_DUMP"]) / name
    r = K.operands(c)["reqs"][0]
    C = r["ctx"]
    k, v = K.keys(r)
    ops = [r["q"][i].reshape(-1).tolist(), k[:C].reshape(-1).tolist(), v[:C].reshape(-1).tolist(),
           k[C:C + i + 1].reshape(-1).tolist(), v[C:C + i + 1].reshape(-1).tolist()]
    if c["path"] == "dense":
        fn = bind(R.RaggedMhaBlackwellContext, C=C, T=i + 1, **R.RAGGED_MHA_BLACKWELL_GLM53)
    else:
        fn = bind(F.MaskedMhaBlackwellContext, C=C, T=i + 1, **F.MASKED_MHA_BLACKWELL_GLM53)
        ops.append(_mask(K.topk(c)[0][i], 0, C + i + 1))
    got = np.array(evaluate(fn, *ops), np.int64)
    want = np.load(d / "merged_out.npy").view(np.uint16)[i].reshape(-1).astype(np.int64)
    return {"case": name, "token": i, "context": C, "words": int(want.size), "mismatch": int((got != want).sum())}


def route(cases: list[dict[str, Any]]) -> dict[str, Any]:
    from vllm.model_executor.layers.attention import mla_attention as MA
    from vllm.model_executor.layers.attention import sparse_mla_attention as SA

    ws = SA.GLOBAL_TOPK_MASK_MAX_BYTES // 4

    def masked(q, seq, ctx, batch=1, chunk=0):
        return (MA._use_masked_mha(backend_name="FLASHINFER_MLA_SPARSE", tensor_parallel_size=8, qk_head_dim=K.NOPE + K.ROPE,
                                   v_head_dim=K.DV, query_len=q, seq_len=seq, has_context=ctx)
                and SA._masked_mha_workspace_fits(batch, q, chunk, ws))

    admitted = {c["name"]: masked(max(c["seqlens"]), max(a + b for a, b in zip(c["ctx"], c["seqlens"])), any(c["ctx"]),
                                  len(c["seqlens"]), max(c["ctx"])) for c in cases if c["path"] == "masked"}
    probes = {f"q{q}_seq{s}_{'ctx' if x else 'pure'}": masked(q, s, x) for q, s, x in ROUTE_PROBES}
    th = MA._MASKED_MHA_THRESHOLDS[(K.NOPE + K.ROPE, K.DV)]["FLASHINFER_MLA_SPARSE"][8]
    return {"thresholds": th, "workspace_words": ws, "admitted": admitted, "probes": probes,
            "ok": all(admitted.values()) and not any(probes.values())}


def lse_sass(outdir: Path) -> dict[str, Any]:
    """The SASS of FlashInfer's `ComputeLSEFromMD` from the JIT-built modules, into <out>/sass/: which FFMA forms it holds."""
    tool, base = shutil.which("cuobjdump"), os.environ.get("FLASHINFER_WORKSPACE_BASE")
    if not tool or not base:
        return {"error": f"cuobjdump {tool}, FLASHINFER_WORKSPACE_BASE {base}"}
    from flashinfer.jit import env as fenv

    found: dict[str, Any] = {}
    roots = {Path(base), Path(fenv.FLASHINFER_JIT_DIR)} if hasattr(fenv, "FLASHINFER_JIT_DIR") else {Path(base)}
    for so in sorted({p for root in roots if root.exists() for p in root.rglob("*.so")}):
        r = subprocess.run([tool, "-sass", str(so)], capture_output=True, text=True)
        blocks = [b for b in r.stdout.split("Function : ")[1:] if "ComputeLSE" in b.split("\n", 1)[0]]
        if blocks:
            (outdir / "sass").mkdir(parents=True, exist_ok=True)
            (outdir / "sass" / f"{so.stem}.compute_lse.sass").write_text("".join("Function : " + b for b in blocks))
            text = "".join(blocks)
            found[str(so)] = {"functions": len(blocks), "FFMA.FTZ": text.count("FFMA.FTZ"),
                              "FFMA": text.count("FFMA ") + text.count("FFMA\t"), "MUFU.LG2": text.count("MUFU.LG2")}
    return found or {"error": "no module holds ComputeLSEFromMD"}


def compare(dump: Path, only: list[str] | None, outdir: Path) -> dict[str, Any]:
    os.environ["GLM53_PREFILL_DUMP"] = str(dump / "cases")
    cases = [c for c in K.case_list() if (not only or c["name"] in only) and (dump / "cases" / c["name"]).is_dir()]
    rec: dict[str, Any] = {"cases": {}, "reference": [], "context_reference": []}
    for c in cases:
        r = compare_rows(dump / "cases" / c["name"], c)
        meta = json.loads((dump / "cases" / c["name"] / "meta.json").read_text())
        r["again"] = all(v.get("again", True) for v in meta.values() if isinstance(v, dict) and "again" in v)
        rec["cases"][c["name"]] = r
        print(f"[capture] {c['name']} " + json.dumps({k: r[k] for k in ("calls", "refuted", "alternative_rows", "again")}),
              flush=True)
    jobs = [(c["name"], ri, call, i) for c in cases for ri, r in enumerate(K.operands(c)["reqs"])
            for call, _, _ in _calls(c, r) for i in sample_rows(r["n"])]
    tokens = [(c["name"], c["seqlens"][0] - 1) for c in cases if any(c["ctx"]) and c["ctx"][0] + c["seqlens"][0] <= CONTEXT_REF_KEYS]
    with ProcessPoolExecutor(max_workers=max(1, min(16, (os.cpu_count() or 2) - 1)), mp_context=multiprocessing.get_context("spawn")) as ex:
        rec["reference"] = list(ex.map(reference_row, jobs))
        rec["context_reference"] = list(ex.map(reference_token, tokens))
    return rec


def verdict(rec: dict[str, Any]) -> dict[str, Any]:
    cases = rec["compare"]["cases"].values()
    words = sum(t["words"] for c in cases for t in c["calls"].values())
    mismatch = sum(t["mismatch"] for c in cases for t in c["calls"].values())
    refs = rec["compare"]["reference"] + rec["compare"]["context_reference"]
    loaded = rec.get("dump", {}).get("dump", {})
    cubins = all(any(n in k and isinstance(v, dict) and v.get("loaded") for k, v in loaded.items()) for n in CUBINS)
    checks = {"words": words > 0 and mismatch == 0,
              "reference": bool(refs) and all(r["mismatch"] == 0 for r in refs),
              "refuted": all(sum(c["refuted"] for n, c in rec["compare"]["cases"].items() if n.startswith(p)) > 0
                             for p in ("dense", "masked")),
              "again": all(c["again"] for c in cases),
              "cubins": cubins or "dump" not in rec,
              "route": rec.get("route", {}).get("ok", "route" not in rec) is True}
    return {"words": words, "mismatch": mismatch, "reference_rows": len(rec["compare"]["reference"]),
            "reference_words": sum(r["words"] for r in refs), "checks": checks, "ok": all(checks.values())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--dump", default=None, help="compare this kept dump; no GPU")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {"schema": SCHEMA}
    if a.dump:
        dump = Path(a.dump)
    else:
        from tests.properties import glm53_b300_prefill_dump_gpu as DG

        dump = outdir / "dump"
        rec["dump"] = DG.run(dump, a.scratch, a.only)
        rec["route"] = route(K.case_list())
        rec["lse_sass"] = lse_sass(outdir)
        print(f"[capture] route {json.dumps(rec['route'])}\n[capture] lse_sass {json.dumps(rec['lse_sass'])}", flush=True)
    rec["compare"] = compare(dump, a.only, outdir)
    rec["verdict"] = verdict(rec)
    rec = seal(json.loads(json.dumps(rec, default=str)), rec["verdict"]["ok"])
    (outdir / RECORD).write_text(json.dumps(rec, indent=1) + "\n")
    print(f"[capture] verdict {json.dumps(rec['verdict'])}")
    print(f"GLM53-PREFILL {'GO' if rec['ok'] else 'NO-GO'} {rec['digest']}", flush=True)
    return 0 if rec["verdict"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

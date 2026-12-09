"""GLM-5.3's prefill attention on a cc 10.x card as vLLM d9105ea80 calls it, over `glm53_b300_prefill_cases`'s shapes: per case the
output words (and lse words) of each kernel call, each call run twice, the cubins and CuTe DSL compiles each call loads, and the
operands' digests (the operands are the cases module's, drawn on the CPU).

  dense    `TrtllmRaggedPrefillBackend`'s calls of `trtllm_ragged_attention_deepseek`: `run_prefill_new_tokens` (causal, the lse
           when the step has context) and, with context, `run_prefill_context_chunk` (one chunk, not causal) and `merge_attn_states`
           (`MLACommonImpl.forward_mha`).
  masked   `SparseMLACommonImpl.forward_mha`'s FA4 masked MHA: without context one causal `_run_masked_mha`; with context the global
           mask (`_try_build_global_mask`), the suffix's causal call at the context's key starts, the context's call (one chunk, not
           causal, `_compute_context_mha`) and `merge_attn_states`.

    $PY tests/properties/glm53_b300_prefill_dump_gpu.py --out DIR [--scratch DIR] [--only NAME ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from tests.properties import glm53_b300_attn_probe_gpu as PR
from tests.properties import glm53_b300_prefill_cases as K


def _t(words: np.ndarray):
    import torch

    return torch.from_numpy(np.ascontiguousarray(words).view(np.int16)).cuda().view(torch.bfloat16)


def _words(x) -> np.ndarray:
    import torch

    if x.dtype == torch.bfloat16:
        return x.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    return x.float().contiguous().cpu().numpy().view(np.uint32)


def tensors(c: dict[str, Any]) -> dict[str, Any]:
    """q over the new rows; k, v over the new rows (`new`) and over the context (`ctx`), as vLLM lays them out: k = k_nope ++ k_pe
    contiguous, v the strided view kv[..., 192:] of kv_b_proj's output."""
    import torch

    ops = K.operands(c)
    digest = hashlib.sha256()
    q, kn, vn, kc, vc = [], [], [], [], []
    for r in ops["reqs"]:
        for a in ("q", "kv", "kpe"):
            digest.update(r[a].tobytes())
        kv, kpe = _t(r["kv"]), _t(r["kpe"])
        k = torch.cat((kv[..., :K.NOPE], kpe[:, None, :].expand(-1, K.NH, K.ROPE)), dim=-1)
        q.append(_t(r["q"]))
        ctx = r["ctx"]
        kc.append(k[:ctx])
        vc.append(kv[:ctx])
        kn.append(k[ctx:])
        vn.append(kv[ctx:])
    kvn, kvc = torch.cat(vn), torch.cat(vc)
    return {"q": torch.cat(q), "k_new": torch.cat(kn), "v_new": kvn[..., K.NOPE:], "k_ctx": torch.cat(kc), "v_ctx": kvc[..., K.NOPE:],
            "digest": digest.hexdigest()}


def _cu(lens: list[int]):
    import torch

    return torch.tensor([0, *np.cumsum(lens).tolist()], dtype=torch.int32, device="cuda")


def dense(c: dict[str, Any], t: dict[str, Any]) -> dict[str, Any]:
    import torch
    from flashinfer.prefill import trtllm_ragged_attention_deepseek
    from vllm import envs
    from vllm.v1.attention.backends.utils import log2_lse_to_ln
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    ws = torch.zeros(envs.VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE, dtype=torch.uint8, device="cuda")
    has_ctx = any(c["ctx"])
    qsl, n = _cu(c["seqlens"]), max(c["seqlens"])

    def new():
        return trtllm_ragged_attention_deepseek(
            query=t["q"], key=t["k_new"], value=t["v_new"], workspace_buffer=ws, seq_lens=qsl[1:] - qsl[:-1], max_q_len=n,
            max_kv_len=n, bmm1_scale=K.SCALE, bmm2_scale=1.0, o_sf_scale=1.0, batch_size=len(c["seqlens"]), window_left=-1,
            cum_seq_lens_q=qsl, cum_seq_lens_kv=qsl, enable_pdl=False, is_causal=True, return_lse=has_ctx,
            out=torch.empty(t["q"].shape[0], K.NH, K.DV, device="cuda", dtype=torch.bfloat16))

    def ctx():
        csl = _cu(c["ctx"])
        return trtllm_ragged_attention_deepseek(
            query=t["q"], key=t["k_ctx"], value=t["v_ctx"], workspace_buffer=ws, seq_lens=csl[1:] - csl[:-1], max_q_len=n,
            max_kv_len=max(c["ctx"]), bmm1_scale=K.SCALE, bmm2_scale=1.0, o_sf_scale=1.0, batch_size=len(c["seqlens"]),
            window_left=-1, cum_seq_lens_q=qsl, cum_seq_lens_kv=csl, enable_pdl=False, is_causal=False, return_lse=True,
            out=torch.empty(t["q"].shape[0], K.NH, K.DV, device="cuda", dtype=torch.bfloat16))

    res: dict[str, Any] = {}
    first: dict[str, Any] = {}
    calls = [("new", new)] + ([("ctx", ctx)] if has_ctx else [])
    for name, fn in calls:
        before = len(PR.LOADED)
        runs = [fn() for _ in range(2)]
        torch.cuda.synchronize()
        first[name] = runs[0]
        outs = [r if isinstance(r, torch.Tensor) else r[0] for r in runs]
        res[name] = {"out": _words(outs[0]), "again": bool(torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))),
                     "cubins": PR.LOADED[before:]}
        if not isinstance(runs[0], torch.Tensor):
            res[name]["lse_raw"] = _words(runs[0][1])
            res[name]["lse"] = _words(log2_lse_to_ln(runs[0][1].transpose(0, 1)))
            res[name]["again"] &= bool(torch.equal(runs[0][1], runs[1][1]))
    if has_ctx:
        out = torch.empty(t["q"].shape[0], K.NH, K.DV, device="cuda", dtype=torch.bfloat16)
        merge_attn_states(output=out, prefix_output=first["ctx"][0], prefix_lse=log2_lse_to_ln(first["ctx"][1].transpose(0, 1)),
                          suffix_output=first["new"][0], suffix_lse=log2_lse_to_ln(first["new"][1].transpose(0, 1)))
        torch.cuda.synchronize()
        res["merged"] = {"out": _words(out)}
    return res


def masked(c: dict[str, Any], t: dict[str, Any]) -> dict[str, Any]:
    import types

    import torch
    from vllm.model_executor.layers.attention.sparse_mla_attention import GLOBAL_TOPK_MASK_MAX_BYTES, SparseMLACommonImpl
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    impl = types.SimpleNamespace(scale=K.SCALE)
    ws = torch.zeros(GLOBAL_TOPK_MASK_MAX_BYTES // 4, dtype=torch.int32, device="cuda")
    tk = [torch.from_numpy(x).cuda() for x in K.topk(c)]
    q_lens, qsl, n = list(c["seqlens"]), _cu(c["seqlens"]), max(c["seqlens"])
    fa4 = Path(os.environ["CUTE_DSL_DUMP_DIR"])
    res: dict[str, Any] = {}

    def record(name, fn):
        before = set(fa4.rglob("*"))
        runs = [fn() for _ in range(2)]
        torch.cuda.synchronize()
        outs = [r if isinstance(r, torch.Tensor) else r[0] for r in runs]
        res[name] = {"out": _words(outs[0][..., :K.DV]),
                     "again": bool(torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))),
                     "compiles": sorted(str(p.relative_to(fa4)) for p in set(fa4.rglob("*")) - before)}
        if not isinstance(runs[0], torch.Tensor):
            res[name]["lse"] = _words(runs[0][1])
            res[name]["again"] &= bool(torch.equal(runs[0][1], runs[1][1]))
        return runs[0]

    if not any(c["ctx"]):
        record("new", lambda: SparseMLACommonImpl._run_masked_mha(impl, t["q"], t["k_new"], t["v_new"], qsl, qsl, n, n, tk, q_lens,
                                                                  causal=True, topk_mask_workspace=ws))
        return res
    seq = max(a + b for a, b in zip(c["ctx"], c["seqlens"]))
    dense_mask = SparseMLACommonImpl._try_build_global_mask(tk, q_lens, n, seq, ws)
    res["global_mask"] = dense_mask is not None
    assert dense_mask is not None, "the global mask fits at every served context case"
    ctx_lens = torch.tensor(c["ctx"], dtype=torch.int32, device="cuda")
    starts = torch.zeros(len(q_lens), dtype=torch.int32, device="cuda")
    suf = record("new", lambda: SparseMLACommonImpl._run_masked_mha(
        impl, t["q"], t["k_new"], t["v_new"], qsl, qsl, n, n, tk, q_lens, causal=True, return_softmax_lse=True,
        dense_mask=dense_mask, key_starts=ctx_lens, topk_mask_workspace=ws))
    pre = record("ctx", lambda: SparseMLACommonImpl._run_masked_mha(
        impl, t["q"], t["k_ctx"], t["v_ctx"], qsl, _cu(c["ctx"]), n, max(c["ctx"]), tk, q_lens, causal=False,
        return_softmax_lse=True, dense_mask=dense_mask, key_starts=starts, topk_mask_workspace=ws))
    out = torch.empty(t["q"].shape[0], K.NH, K.DV, device="cuda", dtype=torch.bfloat16)
    merge_attn_states(output=out, prefix_output=pre[0][..., :K.DV], prefix_lse=pre[1], suffix_output=suf[0][..., :K.DV],
                      suffix_lse=suf[1])
    torch.cuda.synchronize()
    res["merged"] = {"out": _words(out)}
    return res


def run(outdir: Path, scratch: str | None = None, only: list[str] | None = None) -> dict[str, Any]:
    """Every case of `glm53_b300_prefill_cases` (or those ``only`` names) into ``outdir``: ``cases/<name>/``, ``fa4/``, ``cubins/``
    and ``dump.json``, the record it returns."""
    outdir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=scratch))
    os.environ.setdefault("TRITON_CACHE_DIR", str(work / "triton"))
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(work))
    (outdir / "fa4").mkdir(exist_ok=True)
    os.environ.update(CUTE_DSL_KEEP_PTX="1", CUTE_DSL_KEEP_CUBIN="1", CUTE_DSL_DUMP_DIR=str(outdir / "fa4"))
    rec: dict[str, Any] = {}
    PR.step(rec, "versions", PR.versions)
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        PR.step(rec, "selection", PR.selection)
        PR.hook_cubins()
        for c in K.case_list():
            if only and c["name"] not in only:
                continue

            def one(c=c):
                t0 = time.monotonic()
                t = tensors(c)
                res = (dense if c["path"] == "dense" else masked)(c, t)
                d = outdir / "cases" / c["name"]
                d.mkdir(parents=True, exist_ok=True)
                meta: dict[str, Any] = {"case": c, "digest": t["digest"], "seconds": round(time.monotonic() - t0, 2)}
                for call, r in res.items():
                    if not isinstance(r, dict):
                        meta[call] = r
                        continue
                    for key, val in r.items():
                        if isinstance(val, np.ndarray):
                            np.save(d / f"{call}_{key}.npy", val)
                        else:
                            meta.setdefault(call, {})[key] = val
                (d / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
                return {k: v for k, v in meta.items() if k != "case"}

            PR.step(rec, c["name"], one)
        PR.step(rec, "dump", lambda: PR.dump(outdir))
    (outdir / "dump.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    run(Path(a.out), a.scratch, a.only)
    return 0


if __name__ == "__main__":
    sys.exit(main())

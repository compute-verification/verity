"""GLM-5.3's sparse decode on a cc 10.x card with the served FP8 KV cache (`--kv-cache-dtype fp8`), as vLLM d9105ea80's
`FLASHINFER_MLA_SPARSE` `forward_mqa` calls it: q quantized by `scaled_fp8_quant` at the layer's q_scale (the decode's
`_DecodeConcatQuantFP8`, static per tensor), the cache written by `concat_and_cache_mla` at its k_scale, and
`trtllm_batch_decode_with_kv_cache_mla` with bmm1_scale = scale * q_scale * k_scale and bmm2_scale = k_scale.  Per
(q_scale, k_scale) in SCALES and batch in BATCHES, each row a fixed set of distinct cache rows of a valid count from VALID (no top-k
read), the launch run twice; the bf16 operands are generated on the CPU and kept with the e4m3 bytes and the output words in
<out>/fp8_decode.npz, the cubins each launch loads in <out>/fp8_decode.json.

    $PY tests/properties/glm53_b300_fp8_decode_dump_gpu.py --out DIR [--scratch DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from tests.properties import glm53_b300_attn_probe_gpu as PR

NH, DV, DR, NOPE, TOPK, BLOCK = 8, 512, 64, 192, 2048, 64
SCALE = (NOPE + DR) ** -0.5
ROWS = 4096
#: one batch size per CTA bound `sparse_mla_trtllm.ctas_kv` gives on 148 SMs (8 to 1), and the decode's CUDA graphs (MTP's six
#: tokens a request: 6, 12, 18 and 24 rows)
BATCHES = (1, 4, 6, 12, 18, 19, 24, 26, 32, 38, 74, 128)
VALID = (2048, 1, 77, 128, 129, 300, 1100, 2047, 640, 1000, 256, 2000, 1500, 64, 65, 1800)
#: (q_scale, k_scale): the checkpoint's absent scales (vLLM's 1.0), and a pair that exercises both scales
SCALES = ((1.0, 1.0), (0.625, 1.75))


def operands(seed: int = 20261209) -> dict[str, np.ndarray]:
    """The bf16 cache rows (kv_c ++ k_pe) and, per batch, the rows' indices and q, as bf16 words; row magnitudes vary over e4m3's
    range, its subnormals included."""
    rng = np.random.default_rng(seed)

    def bf16(x: np.ndarray) -> np.ndarray:
        b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)

    mag = np.exp(rng.normal(0.0, 1.2, (ROWS, 1)))
    out: dict[str, np.ndarray] = {"rows": bf16(rng.standard_normal((ROWS, DV + DR)) * mag)}
    v = 0
    for B in BATCHES:
        n = [VALID[(v + i) % len(VALID)] for i in range(B)]
        v += B
        idx = np.full((B, TOPK), -1, dtype=np.int32)
        for i, k in enumerate(n):
            idx[i, :k] = rng.choice(ROWS, k, replace=False)
        out[f"b{B}_idx"] = idx
        out[f"b{B}_q"] = bf16(rng.standard_normal((B, NH, DV + DR)) * np.exp(rng.normal(0.0, 0.8, (B, NH, 1))))
    return out


def run(outdir: Path) -> dict[str, Any]:
    import torch
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla
    from vllm import _custom_ops as ops
    from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as FIS

    def dev(w: np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(w).view(np.int16)).cuda().view(torch.bfloat16)

    a = operands()
    keep: dict[str, np.ndarray] = {k: v for k, v in a.items()}
    rec: dict[str, Any] = {"launches": []}
    PR.hook_cubins()
    ws = FIS._get_workspace_buffer(torch.device("cuda"))
    rows = dev(a["rows"])
    nblk = ROWS // BLOCK
    for si, (qs, ks) in enumerate(SCALES):
        k_scale = torch.tensor([ks], dtype=torch.float32, device="cuda")
        q_scale = torch.tensor([qs], dtype=torch.float32, device="cuda")
        cache = torch.zeros(nblk, BLOCK, DV + DR, dtype=torch.uint8, device="cuda")
        ops.concat_and_cache_mla(rows[:, :DV].contiguous(), rows[:, DV:].contiguous(), cache,
                                 torch.arange(ROWS, dtype=torch.int64, device="cuda"), "fp8", k_scale)
        cache8 = cache.view(torch.float8_e4m3fn)
        keep[f"s{si}_cache"] = cache.reshape(ROWS, DV + DR).cpu().numpy()
        bmm1, bmm2 = SCALE * float(qs) * float(ks), 1.0 * float(ks)
        for B in BATCHES:
            q16 = dev(a[f"b{B}_q"])
            q8, _ = ops.scaled_fp8_quant(q16.reshape(B, -1), q_scale)
            q8 = q8.view(B, NH, DV + DR)
            idx = torch.from_numpy(a[f"b{B}_idx"]).cuda()
            n = (idx >= 0).sum(dim=1).to(torch.int32)
            before = len(PR.LOADED)

            def call():
                return trtllm_batch_decode_with_kv_cache_mla(
                    query=q8.unsqueeze(1), kv_cache=cache8.unsqueeze(1), workspace_buffer=ws, qk_nope_head_dim=NOPE,
                    kv_lora_rank=DV, qk_rope_head_dim=DR, block_tables=idx.unsqueeze(1), seq_lens=n, max_seq_len=TOPK,
                    bmm1_scale=bmm1, bmm2_scale=bmm2, sparse_mla_top_k=TOPK, return_lse=False)

            o1, o2 = call(), call()
            torch.cuda.synchronize()
            keep[f"s{si}_b{B}_q8"] = q8.view(torch.uint8).cpu().numpy()
            keep[f"s{si}_b{B}_out"] = o1.reshape(B, NH, DV).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
            rec["launches"].append({"scales": [qs, ks], "bmm1_scale": bmm1, "bmm2_scale": bmm2, "batch": B,
                                    "valid": n.cpu().tolist(), "cubins": PR.LOADED[before:],
                                    "deterministic": bool(torch.equal(o1.view(torch.int16), o2.view(torch.int16))),
                                    "dtype": str(o1.dtype)})
            print(f"[fp8-decode] s{si} b{B} {json.dumps(rec['launches'][-1])[:400]}", flush=True)
    np.savez_compressed(outdir / "fp8_decode.npz", **keep)
    rec["versions"] = PR.versions()
    rec["cubins_dump"] = PR.dump(outdir)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default=None)
    a = ap.parse_args()
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=a.scratch))
    os.environ.setdefault("TRITON_CACHE_DIR", str(work / "triton"))
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(work))
    os.environ.setdefault("CUTE_DSL_DUMP_DIR", str(outdir / "fa4"))
    (outdir / "fa4").mkdir(exist_ok=True)
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        rec = run(outdir)
    (outdir / "fp8_decode.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    ok = all(r["deterministic"] for r in rec["launches"])
    print(f"GLM53-FP8-DECODE {'DUMPED' if ok else 'NONDETERMINISTIC'} {len(rec['launches'])} launches", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

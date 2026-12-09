"""GLM-5.3's attention route on a cc 10.x card at vLLM's defaults: the backends vLLM selects (decode, dense prefill, masked
prefill), the library versions, one call of each kernel at the served shapes (the decode with a bf16 and an FP8 cache), the
cubins each call loads, and their SASS. `--cpu` only fetches the decode cubins of every dtype, with no GPU.

    $PY tests/properties/glm53_b300_attn_probe_gpu.py --out DIR [--scratch DIR] [--cpu]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

NH, DV, DR, NOPE, VH, TOPK, BLOCK = 8, 512, 64, 192, 256, 2048, 64
SCALE = (NOPE + DR) ** -0.5
#: what a probe step records as its result rather than raises
FAILURES = (ImportError, AttributeError, OSError, RuntimeError, ValueError, TypeError, KeyError, AssertionError, NotImplementedError)


def _err(e: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(e), e)).strip()[-800:] + " | " + traceback.format_exc(limit=-4)[-1500:]


def step(rec: dict, name: str, fn):
    try:
        rec[name] = fn()
    except FAILURES as e:
        rec[name] = {"error": _err(e)}
    print(f"[probe] {name} {json.dumps(rec[name], default=str)[:3000]}", flush=True)


def versions() -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {"torch": torch.__version__, "cap": list(torch.cuda.get_device_capability()),
                           "sms": torch.cuda.get_device_properties(0).multi_processor_count,
                           "device": torch.cuda.get_device_name(0)}
    for m in ("vllm", "flashinfer", "flashinfer_cubin", "flashinfer_jit_cache", "vllm.vllm_flash_attn", "flash_attn",
              "cutlass", "quack", "tokenspeed_mla", "deep_gemm", "vllm.third_party.flashmla"):
        try:
            mod = importlib.import_module(m)
            out[m] = {"file": getattr(mod, "__file__", None), "version": getattr(mod, "__version__", None)}
        except FAILURES as e:
            out[m] = repr(e)[:300]
    pl = subprocess.run([sys.executable, "-m", "pip", "list"], capture_output=True, text=True).stdout
    out["pip"] = [ln for ln in pl.splitlines() if any(k in ln.lower() for k in ("flash", "cutlass", "vllm", "torch", "triton",
                                                                              "deep", "tokenspeed", "quack", "tvm", "nvidia-cuda"))]
    try:
        from flashinfer.jit import env as fenv

        out["flashinfer_cubin_dir"] = str(fenv.FLASHINFER_CUBIN_DIR)
    except FAILURES as e:
        out["flashinfer_cubin_dir"] = repr(e)[:300]
    return out


def selection() -> dict[str, Any]:
    import torch
    from vllm.model_executor.layers.attention.sparse_mla_attention import _is_masked_mha_available
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
    from vllm.v1.attention.backends.mla.prefill.base import MLADimensions
    from vllm.v1.attention.backends.mla.prefill.selector import MLAPrefillSelectorConfig, _auto_select_mla_prefill_backend
    from vllm.v1.attention.selector import AttentionSelectorConfig

    cap = current_platform.get_device_capability()
    out: dict[str, Any] = {"cap": str(cap)}
    for kv in ("auto", "fp8", "fp8_ds_mla"):
        for heads in (8, 16):
            cfg = AttentionSelectorConfig(head_size=DV + DR, dtype=torch.bfloat16, kv_cache_dtype=kv, block_size=BLOCK, use_mla=True,
                                          use_sparse=True)
            valid, invalid = current_platform.get_valid_backends(cap, cfg, num_heads=heads)
            out[f"decode kv={kv} heads={heads}"] = {"valid": [c.backend.name for c in sorted(valid, key=lambda c: c.priority)],
                                                   "invalid": {b.name: r for b, r in invalid.items()}}
    dims = MLADimensions(qk_nope_head_dim=NOPE, qk_rope_head_dim=DR, v_head_dim=VH)
    pre = _auto_select_mla_prefill_backend(cap, MLAPrefillSelectorConfig(dtype=torch.bfloat16, mla_dimensions=dims))
    out["prefill_backend"] = pre.get_name()
    try:
        from vllm.vllm_flash_attn.flash_attn_interface import fa_version_unsupported_reason, is_fa_version_supported

        out["fa"] = {v: [bool(is_fa_version_supported(v)), fa_version_unsupported_reason(v)] for v in (2, 3, 4)}
    except FAILURES as e:
        out["fa"] = _err(e)
    out["fa_version_default"] = get_flash_attn_version()
    out["fa_version_256_256"] = get_flash_attn_version(head_size=NOPE + DR, head_size_v=VH)
    out["masked_mha_available"] = {kv: bool(_is_masked_mha_available(64, DV, NOPE, DR, VH, kv)) for kv in ("auto", "fp8")}
    return out


LOADED: list[str] = []


def hook_cubins() -> None:
    from flashinfer.jit import cubin_loader as CL

    orig = CL.get_artifact

    def logged(name, sha256, *a, **k):
        LOADED.append(name)
        return orig(name, sha256, *a, **k)

    CL.get_artifact = logged
    CL.get_cubin = logged


def run_decode(batch: int, valid: list[int], fp8: bool = False) -> dict[str, Any]:
    import torch
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla

    gen = torch.Generator(device="cuda").manual_seed(5)
    nblocks = 64
    dt = torch.float8_e4m3fn if fp8 else torch.bfloat16
    cache = torch.randn(nblocks, BLOCK, DV + DR, generator=gen, device="cuda").to(dt)
    q = torch.randn(batch, NH, DV + DR, generator=gen, device="cuda").to(dt)
    idx = torch.full((batch, TOPK), -1, dtype=torch.int32, device="cuda")
    for b, n in enumerate(valid):
        idx[b, :n] = torch.randperm(nblocks * BLOCK, generator=gen, device="cuda")[:n].to(torch.int32)
    seq = torch.tensor(valid, dtype=torch.int32, device="cuda")
    ws = torch.zeros(512 * 1024 * 1024, dtype=torch.int8, device="cuda")
    before = len(LOADED)
    o = trtllm_batch_decode_with_kv_cache_mla(query=q.unsqueeze(1), kv_cache=cache.unsqueeze(1), workspace_buffer=ws,
                                              qk_nope_head_dim=NOPE, kv_lora_rank=DV, qk_rope_head_dim=DR,
                                              block_tables=idx.unsqueeze(1), seq_lens=seq, max_seq_len=TOPK, bmm1_scale=SCALE,
                                              bmm2_scale=1.0, sparse_mla_top_k=TOPK, return_lse=False)
    torch.cuda.synchronize()
    return {"batch": batch, "valid": valid, "out_shape": list(o.shape), "dtype": str(o.dtype), "cubins": LOADED[before:],
            "finite": bool(torch.isfinite(o.float()).all().item())}


def run_ragged(T: int) -> dict[str, Any]:
    import torch
    from flashinfer.prefill import trtllm_ragged_attention_deepseek

    gen = torch.Generator(device="cuda").manual_seed(6)
    q = torch.randn(T, NH, NOPE + DR, generator=gen, device="cuda").to(torch.bfloat16)
    k = torch.randn(T, NH, NOPE + DR, generator=gen, device="cuda").to(torch.bfloat16)
    v = torch.randn(T, NH, VH, generator=gen, device="cuda").to(torch.bfloat16)
    cu = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    ws = torch.zeros(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    before = len(LOADED)
    o = trtllm_ragged_attention_deepseek(query=q, key=k, value=v, workspace_buffer=ws, seq_lens=cu[1:] - cu[:-1], max_q_len=T,
                                         max_kv_len=T, bmm1_scale=SCALE, bmm2_scale=1.0, o_sf_scale=1.0, batch_size=1, window_left=-1,
                                         cum_seq_lens_q=cu, cum_seq_lens_kv=cu, enable_pdl=False, is_causal=True, return_lse=False)
    torch.cuda.synchronize()
    return {"T": T, "out_shape": list(o.shape), "cubins": LOADED[before:], "finite": bool(torch.isfinite(o.float()).all().item())}


def run_masked(T: int) -> dict[str, Any]:
    """FA4's masked MHA as `SparseMLACommonImpl._run_masked_mha` calls it for a pure prefill of T tokens, each token's top-k
    a fixed random set of at most TOPK earlier tokens."""
    import types

    import torch
    from vllm.model_executor.layers.attention.sparse_mla_attention import GLOBAL_TOPK_MASK_MAX_BYTES, SparseMLACommonImpl

    gen = torch.Generator(device="cuda").manual_seed(7)
    q = torch.randn(T, NH, NOPE + DR, generator=gen, device="cuda").to(torch.bfloat16)
    k = torch.randn(T, NH, NOPE + DR, generator=gen, device="cuda").to(torch.bfloat16)
    v = torch.randn(T, NH, VH, generator=gen, device="cuda").to(torch.bfloat16)
    s = torch.rand(T, T, generator=gen, device="cuda").masked_fill(torch.ones(T, T, device="cuda", dtype=torch.bool).triu(1), -1.0)
    val, idx = s.topk(min(TOPK, T), dim=1)
    idx = torch.where(val >= 0, idx, -1).to(torch.int32)
    cu = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    ws = torch.zeros(GLOBAL_TOPK_MASK_MAX_BYTES // 4, dtype=torch.int32, device="cuda")
    o = SparseMLACommonImpl._run_masked_mha(types.SimpleNamespace(scale=SCALE), q, k, v, cu, cu, T, T, [idx], [T], causal=True,
                                            topk_mask_workspace=ws)
    torch.cuda.synchronize()
    return {"T": T, "out_shape": list(o.shape), "finite": bool(torch.isfinite(o.float()).all().item())}


def fetch(outdir: Path) -> dict[str, Any]:
    """Without a GPU: the trtllm-gen FMHA pin's meta-info header and every MLA sparse decode cubin of it (each dtype), with
    their SASS, and the checkpoint's attention scale tensors."""
    import re

    from flashinfer.artifacts import ArtifactPath, get_checksums
    from flashinfer.jit.cubin_loader import get_artifact

    cs = get_checksums([ArtifactPath.TRTLLM_GEN_FMHA])
    (outdir / "fmha_names.txt").write_text("\n".join(sorted(cs)) + "\n")
    rec: dict[str, Any] = {}
    tool = shutil.which("cuobjdump")
    dest = outdir / "cubins"
    dest.mkdir(parents=True, exist_ok=True)
    for k in sorted(cs):
        if k.endswith("include/flashInferMetaInfo.h"):
            (outdir / "flashInferMetaInfo.h").write_bytes(get_artifact(k, cs[k]))
        elif k.endswith(".cubin") and "HQk576HV512" in k and "Sparse" in k:
            tgt = dest / Path(k).name
            tgt.write_bytes(get_artifact(k, cs[k]))
            r = subprocess.run([tool, "-sass", str(tgt)], capture_output=True, text=True) if tool else None
            if r is not None:
                tgt.with_suffix(".sass").write_text(r.stdout + r.stderr)
            rec[tgt.name] = {"sha256": hashlib.sha256(tgt.read_bytes()).hexdigest(),
                             "sass_lines": None if r is None else r.stdout.count("\n")}
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    for idx in hub.glob("models--zai-org--GLM-5.3/snapshots/*/model.safetensors.index.json"):
        names = [k for k in json.loads(idx.read_text())["weight_map"] if re.search(r"(q|k|v|kv|prob)_scale$", k)]
        cfg = json.loads((idx.parent / "config.json").read_text())
        rec["checkpoint"] = {"index": str(idx), "scale_tensors": len(names), "first": sorted(names)[:12],
                             "quantization_config": cfg.get("quantization_config")}
    return rec


def dump(outdir: Path) -> dict[str, Any]:
    import flashinfer
    from flashinfer.jit import env as fenv

    tool = shutil.which("cuobjdump")
    dest = outdir / "cubins"
    dest.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {"cuobjdump": tool}
    cubin_dir = Path(fenv.FLASHINFER_CUBIN_DIR)
    names = set(LOADED) | {str(p.relative_to(cubin_dir)) for p in cubin_dir.rglob("*.cubin")
                           if ("HQk576HV512" in p.name and "Sparse" in p.name) or ("HQk256HV256" in p.name and "Ragged" in p.name)}
    for name in sorted(names):
        src = cubin_dir / name
        if not src.exists() or not name.endswith(".cubin"):
            rec[name] = "not a local cubin"
            continue
        tgt = dest / Path(name).name
        shutil.copy(src, tgt)
        r = subprocess.run([tool, "-sass", str(tgt)], capture_output=True, text=True) if tool else None
        if r is not None:
            tgt.with_suffix(".sass").write_text(r.stdout + r.stderr)
        rec[name] = {"bytes": src.stat().st_size, "sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "loaded": name in LOADED,
                     "sass_lines": None if r is None else r.stdout.count("\n")}
    srcs = outdir / "src"
    for pkg, sub in ((flashinfer, "data/include/flashinfer/trtllm/fmha"), (None, "vllm/vllm_flash_attn/cute")):
        try:
            if pkg is None:
                import vllm.vllm_flash_attn.cute as fc

                root = Path(fc.__file__).parent
            else:
                root = Path(pkg.__file__).parent / sub
            if root.exists():
                shutil.copytree(root, srcs / sub.replace("/", "_"), dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("*.so", "*.cubin", "__pycache__"))
                rec[f"src {sub}"] = str(root)
        except FAILURES as e:
            rec[f"src {sub}"] = _err(e)
    csrc = Path(flashinfer.__file__).parent / "data" / "csrc"
    for f in csrc.rglob("*fmha*"):
        if f.is_file():
            (srcs / "csrc").mkdir(parents=True, exist_ok=True)
            shutil.copy(f, srcs / "csrc" / f.name)
    fa4 = Path(os.environ["CUTE_DSL_DUMP_DIR"])
    for f in sorted(fa4.rglob("*.cubin")):
        r = subprocess.run([tool, "-sass", str(f)], capture_output=True, text=True) if tool else None
        if r is not None:
            f.with_suffix(".sass").write_text(r.stdout + r.stderr)
    rec["fa4_dump"] = sorted(str(p.relative_to(fa4)) for p in fa4.rglob("*") if p.is_file())[:200]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--cpu", action="store_true", help="only `fetch`: the cubins and their SASS, without a GPU")
    a = ap.parse_args()
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=a.scratch))
    os.environ.setdefault("TRITON_CACHE_DIR", str(work / "triton"))
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(work))
    if a.cpu:
        rec = {}
        step(rec, "fetch", lambda: fetch(outdir))
        (outdir / "probe.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
        shutil.rmtree(work, ignore_errors=True)
        return 0
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    (outdir / "fa4").mkdir(exist_ok=True)
    os.environ.update(CUTE_DSL_KEEP_PTX="1", CUTE_DSL_KEEP_CUBIN="1", CUTE_DSL_DUMP_DIR=str(outdir / "fa4"))
    rec: dict[str, Any] = {}
    step(rec, "versions", versions)
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        step(rec, "selection", selection)
        step(rec, "hook", lambda: hook_cubins() or True)
        for b, valid in ((1, [2048]), (1, [77]), (4, [2048, 1, 300, 2047]), (32, [2048] * 32), (128, [2048] * 128)):
            step(rec, f"decode_b{b}_{valid[0]}", lambda b=b, valid=valid: run_decode(b, valid))
            step(rec, f"decode_fp8_b{b}_{valid[0]}", lambda b=b, valid=valid: run_decode(b, valid, fp8=True))
        for T in (256, 2048):
            step(rec, f"ragged_T{T}", lambda T=T: run_ragged(T))
        for T in (3000, 4096):
            step(rec, f"masked_T{T}", lambda T=T: run_masked(T))
        step(rec, "dump", lambda: dump(outdir))
    (outdir / "probe.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

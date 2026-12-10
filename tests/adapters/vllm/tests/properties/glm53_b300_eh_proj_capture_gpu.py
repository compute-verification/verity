"""GLM-5.3's MTP draft layer's eh_proj on a B300 (cc 10.3): the route vLLM d9105ea80 takes at K 12288, N 6144 for each token count,
the CuTe skinny GEMM's words against `ll_bf16.SkinnyGemm_v1` and its SASS, cuBLAS's from 4 tokens on, and which of the GLM
low-latency plan's projections the FP8 checkpoint swaps.

At the pin `DeepSeekMultiTokenPredictorLayer` (models/deepseek_v32/nvidia/mtp.py) plans eh_proj with `build_glm52_plan` (line 70),
which plans only on cc 10.3 with a bf16 model (glm52_low_latency_gemm.py:143-155), and its forward runs `run_glm52_plan` and, when
that returns None, the plain ``nn.Linear`` (lines 132-134).  `GLM52_EH_PROJECTION` plans the skinny GEMM at 1, 2 and 3 tokens and
nothing from 4 on, so cuBLAS takes those.  `enable_glm52_low_latency_gemm` (the draft model's and the target's, mtp.py:272,
model.py:426) swaps a linear's method only where it is `UnquantizedLinearMethod` at a planned shape: (2624, 6144) qkv_a or
(2048, 2048) q_b.

One GPU process writes `<out>/glm53_b300_eh_proj_capture.json`, the property record `glm53_b300_eh_proj_capture`
(`records.property_record`), every launch's x and output words under `<out>/words/` (W is `weights()`, rebuilt from its seed),
and the skinny kernels' SASS under `<out>/sass/`:

  gate     `fa2_target_capture_gpu.gate`: driver, cc 10.3, 148 SMs; nothing else runs when it fails (exit 3).
  switch   vLLM's served cuBLAS configuration, read back before the first GEMM and after the last (`BG.switch`, `configuration`).
  plan     `build_glm52_plan` on the bf16 eh_proj weight: the cute config at each planned token count, and nothing at 4.
  skinny   at 1, 2 and 3 tokens, each of SKINNY_LAUNCHES twice, through the draft layer's two calls with the skinny GEMM tapped
           (the config it ran, whether it compiled then): the route `cute`, the two launches' words equal, and every word against
           `bf16_gemm_check.skinny_rows` at the plan's config with FMA 1, beside the hypotheses it must refute (FMA 0, the plan's
           other config, cuBLAS's serial chain `linear_rows`), each one's missed words counted.  The `tiny` rows' products
           reach f32's subnormal range, and the `fmaprobe` rows against `FMA_PROBE`'s W rows give FFMA, FMUL then FADD, and
           FTZ each its own word.
  cublas   at every M of CUBLAS_M, `acquire.served.probe_routes` (the route the served Build's probe reads from crafted rows);
           at each M of CUBLAS_WORDS the draft layer's call too (route `cublas`, run_glm52_plan None), rows 0 and M - 1 of
           its words against that route's twin `cublas_route_rows` and against `linear_rows`.
  sass     in its own process (`--sass-run`), the skinny GEMM compiled at each planned config with CuTe DSL keeping its cubin,
           and `cuobjdump -sass` of each: opcode counts (FFMA, FHFMA, FMUL, FADD, F2FP, SHFL, tensor-core ops).  On sm_103a
           ptxas folds the chain's bf16 widening into FHFMA.BF16 (bf16 halves times bf16 halves plus an f32 accumulator, one
           rounding), the same function as FFMA on the widened words.
  swap     `enable_glm52_low_latency_gemm` over linears at the planned shapes and the draft's (layer 78) and target's (layer 0)
           prefixes, under the checkpoint's FP8 config (`GLM53.config.json`'s quantization_config) and with none: each one's
           method after it.

GO = the gate, both read-backs, the plan, every skinny launch on `cute` at its config with 0 missed words and each refuted
hypothesis missing some, every cuBLAS M probed to one route with its compared words exact, the SASS's products all fused (FFMA
or FHFMA, no FMUL) with no FTZ form or tensor-core op, and under FP8 no qkv_a or q_b swapped (and each swapped with none).

    cd tests/adapters/vllm; PYTHONPATH=$PWD:$TREE/adapters/vllm:$TREE
    $PY tests/properties/glm53_b300_eh_proj_capture_gpu.py --out DIR --scratch /tmp
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from tests.properties import fa2_target_capture_gpu as C
from tests.properties import fa_tap_exactness_gpu as G
from tests.properties import glm53_bf16_gemm_capture_gpu as BG
from verity_vllm.records.property_record import REGISTRY
from verity_vllm.records.property_record import seal as seal_record

SCHEMA = REGISTRY["glm53_b300_eh_proj_capture"].schema
RECORD = "glm53_b300_eh_proj_capture.json"
K, N = 2 * 6144, 6144
SEED = 5303
#: the plan's (BS, VEC) at each planned token count (`GLM52_EH_PROJECTION`)
PLAN = {1: (256, 4), 2: (64, 8), 3: (64, 8)}
#: each skinny launch's rows, by kind (`x_rows`)
SKINNY_LAUNCHES = (("normal",), ("ones",), ("spread",), ("tiny",), ("fmaprobe",), ("normal", "tiny"), ("ones", "spread"),
                   ("fmaprobe", "normal"), ("normal", "ones", "tiny"), ("spread", "tiny", "normal"), ("normal", "spread", "fmaprobe"))
CUBLAS_M = (*range(4, 65), 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192)
CUBLAS_WORDS = (4, 5, 6, 8, 16, 32, 64, 256, 1024, 8192)
#: the planned shapes `enable_glm52_low_latency_gemm` swaps, (N, K), and the projections they are
SWAP = {"fused_qkv_a_proj": (2624, 6144), "q_b_proj": (2048, 2048)}
SWAP_LAYERS = {"draft": 78, "target": 0}
TENSOR_OPS = ("HMMA", "UTCHMMA", "UTCQMMA", "UTCMMA", "QMMA", "IMMA", "UMMA")
CHECKPOINT_CONFIG = Path(__file__).resolve().parents[5] / "adapters/vllm/verity_vllm/engine/profiles/hf_configs/GLM53.config.json"


def _bf16(v: float) -> int:
    return int(np.float32(v).view(np.uint32) >> 16)


#: against the `fmaprobe` row (every x 2^-126), W rows whose products in one lane's chain are 1.5 2^-133 (or 1.75 2^-132), -2^-149
#: and then the tie 2^-150: one FFMA leaves the sum on a bf16 tie, which rounds up to even (0x0002, 0x0004), while FMUL rounds
#: 2^-150 to +0 first (0x0001, 0x0003), and FTZ leaves +0; at k 0..2 and 264..266, one lane's at either planned config; then
#: the row without the tie and the row in reverse order, whose words the two agree on
FMA_PROBE = (((0, 1.5 * 2 ** -7), (1, -2 ** -23), (2, 2 ** -24)), ((0, 1.75 * 2 ** -6), (1, -2 ** -23), (2, 2 ** -24)),
             ((264, 1.5 * 2 ** -7), (265, -2 ** -23), (266, 2 ** -24)), ((0, 1.5 * 2 ** -7), (1, -2 ** -23)),
             ((0, 2 ** -24), (1, -2 ** -23), (2, 1.5 * 2 ** -7)))


def weights() -> np.ndarray:
    """W (N, K) bf16 words: rows 0..255 `route_probe_rows`' cancelling rows (one +-2^8..2^13 pair among small words), 256..511
    its spread rows, then the FMA_PROBE rows, the rest served-scale normal words (sigma 2^-6), all from SEED."""
    from verity_vllm.definitions.registry import bf16_gemm_check as BC

    rng = np.random.default_rng(SEED)
    (_, spread), (_, cancel) = BC.route_probe_rows(1, K, 256, rng)
    probe = np.zeros((len(FMA_PROBE), K), np.uint16)
    for r, entries in enumerate(FMA_PROBE):
        for k, v in entries:
            probe[r, k] = _bf16(v)
    rest = (rng.standard_normal((N - 512 - len(probe), K), dtype=np.float32) * np.float32(2 ** -6)).view(np.uint32) >> 16
    return np.concatenate([cancel, spread, probe, rest.astype(np.uint16)])


def x_rows(kinds: tuple[str, ...], seed: int) -> np.ndarray:
    """One bf16 row of K per kind: `normal` (sigma 1), `ones`, `fmaprobe` (2^-126, `FMA_PROBE`'s), `spread` (exponents -6 to 6),
    `tiny` (normal words scaled by 2^-104
    to 2^-133, bf16 subnormals among them, so against W's rest most products are below f32's normal range, many below its
    subnormal precision)."""
    rng = np.random.default_rng(seed)
    out = []
    for kind in kinds:
        f = rng.standard_normal(K, dtype=np.float32)
        if kind == "ones":
            f = np.ones(K, np.float32)
        elif kind == "fmaprobe":
            f = np.full(K, 2.0 ** -126, np.float32)
        elif kind == "spread":
            f = f * np.exp2(rng.integers(-6, 7, K)).astype(np.float32)
        elif kind == "tiny":
            f = f * np.exp2(-rng.integers(104, 134, K).astype(np.float64)).astype(np.float32)
        elif kind != "normal":
            raise ValueError(f"row kind {kind!r}")
        out.append((f.view(np.uint32) >> 16).astype(np.uint16))
    return np.stack(out)


def hypotheses(x: np.ndarray, w: np.ndarray, M: int) -> dict[str, np.ndarray]:
    """The words of each hypothesis of the skinny launch at M: the plan's config at FMA 1 (`skinny`), at FMA 0, the other planned
    config, and cuBLAS's serial chain."""
    from verity_vllm.definitions.registry import bf16_gemm_check as BC

    bs, vec = PLAN[M]
    other = next(c for c in set(PLAN.values()) if c != (bs, vec))
    return {"skinny": BC.skinny_rows(x, w, bs, vec, 1), "fma0": BC.skinny_rows(x, w, bs, vec, 0),
            f"bs{other[0]}_vec{other[1]}": BC.skinny_rows(x, w, *other, 1), "linear": BC.linear_rows(x, w)}


# --------------------------------------------------------------------------------------------------------------------------- sass
def sass_summary(text: str) -> dict[str, int]:
    """Opcode counts of a SASS listing: every FFMA, FHFMA, FMUL, FADD, F2FP and SHFL form, and the tensor-core ops."""
    ops = collections.Counter(m.group(1) for m in re.finditer(r"^\s+/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\d\s+)?([A-Z][A-Z0-9_.]*)", text, re.M))
    keep = {k: v for k, v in ops.items() if k.split(".")[0] in ("FFMA", "FHFMA", "FMUL", "FADD", "F2FP", "SHFL", "FMNMX")}
    keep["tensor_core"] = sum(v for k, v in ops.items() if k.split(".")[0] in TENSOR_OPS)
    keep["instructions"] = sum(ops.values())
    return dict(sorted(keep.items()))


def sass_run(out: Path) -> int:
    """Compile the skinny GEMM at each planned config with CuTe DSL keeping its cubin, then `cuobjdump -sass` each: sass.json."""
    out.mkdir(parents=True, exist_ok=True)
    dump = out / "dump"
    dump.mkdir(exist_ok=True)
    os.environ.update({"CUTE_DSL_KEEP_PTX": "1", "CUTE_DSL_KEEP_CUBIN": "1", "CUTE_DSL_DUMP_DIR": str(dump)})
    import cutlass
    import torch
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
        shape_dynamic_skinny_gemm as S,
    )
    from vllm.models.deepseek_v32.nvidia import glm52_low_latency_gemm as GL

    pkg = Path(cutlass.__file__).resolve().parent
    names = sorted({m for p in pkg.rglob("*.py") for m in re.findall(r"CUTE_DSL_[A-Z_]+", p.read_text(errors="replace"))})
    doc: dict[str, Any] = {"env_names": names, "configs": {}}
    for M, config in GL.GLM52_EH_PROJECTION.cute_configs:
        key = f"M{M}"
        before = {p for p in dump.rglob("*") if p.is_file()}
        S._compile(torch.bfloat16, config, False)
        obj = S._compiled[(torch.bfloat16, config, False)]
        made = sorted(str(p) for p in {p for p in dump.rglob("*") if p.is_file()} - before)
        attrs = {a: type(getattr(obj, a, None)).__name__ for a in dir(obj) if re.search("ptx|cubin|sass", a, re.I)}
        rec: dict[str, Any] = {"config": dataclasses.asdict(config), "files": made, "attrs": attrs}
        cubins = [p for p in made if p.endswith(".cubin")]
        for a in ("__cubin__", "cubin"):
            blob = getattr(obj, a, None)
            if not cubins and isinstance(blob, bytes):
                (out / f"{key}.cubin").write_bytes(blob)
                cubins = [str(out / f"{key}.cubin")]
        if cubins:
            proc = subprocess.run([str(Path(os.environ["CUDA_HOME"]) / "bin" / "cuobjdump"), "-sass", cubins[-1]],
                                  capture_output=True, text=True)
            (out / f"{key}.sass").write_text(proc.stdout + proc.stderr)
            rec.update(cubin=cubins[-1], cuobjdump_rc=proc.returncode, summary=sass_summary(proc.stdout))
        ptx = [p for p in made if p.endswith(".ptx")]
        if ptx:
            t = Path(ptx[-1]).read_text()
            rec["ptx"] = {op: len(re.findall(rf"\b{re.escape(op)}\b", t))
                          for op in ("fma.rn.f32", "fma.rn.ftz.f32", "mul.rn.f32", "add.rn.f32", "add.f32", "mul.f32",
                                     "shfl.sync.bfly.b32", "cvt.rn.bf16.f32", "cvt.rn.bf16x2.f32")}
        doc["configs"][key] = rec
    (out / "sass.json").write_text(json.dumps(doc, indent=1) + "\n")
    return 0


def sass_phase(outdir: Path) -> dict[str, Any]:
    sub = outdir / "sass"
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--sass-run", "--out", str(sub)], capture_output=True,
                          text=True, cwd=Path(__file__).resolve().parents[2])
    sub.mkdir(parents=True, exist_ok=True)
    (sub / "sass.log").write_text(proc.stdout + proc.stderr)
    try:
        doc = json.loads((sub / "sass.json").read_text())
    except (OSError, json.JSONDecodeError) as e:
        return {"ok": False, "returncode": proc.returncode, "errors": {"sass": BG._error(e)}}
    doc["returncode"] = proc.returncode
    sums = [c.get("summary") for c in doc["configs"].values()]
    doc["ok"] = (sorted(doc["configs"]) == [f"M{m}" for m in PLAN] and all(s is not None for s in sums)
                 and all(fused(s) for s in sums))
    return doc


def fused(s: dict[str, int]) -> bool:
    """Every product of a `sass_summary` fused into an f32-accumulating FMA, and no FTZ form or tensor-core op."""
    return (sum(v for k, v in s.items() if k.split(".")[0] in ("FFMA", "FHFMA")) > 0 and not any(k.startswith("FMUL") for k in s)
            and not any(".FTZ" in k for k in s) and s["tensor_core"] == 0)


# --------------------------------------------------------------------------------------------------------------------------- swap
def swap_check(torch: Any) -> dict[str, Any]:
    """`enable_glm52_low_latency_gemm` over one linear at each planned shape and prefix, under the checkpoint's FP8 config and with
    none: each linear's method after it, `ok` when FP8 swaps none and no config swaps each.  `Fp8LinearMethod` reads only the
    current config's `model_config.dtype`, so the check holds a model config of the served dtype, bf16, while it builds."""
    import types

    from torch import nn
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.models.deepseek_v32.nvidia import glm52_low_latency_gemm as GL

    qcfg = json.loads(CHECKPOINT_CONFIG.read_text())["quantization_config"]
    out: dict[str, Any] = {"config": str(CHECKPOINT_CONFIG.name), "quantization": {k: qcfg[k] for k in qcfg if k != "modules_to_not_convert"}}
    vc = get_current_vllm_config()
    held = vc.model_config
    object.__setattr__(vc, "model_config", types.SimpleNamespace(dtype=torch.bfloat16))
    try:
        for label, qc in (("fp8", Fp8Config.from_config(qcfg)), ("none", None)):
            mods, rec = nn.ModuleDict(), {}
            for who, layer in SWAP_LAYERS.items():
                for proj, (n, k) in SWAP.items():
                    prefix = f"model.layers.{layer}.self_attn.{proj}"
                    mods[f"{who}_{proj}"] = ReplicatedLinear(k, n, bias=False, quant_config=qc, prefix=prefix,
                                                             params_dtype=torch.bfloat16)
            GL.enable_glm52_low_latency_gemm(mods, torch.bfloat16)
            for name, m in mods.items():
                rec[name] = {"method": type(m.quant_method).__name__, "weight": [str(m.weight.dtype), list(m.weight.shape)]}
            out[label] = rec
    finally:
        object.__setattr__(vc, "model_config", held)
    swapped = "GLM52LowLatencyLinearMethod"
    out["ok"] = (all(r["method"] != swapped for r in out["fp8"].values()) and all(r["method"] == swapped for r in out["none"].values()))
    return out


# ---------------------------------------------------------------------------------------------------------------------------- run
def _u16(t: Any) -> np.ndarray:
    import torch

    return t.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def _verdict(doc: dict[str, Any]) -> bool:
    sk, cb = doc["skinny"], doc["cublas"]
    return bool(doc["gate"]["ok"] and not doc["errors"] and all(doc.get(k, {}).get("ok") is True for k in ("switch", "switch_after"))
                and doc["plan"].get("ok") is True and doc["swap"].get("ok") is True and doc["sass"].get("ok") is True
                and len(sk) == len(SKINNY_LAUNCHES) and all(c["ok"] for c in sk)
                and all(sum(c["missed"].get(h, 0) for c in sk) > 0 for h in {h for c in sk for h in c["missed"]} - {"skinny"})
                and sorted(cb["probe"]) == sorted(str(m) for m in CUBLAS_M) and all(isinstance(r, dict) for r in cb["probe"].values())
                and len(cb["launches"]) == len(CUBLAS_WORDS) and all(c["ok"] for c in cb["launches"]))


def run(a: argparse.Namespace) -> dict[str, Any]:
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.TemporaryDirectory(dir=a.scratch)
    work = Path(tmp.name)
    env, cleared = BG.environment(True, work / "triton_cache")
    doc: dict[str, Any] = {"schema": SCHEMA, "argv": sys.argv, "env": env, "env_cleared": cleared, "shape": {"K": K, "N": N},
                           "seed": SEED, "environment": G._environment(), "gate": C.gate(a.min_driver, a.want_cc, a.want_sms),
                           "errors": {}, "plan": {}, "skinny": [], "cublas": {"probe": {}, "launches": []}}
    print(f"[glm53-b300-eh-proj] gate {json.dumps(doc['gate'])} cleared {sorted(cleared)}", flush=True)
    if not doc["gate"]["ok"]:
        (outdir / RECORD).write_text(json.dumps(seal_record(doc, False), indent=1) + "\n")
        print("GLM53-B300-EH-PROJ GATE-FAIL", flush=True)
        raise SystemExit(3)
    doc["sass"] = sass_phase(outdir)
    print(f"[glm53-b300-eh-proj] sass ok={doc['sass'].get('ok')} "
          f"{json.dumps({k: c.get('summary') for k, c in doc['sass'].get('configs', {}).items()})}", flush=True)
    import importlib.metadata as md

    import torch
    from torch import nn
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.models.deepseek_v32.nvidia import glm52_low_latency_gemm as GL

    from verity_vllm.acquire import served as SV
    from verity_vllm.acquire.inductor_templates import Unmodelled
    from verity_vllm.definitions.registry import bf16_gemm_check as BC

    doc["versions"] = {}
    for dist in ("nvidia-cutlass-dsl", "quack-kernels", "cuda-python", "torch", "vllm"):
        try:
            doc["versions"][dist] = md.version(dist)
        except md.PackageNotFoundError:
            doc["versions"][dist] = None
    doc["switch"] = BG.switch(True)
    w_np = weights()
    with set_current_vllm_config(VllmConfig(compilation_config=CompilationConfig(custom_ops=["all"]))):
        BG.distributed(work)
        try:
            doc["swap"] = swap_check(torch)
        except (ImportError, AttributeError, KeyError, TypeError, ValueError, RuntimeError) as e:
            doc["swap"] = {"ok": False, "error": BG._error(e)}
        print(f"[glm53-b300-eh-proj] swap {json.dumps(doc['swap'])}", flush=True)
        lin = nn.Linear(K, N, bias=False, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(w_np.view(np.int16)).view(torch.bfloat16))
        plan = GL.build_glm52_plan(lin.weight, torch.bfloat16)
        inner = GL.shape_dynamic_skinny_gemm
        doc["plan"] = {"available": inner.is_available(),
                       "plan": {str(m): [b, dataclasses.asdict(c) if c else None] for m, (b, c) in sorted((plan or {}).items())}}
        doc["plan"]["ok"] = bool(doc["plan"]["available"] and plan is not None and 4 not in plan and all(
            plan.get(m) is not None and plan[m][0] == "cute" and (plan[m][1].block_size, plan[m][1].vector_width) == PLAN[m]
            for m in PLAN))
        print(f"[glm53-b300-eh-proj] plan {json.dumps(doc['plan'])}", flush=True)
        calls: list[dict[str, Any]] = []

        class Tap:
            """The skinny GEMM as `run_glm52_plan` reaches it, recording each call's config and whether it compiled then."""
            def is_available(self) -> bool:
                return inner.is_available()

            def __call__(self, x: Any, w: Any, config: Any = None, residual: Any = None) -> Any:
                had = set(inner._compiled)
                y = inner(x, w, config, residual)
                calls.append({"M": int(x.shape[0]), "config": dataclasses.asdict(config) if config else None,
                              "compiled": len(set(inner._compiled) - had)})
                return y

        GL.shape_dynamic_skinny_gemm = Tap()

        def eh_proj(x: Any) -> tuple[str, Any]:
            h = GL.run_glm52_plan(plan, x, lin.weight)
            return ("cute", h) if h is not None else ("cublas", lin(x))

        wd = outdir / "words"
        for i, kinds in enumerate(SKINNY_LAUNCHES):
            M, seed = len(kinds), 9000 + i
            x = x_rows(kinds, seed)
            xt = torch.from_numpy(x.view(np.int16)).view(torch.bfloat16).cuda()
            del calls[:]
            with torch.no_grad():
                route, y = eh_proj(xt)
                route2, y2 = eh_proj(xt)
            torch.cuda.synchronize()
            got, got2 = _u16(y), _u16(y2)
            BG._save(wd / f"skinny{i}", x=x, out=got)
            missed = {h: int(np.count_nonzero(v != got)) for h, v in hypotheses(x, w_np, M).items()}
            per_kind = {k: int(np.count_nonzero(BC.skinny_rows(x[j:j + 1], w_np, *PLAN[M], 0) != got[j:j + 1]))
                        for j, k in enumerate(kinds)}
            c = {"launch": i, "M": M, "kinds": list(kinds), "seed": seed, "route": [route, route2], "calls": list(calls),
                 "deterministic": bool(np.array_equal(got, got2)), "words": int(got.size), "missed": missed,
                 "fma0_missed_by_row": per_kind}
            c["ok"] = bool(route == route2 == "cute" and c["deterministic"] and missed["skinny"] == 0
                           and len(calls) == 2 and all(k["M"] == M and (k["config"]["block_size"], k["config"]["vector_width"]) == PLAN[M]
                                                       for k in calls))
            doc["skinny"].append(c)
            print(f"[glm53-b300-eh-proj] skinny {i} M={M} {kinds} {'GO' if c['ok'] else 'NO-GO'} route={c['route']} "
                  f"det={c['deterministic']} missed={missed} fma0_by_row={per_kind} calls={calls}", flush=True)
        for M in CUBLAS_M:
            try:
                doc["cublas"]["probe"][str(M)] = SV.probe_routes([[M, K, N]])["routes"][f"{M},{K},{N}"]
            except Unmodelled as e:
                doc["cublas"]["probe"][str(M)] = str(e)
        print(f"[glm53-b300-eh-proj] cublas probe {json.dumps(doc['cublas']['probe'])}", flush=True)
        for M in CUBLAS_WORDS:
            x = np.concatenate([x_rows(("normal",), 20000 + M), x_rows(("spread",) * (M - 1), 30000 + M)])
            xt = torch.from_numpy(x.view(np.int16)).view(torch.bfloat16).cuda()
            del calls[:]
            with torch.no_grad():
                route, y = eh_proj(xt)
                route2, y2 = eh_proj(xt)
            torch.cuda.synchronize()
            rows = sorted({0, M - 1})
            got = _u16(y)[rows]
            BG._save(wd / f"cublas{M}", x=x[rows], out=got)
            probed = doc["cublas"]["probe"][str(M)]
            twin = BC.cublas_route_rows(probed, x[rows], w_np) if isinstance(probed, dict) else None
            c = {"M": M, "rows": rows, "route": [route, route2], "skinny_calls": len(calls),
                 "deterministic": bool(np.array_equal(_u16(y), _u16(y2))), "words": int(got.size), "probed": probed,
                 "missed": {"probed": None if twin is None else int(np.count_nonzero(twin != got)),
                            "linear": int(np.count_nonzero(BC.linear_rows(x[rows], w_np) != got))}}
            c["ok"] = bool(route == route2 == "cublas" and not calls and c["deterministic"] and c["missed"]["probed"] == 0)
            doc["cublas"]["launches"].append(c)
            print(f"[glm53-b300-eh-proj] cublas M={M} {'GO' if c['ok'] else 'NO-GO'} route={c['route']} probed={probed} "
                  f"missed={c['missed']} det={c['deterministic']}", flush=True)
        GL.shape_dynamic_skinny_gemm = inner
        doc["switch_after"] = BG.configuration(True)
    doc = seal_record(doc, _verdict(doc))
    (outdir / RECORD).write_text(json.dumps(doc, indent=1, default=str) + "\n")
    tmp.cleanup()
    print(f"GLM53-B300-EH-PROJ {'GO' if doc['ok'] else 'NO-GO'} {doc['digest']} "
          f"skinny_words={sum(c['words'] for c in doc['skinny'])} cublas_words={sum(c['words'] for c in doc['cublas']['launches'])} "
          f"errors={sorted(doc['errors'])}", flush=True)
    return doc


#: the W rows `keep` keeps: cancelling and spread probe rows, the FMA_PROBE rows and normal rows; rows 3 and 4832 are ones where
#: the other planned config's words differ from the device's
KEEP_W = (0, 3, 256, *range(512, 512 + len(FMA_PROBE)), 512 + len(FMA_PROBE), 4832, N - 1)
#: the (skinny launch, row) pairs `keep` keeps: normal, tiny and fmaprobe rows at each planned config
KEEP_X = ((0, 0), (3, 0), (4, 0), (10, 0), (9, 1), (10, 2))


def keep(out: Path, npz: Path) -> None:
    """The kept device words: the KEEP_X rows of `<out>/words/skinny*` (x, the launch's M, the row's kind) against the KEEP_W rows
    of W."""
    xs, outs = [], []
    for i, r in KEEP_X:
        d = out / "words" / f"skinny{i}"
        xs.append(np.load(d / "x.npy")[r])
        outs.append(np.load(d / "out.npy")[r, list(KEEP_W)])
    np.savez_compressed(npz, x=np.stack(xs), M=np.array([len(SKINNY_LAUNCHES[i]) for i, _ in KEEP_X]),
                        kind=np.array([SKINNY_LAUNCHES[i][r] for i, r in KEEP_X]), w=weights()[list(KEEP_W)],
                        w_rows=np.array(KEEP_W), out=np.stack(outs))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GLM-5.3's MTP eh_proj (K 12288, N 6144) on this B300: its routes, the skinny GEMM's "
                                             "words and SASS, cuBLAS's words, and the plan's swaps")
    ap.add_argument("--out", required=True, help=f"directory for {RECORD}, words/ and sass/")
    ap.add_argument("--scratch", default=None, help="parent of the scratch directory (Triton cache)")
    ap.add_argument("--min-driver", type=int, default=575)
    ap.add_argument("--want-cc", default="10.3")
    ap.add_argument("--want-sms", type=int, default=148)
    ap.add_argument("--sass-run", action="store_true", help="internal: compile the planned configs and dump their SASS into --out")
    ap.add_argument("--keep", default=None, help="write the kept device words of --out's words/ to this .npz and exit")
    a = ap.parse_args(argv)
    if a.keep:
        keep(Path(a.out), Path(a.keep))
        return 0
    if a.sass_run:
        return sass_run(Path(a.out))
    return 0 if run(a)["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

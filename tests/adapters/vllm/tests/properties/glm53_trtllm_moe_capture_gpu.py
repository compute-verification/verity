"""GLM-5.3-FP8's routed experts on cc 10.x as vLLM d9105ea80 serves them at its defaults: FlashInfer's TRT-LLM fused MoE
(`FLASHINFER_TRTLLM`, `TrtLlmFp8ExpertsMonolithic`), which `select_fp8_moe_backend` picks there for block-FP8 experts under TP.

One GPU process writes, under `--out`:

  selection.json  vLLM's choice ("auto") per regime (`REGIMES`: each TP rank's shard, EP, EPLB, DeepGEMM forced on or off, batch
                  invariance), every candidate backend's `is_supported_config` in vLLM's priority order, the source lines that set
                  `enable_flashinfer_autotune`, and the FlashInfer tactic (tile N, config) each token count takes untuned and after
                  vLLM's warmup autotune.
  timing.json     the experts call at each token count of `TIME_M` (E = 256, top-8, hidden 6144, one TP8 rank's I = 256, block
                  [128, 128]): FlashInfer TRT-LLM untuned and autotuned (`apply_monolithic`: input quant, routing and experts), and
                  TritonExperts at its default tiles behind vLLM's fused sigmoid router (`fused_grouped_topk`, then `apply`), in
                  microseconds by CUDA events (median of `ITERS`) over a captured CUDA graph's replays and over eager calls, and the
                  ratio of the graphs'.
  words/<case>/   for each case of `WORD_M`: the operands (bf16 x, f32 logits and bias, the checkpoint's w13 / w2 and their scales),
                  the prepare step's fp8 input and scales, the final bf16 output, the unfinalized FC2 rows with their expert weights
                  and expanded-to-permuted map (`do_finalize=False`), and every device buffer the FlashInfer call allocated
                  (`blocks/`: read back once the call is done, before anything else allocates, from the allocator's trace), so
                  each kernel of the chain is compared offline on what the previous one wrote.
  tactics.json    for each case, every valid tactic forced in turn: whether its final output and its FC2 rows are the untuned
                  tactic's words.
  cubins/, sass/  every cubin FlashInfer loaded (`get_artifact`: name, sha256, bytes) and its SASS, and the SASS of the fused-MoE
                  module's library (`cuobjdump -sass`), with each one's instruction counts (`MNEMONICS`).
  mufu.json       MUFU ex2 / rcp and tanh on every 32-bit word against the pinned tables (the activation's and routing's units).
  compare.json    each kernel of the chain against its twin on the kept words (`--only compare` reruns it on CPU), and
  fixture.npz     the slice of them test_trtllm_moe.py reads (its `--write` copies it into the tree).

    cd adapters/vllm; PY=$WORK/venv312/bin/python     # PYTHONPATH as for the other captures
    $PY tests/properties/glm53_trtllm_moe_capture_gpu.py --out DIR --want-cc 10.3 --want-sms 148 [--only select,time,words,sass,mufu]
    FLASHINFER_CUDA_ARCH_LIST=10.3a $PY tests/properties/glm53_trtllm_moe_capture_gpu.py --out DIR --only build   # no GPU
    $PY tests/properties/glm53_trtllm_moe_capture_gpu.py --out DIR --only compare                                 # no GPU
"""
from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import traceback
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from verity_vllm.engine.env import served_defaults

from tests.properties import fa2_target_capture_gpu as C
from tests.properties import fa_tap_exactness_gpu as G
from tests.properties import glm53_block_fp8_capture_gpu as B

SCHEMA = "verity-vllm/glm53-trtllm-moe-capture/v1"
GROUP, HIDDEN, NUM_EXPERTS, TOP_K, SCALE = 128, 6144, 256, 8, 2.5
INTER = 256
TIME_M = (1, 8, 64, 256, 1024, 4096)
WORD_M = (1, 5, 64, 256, 1024)
#: token counts whose every tactic is compared, nothing kept
TACTIC_M = (4096,)
WARMUP, ITERS, REPLAYS = 10, 50, 20
WEIGHT_SEED = 9100
#: a device block larger than this keeps only its digest under `words/`
BLOCK_KEEP_BYTES = 96 << 20
#: what a probe step records and goes on past: torch's and FlashInfer's failures (CUDA, JIT, an unsupported config)
PROBE_ERRORS = (RuntimeError, ValueError, TypeError, AttributeError, KeyError, IndexError, AssertionError, NotImplementedError,
                ImportError, OSError, ArithmeticError, subprocess.SubprocessError)
#: `fixture.npz`'s slice of each case: the routed tokens, GEMM2's columns per slot and the finalized columns it keeps
FIX_TOKENS, FIX_COLS, FIX_FINAL_COLS = 16, 1024, 256
PHASES = ("select", "time", "words", "sass", "mufu")
OP = "flashinfer::trtllm_fp8_block_scale_moe"
#: (name, I per rank, parallel overrides, env overrides)
REGIMES = (("tp8", 256, {}, {}), ("tp4", 512, {}, {}), ("tp2", 1024, {}, {}), ("tp1", 2048, {}, {}),
           ("tp8_ep8_agrs", 2048, {"use_ep": True, "ep_size": 8, "tp_size": 1}, {}),
           ("tp8_ep8_deepep_ll", 2048, {"use_ep": True, "ep_size": 8, "tp_size": 1, "all2all_backend": "deepep_low_latency"}, {}),
           ("tp8_ep8_eplb", 2048, {"use_ep": True, "ep_size": 8, "tp_size": 1, "enable_eplb": True}, {}),
           ("tp8_deepgemm_on", 256, {}, {"VLLM_USE_DEEP_GEMM": "1", "VLLM_MOE_USE_DEEP_GEMM": "1"}),
           ("tp8_deepgemm_off", 256, {}, {"VLLM_USE_DEEP_GEMM": "0"}),
           ("tp8_batch_invariant", 256, {}, {"VLLM_BATCH_INVARIANT": "1"}))
MNEMONICS = ("UTCQMMA", "UTCOMMA", "UTCHMMA", "UTCMMA", "UTCBAR", "QMMA", "HMMA", "FFMA", "FMUL", "FADD", "FMNMX", "F2FP", "F2F",
             "MUFU", "FCHK", "LDTM", "STTM", "I2F", "F2I")


def _error(e: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(e), e)).strip()[-600:] + " | " + traceback.format_exc(limit=-3)[-900:]


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _dump(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, default=str) + "\n")


# ------------------------------------------------------------------------------------------------------------------- hooks
class Hooks:
    """FlashInfer's cubin loads (`get_artifact`), the libraries it binds a loader to, and every `choose_one` of the FP8
    block-scale MoE op: its tactic, its valid tactics, and a forced tactic when `force` is set."""

    def __init__(self, outdir: Path):
        self.outdir, self.cubins, self.libraries, self.choices = outdir, {}, [], []
        self.force: Any = None

    def __enter__(self):
        import flashinfer.jit.cubin_loader as L
        from flashinfer.autotuner import AutoTuner

        self.L, self.AT = L, AutoTuner
        self.get_artifact, self.setup, self.choose = L.get_artifact, L.setup_cubin_loader, AutoTuner.choose_one
        hooks = self

        def get_artifact(file_name, sha256, *a, **kw):
            data = hooks.get_artifact(file_name, sha256, *a, **kw)
            if data and file_name not in hooks.cubins:
                p = hooks.outdir / "cubins" / file_name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
                hooks.cubins[file_name] = {"sha256": _sha(data), "declared_sha256": sha256, "bytes": len(data), "path": str(p)}
            return data

        def setup_cubin_loader(dll_path):
            hooks.libraries.append(str(dll_path))
            return hooks.setup(dll_path)

        def choose_one(tuner, custom_op, runners, tuning_config, inputs, **kw):
            runner, tactic = hooks.choose(tuner, custom_op, runners, tuning_config, inputs, **kw)
            if custom_op != OP:
                return runner, tactic
            rec: dict[str, Any] = {"tactic": tactic, "shapes": [list(getattr(t, "shape", ())) for t in inputs]}
            try:
                rec["valid"] = [list(map(int, t)) for t in runner.get_valid_tactics(inputs, None)]
            except PROBE_ERRORS as e:
                rec["valid_error"] = _error(e)
            hooks.choices.append(rec)
            return (runner, hooks.force) if hooks.force is not None else (runner, tactic)

        L.get_artifact, L.setup_cubin_loader, AutoTuner.choose_one = get_artifact, setup_cubin_loader, choose_one
        return self

    def __exit__(self, *exc):
        self.L.get_artifact, self.L.setup_cubin_loader, self.AT.choose_one = self.get_artifact, self.setup, self.choose


class Blocks:
    """Every allocation the wrapped FlashInfer call makes, read back right after it (the caching allocator keeps a freed
    block's words until it hands the block out again, and nothing allocates between the call's end and the read)."""

    def __init__(self):
        self.last: list[dict[str, Any]] = []
        self.data: list[np.ndarray] = []
        self.armed = False

    def __enter__(self):
        import flashinfer.fused_moe as F

        self.F, self.inner = F, F.trtllm_fp8_block_scale_moe
        self.cuda = ctypes.CDLL("libcuda.so.1")
        self.cuda.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        blocks = self

        def wrapped(*a, **kw):
            import torch

            if not blocks.armed:
                return blocks.inner(*a, **kw)
            torch.cuda.synchronize()
            torch.cuda.memory._record_memory_history(enabled="all", context=None, stacks="python", max_entries=1_000_000)
            out = blocks.inner(*a, **kw)
            torch.cuda.synchronize()
            snap = torch.cuda.memory._snapshot()
            torch.cuda.memory._record_memory_history(enabled=None)
            dev = torch.cuda.current_device()
            trace = snap["device_traces"][dev]
            blocks.last = [{"i": i, "action": t["action"], "addr": int(t["addr"]), "size": int(t["size"])}
                           for i, t in enumerate(trace) if t["action"] in ("alloc", "free_requested", "free_completed")]
            blocks.data = []
            for t in blocks.last:
                if t["action"] != "alloc":
                    continue
                buf = np.empty(t["size"], dtype=np.uint8)
                rc = blocks.cuda.cuMemcpyDtoH_v2(buf.ctypes.data, t["addr"], t["size"])
                t["read_rc"] = int(rc)
                blocks.data.append(buf)
            return out

        F.trtllm_fp8_block_scale_moe = wrapped
        return self

    def __exit__(self, *exc):
        self.F.trtllm_fp8_block_scale_moe = self.inner


# -------------------------------------------------------------------------------------------------------------- selection
def _parallel(over: dict[str, Any]):
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

    p = FusedMoEParallelConfig.make_no_parallel()
    for k, v in over.items():
        setattr(p, k, v)
    return p


def moe_config(inter: int, backend: str, over: dict[str, Any] | None = None):
    import torch
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        RoutingMethodType,
    )

    par = _parallel(over or {})
    local = NUM_EXPERTS // par.ep_size if par.use_ep else NUM_EXPERTS
    return FusedMoEConfig(num_experts=NUM_EXPERTS, experts_per_token=TOP_K, hidden_dim=HIDDEN, intermediate_size=inter,
                          num_local_experts=local, num_logical_experts=NUM_EXPERTS, activation=MoEActivation.SILU, device="cuda",
                          routing_method=RoutingMethodType.DeepSeekV3, moe_parallel_config=par, in_dtype=torch.bfloat16,
                          router_logits_dtype=torch.float32, moe_backend=backend)


def candidates(cfg) -> list[dict[str, Any]]:
    """Every backend in vLLM's priority order for this config and each of its kernel classes' `is_supported_config`."""
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.oracle import fp8 as O

    wkey, akey = B._keys()
    fmt = (mk.FusedMoEActivationFormat.BatchedExperts if cfg.moe_parallel_config.use_batched_activation_format
           else mk.FusedMoEActivationFormat.Standard)
    rows = []
    for b in O._get_priority_backends(cfg, wkey, akey):
        try:
            classes = O.backend_to_kernel_cls(b)
        except PROBE_ERRORS as e:
            rows.append({"backend": b.name, "error": _error(e)[:300]})
            continue
        for k in classes:
            try:
                ok, reason = k.is_supported_config(k, cfg, wkey, akey, fmt)
            except PROBE_ERRORS as e:
                ok, reason = False, _error(e)[:300]
            rows.append({"backend": b.name, "experts": k.__name__, "ok": bool(ok), "reason": reason})
    return rows


def selection() -> dict[str, Any]:
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import select_fp8_moe_backend

    wkey, akey = B._keys()
    rec: dict[str, Any] = {"regimes": {}}
    for name, inter, over, env in REGIMES:
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        r: dict[str, Any] = {"I": inter, "parallel": over, "env": env}
        try:
            cfg = moe_config(inter, "auto", over)
            backend, cls = select_fp8_moe_backend(config=cfg, weight_key=wkey, activation_key=akey, allow_vllm_cutlass=False)
            r.update(backend=getattr(backend, "name", str(backend)), experts=getattr(cls, "__name__", None))
            r["candidates"] = candidates(cfg)
        except PROBE_ERRORS as e:
            r["error"] = _error(e)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        rec["regimes"][name] = r
        print(f"[glm53-trtllm] select {name}: {r.get('backend')} / {r.get('experts')} {r.get('error', '')[:200]}", flush=True)
    import vllm.config as VC

    lines = []
    for p in sorted(Path(VC.__file__).parent.glob("*.py")):
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if "flashinfer_autotune" in line:
                lines.append(f"{p.name}:{i}: {line.strip()}")
    rec["autotune_source"] = lines
    from vllm.model_executor.layers.fused_moe.utils import fi_moe_largest_bucket

    rec["tune_max_num_tokens"] = int(fi_moe_largest_bucket(moe_config(INTER, "auto")))
    return rec


# ------------------------------------------------------------------------------------------------------------------ kernels
def expert_weights(seed: int, e: int, inter: int = INTER) -> dict[str, np.ndarray]:
    """Expert e of the checkpoint from numpy's PCG64 seeded [seed, e], so a CPU regenerates any one expert: e4m3 bytes of every
    code but NaN (0x7F / 0xFF -> 0x7E / 0xFE), block scales 2^U(-12, -6)."""
    rng = np.random.default_rng([seed, e])

    def e4m3(shape):
        b = rng.integers(0, 256, shape, dtype=np.uint8)
        return np.where((b & 0x7F) == 0x7F, b ^ 1, b).astype(np.uint8)

    return {"w13": e4m3((2 * inter, HIDDEN)), "w2": e4m3((HIDDEN, inter)),
            "s13": np.exp2(rng.uniform(-12, -6, (2 * inter // GROUP, HIDDEN // GROUP))).astype(np.float32),
            "s2": np.exp2(rng.uniform(-12, -6, (HIDDEN // GROUP, inter // GROUP))).astype(np.float32)}


def host_weights(seed: int, inter: int = INTER) -> dict[str, np.ndarray]:
    """Every expert's `expert_weights`, stacked, and a correction bias U(-0.1, 0.1) from PCG64 seeded [seed, E]."""
    ex = [expert_weights(seed, e, inter) for e in range(NUM_EXPERTS)]
    out = {k: np.stack([x[k] for x in ex]) for k in ex[0]}
    out["bias"] = ((np.random.default_rng([seed, NUM_EXPERTS]).random(NUM_EXPERTS) - 0.5) * 0.2).astype(np.float32)
    return out


def operands(seed: int, inter: int = INTER):
    import torch

    h = host_weights(seed, inter)
    dev = {k: torch.from_numpy(v).cuda() for k, v in h.items()}
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (gen, dev["w13"].view(torch.float8_e4m3fn), dev["w2"].view(torch.float8_e4m3fn), dev["s13"], dev["s2"], dev["bias"],
            {k: _sha(v.tobytes()) for k, v in h.items()})


def inputs(gen, M: int):
    import torch

    x = B._activation(gen, M, HIDDEN)
    logits = torch.randn(M, NUM_EXPERTS, generator=gen, device="cuda", dtype=torch.float32) * 2.0
    return x, logits.contiguous()


def trtllm_kernel(w13, w2, s13, s2, inter: int = INTER):
    """The kernel `Fp8MoEMethod` builds on cc 10.x at vLLM's choice: the weights through `convert_to_fp8_moe_kernel_format`
    (w13 -> w31, BlockMajorK shuffle), the quant config over the converted scales, `make_fp8_moe_kernel`."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        convert_to_fp8_moe_kernel_format,
        make_fp8_moe_kernel,
        make_fp8_moe_quant_config,
        select_fp8_moe_backend,
    )

    cfg = moe_config(inter, "auto")
    wkey, akey = B._keys()
    backend, cls = select_fp8_moe_backend(config=cfg, weight_key=wkey, activation_key=akey, allow_vllm_cutlass=False)
    layer = SimpleNamespace(moe_config=cfg, weight_block_size=[GROUP, GROUP], activation=MoEActivation.SILU)
    cw13, cw2, cs13, cs2 = convert_to_fp8_moe_kernel_format(backend, layer, w13.clone(), w2.clone(), s13.clone(), s2.clone(), None, None)
    qc = make_fp8_moe_quant_config(backend, w1_scale=cs13, w2_scale=cs2, a1_scale=None, a2_scale=None, block_shape=[GROUP, GROUP])
    return make_fp8_moe_kernel(qc, cfg, cls, backend), (cw13, cw2, cs13, cs2), getattr(backend, "name", str(backend)), cls.__name__


def trtllm_call(kernel, cw, x, logits, bias):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    return kernel.apply_monolithic(hidden_states=x, w1=cw[0], w2=cw[1], router_logits=logits, activation=MoEActivation.SILU,
                                   global_num_experts=NUM_EXPERTS, expert_map=None, apply_router_weight_on_input=False,
                                   num_expert_group=1, e_score_correction_bias=bias, routed_scaling_factor=SCALE, topk_group=1)


def triton_kernel(w13, w2, s13, s2, inter: int = INTER):
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        make_fp8_moe_kernel,
        make_fp8_moe_quant_config,
        select_fp8_moe_backend,
    )

    cfg = moe_config(inter, "triton")
    wkey, akey = B._keys()
    backend, cls = select_fp8_moe_backend(config=cfg, weight_key=wkey, activation_key=akey, allow_vllm_cutlass=False)
    qc = make_fp8_moe_quant_config(backend, w1_scale=s13, w2_scale=s2, a1_scale=None, a2_scale=None, block_shape=[GROUP, GROUP])
    return make_fp8_moe_kernel(qc, cfg, cls, backend)


def triton_call(kernel, w13, w2, x, logits, bias):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
        fused_grouped_topk,
    )

    tw, ids = fused_grouped_topk(hidden_states=x, gating_output=logits, topk=TOP_K, renormalize=True, e_score_correction_bias=bias,
                                 num_expert_group=1, topk_group=1, scoring_func="sigmoid", routed_scaling_factor=SCALE)
    return kernel.apply(hidden_states=x, w1=w13, w2=w2, topk_weights=tw, topk_ids=ids, activation=MoEActivation.SILU,
                        global_num_experts=NUM_EXPERTS, expert_map=None, apply_router_weight_on_input=False)


def _events(fn, iters: int, reps: int) -> dict[str, float]:
    import torch

    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0 / reps)
    ts.sort()
    return {"median_us": ts[len(ts) // 2], "min_us": ts[0], "p90_us": ts[int(len(ts) * 0.9)]}


def _time(fn, iters: int = ITERS) -> dict[str, Any]:
    """`median_us` is the call captured once as a CUDA graph, as vLLM serves decode, and replayed `REPLAYS` times back to back;
    `eager` is one Python call between the events, synchronized after each, so the host's launch path is in it."""
    import torch

    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    out: dict[str, Any] = {"eager": _events(fn, iters, 1)}
    try:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            fn()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        g.replay()
        torch.cuda.synchronize()
        out.update(_events(g.replay, iters, REPLAYS))
    except PROBE_ERRORS as e:
        out["graph_error"] = _error(e)
        out["median_us"] = float("nan")
    return out


def autotune(kernel, cw, bias, gen, tokens: int) -> None:
    """vLLM's warmup autotune (kernel_warmup.py `flashinfer_autotune`): one dummy run at the largest token count under
    FlashInfer's `autotune()`, which profiles every bucket up to `tune_max_num_tokens` and caches each one's tactic."""
    from flashinfer.autotuner import autotune as fi_autotune

    x, logits = inputs(gen, tokens)
    with fi_autotune(True):
        trtllm_call(kernel, cw, x, logits, bias)


def timing(hooks: Hooks, tune_tokens: int) -> dict[str, Any]:
    from flashinfer.autotuner import AutoTuner

    gen, w13, w2, s13, s2, bias, _ = operands(7000)
    tk, cw, backend, cls = trtllm_kernel(w13, w2, s13, s2)
    tr = triton_kernel(w13, w2, s13, s2)
    rows: dict[str, Any] = {"backend": backend, "experts": cls, "rows": []}
    xs = {M: inputs(gen, M) for M in TIME_M}
    rows["tuner_cache_before"] = len(getattr(AutoTuner.get(), "profiling_cache", {}) or {})
    untuned = {}
    for M in TIME_M:
        x, lg = xs[M]
        n0 = len(hooks.choices)
        untuned[M] = _time(partial(trtllm_call, tk, cw, x, lg, bias))
        untuned[M]["tactic"] = hooks.choices[n0]["tactic"] if len(hooks.choices) > n0 else None
    try:
        autotune(tk, cw, bias, gen, tune_tokens)
        rows["autotune_tokens"] = tune_tokens
    except PROBE_ERRORS as e:
        rows["autotune_error"] = _error(e)
    for M in TIME_M:
        x, lg = xs[M]
        n0 = len(hooks.choices)
        tuned = _time(partial(trtllm_call, tk, cw, x, lg, bias))
        tuned["tactic"] = hooks.choices[n0]["tactic"] if len(hooks.choices) > n0 else None
        tri = _time(partial(triton_call, tr, w13, w2, x, lg, bias))
        row = {"M": M, "trtllm_untuned": untuned[M], "trtllm_tuned": tuned, "triton": tri,
               "ratio_triton_over_trtllm_tuned": tri["median_us"] / tuned["median_us"],
               "ratio_triton_over_trtllm_untuned": tri["median_us"] / untuned[M]["median_us"]}
        rows["rows"].append(row)
        print(f"[glm53-trtllm] time M={M:5d} graph: trtllm untuned {untuned[M]['median_us']:8.1f} us (tactic {untuned[M]['tactic']}) "
              f"tuned {tuned['median_us']:8.1f} us (tactic {tuned['tactic']}) triton {tri['median_us']:8.1f} us "
              f"ratio {row['ratio_triton_over_trtllm_tuned']:.2f}; eager: trtllm tuned {tuned['eager']['median_us']:8.1f} us "
              f"triton {tri['eager']['median_us']:8.1f} us {tuned.get('graph_error', '')[:200]} {tri.get('graph_error', '')[:200]}",
              flush=True)
    return rows


# -------------------------------------------------------------------------------------------------------------------- words
def _np(t) -> np.ndarray:
    import torch

    return t.contiguous().view(torch.uint8).cpu().numpy()


class Prepared:
    """The prepare step's output (fp8 x, its scales), cloned from the monolithic kernel's `prepare_finalize.prepare`."""

    def __init__(self, kernel):
        self.pf, self.got = kernel.impl.prepare_finalize, []

    def __enter__(self):
        inner = self.pf.prepare

        def prepare(*a, **kw):
            r = inner(*a, **kw)
            self.got.append((r[0].clone(), r[1].clone()))
            return r

        self.inner, self.pf.prepare = inner, prepare
        return self

    def __exit__(self, *exc):
        del self.pf.prepare


def unfinalized(cw, kernel, a1q, a1s, logits, bias):
    """The same FlashInfer call vLLM makes, with `do_finalize=False`: (FC2 rows, expert weights, expanded-to-permuted map)."""
    import flashinfer.fused_moe as F
    from flashinfer.fused_moe import Fp8QuantizationType, WeightLayout

    fe = kernel.impl.fused_experts
    out = F.trtllm_fp8_block_scale_moe(
        routing_logits=logits, routing_bias=bias, hidden_states=a1q, hidden_states_scale=a1s.t().contiguous(),
        gemm1_weights=cw[0], gemm1_weights_scale=fe.quant_config.w1_scale, gemm2_weights=cw[1],
        gemm2_weights_scale=fe.quant_config.w2_scale, num_experts=NUM_EXPERTS, top_k=TOP_K, n_group=1, topk_group=1,
        intermediate_size=INTER, local_expert_offset=0, local_num_experts=NUM_EXPERTS, routed_scaling_factor=SCALE,
        routing_method_type=fe.routing_method_type, use_shuffled_weight=True, weight_layout=WeightLayout.BlockMajorK,
        fp8_quantization_type=Fp8QuantizationType.DeepSeekFp8, do_finalize=False,
        tune_max_num_tokens=_tune_max(kernel))
    return out


def _tune_max(kernel) -> int:
    from vllm.model_executor.layers.fused_moe.utils import fi_moe_largest_bucket

    return int(fi_moe_largest_bucket(kernel.impl.fused_experts.moe_config))


def words(outdir: Path, hooks: Hooks, blocks: Blocks) -> dict[str, Any]:
    import torch

    gen, w13, w2, s13, s2, bias, digests = operands(WEIGHT_SEED)
    tk, cw, backend, cls = trtllm_kernel(w13, w2, s13, s2)
    rec: dict[str, Any] = {"backend": backend, "experts": cls, "kernel": type(tk.impl).__name__, "weight_seed": WEIGHT_SEED,
                           "weight_sha256": digests, "prepare_finalize": type(tk.impl.prepare_finalize).__name__, "cases": {}}
    wdir = outdir / "words"
    wdir.mkdir(parents=True, exist_ok=True)
    for k, v in {"s13": s13, "s2": s2, "bias": bias, "cs13": cw[2], "cs2": cw[3], "cw13_e0": cw[0][0], "cw2_e0": cw[1][0]}.items():
        np.save(wdir / f"{k}.npy", _np(v))
        rec.setdefault("shapes", {})[k] = [list(v.shape), str(v.dtype)]
    rec["converted"] = {"cw13": [list(cw[0].shape), str(cw[0].dtype)], "cw2": [list(cw[1].shape), str(cw[1].dtype)]}
    for M in WORD_M + TACTIC_M:
        x, logits = inputs(gen, M)
        save = M in WORD_M
        d = wdir / f"m{M}"
        (d / "blocks").mkdir(parents=True, exist_ok=True)
        c: dict[str, Any] = {"M": M, "saved": save}
        try:
            with Prepared(tk) as prep:
                n0 = len(hooks.choices)
                blocks.armed = True
                y = trtllm_call(tk, cw, x, logits, bias)
                blocks.armed = False
                trace, data = list(blocks.last), list(blocks.data)
                y2 = trtllm_call(tk, cw, x, logits, bias)
            torch.cuda.synchronize()
            c["choice"] = hooks.choices[n0] if len(hooks.choices) > n0 else None
            c["deterministic"] = B.same_words(y, y2)
            a1q, a1s = prep.got[0]
            c["prepare"] = {"a1q": list(a1q.shape), "a1q_dtype": str(a1q.dtype), "a1s": list(a1s.shape), "a1s_dtype": str(a1s.dtype),
                            "a1s_stride": list(a1s.stride())}
            j = 0
            for t in trace:
                if t["action"] == "alloc":
                    t["sha256"] = _sha(data[j].tobytes())
                    if save and t["size"] <= BLOCK_KEEP_BYTES:
                        t["file"] = f"{j:03d}_{t['addr']:x}_{t['size']}.npy"
                        np.save(d / "blocks" / t["file"], data[j])
                    j += 1
            c["trace"] = trace
            c["output_ptr"] = int(y.data_ptr())
            g2, ew, e2p = unfinalized(cw, tk, a1q, a1s, logits, bias)[:3]
            g2rows = g2[e2p.reshape(-1).long()]
            for k, v in {"x": x, "logits": logits, "a1q": a1q, "a1s": a1s, "y": y, "g2rows": g2rows, "ew": ew, "e2p": e2p}.items():
                if save:
                    np.save(d / f"{k}.npy", _np(v))
                c.setdefault("shapes", {})[k] = [list(v.shape), str(v.dtype)]
            c["tactics"] = tactics(tk, cw, hooks, x, logits, bias, a1q, a1s, y, g2, e2p)
            print(f"[glm53-trtllm] words M={M}: tactic {c['choice'] and c['choice']['tactic']} det={c['deterministic']} "
                  f"blocks={j} tactics={c['tactics']['n']} same_final={c['tactics']['same_final']} "
                  f"same_fc2={c['tactics']['same_fc2']} errors={c['tactics']['errors']}", flush=True)
        except PROBE_ERRORS as e:
            blocks.armed, hooks.force = False, None
            c["error"] = _error(e)
            print(f"[glm53-trtllm] words M={M} ERROR {c['error'][:600]}", flush=True)
        rec["cases"][str(M)] = c
        _dump(outdir / "words.json", rec)
    return rec


def tactics(tk, cw, hooks, x, logits, bias, a1q, a1s, y, g2, e2p) -> dict[str, Any]:
    """Every valid tactic of this token count forced in turn: its final output and its FC2 rows (at every expanded slot)
    against the untuned call's."""
    import torch

    valid = (hooks.choices[-1].get("valid") or []) if hooks.choices else []
    rows, idx = [], e2p.reshape(-1).long()
    ref_fc2 = g2[idx]
    for t in valid:
        hooks.force = t
        try:
            yt = trtllm_call(tk, cw, x, logits, bias)
            g2t, _, e2pt = unfinalized(cw, tk, a1q, a1s, logits, bias)[:3]
            torch.cuda.synchronize()
            rows.append({"tactic": t, "final": B.same_words(yt, y), "fc2": B.same_words(g2t[e2pt.reshape(-1).long()], ref_fc2)})
        except PROBE_ERRORS as e:
            rows.append({"tactic": t, "error": _error(e)[:400]})
        finally:
            hooks.force = None
    return {"n": len(rows), "same_final": sum(bool(r.get("final")) for r in rows), "same_fc2": sum(bool(r.get("fc2")) for r in rows),
            "errors": sum("error" in r for r in rows), "rows": rows}


# --------------------------------------------------------------------------------------------------------------------- sass
def sass(outdir: Path, hooks: Hooks) -> dict[str, Any]:
    tool = C._cuda_tool("cuobjdump")
    import flashinfer.jit as J

    rec: dict[str, Any] = {"cubins": hooks.cubins, "libraries": sorted(set(hooks.libraries)), "sass": {},
                           "jit_flags": [f"{p.name}:{i}: {line.strip()}" for p in sorted(Path(J.__file__).parent.glob("*.py"))
                                         for i, line in enumerate(p.read_text().splitlines(), 1)
                                         if re.search(r"fast_math|fast-math|ftz|prec-div|fmad", line)]}
    mapped = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
              if line.endswith(".so") and re.search(r"fused_moe|trtllm", Path(line.split()[-1]).name)}
    rec["libraries"] = sorted(set(hooks.libraries) | mapped)
    targets = [(n, v["path"]) for n, v in hooks.cubins.items()] + [(Path(p).name, p) for p in rec["libraries"]]
    for name, path in targets:
        rec["sass"][name] = _sass_of(tool, outdir, name, path)
    return rec


def _sass_of(tool: str, outdir: Path, name: str, path: str) -> dict[str, Any]:
    r = C._run([tool, "-sass", path])
    text = r.stdout
    dst = outdir / "sass" / (Path(name).name + ".sass.gz")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dst, "wt") as f:
        f.write(text)
    funcs = re.findall(r"Function : (\S+)", text)
    counts = {m: len(re.findall(rf"\b{m}\b", text)) for m in MNEMONICS}
    print(f"[glm53-trtllm] sass {name}: rc={r.returncode} functions={len(funcs)} {json.dumps(counts)}", flush=True)
    return {"rc": r.returncode, "err": r.stderr[-300:], "functions": len(funcs), "counts": counts, "file": str(dst),
            "sha256": C._sha256_file(path), "utc": sorted(set(re.findall(r"\b(UTC\w+(?:\.\w+)*)", text)))[:60]}


def build(outdir: Path) -> dict[str, Any]:
    """The fused-MoE JIT module built without a GPU (`FLASHINFER_CUDA_ARCH_LIST` names the target), its nvcc flags, its ninja
    file and its library's SASS; the GPU run then loads the same module from `FLASHINFER_WORKSPACE_BASE`."""
    import flashinfer.jit as J
    from flashinfer.jit import env as JE
    from flashinfer.jit import fused_moe as JF

    rec: dict[str, Any] = {"arch_list": os.environ.get("FLASHINFER_CUDA_ARCH_LIST"), "workspace": str(JE.FLASHINFER_WORKSPACE_DIR)}
    src = Path(J.__file__).parent
    rec["jit_sources"] = {p.name: p.read_text() for p in sorted(src.glob("*.py")) if p.name in ("core.py", "cpp_ext.py")}
    spec = JF.gen_trtllm_gen_fused_moe_sm100_module()
    try:
        spec.build_and_load()
    except PROBE_ERRORS as e:
        rec["build_error"] = _error(e)
    so = sorted(JE.FLASHINFER_JIT_DIR.rglob("*.so"))
    rec["libraries"] = [str(p) for p in so]
    rec["ninja"] = {str(p): p.read_text()[-20000:] for p in JE.FLASHINFER_JIT_DIR.rglob("build.ninja")}
    tool = C._cuda_tool("cuobjdump")
    rec["sass"] = {p.name: _sass_of(tool, outdir, p.name, str(p)) for p in so if re.search(r"fused_moe|trtllm", p.name)}
    print(f"[glm53-trtllm] build libraries={[p.name for p in so]} {rec.get('build_error', '')[:400]}", flush=True)
    return rec


def mufu_tables(outdir: Path) -> dict[str, Any]:
    """MUFU ex2 / rcp (`fa2_target_capture_gpu.mufu`) and tanh (`fa2_softcap_capture_gpu.tanh_probe`) on every 32-bit word, the units
    the activation and routing kernels use; a mismatching table is kept under `outdir`."""
    import tempfile

    import torch

    from tests.properties import fa2_softcap_capture_gpu as S

    p = torch.cuda.get_device_properties(0)
    sm = f"sm_{p.major}{p.minor}"
    with tempfile.TemporaryDirectory(dir=outdir) as work:
        rec: dict[str, Any] = {"sm": sm, "mufu": C.mufu(Path(work), sm)}
        for b in rec["mufu"]["builds"].values():
            if b.get("tables_kept"):
                kept = outdir / Path(b["tables_kept"]).name
                os.replace(b["tables_kept"], kept)
                b["tables_kept"] = str(kept)
        words, lo, trec = S.tanh_table()
        ref = Path(work) / "tanh_sm89_table.bin"
        words.tofile(ref)
        del words
        rec["tanh"] = {"table": trec, "probe": S.tanh_probe(Path(work), outdir, ref, lo, int(trec["hi"], 16), sm)}
    rec["ok"] = bool(rec["mufu"]["ok"] and rec["tanh"]["table"]["ok"] and rec["tanh"]["probe"]["ok"])
    print(f"[glm53-trtllm] mufu ok={rec['ok']} {json.dumps(rec)[:1200]}", flush=True)
    return rec


# ------------------------------------------------------------------------------------------------------------------ compare
def _r512(n: int) -> int:
    return -(-n // 512) * 512


def _max_padded(T: int, tile: int) -> int:
    """`Routing::getMaxPermutedPaddedCount` (runner.h)."""
    rem = T * TOP_K
    ctas = min(NUM_EXPERTS, rem)
    rem -= ctas
    return (ctas + (rem // tile if rem > 0 else 0)) * tile


def chain_blocks(case: dict[str, Any], inter: int = INTER) -> dict[str, Any]:
    """The DeepSeek-FP8 launcher's buffers (`Fp8BlockScaleLauncher::prepare_routing` / `prepare_moe`) found in the call's allocation
    trace by their sizes and order: expert_indexes (packed top-k), gemm1_output and its scales, activation_output and its scales,
    and the 4-byte counters, the first of which is the routing's padded row count, the scales' row stride."""
    T, tactic = case["M"], (case.get("choice") or {}).get("tactic")
    tiles = [int(tactic[0])] if isinstance(tactic, (list, tuple)) else [8, 16, 32, 64, 128, 256]
    allocs = [t for t in case["trace"] if t["action"] == "alloc"]
    out: dict[str, Any] = {}
    for tile in tiles:
        P = _max_padded(T, tile)
        P1 = max(P, -(-(128 * 1024 * 8) // (inter * 8)))
        want = [_r512(P1 * 2 * inter), _r512(2 * inter // GROUP * P * 4), _r512(P1 * inter), _r512(inter // GROUP * P1 * 4)]
        out = {"P": P, "P1": P1, "tile": tile}
        hit = [i for i in range(len(allocs) - 3) if [a["size"] for a in allocs[i:i + 4]] == want]
        if hit:
            out.update(zip(("g1", "g1s", "act", "acts"), allocs[hit[0]:hit[0] + 4]))
            out["P2"] = max(P, -(-(128 * 1024 * 8) // (HIDDEN * 16)))
            nxt = allocs[hit[0] + 4:hit[0] + 5]
            if nxt and nxt[0]["size"] == _r512(out["P2"] * HIDDEN * 2):
                out["g2"] = nxt[0]
            break
    out["packed"] = [a for a in allocs if a["size"] == T * TOP_K * 4]
    out["counters"] = [a for a in allocs if a["size"] == 4]
    return out


def _words(d: Path, name: str, dt) -> np.ndarray:
    return np.load(d / f"{name}.npy").view(dt)


def _block(d: Path, t: dict[str, Any] | None) -> np.ndarray | None:
    return None if not t or "file" not in t else np.load(d / "blocks" / t["file"])


def _cmp(got: np.ndarray, want: np.ndarray) -> dict[str, Any]:
    got, want = np.asarray(got).reshape(-1), np.asarray(want).reshape(-1)
    bad = np.flatnonzero(got != want)
    return {"words": int(got.size), "mismatched": int(bad.size), "first": [[int(i), int(got[i]), int(want[i])] for i in bad[:4]]}


#: the experts' weights, set before the GEMM comparison forks its workers, which read them copy-on-write
_HOST: dict[str, np.ndarray] = {}


def _w31(e: int) -> tuple[np.ndarray, np.ndarray]:
    """Expert e's w13 as the GEMM1 cubin reads it, the halves swapped (`swap_w13_to_w31`): the linear half first."""
    w, s, nb = _HOST["w13"][e], _HOST["s13"][e].view(np.uint32), INTER // GROUP
    return np.concatenate([w[INTER:], w[:INTER]]), np.concatenate([s[nb:], s[:nb]])


def _gemm_job(job: tuple) -> tuple:
    from verity_vllm.definitions.numerics import trtllm_moe_twins as T

    kind, e, xq, sx = job
    if kind == 1:
        w, s = _w31(e)
        return T.gemm1_quant_rows(T.dsfp8_accs(xq, sx, w, s))
    return (T.bf16_satfinite(T.dsfp8_accs(xq, sx, _HOST["w2"][e], _HOST["s2"][e].view(np.uint32))),)


def _gemms(jobs: list[tuple]) -> list[tuple]:
    import multiprocessing as mp

    with mp.get_context("fork").Pool(max(1, min(len(jobs), len(os.sched_getaffinity(0))))) as pool:
        return pool.map(_gemm_job, jobs, chunksize=1)


def compare(outdir: Path) -> dict[str, Any]:
    """Each kernel of the chain against its twin (`trtllm_moe_twins`, and the prepare step's quant twins) on the words the kernel
    before it wrote, from what `words` kept; no GPU."""
    from verity_vllm.definitions.numerics import deepgemm_twins as DG
    from verity_vllm.definitions.numerics import derived_rows as DR
    from verity_vllm.definitions.numerics import trtllm_moe_twins as T

    rec = json.loads((outdir / "words.json").read_text())
    wdir = outdir / "words"
    bias = _words(wdir, "bias", np.uint32)
    _HOST.update(host_weights(rec["weight_seed"]))
    res: dict[str, Any] = {"weights_regenerated": {k: _sha(v.tobytes()) == rec["weight_sha256"][k] for k, v in _HOST.items()}}
    cs13 = _words(wdir, "cs13", np.uint32).reshape(NUM_EXPERTS, 2 * INTER // GROUP, HIDDEN // GROUP)
    res["cs13_is_s13_swapped"] = bool(all((cs13[e] == _w31(e)[1]).all() for e in range(NUM_EXPERTS)))
    res["cs2_is_s2"] = bool((_words(wdir, "cs2", np.uint32).reshape(-1) == _HOST["s2"].view(np.uint32).reshape(-1)).all())
    fix: dict[str, np.ndarray] = {"seed": np.array(rec["weight_seed"]), "bias": bias,
                                  "expert_sha256": np.array([_sha(b"".join(_HOST[k][e].tobytes() for k in ("w13", "w2", "s13", "s2")))
                                                             for e in range(NUM_EXPERTS)])}
    for key, case in rec["cases"].items():
        if not case.get("saved") or "error" in case:
            continue
        d, M = wdir / f"m{key}", case["M"]
        r: dict[str, Any] = {}
        logits = _words(d, "logits", np.uint32).reshape(M, NUM_EXPERTS)
        w, ids = T.router_rows(logits, bias, TOP_K, SCALE)
        ew = _words(d, "ew", np.uint16).reshape(M, TOP_K)
        r["router_weights"] = _cmp(ew, w)
        cb = chain_blocks(case)
        r["layout"] = {k: (v if isinstance(v, int) else (v and (v.get("file") if isinstance(v, dict) else len(v)))) for k, v in cb.items()}
        e2p, dev_ids = None, ids
        for t in cb["packed"]:
            b = _block(d, t)
            if b is None:
                continue
            i32 = b[:M * TOP_K * 4].view(np.int32)
            if e2p is None and (i32 >= 0).all() and (i32 < cb["P"]).all() and np.unique(i32).size == i32.size:
                e2p = i32
                continue
            pk = b[:M * TOP_K * 4].view(np.uint16).reshape(M, TOP_K, 2)
            topk = np.sort(pk[..., 1], axis=1)
            if (topk < NUM_EXPERTS).all() and (np.diff(topk, axis=1) > 0).all() and \
                    ((pk[..., 1].astype(np.int32) == ids).all() or "router_packed" not in r):
                r["router_packed"] = {"ids": _cmp(pk[..., 1].astype(np.int32), ids), "weights": _cmp(pk[..., 0], w), "file": t.get("file")}
                dev_ids = pk[..., 1].astype(np.int32)
        r["e2p_same_as_unfinalized"] = None if e2p is None else bool((e2p == _words(d, "e2p", np.int32).reshape(-1)).all())
        x = _words(d, "x", np.uint16).reshape(M, HIDDEN)
        a1q, a1s = np.load(d / "a1q.npy").reshape(M, HIDDEN), _words(d, "a1s", np.uint32).reshape(M, HIDDEN // GROUP)
        quants = {"Fp8GroupQuant_v1": DR.fp8_group_quant_row, "Fp8GroupQuantUe8m0_v1": DG.ue8m0_group_quant_row,
                  "FlashInferFp8Quant1x128_v1": DG.flashinfer_quant_1x128_row}
        r["prepare"] = {}
        for name, fn in quants.items():
            q, s = zip(*(fn(row) for row in x))
            r["prepare"][name] = {"q": _cmp(a1q, np.asarray(q, dtype=np.uint8)), "s": _cmp(a1s, np.asarray(s, dtype=np.uint32))}
        g1, g1s, act, acts = (_block(d, cb.get(k)) for k in ("g1", "g1s", "act", "acts"))
        npad = next((int(v) for v in (_block(d, t)[:4].view(np.int32)[0] for t in cb["counters"] if _block(d, t) is not None)
                     if M * TOP_K <= v <= cb["P"] and v % cb["tile"] == 0), None)
        r["padded_rows"] = npad
        if e2p is not None and npad is not None and g1 is not None and g1s is not None and act is not None and acts is not None:
            P1, rows = cb["P1"], e2p
            q1 = g1[:P1 * 2 * INTER].reshape(P1, 2 * INTER)[rows]
            s1 = g1s[:2 * INTER // GROUP * npad * 4].view(np.uint32).reshape(2 * INTER // GROUP, npad)[:, rows].T
            qa, sa = T.swiglu_rows(q1, s1)
            q2 = act[:P1 * INTER].reshape(P1, INTER)[rows]
            s2 = acts[:INTER // GROUP * npad * 4].view(np.uint32).reshape(INTER // GROUP, npad)[:, rows].T
            r["activation"] = {"q": _cmp(q2, qa), "s": _cmp(s2, sa)}
            ex = dev_ids.reshape(-1)
            tok = np.repeat(np.arange(M), TOP_K)
            experts = sorted(set(ex.tolist()))
            sel = {e: np.flatnonzero(ex == e) for e in experts}
            out1 = _gemms([(1, e, a1q[tok[sel[e]]], a1s[tok[sel[e]]]) for e in experts])
            m1q, m1s = np.empty_like(q1), np.empty_like(s1)
            for e, (q, s) in zip(experts, out1):
                m1q[sel[e]], m1s[sel[e]] = q, s
            r["gemm1"] = {"q": _cmp(q1, m1q), "s": _cmp(s1, m1s)}
            out2 = _gemms([(2, e, q2[sel[e]], s2[sel[e]]) for e in experts])
            m2 = np.empty((M * TOP_K, HIDDEN), dtype=np.uint16)
            for e, (y2,) in zip(experts, out2):
                m2[sel[e]] = y2
            g2 = _block(d, cb.get("g2"))
            dev2 = _words(d, "g2rows", np.uint16).reshape(M * TOP_K, HIDDEN)
            if g2 is not None:
                dev2 = g2[:cb["P2"] * HIDDEN * 2].view(np.uint16).reshape(cb["P2"], HIDDEN)[rows]
                r["gemm2"] = _cmp(dev2, m2)
            r["gemm2_vs_unfinalized_rows"] = _cmp(_words(d, "g2rows", np.uint16).reshape(M * TOP_K, HIDDEN), m2)
            sl = np.array([0, M * TOP_K - 1])
            fix.update({f"g{M}_x": a1q[tok[sl]], f"g{M}_sx": a1s[tok[sl]], f"g{M}_e": ex[sl], f"g{M}_q1": q1[sl], f"g{M}_s1": s1[sl],
                        f"g{M}_q2": q2[sl], f"g{M}_s2": s2[sl], f"g{M}_y2": dev2[sl, :FIX_COLS]})
        g2rows = _words(d, "g2rows", np.uint16).reshape(M, TOP_K, HIDDEN)
        y = _words(d, "y", np.uint16).reshape(M, HIDDEN)
        r["finalize"] = _cmp(y, T.finalize_rows(ew, g2rows))
        n = min(M, FIX_TOKENS)
        fix.update({f"r{M}_logits": logits[:n], f"r{M}_ew": ew[:n], f"r{M}_ids": dev_ids[:n], f"f{M}_w": ew[0],
                    f"f{M}_y": g2rows[0, :, :FIX_FINAL_COLS], f"f{M}_out": y[0, :FIX_FINAL_COLS]})
        res[key] = r
        print(f"[glm53-trtllm] compare M={M}: {json.dumps(r)[:1500]}", flush=True)
    _dump(outdir / "compare.json", res)
    np.savez_compressed(outdir / "fixture.npz", **fix)
    return res


# ---------------------------------------------------------------------------------------------------------------------- run
def run(out: str, min_driver: int, want_cc: str, want_sms: int, only: set[str]) -> dict[str, Any]:
    outdir = Path(out)
    outdir.mkdir(parents=True, exist_ok=True)
    cleared = served_defaults()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if only == {"compare"}:
        doc = {"schema": SCHEMA, "argv": sys.argv, "errors": {}}
        try:
            compare(outdir)
        except PROBE_ERRORS as e:
            doc["errors"]["compare"] = _error(e)
        print(f"GLM53-TRTLLM-MOE compare errors={json.dumps(doc['errors'])[:3000]}", flush=True)
        return doc
    if only == {"build"}:
        doc = {"schema": SCHEMA, "argv": sys.argv, "errors": {}}
        try:
            doc["build"] = build(outdir)
        except PROBE_ERRORS as e:
            doc["errors"]["build"] = _error(e)
        _dump(outdir / "build.json", doc)
        print(f"GLM53-TRTLLM-MOE build errors={sorted(doc['errors'])} {json.dumps(doc['errors'])[:1500]}", flush=True)
        return doc
    import torch
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config

    doc: dict[str, Any] = {"schema": SCHEMA, "argv": sys.argv, "env_cleared": cleared, "environment": G._environment(),
                           "gate": C.gate(min_driver, want_cc, want_sms), "errors": {}}
    print(f"[glm53-trtllm] gate {json.dumps(doc['gate'])}", flush=True)
    if not doc["gate"]["ok"]:
        _dump(outdir / "capture.json", doc)
        raise SystemExit(3)
    with set_current_vllm_config(VllmConfig(compilation_config=CompilationConfig(custom_ops=["all"]))), Hooks(outdir) as hooks, \
            Blocks() as blocks:
        from vllm.v1.worker.workspace import (
            init_workspace_manager,
            is_workspace_manager_initialized,
        )

        if not is_workspace_manager_initialized():
            init_workspace_manager(torch.device("cuda"))
        try:
            doc["served"] = B.served()
        except PROBE_ERRORS as e:
            doc["errors"]["served"] = _error(e)
        sel: dict[str, Any] = {}
        if "select" in only:
            try:
                sel = selection()
            except PROBE_ERRORS as e:
                doc["errors"]["select"] = _error(e)
            _dump(outdir / "selection.json", sel)
        tune_tokens = int(sel.get("tune_max_num_tokens") or 8192)
        if "words" in only:
            try:
                words(outdir, hooks, blocks)
            except PROBE_ERRORS as e:
                doc["errors"]["words"] = _error(e)
        if "time" in only:
            try:
                tm = timing(hooks, tune_tokens)
                tm["choices"] = hooks.choices
                _dump(outdir / "timing.json", tm)
            except PROBE_ERRORS as e:
                doc["errors"]["time"] = _error(e)
        if "sass" in only:
            try:
                _dump(outdir / "sass.json", sass(outdir, hooks))
            except PROBE_ERRORS as e:
                doc["errors"]["sass"] = _error(e)
        if "mufu" in only:
            try:
                _dump(outdir / "mufu.json", mufu_tables(outdir))
            except PROBE_ERRORS as e:
                doc["errors"]["mufu"] = _error(e)
        doc["cubins"], doc["libraries"] = hooks.cubins, sorted(set(hooks.libraries))
    if "words" in only and (outdir / "words.json").exists():
        try:
            compare(outdir)
        except PROBE_ERRORS as e:
            doc["errors"]["compare"] = _error(e)
    try:
        import flashinfer
        import vllm

        doc["versions"] = {"vllm": vllm.__version__, "flashinfer": flashinfer.__version__, "torch": torch.__version__,
                           "flashinfer_source": inspect.getsourcefile(flashinfer)}
    except PROBE_ERRORS as e:
        doc["errors"]["versions"] = _error(e)
    _dump(outdir / "capture.json", doc)
    print(f"GLM53-TRTLLM-MOE done errors={sorted(doc['errors'])}", flush=True)
    for k, v in doc["errors"].items():
        print(f"[glm53-trtllm] error {k}: {v[:1500]}", flush=True)
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GLM-5.3's experts as vLLM serves them on cc 10.x: FlashInfer TRT-LLM's fused MoE")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-driver", type=int, default=575)
    ap.add_argument("--want-cc", default="10.3")
    ap.add_argument("--want-sms", type=int, default=148)
    ap.add_argument("--only", default=",".join(PHASES), help=f"comma list of phases: {', '.join(PHASES)}; or build or compare alone, no GPU")
    a = ap.parse_args(argv)
    doc = run(a.out, a.min_driver, a.want_cc, a.want_sms, set(a.only.split(",")))
    return 0 if not doc["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())

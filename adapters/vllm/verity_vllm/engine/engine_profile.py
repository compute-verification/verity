"""Execution profile (CONTRACT.md §2 / §2.1) of the engines the adapter builds.

Everything that decides *what vLLM runs* lives here so that every engine is
constructed from one place.  The declared flags are ``engine.env.ENGINE``, each with
its reason in ``engine.env.REASONS``; batch invariance is the row's execution label's
(``engine.served``), and a served Commit reads every switch back (``engine.served.require``).

Import this module *before* ``vllm`` so the environment is set first.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

from verity_vllm import settings
from verity_vllm.engine.profiles.engine_pin import CONTENT, checkpoint_digest, checkpoint_entries, checkpoints_hf_home
from verity_vllm.engine import env, handle
from verity_vllm.engine.profiles.cases import CASES
from verity_vllm.log import init_logger
from verity_vllm.records.schema_ids import ENGINE_PROFILE_SCHEMA

__all__ = ["ENGINE_SEED", "apply_env", "checkpoint_for", "engine_kwargs", "profile_id_of", "verify_local_weights"]

logger = init_logger(__name__)

MAX_MODEL_LEN = 4096
GPU_MEMORY_UTILIZATION = 0.80


def snapshot_dir(hf_home: str, repo: str, revision: str) -> Path:
    return Path(hf_home) / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def max_model_len_for(cp: dict[str, Any]) -> int:
    """[coverage cov-ln, additive] `MAX_MODEL_LEN` capped at the checkpoint's `max_position_embeddings` (its config.json) when that
    is smaller: vLLM refuses `max_model_len` above the derived maximum (Pythia-160M: 2048) unless `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
    is set, which would let positions run past the rotary table.  Every earlier case (SmolLM2 8192, Qwen2.5 32768, Gemma-2 8192,
    Phi-3 4096) keeps 4096, so their profile ids are unchanged; the value is recorded in versions.json / run.json as before."""
    try:
        cfg = json.loads((Path(cp["local_path"]) / "config.json").read_text())
    except (OSError, ValueError, KeyError):
        return MAX_MODEL_LEN
    mpe = cfg.get("max_position_embeddings")
    if isinstance(mpe, (int, float)) and 0 < int(mpe) < MAX_MODEL_LEN:
        return int(mpe)
    return MAX_MODEL_LEN


def apply_env() -> dict[str, str]:
    return env.apply_engine(checkpoints_hf_home())


def load_checkpoints(path: str | Path) -> dict[str, dict[str, Any]]:
    return {c["repo"]: c for c in checkpoint_entries(path)}


def checkpoint_for(case: str, checkpoints_path: str | Path) -> dict[str, Any]:
    if case in CASES:
        repo = CASES[case]["repo"]
        cp = load_checkpoints(checkpoints_path)[repo]
        # read by repo, the later of two pins wins: a second revision of the case's repo would be served without a word.
        # Pins at one revision (a repo under two roles) are one checkpoint and pass.
        revisions = [str(c.get("revision")) for c in checkpoint_entries(checkpoints_path) if c.get("repo") == repo]
        if len(set(revisions)) > 1:
            raise SystemExit(f"case {case!r}: {len(revisions)} pins of {repo} differ in revision "
                             f"({', '.join(r[:12] for r in revisions)}); a fixed case reads its checkpoint by repo, "
                             "so the manifest pins one revision of that repo")
    else:
        # a role of the manifest (an entry added to `manifests/checkpoints.json` by hand, or by `fp8-checkpoint pin` or
        # `int8-checkpoint pin` for a recipe pin) carries `role == case`
        matches = [c for c in checkpoint_entries(checkpoints_path) if c.get("role") == case]
        if not matches:
            raise SystemExit(f"case {case!r}: not in CASES and no checkpoints.json entry with role {case!r}")
        if len(matches) > 1:
            raise SystemExit(f"case {case!r}: {len(matches)} pins carry role {case!r} "
                             f"({', '.join(str(c.get('revision'))[:12] for c in matches)}); a role names one checkpoint, "
                             "so another revision of a model is pinned under a role of its own")
        cp = matches[0]
    # a recipe pin (fp8_checkpoint, int8_checkpoint) is made on the pod, never downloaded: its snapshot is there or not
    if not (cp.get("downloaded") or cp.get("recipe")) or not cp.get("local_path"):
        raise SystemExit(f"{cp['repo']} is not downloaded on this pod (manifest says resolve-only)")
    local = str(cp.get("revision", "")).startswith(CONTENT)
    if Path(cp["local_path"]).exists():
        if local and (found := CONTENT + checkpoint_digest(cp["local_path"])) != cp["revision"]:
            raise SystemExit(f"{cp['repo']}: its files hash to {found}, not its pin's revision {cp['revision']}")
        return cp
    # the manifest's local_path is the HF cache it names (checkpoints_hf_home); a pin made or fetched under this process's
    # HF_HOME, which `apply_env` leaves as it found it, is the same revision's snapshot there
    hf_home = settings.HF_HOME
    here = snapshot_dir(hf_home, cp["repo"], str(cp["revision"])) if hf_home and cp.get("revision") and not local else None
    if here is None or not here.is_dir():
        raise SystemExit(f"{cp['repo']}: local snapshot {cp['local_path']} missing"
                         + (f", and none of its revision at {here} (HF_HOME)" if here is not None else ""))
    return {**cp, "local_path": str(here)}


def verify_local_weights(cp: dict[str, Any]) -> None:
    """Fail loudly if the snapshot on disk does not match the frozen shas (contract §1)."""
    local = Path(cp["local_path"])
    for fname, sha in cp["safetensors_sha256"].items():
        h = hashlib.sha256()
        with (local / fname).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        if h.hexdigest() != sha:
            raise SystemExit(f"{fname}: sha256 {h.hexdigest()} != frozen {sha}")


#: vLLM's engine seed (`LLM(seed=...)`) for every profile; the manifest records it in `engine_kwargs`.
ENGINE_SEED = 0


def engine_kwargs(cp: dict[str, Any], *, replay: bool, seed: int, enforce_eager: bool = False, custom_ops: str | None = None,
                  max_num_batched_tokens: int | None = None,
                  tensor_parallel_size: int | None = 1, quantization: str | None = None) -> dict[str, Any]:
    """LLM(...) kwargs: stock defaults (``enforce_eager`` is a declared flag for the
    eager serving profile row, §15.5; ``custom_ops`` = ``"all"`` keeps vLLM's CUDA custom ops
    inside the compiled forward instead of inductor-generated kernels, another declared flag / new
    profile row; ``max_num_batched_tokens`` is a declared scheduler flag, used by the varied-batch
    cases (M2) to change batch composition).
    ``tensor_parallel_size`` > 1 (a profile port's
    ``parallelism.tensor_parallel_size``) is a declared serving flag: the model is sharded over that
    many GPUs (vLLM's multiprocess executor; the engine core stays in-process). The key is absent at 1 so
    earlier profile ids are unchanged.
    ``replay`` is False at every call and True is refused: there is no replay engine, the replay
    evaluates a Build (``check/replay``)."""
    if replay:
        raise ValueError("engine_kwargs(replay=True): there is no replay engine; the replay evaluates a Build (check/replay), "
                         "so an engine is built with replay=False")
    kw: dict[str, Any] = {
        "model": cp["local_path"],
        "tokenizer": cp["local_path"],
        "dtype": "bfloat16",
        "seed": seed,
        "max_model_len": max_model_len_for(cp),
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "trust_remote_code": False,
    }
    if tensor_parallel_size is not None and int(tensor_parallel_size) > 1:
        kw["tensor_parallel_size"] = int(tensor_parallel_size)
    if quantization:
        # `--quantization fp8` (the b1-fp8 port) is a declared
        # serving flag (LLM(quantization=...)); the key is absent when unset so earlier profile ids are unchanged.
        kw["quantization"] = str(quantization)
    if max_num_batched_tokens is not None:
        kw["max_num_batched_tokens"] = int(max_num_batched_tokens)
    if enforce_eager:
        kw["enforce_eager"] = True
    if custom_ops:
        kw["compilation_config"] = {"custom_ops": [custom_ops]}
    return kw


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def gpu_info() -> dict[str, Any]:
    import torch

    props = torch.cuda.get_device_properties(0)
    drv = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    pod = settings.raw("RUNPOD_POD_ID")
    return {
        "name": props.name,
        "count": torch.cuda.device_count(),
        "driver": drv,
        "compute_capability": f"{props.major}.{props.minor}",
        "pod": os.uname().nodename if pod is None else pod,
        "total_memory_gb": round(props.total_memory / 2**30, 2),
        # W1cF F7/F10: the batch-invariant GEMM specialises on the SM count (NUM_SMS); a verifier on a
        # different device reports `specialised: NUM_SMS` for its PTX rather than a mismatch.
        "multi_processor_count": int(props.multi_processor_count),
        # the tuned-GEMM arch family vLLM selects its batch-invariant GEMM table by, from vLLM's OWN function on this
        # device's capability (None = no table = default tiling, e.g. Ampere): the fold's GEMM target selection
        # (verity_vllm.program.frontend.gemm_targets) checks the record against it.
        "tuned_gemm_arch_family": _tuned_gemm_arch_family(props.major, props.minor),
    }


def _tuned_gemm_arch_family(major: int, minor: int):
    try:
        from vllm.model_executor.determinism.batch_invariant_configs import (
            _get_tuned_matmul_arch_family,
        )
        from vllm.platforms.interface import DeviceCapability

        return _get_tuned_matmul_arch_family(DeviceCapability(int(major), int(minor)))
    except Exception as e:  # noqa: BLE001  (another vLLM layout: the field is absent, not guessed)
        logger.debug("vLLM gave no tuned-GEMM arch family for capability %r.%r: %r", major, minor, e)
        return "<unavailable>"


def dist_identity(name: str) -> dict[str, Any]:
    """Identity of an installed distribution: version, sha256 of its RECORD (every installed file with
    its hash: an installation fingerprint), pip's ``direct_url.json`` and, when that names a local wheel
    file that still exists, the wheel's sha256."""
    import importlib.metadata as md

    try:
        dist = md.distribution(name)
    except md.PackageNotFoundError:
        return {"installed": False}
    out: dict[str, Any] = {"installed": True, "version": dist.version, "record_sha256": None, "direct_url": None, "wheel_sha256": None}
    rec = dist.read_text("RECORD")
    if rec:
        out["record_sha256"] = hashlib.sha256(rec.encode()).hexdigest()
    du = dist.read_text("direct_url.json")
    if du:
        try:
            d = json.loads(du)
        except ValueError:
            d = {}
        url = d.get("url")
        out["direct_url"] = url
        info = d.get("archive_info")
        h = info.get("hash") if info else None
        if isinstance(h, str) and h.startswith("sha256="):
            out["wheel_sha256"] = h.split("=", 1)[1]
        if out["wheel_sha256"] is None and isinstance(url, str) and url.startswith("file://"):
            p = Path(url[len("file://"):])
            if p.is_file():
                hh = hashlib.sha256()
                with p.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 22), b""):
                        hh.update(chunk)
                out["wheel_sha256"] = hh.hexdigest()
    return out


def software_info(wheel_sha256: str | None, vllm_commit: str | None) -> dict[str, Any]:
    import importlib.metadata as md

    import torch
    import vllm

    def ver(name: str) -> str | None:
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    return {
        "vllm": {"version": vllm.__version__, "wheel_sha256": wheel_sha256, "commit": vllm_commit},
        "python": {
            "version": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "triton": ver("triton"),
            "flashinfer": ver("flashinfer-python"),
            "xformers": ver("xformers"),
            "transformers": ver("transformers"),
        },
        # W1cF F7: installation identities (dist_identity):
        # version, sha256 of the dist's RECORD (every installed file with its hash), pip's direct_url and, when
        # the installed wheel file is still present, its sha256 (the caller-supplied wheel_sha256 above is a claim).
        "dists": {name: dist_identity(name) for name in ("vllm", "torch", "triton")},
    }


def breakable_cudagraph() -> bool:
    """Whether this process's vLLM runs breakable CUDA graphs: ``VLLM_USE_BREAKABLE_CUDAGRAPH`` as vllm/envs.py parses it (``== "1"``),
    which `VllmConfig._maybe_enable_breakable_cudagraph` sets for the architectures vLLM serves that way unless it is set."""
    return env.snapshot().get("VLLM_USE_BREAKABLE_CUDAGRAPH") == "1"


def effective_compilation(llm: Any) -> dict[str, Any]:
    vc = handle.engine_of(llm).vllm_config
    cc = vc.compilation_config
    return {
        "mode": str(getattr(cc, "mode", None)),
        "cudagraph_mode": str(getattr(cc, "cudagraph_mode", None)),
        "enforce_eager": bool(vc.model_config.enforce_eager),
        "breakable_cudagraph": breakable_cudagraph(),
        "capture_sizes": sorted(int(s) for s in (getattr(cc, "cudagraph_capture_sizes", None) or [])),
        "model_runner": "v2" if vc.use_v2_model_runner else "v1",
        "custom_ops": list(getattr(cc, "custom_ops", [])),
        "optimization_level": int(getattr(vc, "optimization_level", -1)),
    }


def cache_info(llm: Any) -> dict[str, Any]:
    """Effective KV-cache flags (§15.8: 'prefix caching enabled' is recorded as the effective
    value, and whether the recorded workload hit it is the served run's `workload_exercised.json`)."""
    vc = handle.engine_of(llm).vllm_config
    cc = vc.cache_config
    return {
        "enable_prefix_caching": bool(cc.enable_prefix_caching),
        "block_size": int(cc.block_size),
        "kv_cache_dtype": str(getattr(cc, "cache_dtype", "auto")),
        "enable_chunked_prefill": bool(getattr(vc.scheduler_config, "enable_chunked_prefill", False)),
        "max_num_seqs": int(getattr(vc.scheduler_config, "max_num_seqs", 0)),
        "max_num_batched_tokens": int(getattr(vc.scheduler_config, "max_num_batched_tokens", 0)),
    }


def _backends_of_runner(runner: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"attention": None, "linear": None, "moe": None, "sampler": None}
    model = runner.get_model()
    for name, mod in model.named_modules():
        impl = getattr(mod, "impl", None)
        if impl is not None and hasattr(mod, "kv_cache_spec") or (impl is not None and name.endswith(".attn")):
            out["attention"] = f"{impl.__class__.__module__}.{impl.__class__.__name__}"
            break
    out["linear"] = (
        "vllm.model_executor.determinism.batch_invariant.linear_batch_invariant (triton matmul_persistent)"
        if settings.raw("VLLM_BATCH_INVARIANT") == "1"
        else "UnquantizedLinearMethod._gemm_impl"
    )
    sampler = getattr(runner, "sampler", None)
    out["sampler"] = f"{sampler.__class__.__module__}.{sampler.__class__.__name__}" if sampler else None
    return out


def _backends_probe(worker: Any) -> dict[str, Any]:
    """Runs inside a TP worker process (``LLM.collective_rpc`` with a callable): read-only class names of
    the layers that ran, plus the collective implementation the TP group chose."""
    out = _backends_of_runner(worker.model_runner)
    try:
        from vllm.distributed import parallel_state as ps

        tp = ps.get_tp_group()
        comm = getattr(tp, "device_communicator", None)
        ca = getattr(comm, "ca_comm", None)
        out["tp_rank"] = int(tp.rank_in_group)
        out["tp_world_size"] = int(tp.world_size)
        out["all_reduce"] = {
            "device_communicator": f"{comm.__class__.__module__}.{comm.__class__.__name__}" if comm is not None else None,
            "custom_allreduce": None if ca is None else {"class": ca.__class__.__name__, "disabled": bool(getattr(ca, "disabled", False)),
                                                          "max_size_bytes": int(getattr(ca, "max_size", 0))},
            "symm_mem": getattr(comm, "symm_mem_comm", None) is not None and not getattr(getattr(comm, "symm_mem_comm", None), "disabled", True),
            "quick_allreduce": getattr(comm, "qr_comm", None) is not None and not getattr(getattr(comm, "qr_comm", None), "disabled", True),
            "flashinfer_allreduce": getattr(comm, "fi_allreduce_fusion", None) is not None,
            "pynccl": getattr(comm, "pynccl_comm", None) is not None and not getattr(getattr(comm, "pynccl_comm", None), "disabled", True),
            "nccl_env": {k: held for k in ("NCCL_ALGO", "NCCL_PROTO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS", "NCCL_NTHREADS",
                                           "NCCL_BUFFSIZE", "NCCL_LAUNCH_MODE") if (held := settings.raw(k)) is not None},
        }
    except Exception as e:  # noqa: BLE001
        out["tp_error"] = repr(e)
    return out


def backends_info(llm: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"attention": None, "linear": None, "moe": None, "sampler": None}
    try:
        tp = int(handle.engine_of(llm).vllm_config.parallel_config.tensor_parallel_size)
        if tp > 1:
            # the model lives in the worker processes: ask rank 0 (all ranks run the same classes), through the `vllm.LLM`
            # a `verity_vllm.LLM` holds, since the wrapper has no `collective_rpc` of its own
            per_rank = getattr(llm, "vllm", llm).collective_rpc(_backends_probe)
            out = dict(per_rank[0])
            out["ranks"] = len(per_rank)
            out.pop("tp_rank", None)
            return out
        out = _backends_of_runner(handle.model_runner(llm))
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
    return out


def build_manifest(
    *,
    case: str,
    cp: dict[str, Any],
    llm: Any,
    wheel_sha256: str | None,
    vllm_commit: str | None,
    adapter_revision: str,
    interception: str,
    sampling: dict[str, Any],
    env_flags: dict[str, str],
    enforce_eager: bool = False,
    custom_ops: str | None = None,
    max_num_batched_tokens: int | None = None,
    request_order: str = "workload",
    engine_overrides: dict[str, Any] | None = None,
    tensor_parallel_size: int = 1,
    quantization: str | None = None,
) -> dict[str, Any]:
    sw = software_info(wheel_sha256, vllm_commit)
    kw = {k: v for k, v in engine_kwargs(cp, replay=False, seed=ENGINE_SEED, enforce_eager=enforce_eager, custom_ops=custom_ops,
                                         max_num_batched_tokens=max_num_batched_tokens,
                                         tensor_parallel_size=tensor_parallel_size,
                                         quantization=quantization).items() if k not in ("model", "tokenizer")}
    # declared engine overrides are part of the profile (they change the profile id) and are replayed under the same values
    if engine_overrides:
        kw.update(engine_overrides)
    doc = {
        "schema": ENGINE_PROFILE_SCHEMA,
        "case": case,
        "model": {
            "repo": cp["repo"],
            "revision": cp["revision"],
            "weights_sha256": dict(cp["safetensors_sha256"]),
            "config_sha256": cp.get("config_sha256"),
        },
        "vllm": sw["vllm"],
        "python": sw["python"],
        "dists": sw["dists"],
        "gpu": gpu_info(),
        "dtype": "bfloat16",
        # the declared quantization scheme (None = the bf16 profiles; "fp8" = the b1-fp8 port,
        # vLLM online per-tensor weight quantisation + dynamic per-token activation quantisation); the harness's C0
        # check compares this field with the port's `quantization`
        "quantization": (str(quantization) if quantization else None),
        "backends": backends_info(llm),
        "parallelism": {"tensor_parallel_size": int(tensor_parallel_size), "pipeline_parallel_size": 1},
        "compilation": effective_compilation(llm),
        "cache": cache_info(llm),
        "engine_flags": dict(env_flags),
        "engine_kwargs": kw,
        "sampling": sampling,
        "adapter": {"revision": adapter_revision, "interception": interception},
        **({"engine_overrides": dict(engine_overrides)} if engine_overrides else {}),
    }
    if request_order != "workload":
        # varied batch composition (M2): the workload's requests are submitted in another order;
        # key present only when non-default so earlier profile ids are unchanged
        doc["workload_order"] = request_order
    return doc


def profile_id_of(manifest: dict[str, Any]) -> str:
    from verity.circuits.codec import canonical_json
    return hashlib.sha256(canonical_json(manifest)).hexdigest()[:12]

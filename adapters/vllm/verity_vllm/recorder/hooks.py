"""Data: every site where the adapter hooks vLLM, per build, and the one way to install them."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Literal

from ..errors import Refused


@dataclass(frozen=True, kw_only=True)
class HookSite:
    """Attribute ``attribute`` (dotted within the module) of module ``module`` at vLLM build ``build``, hooked for
    ``role``: wrapped while serving (``around``), replaced by an engine pin (``pin``), or in the replay: a step's part
    whose launches are observed (``phase``), a part of a phase whose launches the plan names (``pass``: one of the
    model's passes, its head's row gather and sampling included), a Python entry observed as one launch (``entry``), or
    the registered body of dispatcher op ``role``, re-entered so its launches are observed (``reenter``)."""

    build: str
    role: str
    module: str
    attribute: str
    kind: Literal["around", "pin", "phase", "pass", "entry", "reenter"]


_D9105EA80 = "d9105ea8001e0a6d77a96327d17515bb5791fb36"
_CORE = "vllm.v1.engine.core"
_SCHEDULER = "vllm.v1.core.sched.scheduler"
_DSA = "vllm.models.deepseek_v32.attention"
_RUNNER = "vllm.v1.worker.gpu.model_runner"
_SPECULATOR = "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator"
_BUFFERS = "vllm.v1.worker.gpu.buffer_utils"
_ATTENTION = "vllm.model_executor.layers.attention.attention"
_MOE = "vllm.model_executor.layers.fused_moe.runner.moe_runner"
# binds DeepGEMM's logits at its import: the indexer calls them by these names
_INDEXER = "vllm.model_executor.layers.sparse_attn_indexer"
# imports the extension that registers the `_C` ops, so its `torch.ops._C` holds them once it has run
_CUDA = "vllm.platforms.cuda"


def _at(role: str, module: str, attribute: str, kind: Literal["around", "pin", "phase", "pass", "entry", "reenter"]) -> HookSite:
    return HookSite(build=_D9105EA80, role=role, module=module, attribute=attribute, kind=kind)


SITES: tuple[HookSite, ...] = (
    _at("engine-core-add-request", _CORE, "EngineCore.add_request", "around"),
    _at("engine-core-step", _CORE, "EngineCore.step", "around"),
    _at("engine-core-step-batch-queue", _CORE, "EngineCore.step_with_batch_queue", "around"),
    _at("scheduler-add-request", _SCHEDULER, "Scheduler.add_request", "around"),
    _at("scheduler-schedule", _SCHEDULER, "Scheduler.schedule", "around"),
    _at("scheduler-update-from-output", _SCHEDULER, "Scheduler.update_from_output", "around"),
    _at("scheduler-finish-requests", _SCHEDULER, "Scheduler.finish_requests", "around"),
    _at("block-pool-new-blocks", "vllm.v1.core.block_pool", "BlockPool.get_new_blocks", "around"),
    _at("topp-split", "vllm.v1.sample.ops.topk_topp_triton", "_apply_topp_split", "pin"),
    _at("nccl-communicator", "vllm.distributed.device_communicators.pynccl", "PyNcclCommunicator.__init__", "pin"),
    _at("nccl-all-reduce", "vllm.distributed.device_communicators.cuda_communicator", "CudaCommunicator.all_reduce",
        "pin"),
    _at("dsa-topk-prefill", _CUDA, "torch.ops._C.top_k_per_row_prefill", "pin"),
    _at("dsa-topk-decode", _CUDA, "torch.ops._C.top_k_per_row_decode", "pin"),
    _at("dsa-topk-persistent", _CUDA, "torch.ops._C.persistent_topk", "pin"),
    _at("dsa-topk-cooperative", _CUDA, "torch.ops._C.cooperative_topk", "pin"),
    _at("dsa-norm-rope", _DSA, "fused_norm_rope", "pin"),
    _at("dsa-forward", _DSA, "DeepseekV32Attention.forward", "pin"),
    _at("dsa-eager", _DSA, "DeepseekV32Attention._sparse_indexer_and_attn", "pin"),
    _at("dsa-draft-topk", "vllm.models.deepseek_v32.nvidia.mtp", "DeepseekV32MultiTokenPredictor.compact_topk_indices",
        "pin"),
    _at("uva-buffer", _BUFFERS, "UvaBuffer.__init__", "pin"),
    _at("uva-buffer-pool", _BUFFERS, "UvaBufferPool.copy_to_uva", "pin"),
    _at("forward", _RUNNER, "GPUModelRunner.execute_model", "phase"),
    _at("sample-and-draft", _RUNNER, "GPUModelRunner.sample_tokens", "phase"),
    _at("target-forward", "vllm.models.deepseek_v32.nvidia.model", "DeepseekV32Model.forward", "pass"),
    _at("target-head", _RUNNER, "GPUModelRunner.sample", "pass"),
    _at("draft-prefill", _SPECULATOR, "AutoRegressiveSpeculator._prefill", "pass"),
    _at("draft-decode", _SPECULATOR, "AutoRegressiveSpeculator._generate_draft", "pass"),
    _at("vllm.unified_attention_with_output", _ATTENTION, "unified_attention_with_output", "reenter"),
    _at("vllm.unified_kv_cache_update", _ATTENTION, "unified_kv_cache_update", "reenter"),
    _at("vllm.moe_forward", _MOE, "_moe_forward", "reenter"),
    _at("vllm.moe_forward_shared", _MOE, "_moe_forward_shared", "reenter"),
    _at("py.ll_bf16_gemm", "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16", "ll_bf16_gemm", "entry"),
    _at("py.trtllm_batch_decode_with_kv_cache_mla", "flashinfer.decode", "trtllm_batch_decode_with_kv_cache_mla", "entry"),
    _at("py.trtllm_fp8_block_scale_moe", "flashinfer.fused_moe", "trtllm_fp8_block_scale_moe", "entry"),
    _at("py.trtllm_ragged_attention_deepseek", "flashinfer.prefill", "trtllm_ragged_attention_deepseek", "entry"),
    _at("py.fused_q_cutedsl", "vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl", "fused_q_cutedsl", "entry"),
    _at("py.flash_attn_varlen_func", "vllm.vllm_flash_attn", "flash_attn_varlen_func", "entry"),
    _at("py.fp8_fp4_mqa_logits", _INDEXER, "fp8_fp4_mqa_logits", "entry"),
    _at("py.fp8_fp4_paged_mqa_logits", _INDEXER, "fp8_fp4_paged_mqa_logits", "entry"),
    _at("py.build_topk_mask", "vllm.model_executor.layers.attention.sparse_mla_attention", "_build_topk_mask", "entry"),
)
"""Every site; no two share a build and a role."""


def site(sites: Sequence[HookSite], role: str) -> HookSite:
    """The site of ``role`` among one build's ``sites``. Refused ``hook-site-missing`` where they hold none."""
    for s in sites:
        if s.role == role:
            return s
    raise Refused("hook-site-missing", f"no site of role {role} among {sorted({s.build for s in sites})}")


def install(sites: Sequence[HookSite], wrappers: Mapping[str, Callable[[Any], Any]]) -> Callable[[], None]:
    """Replace the site among one build's ``sites`` of each role of ``wrappers`` with ``wrappers[role](original)``; the
    returned function restores them. A site's module that is not yet imported is wrapped when it is, before any of its callers
    runs. Refused ``hook-site-missing`` naming the module and attribute: before anything is wrapped for an imported
    module, at its import for one imported later. A wrapper's own refusal undoes what was wrapped. Nothing is hooked at
    import of this module."""
    found = [site(sites, role) for role in wrappers]
    for s in found:
        if s.module in sys.modules:
            _owner(sys.modules[s.module], s)
    undo: list[Callable[[], None]] = []

    def restore() -> None:
        while undo:
            undo.pop()()
    later: dict[str, list[tuple[HookSite, Callable[[Any], Any]]]] = {}
    try:
        for s in found:
            if s.module in sys.modules:
                undo.append(_wrap(sys.modules[s.module], s, wrappers[s.role]))
            else:
                later.setdefault(s.module, []).append((s, wrappers[s.role]))
    except Refused:
        restore()
        raise
    for module, each in later.items():
        finder = _OnImport(module, each, undo)
        sys.meta_path.insert(0, finder)
        undo.append(finder.disarm)
    return restore


def in_force(sites: Sequence[HookSite], roles: Iterable[str]) -> bool:
    """Whether every site among one build's ``sites`` of ``roles`` is wrapped in this process, or waits for its module, which the
    installed packages hold, to be imported."""
    for role in roles:
        s = site(sites, role)
        module = sys.modules.get(s.module)
        if module is not None:
            owner, name = _owner(module, s)
            if getattr(getattr(owner, name), "verity_role", None) != role:
                return False
        elif not any(isinstance(f, _OnImport) and s in f.sites for f in sys.meta_path) \
                or importlib.util.find_spec(s.module) is None:
            return False
    return True


def _owner(module: ModuleType, s: HookSite) -> tuple[Any, str]:
    *path, name = s.attribute.split(".")
    owner: Any = module
    for part in path:
        owner = getattr(owner, part, None)
    if owner is None or not hasattr(owner, name):
        raise Refused("hook-site-missing", f"{s.module}.{s.attribute} (role {s.role}) at vLLM {s.build}")
    return owner, name


def _wrap(module: ModuleType, s: HookSite, make: Callable[[Any], Any]) -> Callable[[], None]:
    owner, name = _owner(module, s)
    own = vars(owner).get(name, _ABSENT) if hasattr(owner, "__dict__") else _ABSENT
    replacement = make(getattr(owner, name))
    replacement.verity_role = s.role
    setattr(owner, name, staticmethod(replacement) if isinstance(own, staticmethod) else replacement)

    def restore() -> None:
        if own is _ABSENT:
            delattr(owner, name)
        else:
            setattr(owner, name, own)
    return restore


_ABSENT = object()


class _OnImport(importlib.abc.MetaPathFinder):
    """Finds ``module`` as the path finder would and wraps each of its sites once the module's own code has run."""

    def __init__(self, module: str, each: Sequence[tuple[HookSite, Callable[[Any], Any]]],
                 undo: list[Callable[[], None]]) -> None:
        self.module, self.each, self.undo = module, tuple(each), undo
        self.sites = tuple(s for s, _ in each)

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        if name != self.module:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        run = spec.loader.exec_module

        def exec_module(module: ModuleType) -> None:
            run(module)
            if self in sys.meta_path:       # a spec found and never executed (`importlib.util.find_spec`) wraps nothing
                self.disarm()
                for s, make in self.each:
                    self.undo.append(_wrap(module, s, make))
        spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec

    def disarm(self) -> None:
        if self in sys.meta_path:
            sys.meta_path.remove(self)

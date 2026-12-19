"""The engine pins: what serving arms so a value the hardware would otherwise decide is canonical. A kernel names the
pins its own launches rest on (`kernels.kernel.pins`); `ENGINE` are those no kernel names, which every served epoch
rests on. The recorder arms them and the advice's header states the armed ones by name."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Pin:
    """Engine pin ``name``, armed by replacing the hook sites of ``roles`` with what ``wrappers`` (``module:function``,
    a function of the `Configuration` to a wrapper factory per role) makes and setting ``environment`` in the process."""

    name: str
    roles: tuple[str, ...]
    environment: tuple[tuple[str, str], ...]
    wrappers: str
    why: str


# vLLM's NCCL settings for batch invariance (`override_envs_for_invariance`)
NCCL: tuple[tuple[str, str], ...] = (
    ("NCCL_LAUNCH_MODE", "GROUP"), ("NCCL_COLLNET_ENABLE", "0"), ("NCCL_NVLS_ENABLE", "0"),
    ("NCCL_P2P_NET_DISABLE", "1"), ("NCCL_MIN_NCHANNELS", "1"), ("NCCL_MAX_NCHANNELS", "1"), ("NCCL_PROTO", "Simple"),
    ("NCCL_ALGO", "allreduce:tree"), ("NCCL_NTHREADS", "1"), ("NCCL_SOCKET_NTHREADS", "1"),
)

_ARM = "verity_vllm.recorder.arming:"

TOPP_SPLITS = Pin(
    name="topp-splits", roles=("topp-split",), environment=(), wrappers=f"{_ARM}topp_splits",
    why="where the sampler takes the split top-p pipeline, it runs at the split count a lone row gets, whatever the "
        "batch's size; whether it takes that pipeline still depends on the batch")
CAPTURED_KV_WRITES = Pin(
    name="captured-kv-writes", roles=("dsa-norm-rope", "dsa-forward", "dsa-eager", "dsa-draft-topk"), environment=(),
    wrappers=f"{_ARM}captured_kv_writes",
    why="a step replaying a breakable CUDA graph writes the KV cache and reads the draft passes' top-k rows as an eager "
        "step does")
NCCL_ALGORITHM = Pin(
    name="nccl-algorithm", roles=("nccl-communicator", "nccl-all-reduce"), environment=NCCL,
    wrappers=f"{_ARM}nccl_algorithm",
    why="every all-reduce a group's communicator runs (`vllm.all_reduce`) runs on NCCL, never the custom, FlashInfer or "
        "symmetric-memory all-reduce it picks by the tensor's size, on a communicator built under `NCCL`: one channel, "
        "the tree algorithm, the Simple protocol, NVLS and CollNet off")
CANONICAL_DSA_TOPK = Pin(
    name="canonical-dsa-topk",
    roles=("dsa-topk-prefill", "dsa-topk-decode", "dsa-topk-persistent", "dsa-topk-cooperative"), environment=(),
    wrappers=f"{_ARM}canonical_dsa_topk",
    why="the indexer's top-k selectors write each row's top-k set in ascending index order, with a tie at the k-th "
        "score going to the smaller index: the canonical selectors the configuration's build names replace vLLM's, "
        "whose rows past top-k keys are placed by shared-memory atomics")

DEVICE_STAGED_INPUTS = Pin(
    name="device-staged-inputs", roles=("uva-buffer", "uva-buffer-pool"), environment=(),
    wrappers=f"{_ARM}device_staged_inputs",
    why="the device reads every input the model runner stages from a device copy of the pinned host buffer, made by "
        "DMA when vLLM stages it, never through a device view of host memory, which a confidential-computing device "
        "can read stale")

ENGINE: tuple[Pin, ...] = (TOPP_SPLITS, CAPTURED_KV_WRITES, DEVICE_STAGED_INPUTS)
"""The pins of the sampler, the step's replay of a CUDA graph and the runner's input staging, which no kernel launches."""

PINS: tuple[Pin, ...] = (TOPP_SPLITS, CAPTURED_KV_WRITES, NCCL_ALGORITHM, CANONICAL_DSA_TOPK, DEVICE_STAGED_INPUTS)
"""Every engine pin."""

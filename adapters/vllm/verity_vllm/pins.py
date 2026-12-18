"""The engine pins: what serving arms so a value the hardware would otherwise decide is canonical. Kernels name these
objects, the recorder arms them and the advice's header states the armed ones by name."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Pin:
    """Engine pin ``name``, armed by replacing the hook sites of ``roles`` and setting ``environment`` in the process;
    ``unarmable`` says why no way to arm it is known, None where one is."""

    name: str
    roles: tuple[str, ...]
    environment: tuple[tuple[str, str], ...]
    why: str
    unarmable: str | None


# vLLM's NCCL settings for batch invariance (`override_envs_for_invariance`)
NCCL: tuple[tuple[str, str], ...] = (
    ("NCCL_LAUNCH_MODE", "GROUP"), ("NCCL_COLLNET_ENABLE", "0"), ("NCCL_NVLS_ENABLE", "0"),
    ("NCCL_P2P_NET_DISABLE", "1"), ("NCCL_MIN_NCHANNELS", "1"), ("NCCL_MAX_NCHANNELS", "1"), ("NCCL_PROTO", "Simple"),
    ("NCCL_ALGO", "allreduce:tree"), ("NCCL_NTHREADS", "1"), ("NCCL_SOCKET_NTHREADS", "1"),
)

TOPP_SPLITS = Pin(
    name="topp-splits", roles=("topp-split",), environment=(), unarmable=None,
    why="where the sampler takes the split top-p pipeline, it runs at the split count a lone row gets, whatever the "
        "batch's size; whether it takes that pipeline still depends on the batch")
CAPTURED_KV_WRITES = Pin(
    name="captured-kv-writes", roles=("dsa-norm-rope", "dsa-forward", "dsa-eager", "dsa-draft-topk"), environment=(),
    unarmable=None,
    why="a step replaying a breakable CUDA graph writes the KV cache and reads the draft passes' top-k rows as an eager "
        "step does")
NCCL_ALGORITHM = Pin(
    name="nccl-algorithm", roles=("nccl-communicator", "nccl-all-reduce"), environment=NCCL, unarmable=None,
    why="every all-reduce runs on NCCL, never the custom, FlashInfer or symmetric-memory all-reduce vLLM picks by the "
        "tensor's size, on a communicator built under `NCCL`: one channel, the tree algorithm, the Simple protocol, "
        "NVLS and CollNet off")
CANONICAL_DSA_TOPK = Pin(
    name="canonical-dsa-topk", roles=(), environment=(),
    why="the indexer's top-k selectors write each row's top-k set in ascending index order, with a tie at the k-th "
        "score going to the smaller index",
    unarmable="vLLM's selectors (`top_k_per_row_prefill`, `persistent_topk`, `cooperative_topk`) place a row past "
              "top-k keys by shared-memory atomics, and vLLM has no setting that makes them canonical; no selectors "
              "that do are installed with the adapter")

PINS: tuple[Pin, ...] = (TOPP_SPLITS, CAPTURED_KV_WRITES, NCCL_ALGORITHM, CANONICAL_DSA_TOPK)
"""Every engine pin: a kernel names one of these, and the header states the armed ones by name."""

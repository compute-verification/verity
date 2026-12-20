"""Stock vLLM launch policy shared by the runner and offline report."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

SCHEDULERS = ("matched", "default")
BATCH_LIMITS = ("max_num_seqs", "max_num_batched_tokens")
STOCK = ("model", "tensor_parallel_size", "kv_cache_dtype", "speculative_config", "seed",
         "max_model_len", "block_size", "num_gpu_blocks_override", *BATCH_LIMITS)


def stock(arguments: Mapping[str, Any], scheduler: str = "matched") -> dict[str, Any]:
    """Keep context and KV allocation fixed. Only the stock arm can delegate batching to vLLM."""
    if scheduler not in SCHEDULERS:
        raise ValueError(f"unknown stock scheduler policy {scheduler!r}")
    return {k: arguments[k] for k in STOCK if k in arguments and (scheduler == "matched" or k not in BATCH_LIMITS)}


def classify(provenance: dict, launch: dict | None) -> str:
    """Check the emitted CLI arguments. Engine-resolved defaults still require hardware observations."""
    scheduler = provenance.get("stock_scheduler", "matched")
    if not launch and "stock_scheduler" not in provenance:
        return "unclassified stock"
    engine = provenance.get("engine")
    if not isinstance(engine, dict) or not isinstance(launch, dict):
        raise ValueError("missing stock launch or engine")
    if launch.get("arguments") != stock(engine, scheduler) or launch.get("environment") != {}:
        raise ValueError("stock launch differs from declared policy")
    if scheduler == "default":
        return "stock with vLLM batch defaults"
    return "capacity-matched stock"

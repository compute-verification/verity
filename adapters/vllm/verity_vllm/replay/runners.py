"""What a step of each of vLLM's GPU model runners, V2 or V1 (`runner_kind`), holds where the capture reads it: the sample
method it wraps, the step's batch after execute_model, its block-table rows and its input buffers."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

__all__ = ["PROPOSE", "SAMPLE_METHOD", "SPECULATOR", "LiveStep", "generator_offsets", "input_buffers", "live_step", "propose_site", "runner_kind",
           "scheduled_block_rows"]

#: the method that samples a step's tokens from its logits, which the capture wraps, on each of vLLM's GPU model runners
#: (V2: `vllm.v1.worker.gpu.model_runner`; V1: `vllm.v1.worker.gpu_model_runner`); neither runner has the other's
SAMPLE_METHOD = {"v2": "sample", "v1": "_sample"}

#: the runner attribute holding its speculator, whose `model` is the drafter
SPECULATOR = {"v2": "speculator", "v1": "drafter"}

#: (owner, method) of the call that proposes a step's drafts after its sample, which the draft phase observes whole: the
#: speculator's own on V2, the runner's on V1, whose `propose_draft_token_ids` picks each request's next token from the
#: verify step's output and pads the drafter's inputs (`prepare_next_token_ids_padded`, `prepare_inputs_padded`) before
#: it calls `drafter.propose`, so that the drafter's inputs are written inside the phase
PROPOSE = {"v2": ("speculator", "propose"), "v1": ("runner", "propose_draft_token_ids")}


def propose_site(runner: Any, kind: str) -> tuple[Any, str]:
    """The object and method name `PROPOSE` names for ``runner``."""
    owner, method = PROPOSE[kind]
    return (runner if owner == "runner" else getattr(runner, SPECULATOR[kind])), method


def runner_kind(runner: Any) -> str:
    """"v2" or "v1": which of vLLM's model runners ``runner`` is, by the sample method it has; refuses one with neither."""
    kinds = [k for k, m in SAMPLE_METHOD.items() if callable(getattr(runner, m, None))]
    if len(kinds) != 1:
        raise TypeError(f"{type(runner).__module__}.{type(runner).__name__} has {kinds or 'neither'} of the model runners' sample "
                        f"methods {SAMPLE_METHOD}")
    return kinds[0]


@dataclass(frozen=True)
class LiveStep:
    """One step's batch as the live runner holds it after execute_model: requests in batch order, external ids."""
    n: int
    qsl: np.ndarray
    nct: np.ndarray
    req_ids: list[str]
    num_tokens: int
    num_padded: int
    prompt_len: dict[str, int]
    ngroups: int
    input_ids: torch.Tensor
    positions: torch.Tensor
    logits_indices: torch.Tensor
    slot_mappings: dict[str, torch.Tensor] | None
    nblocks: Callable[[int], list[int]]
    table: Callable[[int], torch.Tensor]
    block_size: Callable[[int], int]


def _step_from_execute_state(runner: Any) -> LiveStep:
    from verity_vllm.recorder.engine_driver import external_id

    ems = runner.execute_model_state
    ib = ems.input_batch
    n = int(ib.num_reqs)
    idx = np.asarray(ib.idx_mapping_np[:n]).astype(np.int64).copy()
    req_ids = [external_id(r) for r in ib.req_ids[:n]]
    rs, bt = runner.req_states, runner.block_tables
    groups = runner.kv_cache_config.kv_cache_groups
    return LiveStep(
        n=n, qsl=np.asarray(ib.query_start_loc_np[: n + 1]).astype(np.int64).copy(),
        nct=np.asarray(ib.num_computed_tokens_np[:n]).astype(np.int64).copy(), req_ids=req_ids,
        num_tokens=int(ib.num_tokens), num_padded=int(ib.num_tokens_after_padding),
        prompt_len={rid: int(rs.prompt_len.np[int(idx[i])]) for i, rid in enumerate(req_ids)},
        ngroups=int(bt.num_kv_cache_groups or 0), input_ids=ib.input_ids, positions=ib.positions, logits_indices=ib.logits_indices,
        slot_mappings=ems.slot_mappings_by_layer,
        nblocks=lambda g: [int(bt.num_blocks.np[g, int(idx[i])]) for i in range(n)],
        table=lambda g: bt.input_block_tables[g], block_size=lambda g: int(groups[g].kv_cache_spec.block_size))


def _step_from_persistent_batch(runner: Any) -> LiveStep:
    from verity_vllm.recorder.engine_driver import external_id

    ems = runner.execute_model_state
    ib = runner.input_batch
    n = int(ib.num_reqs)
    qsl = np.asarray(runner.query_start_loc.np[: n + 1]).astype(np.int64).copy()
    num_tokens = int(qsl[n])
    sm = ems.slot_mappings
    if isinstance(sm, list):
        raise RuntimeError("the V1 runner split the step into micro-batches (one slot mapping each); the capture reads one batch")
    spec = ems.spec_decode_metadata
    li = spec.logits_indices if spec is not None else torch.from_numpy(qsl[1:] - 1)
    tables = ib.block_table.block_tables
    return LiveStep(
        n=n, qsl=qsl, nct=np.asarray(ib.num_computed_tokens_cpu[:n]).astype(np.int64).copy(),
        req_ids=[external_id(r) for r in ib.req_ids[:n]], num_tokens=num_tokens, num_padded=int(ems.hidden_states.shape[0]),
        prompt_len={external_id(r): int(ib.num_prompt_tokens[i]) for i, r in enumerate(ib.req_ids[:n])},
        ngroups=len(tables), input_ids=runner.input_ids.gpu, positions=runner.positions, logits_indices=li, slot_mappings=sm,
        nblocks=lambda g: [int(tables[g].num_blocks_per_row[i]) for i in range(n)],
        table=lambda g: tables[g].block_table.gpu, block_size=lambda g: int(tables[g].block_size))


def generator_offsets(runner: Any) -> dict[str, int]:
    """Each seeded request the runner holds (its `requests`, by external id) with its generator's offset now."""
    from verity_vllm.recorder.engine_driver import external_id

    held = getattr(runner, "requests", None) or {}
    return {external_id(rid): int(g.get_offset()) for rid, r in held.items() if (g := getattr(r, "generator", None)) is not None}


def scheduled_block_rows(runner: Any, kind: str, req_ids: list[str]) -> list[tuple[torch.Tensor, int]]:
    """(block-table row, blocks in use) of each scheduled request in each KV-cache group, read during the step's forward."""
    out = []
    if kind == "v1":
        ib = runner.input_batch
        for t in ib.block_table.block_tables:
            for rid in req_ids:
                ri = ib.req_id_to_index.get(rid)
                if ri is not None:
                    out.append((t.block_table.gpu[ri], int(t.num_blocks_per_row[ri])))
        return out
    bt, rs = runner.block_tables, runner.req_states
    for g in range(int(bt.num_kv_cache_groups or 1)):
        for rid in req_ids:
            ri = rs.req_id_to_index.get(rid)
            if ri is not None:
                out.append((bt.block_tables[g].gpu[ri], int(bt.num_blocks.np[g, ri])))
    return out


def input_buffers(runner: Any, kind: str) -> list[tuple[str, Any]]:
    if kind == "v1":
        return [("runner.input_ids", getattr(getattr(runner, "input_ids", None), "gpu", None)),
                ("runner.positions", getattr(runner, "positions", None))]
    ib = getattr(runner, "input_buffers", None)
    return [(f"input_buffers.{a}", getattr(ib, a, None)) for a in ("input_ids", "positions")]


def live_step(runner: Any, kind: str) -> LiveStep:
    return (_step_from_persistent_batch if kind == "v1" else _step_from_execute_state)(runner)

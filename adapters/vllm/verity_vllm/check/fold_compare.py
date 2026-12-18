"""The values of a folded observation log by provenance (`Values`), and the reads of snapshot metadata the call match and the
recorded fold share.

Where the values come from (the loaders, `SnapshotStore`, the weight tables and `WeightSource`) is `fold_sources`; every name of
it is handed on here, and other code reads it from `fold_compare`.
"""
from __future__ import annotations

import numpy as np
from verity.circuits.refs import Refs, runs
from verity.circuits.types import Tuple as TupleT

from verity_vllm.replay.fold_sources import _EXTRA_NORM_SOURCES as _EXTRA_NORM_SOURCES
from verity_vllm.replay.fold_sources import _LAYER_FIELDS as _LAYER_FIELDS
from verity_vllm.replay.fold_sources import _NP as _NP
from verity_vllm.replay.fold_sources import _WEIGHT_FIELDS as _WEIGHT_FIELDS
from verity_vllm.replay.fold_sources import DEFAULT_COS_SIN as DEFAULT_COS_SIN
from verity_vllm.replay.fold_sources import HF_GLOB as HF_GLOB
from verity_vllm.replay.fold_sources import Snapshot as Snapshot
from verity_vllm.replay.fold_sources import (
    SnapshotStore,
    WeightSource,
    _extent,
    fold_log,
    load_profile,
)
from verity_vllm.replay.fold_sources import (
    _extra_norm_layer_fields as _extra_norm_layer_fields,
)
from verity_vllm.replay.fold_sources import _f16_words_to_bf16 as _f16_words_to_bf16
from verity_vllm.replay.fold_sources import (
    _layernorm_family_fields as _layernorm_family_fields,
)
from verity_vllm.replay.fold_sources import _moe_layer_fields as _moe_layer_fields
from verity_vllm.replay.fold_sources import _qkv_neox_permute as _qkv_neox_permute
from verity_vllm.replay.fold_sources import _storage_indices as _storage_indices
from verity_vllm.replay.fold_sources import hf_safetensors_glob as hf_safetensors_glob
from verity_vllm.replay.fold.fold import FoldResult

__all__ = ["SnapshotStore", "Values", "fold_log", "load_profile"]

# --- values by provenance ----------------------------------------------------------------------------------

class Values:
    """Words of a reference sequence resolved through the fold: parameter leaves from the prompt / checkpoint, node
    output leaves from the snapshot of the producing event's output view."""

    def __init__(self, result: FoldResult, store: SnapshotStore, weights: WeightSource | None) -> None:
        self.r, self.store, self.weights = result, store, weights
        self.by_node = {m["node"]: m for m in result.instances}
        self.W = len(result.params) - 1

    def of_refs(self, refs: Refs) -> np.ndarray:
        parts = [self.of_run(space, idx, lo, hi) for space, idx, lo, hi in runs(refs)]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint32)

    def of_run(self, space: str, idx: int, lo: int, hi: int) -> np.ndarray:
        if space == "p":
            if idx == self.W:
                if self.weights is None or not self.weights.available():
                    raise LookupError("no weight source (checkpoint safetensors / cos_sin fixture)")
                return self.weights.words(lo, hi)
            toks = self.r.requests[idx]["prompt_token_ids"]
            return np.array([int(t) & 0xFFFFFFFF for t in toks[lo:hi]], dtype=np.uint32)
        if space != "n":
            raise LookupError(f"reference space {space!r}")
        m = self.by_node.get(idx)
        if m is None:
            raise LookupError(f"node {idx} has no instance record")
        if not m["output_views"] and m.get("_spec") is not None and not m["_spec"].signature()[0]:
            # a constant writes no memory: its words are its Definition's, which reads nothing
            from verity.circuits.evaluation.reference import evaluate
            return np.array(evaluate(m["_spec"]), dtype=np.uint64)[lo:hi]
        out = []
        for k, (clo, chi) in enumerate(_component_ranges(m)):
            if chi <= lo or clo >= hi:
                continue
            view = m["output_views"][k]
            if view is None:
                raise LookupError(f"node {idx} component {k}: output view unknown")
            s = self.store.find(view, at=m["event"])
            if s is None:
                raise LookupError(f"node {idx} ({m['name']}): no snapshot of event {m['event']} covers {view!r}")
            words = self.store.extract(s, view)
            out.append(words[max(lo, clo) - clo:min(hi, chi) - clo])
        w = np.concatenate(out)
        if w.size != hi - lo:
            raise LookupError(f"node {idx}: leaves [{lo}, {hi}) outside its {sum(chi - clo for clo, chi in _component_ranges(m))} outputs")
        return w


def _component_ranges(meta: dict) -> list[tuple[int, int]]:
    """Leaf ranges of the return components of the instance's specialization."""
    spec = meta.get("_spec")
    if spec is None:
        raise LookupError("instance metadata carries no specialization object")
    _, ret = spec.signature()
    comps = ret.fields if isinstance(ret, TupleT) else (ret,)
    out, off = [], 0
    for t in comps:
        out.append((off, off + t.leaves))
        off += t.leaves
    return out


def _attach_specs(result: FoldResult) -> None:
    """The instance records carry `spec` labels; comparisons need the specialization object of each node."""
    for m in result.instances:
        m["_spec"] = result.body.nodes[m["node"]].fn


def _in_place(meta: dict) -> bool:
    outs = [v for v in meta.get("output_views", []) if v is not None]
    for op in meta.get("operand_views", []):
        if op is None:
            continue
        for ov in outs:
            if op.alloc == ov.alloc and _extent(op)[0] < _extent(ov)[1] and _extent(ov)[0] < _extent(op)[1]:
                return True
    return False

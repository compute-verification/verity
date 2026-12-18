"""Every pinned config.json describes or is refused by name, and its regions are named from its parameters."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

from verity_vllm2.configuration import Checkpoint
from verity_vllm2.errors import Refused
from verity_vllm2.model.architectures import ARCHITECTURES
from verity_vllm2.model.describe import MoE, Model, SparseMLA, describe
from verity_vllm2.model.weights import parameter, region_of, regions

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MODELS: dict[str, Any] = json.loads((FIXTURES / "models.json").read_text())
DESCRIBED = sorted(name for name, entry in MODELS.items() if "description" in entry)
INT8 = {"LLAMA31_70B_INT8", "LLAMA31_8B_INT8", "LLAMA31_8B_INT8_V2", "LLAMA32_1B_INT8", "QWEN3_06B_INT8", "QWEN3_14B_INT8"}
"""The old package described these through a quantization of its own, which no vLLM build serves: refused here."""


def config(name: str) -> bytes:
    return (FIXTURES / "configs" / name).read_bytes()


def at(name: str, world: int, rank: int, data: bytes | None = None) -> Model:
    data = config(name) if data is None else data
    return describe(data, Checkpoint(repo="r", revision="v", config_sha512=hashlib.sha512(data).hexdigest()), world, rank)


def words(m: Model) -> dict[str, Any]:
    """``m`` in the old description's fields (`make_models.py`)."""
    def layer(x: Any) -> dict[str, Any]:
        a, f = x.attention, x.ffn
        if isinstance(a, SparseMLA):
            i = a.indexer
            attention = {"heads": a.heads, "q_latent": a.q_latent, "kv_latent": a.kv_latent, "rope": a.rope,
                         "nope": a.nope, "v_head": a.v_head,
                         "indexer": {"heads": i.heads, "dim": i.dim, "topk": i.topk, "own": i.own}}
        else:
            attention = {"heads": a.heads, "kv_heads": a.kv_heads, "head_dim": a.head_dim, "rotary": m.rope.dim,
                         "bias": a.bias, "qk_norm": a.qk_norm != "none", "window": a.window, "softcap": a.softcap,
                         "scale": a.scale}
        ffn = ({k: getattr(f, k) for k in ("experts", "topk", "scale", "width", "shared", "renormalize")}
               if isinstance(f, MoE) else {k: getattr(f, k) for k in ("width", "activation", "gated", "bias")})
        return {"attention": attention, "ffn": ffn, "norms": x.norms, "parallel": x.parallel}

    runs: list[list[Any]] = []
    for x in map(layer, m.layers):
        if runs and runs[-1][1] == x:
            runs[-1][0] += 1
        else:
            runs.append([1, x])
    s = m.rope.scaling
    return {"vocab": m.vocab, "hidden": m.hidden, "eps": m.eps, "tied": m.tied_embeddings, "theta": m.rope.base,
            "positions": m.rope.positions, "norm": m.norm, "embed_scale": m.embed_scale, "logit_softcap": m.logit_softcap,
            "scaling": None if s is None else {"factor": s.factor, "low_freq_factor": s.low_freq_factor,
                                               "high_freq_factor": s.high_freq_factor, "rope_type": "llama3",
                                               "original_max_position_embeddings": s.original_positions},
            "weights": "bf16" if m.weights.block is None else f"fp8_block{m.weights.block[0]}",
            "layers": runs, "draft": [] if m.draft is None else [layer(m.draft)]}


def by_role(m: Model) -> dict[str, list[int]]:
    """[regions, leaves] by role, as `make_models.py` sums the old weights type."""
    names = [r for r in ARCHITECTURES[m.architecture].parameters if r not in ("layer", "draft")]
    role = {parameter(m, r, layer): r for r in [*names, *(f"draft.{r}" for r in names if m.draft is not None)]
            for r in (r, f"{r}_scales") for layer in (None, *range(len(m.layers) + 1))}
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for region in regions(m):
        out[role[region.parameter]][0] += 1
        out[role[region.parameter]][1] += region.leaves
    return dict(out)


@pytest.mark.parametrize("name", [n for n in DESCRIBED if n.removesuffix(".config.json") not in INT8])
def test_describes_as_the_old_description(name: str) -> None:
    """At one rank every config.json the old package described gives the same description, field by field."""
    assert words(at(name, 1, 0)) == MODELS[name]["description"]


@pytest.mark.parametrize("name", ["GLM53.config.json", "LLAMA32_1B.config.json", "OLMOE.config.json",
                                  "PYTHIA160M.config.json", "GEMMA2_2B_FP8.config.json", "QWEN3_30B_A3B_FP8.config.json"])
def test_regions_have_the_old_layout(name: str) -> None:
    """At one rank the regions hold, role by role, the old weights type's leaves; the fp8 cache's k scale is a region
    of every sparse attention layer whatever the KV format."""
    new = by_role(at(name, 1, 0))
    new.pop("k_scale", None), new.pop("draft.k_scale", None)
    assert new == MODELS[name]["weights"]


def test_glm_at_eight_ranks() -> None:
    """GLM-5.3 at rank 3 of 8 has the old world-8 widths and, but for the scales' card-specific layout, its regions."""
    m, old = at("GLM53.config.json", 8, 3), MODELS["GLM53.config.json"]["world8"]
    moe, dense = m.layers[-1].ffn, m.layers[0].ffn
    assert isinstance(moe, MoE) and not isinstance(dense, MoE)
    assert (m.layers[0].attention.heads, m.vocab_rows, moe.width, dense.width, moe.width * moe.shared) == (
        old["heads"], old["vocab_rows"], old["expert_width"], old["dense_width"], old["shared_width"])
    assert sum(isinstance(x.attention, SparseMLA) and x.attention.indexer.own for x in m.layers) == 21
    assert m.draft is not None and len(m.layers) == 78
    new = by_role(m)
    assert {k: v for k, v in new.items() if not k.endswith("_scales")} == {
        k: v for k, v in old["weights"].items() if not k.endswith("_scales")}


def test_regions_are_named_from_parameters() -> None:
    """Every region is ``r<rank>/`` and vLLM's parameter, one each, the same at every rank but for the prefix, and
    `region_of` finds it."""
    m0, m5 = at("GLM53.config.json", 8, 0), at("GLM53.config.json", 8, 5)
    r0, r5 = regions(m0), regions(m5)
    assert len({r.parameter for r in r0}) == len(r0)
    assert [dataclasses.replace(r, name=r.name.removeprefix("r5/"), rank=0) for r in r5] == [
        dataclasses.replace(r, name=r.name.removeprefix("r0/")) for r in r0]
    assert all(r.name == f"r5/{r.parameter}" for r in r5)
    q = region_of(m5, "model.layers.40.self_attn.q_b_proj.weight")
    assert (q.leaf_bits, q.leaves) == (8, 8 * 256 * 2048)
    with pytest.raises(Refused) as e:
        region_of(m5, "model.layers.40.self_attn.q_proj.weight")
    assert e.value.reason == "unmapped-parameter"


def edited(name: str, **changes: Any) -> bytes:
    data = json.loads(config(name))
    for k, v in changes.items():
        if v is None:
            data.pop(k)
        else:
            data[k] = v
    return json.dumps(data).encode()


@pytest.mark.parametrize(("name", "data", "world", "reason", "named"), [
    ("DEEPSEEK_V4.config.json", None, 1, "undescribed-model", "deepseek_v4"),
    ("QWEN15_AWQ.config.json", None, 1, "undescribed-model", "awq"),
    ("LLAMA32_1B_INT8.config.json", None, 1, "undescribed-model", "verity_int8"),
    ("GLM53.config.json", None, 7, "indivisible", "num_attention_heads"),
    ("GLM53.config.json", edited("GLM53.config.json", n_group=8), 1, "undescribed-model", "n_group"),
    ("GLM53.config.json", edited("GLM53.config.json", q_lora_rank=None), 1, "undescribed-model", "q_lora_rank"),
    ("GLM53.config.json", edited("GLM53.config.json", index_topk_freq=2), 1, "undescribed-model", "indexer_types"),
    ("LLAMA32_1B.config.json", edited("LLAMA32_1B.config.json", rope_scaling={"rope_type": "yarn"}), 1,
     "undescribed-model", "yarn"),
    ("QWEN3_30B_A3B_FP8.config.json", None, 3, "indivisible", "num_attention_heads"),
])
def test_refusals_name_what_is_refused(name: str, data: bytes | None, world: int, reason: str, named: str) -> None:
    """A structure no architecture describes is refused by name, as is a width that does not divide among the ranks."""
    with pytest.raises(Refused) as e:
        at(name, world, 0, data)
    assert e.value.reason == reason and named in e.value.detail


def test_only_the_checkpoints_config_describes() -> None:
    """A config.json whose digest is not the checkpoint's is refused before it is read."""
    pin = Checkpoint(repo="r", revision="v", config_sha512=hashlib.sha512(b"other").hexdigest())
    with pytest.raises(Refused) as e:
        describe(config("LLAMA32_1B.config.json"), pin, 1, 0)
    assert e.value.reason == "undescribed-model"

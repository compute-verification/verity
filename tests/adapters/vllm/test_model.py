"""Every pinned config.json describes or is refused by name, and its regions are named from its parameters."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from verity_vllm.configuration import Checkpoint, Hub
from verity_vllm.errors import Refused
from verity_vllm.model.architectures import ARCHITECTURES
from verity_vllm.model.describe import MoE, Model, SparseMLA, describe
from verity_vllm.kernels.single_launch import UE8M0_ROWS
from verity_vllm.compiler.programs import BLOCKS
from verity_vllm.model.weights import F32_BLOCKS, ScaleLayout, parameter, regions


def pinned(data: bytes) -> Checkpoint:
    """A hub checkpoint whose config.json is ``data``."""
    return Checkpoint(config_sha512=hashlib.sha512(data).hexdigest(), source=Hub(repo="r", revision="0" * 40))


FIXTURES = Path(__file__).resolve().parent / "fixtures"
BLOCK_REGIONS = {kind: b.regions for kind, b in BLOCKS.items()}
DESCRIBERS = {kind: b.describe for kind, b in BLOCKS.items()}
MODELS: dict[str, Any] = json.loads((FIXTURES / "models.json").read_text())
DESCRIBED = sorted(name for name, entry in MODELS.items() if "description" in entry)
INT8 = {"LLAMA31_70B_INT8", "LLAMA31_8B_INT8", "LLAMA31_8B_INT8_V2", "LLAMA32_1B_INT8", "QWEN3_06B_INT8", "QWEN3_14B_INT8"}
"""The old package described these through a quantization of its own, which no vLLM build serves: refused here."""


def config(name: str) -> bytes:
    return (FIXTURES / "configs" / name).read_bytes()


def at(name: str, world: int, rank: int, data: bytes | None = None) -> Model:
    data = config(name) if data is None else data
    return describe(data, pinned(data), world, rank, ARCHITECTURES, DESCRIBERS)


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


def by_role(m: Model, layout: Callable[[str], ScaleLayout] = lambda name: F32_BLOCKS) -> dict[str, list[int]]:
    """[regions, leaves] by role, as `make_models.py` sums the old weights type."""
    names = [r for r in ARCHITECTURES[m.architecture].parameters if r not in ("layer", "draft")]
    role = {parameter(m, r, layer): r for r in [*names, *(f"draft.{r}" for r in names if m.draft is not None)]
            for r in (r, f"{r}_scales") for layer in (None, *range(len(m.layers) + 1))}
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for region in regions(m, layout, BLOCK_REGIONS):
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
    """At one rank the regions hold, role by role, the old weights type's leaves; the attention's k and q scales are
    regions of every sparse attention layer whatever the KV format."""
    new = by_role(at(name, 1, 0))
    for role in ("k_scale", "draft.k_scale", "q_scale", "draft.q_scale"):
        new.pop(role, None)
    assert new == MODELS[name]["weights"]


def test_glm_at_eight_ranks() -> None:
    """GLM-5.3 at rank 3 of 8 has the old world-8 widths and, its scales in DeepGEMM's UE8M0 rows, its regions."""
    m, old = at("GLM53.config.json", 8, 3), MODELS["GLM53.config.json"]["world8"]
    moe, dense = m.layers[-1].ffn, m.layers[0].ffn
    assert isinstance(moe, MoE) and not isinstance(dense, MoE)
    assert (m.layers[0].attention.heads, m.vocab_rows, moe.width, dense.width, moe.width * moe.shared) == (
        old["heads"], old["vocab_rows"], old["expert_width"], old["dense_width"], old["shared_width"])
    assert sum(isinstance(x.attention, SparseMLA) and x.attention.indexer.own for x in m.layers) == 21
    assert m.draft is not None and len(m.layers) == 78
    new = by_role(m, lambda name: F32_BLOCKS if ".experts." in name else UE8M0_ROWS)
    new.pop("q_scale"), new.pop("draft.q_scale")
    assert new == old["weights"]


def region_of(model: Any, scales: ScaleLayout, name: str) -> Any:
    (region,) = (r for r in regions(model, lambda name: scales, BLOCK_REGIONS) if r.parameter == name)
    return region


def test_regions_are_named_from_parameters() -> None:
    """Every region is ``r<rank>/`` and vLLM's parameter, one each, the same at every rank but for the prefix, and
    every parameter has its region."""
    m0, m5 = at("GLM53.config.json", 8, 0), at("GLM53.config.json", 8, 5)
    r0, r5 = regions(m0, lambda name: F32_BLOCKS, BLOCK_REGIONS), regions(m5, lambda name: F32_BLOCKS, BLOCK_REGIONS)
    assert len({r.parameter for r in r0}) == len(r0)
    assert [dataclasses.replace(r, name=r.name.removeprefix("r5/"), rank=0) for r in r5] == [
        dataclasses.replace(r, name=r.name.removeprefix("r0/")) for r in r0]
    assert all(r.name == f"r5/{r.parameter}" for r in r5)
    q = region_of(m5, F32_BLOCKS, "model.layers.40.self_attn.q_b_proj.weight")
    assert (q.leaf_bits, q.leaves) == (8, 8 * 256 * 2048)
    assert "model.layers.40.self_attn.q_proj.weight" not in {r.parameter for r in r5}


def edited(name: str, **changes: Any) -> bytes:
    data = json.loads(config(name))
    for k, v in changes.items():
        if v is None:
            data.pop(k)
        else:
            data[k] = v
    return json.dumps(data).encode()


@pytest.mark.parametrize(("name", "data", "world", "reason", "named"), [
    ("DEEPSEEK_V4.config.json", None, 1, "model-undescribed", "deepseek_v4"),
    ("QWEN15_AWQ.config.json", None, 1, "model-undescribed", "awq"),
    ("LLAMA32_1B_INT8.config.json", None, 1, "model-undescribed", "verity_int8"),
    ("GLM53.config.json", None, 7, "width-indivisible", "num_attention_heads"),
    ("GLM53.config.json", edited("GLM53.config.json", n_group=8), 1, "model-undescribed", "n_group"),
    ("GLM53.config.json", edited("GLM53.config.json", q_lora_rank=None), 1, "model-undescribed", "q_lora_rank"),
    ("GLM53.config.json", edited("GLM53.config.json", index_topk_freq=2), 1, "model-undescribed", "indexer_types"),
    ("LLAMA32_1B.config.json", edited("LLAMA32_1B.config.json", rope_scaling={"rope_type": "yarn"}), 1,
     "model-undescribed", "yarn"),
    ("QWEN3_30B_A3B_FP8.config.json", None, 3, "width-indivisible", "num_attention_heads"),
    ("GLM53.config.json", edited("GLM53.config.json", index_share_for_mtp_iteration=False), 1, "model-undescribed",
     "index_share_for_mtp_iteration"),
    ("QWEN3_30B_A3B.config.json", edited("QWEN3_30B_A3B.config.json", rope_theta=None), 1, "model-undescribed",
     "rope_theta"),
    ("QWEN3_30B_A3B_FP8.config.json", edited("QWEN3_30B_A3B_FP8.config.json", moe_intermediate_size=784), 1,
     "width-indivisible", "the experts' width 784 at the rank has no FP8 scale block (gcd 16)"),
    ("GLM53.config.json", edited("GLM53.config.json", intermediate_size=2000), 1, "width-indivisible",
     "= 2000 is not a whole number of FP8 blocks of 128"),
])
def test_refusals_name_what_is_refused(name: str, data: bytes | None, world: int, reason: str, named: str) -> None:
    """A structure no architecture describes is refused by name, as is a width that does not divide among the ranks."""
    with pytest.raises(Refused) as e:
        at(name, world, 0, data)
    assert e.value.reason == reason and named in e.value.detail


def test_only_the_checkpoints_config_describes() -> None:
    """A config.json whose digest is not the checkpoint's is refused before it is read."""
    pin = pinned(b"other")
    with pytest.raises(Refused) as e:
        describe(config("LLAMA32_1B.config.json"), pin, 1, 0, ARCHITECTURES, DESCRIBERS)
    assert e.value.reason == "model-undescribed"
    with pytest.raises(Refused, match="configuration-malformed: rank 1 of 1"):
        at("LLAMA32_1B.config.json", 1, 1)


def test_scales_are_held_in_the_kernels_layout() -> None:
    """An FP8 linear's scales are the checkpoint's f32 blocks, or DeepGEMM's UE8M0 rows: a byte a K block for every
    output row, in whole words."""
    m = at("GLM53.config.json", 8, 5)
    name = "model.layers.40.self_attn.q_b_proj.weight_scale_inv"
    f32, rows = region_of(m, F32_BLOCKS, name), region_of(m, UE8M0_ROWS, name)
    assert (f32.leaf_bits, f32.leaves) == (32, 16 * 16) and (rows.leaf_bits, rows.leaves) == (8, 2048 * 16)


def test_the_drafter_is_named_as_the_v2_runner_holds_it() -> None:
    """The draft layer's parameters are the speculator model's own, its attention reads its q scale, and it owns an
    indexer whatever the skip rule says."""
    m = at("GLM53.config.json", 8, 0)
    names = {r.parameter for r in regions(m, lambda name: F32_BLOCKS, BLOCK_REGIONS)}
    assert {"model.layers.78.enorm.weight", "model.layers.78.shared_head.norm.weight",
            "model.layers.78.mtp_block.self_attn._q_scale", "model.layers.0.self_attn._q_scale"} <= names
    assert m.draft is not None and isinstance(m.draft.attention, SparseMLA) and m.draft.attention.indexer.own


def test_fp8_blocks_are_vllms_rule() -> None:
    """An unsplit input (kv_b's latent) and a merged linear's last part need not be whole blocks; an indexers_proj
    entry, which names no vLLM module, may be listed or not."""
    data = json.loads(config("GLM53.config.json"))
    data["kv_lora_rank"] = 448
    q = data["quantization_config"]
    q["modules_to_not_convert"] = [x for x in q["modules_to_not_convert"] if "indexers_proj" not in x]
    assert at("GLM53.config.json", 1, 0, json.dumps(data).encode()).layers[0].attention.kv_latent == 448


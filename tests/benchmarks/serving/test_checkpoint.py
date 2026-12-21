"""The configurations whose checkpoint is generated: each states the config.json its sizes make, each rank holds a
rank of the base's blocks, the adapter constructs on it and plans a step, and the generator writes the same safetensors
from the same seed."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from verity_vllm import advice as A
from verity_vllm.adapter import Adapter
from verity_vllm.compiler.plan import EMPTY, plan_step
from verity_vllm.compiler.programs import BLOCKS
from verity_vllm.configuration import SUPPORTED, Generated, load
from verity_vllm.extensions import DEFAULT
from verity_vllm.model.architectures import ARCHITECTURES
from verity_vllm.model.describe import describe
from verity_vllm.replay.engine import Engine, allocations, fit

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("serving_checkpoint", ROOT / "benchmarks/serving/checkpoint.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)

BASE = ROOT / "tests/adapters/vllm/fixtures/configs/GLM53.config.json"
GENERATED = sorted(n for n, e in tomllib.loads(SUPPORTED.read_text()).items() if "base" in e.get("checkpoint", {}))
DESCRIBERS = {kind: b.describe for kind, b in BLOCKS.items()}


def made(name: str) -> bytes:
    source = load(name).checkpoint.source
    assert isinstance(source, Generated)
    return K.config(BASE.read_bytes(), source.sizes)


def test_one_and_eight_cards() -> None:
    assert [load(n).world for n in GENERATED] == [1, 8]


@pytest.mark.parametrize("name", GENERATED)
def test_each_rank_s_stated_allocations_fit_its_card(name: str) -> None:
    c = load(name)
    fit(c, made(name))
    held = allocations(c, describe(made(name), c.checkpoint, c.world, c.world - 1, ARCHITECTURES, DESCRIBERS))
    # a rank's pool and indexer buffers are one card's whatever the world: only its weights divide
    assert {k: v for k, v in held.items() if k != "weights"} == {
        "KV pool": 16386 * 64 * 5268, "indexer decode logits": 24 << 30, "indexer prefill logits": 512 << 20,
        "indexer prefill keys": 40 * (1 << 20) * 132, "top-k buffers": 2 * 16384 * 2048 * 4}
    assert sum(held.values()) < 45 << 30


@pytest.mark.parametrize("name", GENERATED)
def test_a_generated_checkpoint_states_the_config_its_sizes_make(name: str) -> None:
    c = load(name)
    assert isinstance(c.checkpoint.source, Generated)
    base = load(c.checkpoint.source.base)
    assert hashlib.sha512(BASE.read_bytes()).hexdigest() == base.checkpoint.config_sha512
    assert hashlib.sha512(made(name)).hexdigest() == c.checkpoint.config_sha512


@pytest.mark.parametrize("name", GENERATED)
def test_each_rank_holds_a_rank_of_the_bases_blocks(name: str) -> None:
    """Every layer kind, the indexer's own and shared selections and the draft layer, at a full-model rank's widths."""
    c, base = load(name), load("glm53-fp8-b300-tp8-mtp5")
    full = describe(BASE.read_bytes(), base.checkpoint, base.world, 0, ARCHITECTURES, DESCRIBERS)
    for rank in range(c.world):
        m = describe(made(name), c.checkpoint, c.world, rank, ARCHITECTURES, DESCRIBERS)
        assert m.layers == full.layers[:len(m.layers)] and m.draft == full.draft
    kinds = {(x.attention.indexer.own, x.ffn.kind) for x in m.layers}
    assert kinds == {(True, "mlp"), (False, "moe"), (True, "moe")}


REQUESTS = {0: A.Arrive(request=0, before_step=0, prompt_tokens=4, sampling=A.Sampling.GREEDY, seed=None),
            1: A.Arrive(request=1, before_step=0, prompt_tokens=3, sampling=A.Sampling.GREEDY, seed=None)}
PREFILL = A.Step(step=0, spans=(A.Span(request=0, start=0, length=4), A.Span(request=1, start=0, length=3)),
                 cached={}, preempted=(), launch_tokens=8, accepted={})
DECODE = A.Step(step=1, spans=(A.Span(request=0, start=4, length=6), A.Span(request=1, start=3, length=6)),
                cached={}, preempted=(), launch_tokens=12, accepted={0: 1, 1: 5})


@pytest.mark.parametrize("name", GENERATED)
def test_the_adapter_constructs_and_plans_a_prefill_and_a_decode(tmp_path: Path, name: str) -> None:
    c, data = load(name), made(name)
    (tmp_path / "config.json").write_bytes(data)
    Adapter(c, tmp_path / "store", tmp_path, Engine, 1 << 20, DEFAULT)
    dispatch = DEFAULT.resolve(c, data)
    if c.world == 1:
        # every FP8 weight written is one the adapter registers, but the indexer's wk, which vLLM dequantizes at load
        fp8 = sum(math.prod(s) for n, t, s in K.tensors(json.loads(data)) if t == "F8_E4M3" and ".indexer.wk." not in n)
        assert fp8 == sum(r.leaves for r in dispatch.registered if r.leaf_bits == 8 and not r.parameter.endswith("_scale_inv"))
    first, state = plan_step(dispatch, REQUESTS, PREFILL, 0, EMPTY)
    second, _ = plan_step(dispatch, REQUESTS, DECODE, 0, state)
    assert len(first.launches) == len(second.launches) == c.world


TINY = {"num_hidden_layers": 4, "hidden_size": 256, "vocab_size": 64, "num_attention_heads": 2, "num_key_value_heads": 2,
        "q_lora_rank": 128, "kv_lora_rank": 128, "qk_nope_head_dim": 32, "index_n_heads": 2, "n_routed_experts": 4,
        "intermediate_size": 128, "moe_intermediate_size": 128}


def test_the_weights_are_the_seeds_and_finite(tmp_path: Path) -> None:
    """Shards of contiguous tensors their index maps, the same bytes from the same seed, no FP8, BF16 or F32 value
    infinite or NaN, every norm one."""
    cfg = json.loads(K.config(BASE.read_bytes(), TINY))
    for out in (tmp_path / "a", tmp_path / "b"):
        out.mkdir()
        K.write(cfg, 7, out)
    files = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert all((tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes() for f in files)
    index = json.loads((tmp_path / "a" / "model.safetensors.index.json").read_text())
    listed = list(K.tensors(cfg))
    assert sorted(index["weight_map"]) == sorted(t[0] for t in listed) and index["metadata"]["total_size"] == sum(map(K.size, listed))
    assert "model.layers.4.eh_proj.weight" in index["weight_map"] and "model.layers.3.self_attn.indexer.wk.weight" not in index["weight_map"]
    for shard in sorted(set(index["weight_map"].values())):
        data = (tmp_path / "a" / shard).read_bytes()
        length = int.from_bytes(data[:8], "little")
        h = json.loads(data[8:8 + length])
        h.pop("__metadata__")
        body = data[8 + length:]
        spans = sorted(e["data_offsets"] for e in h.values())
        assert spans[0][0] == 0 and spans[-1][1] == len(body) and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
        for name, e in h.items():
            raw = body[e["data_offsets"][0]:e["data_offsets"][1]]
            assert len(raw) == np.prod(e["shape"]) * K.BYTES[e["dtype"]]
            if e["dtype"] == "F8_E4M3":
                assert ((np.frombuffer(raw, np.uint8) & 0x7F) != 0x7F).all()
            else:
                width = {"BF16": np.dtype("<u2"), "F32": np.dtype("<u4")}[e["dtype"]]
                words = np.frombuffer(raw, width).astype(np.uint32) << (16 if e["dtype"] == "BF16" else 0)
                values = words.view(np.float32)
                assert np.isfinite(values).all()
                if name.endswith("norm.weight"):
                    assert (values == 1.0).all()


def test_the_generator_refuses_a_base_not_its_own(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="is not glm53-fp8-b300-tp8-mtp5's"):
        K.generate(GENERATED[0], tmp_path, tmp_path / "out")
    with pytest.raises(ValueError, match="its checkpoint is not generated"):
        K.generate("glm53-fp8-b300-tp8-mtp5", tmp_path, tmp_path / "out")

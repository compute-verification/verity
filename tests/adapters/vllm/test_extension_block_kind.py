"""A layer block of a kind the package does not know arrives from outside as one entry: its description, its program
and its regions."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Iterator, Mapping
from typing import ClassVar

import pytest

from test_plan import EMPTY, LLAMA, PREFILL, REQUESTS, StandIn, dense
from verity_vllm.compiler.plan import BlockKind, Op, Pass, Read, plan_step
from verity_vllm.configuration import Configuration
from verity_vllm.errors import Refused
from verity_vllm.extensions import DEFAULT, Extensions
from verity_vllm.kernels.attention import Rotary
from verity_vllm.kernels.dispatch import Choice
from verity_vllm.model.architectures import ARCHITECTURES
from verity_vllm.model.describe import Model, Reader, split
from verity_vllm.model.weights import RegionEntry, RankRegions, parameter


@dataclasses.dataclass(frozen=True, kw_only=True)
class ReluMLP:
    kind: ClassVar[str] = "relu_mlp"
    unquantized: ClassVar[tuple[str, ...]] = ()
    width: int
    reduces: bool

    def fp8(self, block: int, world: int, hidden: int) -> None:
        pass


def describe_relu(r: Reader, world: int, layers: int) -> Mapping[int, ReluMLP]:
    return dict.fromkeys(range(layers), ReluMLP(width=split(r.integer("width"), world, "intermediate_size"),
                                                reduces=True))


def relu_program(model: Model, at: Pass) -> list[Op]:
    assert at.layer is not None
    f = model.layers[at.layer].ffn
    assert isinstance(f, ReluMLP)
    up, down = (parameter(model, role, at.layer).removesuffix(".weight") for role in ("up", "down"))
    h, fmt = model.hidden, model.weights.format

    def op(operation: str, module: str, format: str, features: tuple[int, int], x: str, y: str) -> Op:
        return Op(operation=operation, module=module, format=format, features=features, layer=at.layer,
                  reads={"x": Read(key=x, columns=None)}, writes={"y": y})

    return [op("linear", up, fmt, (h, f.width), "x", "u"),
            op("activation", up.rpartition(".")[0] + ".act_fn", "relu", (f.width, f.width), "u", "m"),
            op("linear", down, fmt, (f.width, h), "m", "ffn")]


def relu_regions(w: RankRegions, layer: int, f: ReluMLP) -> Iterator[RegionEntry]:
    yield from w.linear("up", layer, f.width, w.model.hidden)
    yield from w.linear("down", layer, w.model.hidden, f.width)


RELU = BlockKind(describe=describe_relu, program=relu_program, regions=relu_regions)
ARCH = dataclasses.replace(ARCHITECTURES["llama"], model_type="toy_relu", vllm_class="ToyReluForCausalLM",
                           ffn=("relu_mlp",), parameters={**ARCHITECTURES["llama"].parameters,
                                                          "up": "mlp.up_proj.weight"})


def toy() -> tuple[Configuration, bytes]:
    c, _ = dense(1)
    data = json.dumps(json.loads(LLAMA.read_bytes()) | {
        "num_hidden_layers": 2, "model_type": "toy_relu", "architectures": ["ToyReluForCausalLM"]}).encode()
    return dataclasses.replace(c, checkpoint=dataclasses.replace(
        c.checkpoint, config_sha512=hashlib.sha512(data).hexdigest())), data


def extensions(c: Configuration, blocks: Mapping[str, BlockKind]) -> Extensions:
    rows = [Choice(architecture=c.card.arch, mode=c.mode, ops=(key,), kernel=kernel, evidence=())
            for key, kernel in ((("rope", "bfloat16"), Rotary()), (("attention", "bf16"), StandIn("attention")),
                                (("activation", "relu"), StandIn("activation")))]
    return DEFAULT.with_(choices=rows, architectures={"toy_relu": ARCH}, blocks=blocks)


def test_a_block_kind_given_from_outside_is_described_planned_and_registered() -> None:
    c, data = toy()
    d = extensions(c, {"relu_mlp": RELU}).resolve(c, data)
    model = d.models[0]
    assert [x.ffn for x in model.layers] == [ReluMLP(width=8192, reduces=True)] * 2
    plan, _ = plan_step(d, REQUESTS, PREFILL, 0, EMPTY)
    assert [p.operation for p in plan.launches[0] if p.layer == 1][-3:] == ["linear", "activation", "linear"]
    up = d.regions[0]["model.layers.1.mlp.up_proj.weight"]
    assert (up.leaf_bits, up.leaves) == (16, 8192 * model.hidden)


def test_a_block_kind_no_entry_describes_is_refused() -> None:
    c, data = toy()
    with pytest.raises(Refused, match="model-undescribed: a relu_mlp block, which no block kind describes"):
        extensions(c, {}).resolve(c, data)


def test_a_block_kind_describing_blocks_of_another_kind_is_refused() -> None:
    c, data = toy()
    wrong = dataclasses.replace(RELU, describe=DEFAULT.blocks["mlp"].describe)
    with pytest.raises(Refused, match="model-undescribed: the relu_mlp block kind describes a mlp block"):
        extensions(c, {"relu_mlp": wrong}).resolve(c, data)

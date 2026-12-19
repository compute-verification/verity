"""The collectives across ranks: all-reduce alone, fused with the norm after it, and the all-gather of the logits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from operations.collective import all_reduce

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model
from ..pins import NCCL_ALGORITHM, Pin
from . import all_reduce_routes
from .kernel import Builder, Call, Entry, Kernel, Launch, Invocation, Signature, tokens
from .single_launch import operand, parameter

TP_GROUP = "tp:0"
"""The name vLLM gives the tensor-parallel group of a single engine, which its collectives carry."""


def _world(model: Model, what: str) -> int:
    if model.world < 2:
        raise Refused("kernel-missing", f"{what} at one rank")
    return model.world


@dataclass(frozen=True, kw_only=True)
class AllReduce:
    """A rank's launch of the sum over ranks of its tokens' rows; the slices it receives from other ranks are wired by
    the plan, not computed here."""

    PINS: ClassVar[tuple[Pin, ...]] = (NCCL_ALGORITHM,)

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        world = _world(model, "an all-reduce")
        statics = all_reduce.launch("nccl_tree", world, 1, model.hidden, node={"chain": tuple(range(world))})
        return (Launch(signature=Signature("vllm.all_reduce.default", Entry.DISPATCHER, writes=(),
                                           constants={"group_name": TP_GROUP}), calls=(
            Call(definition=all_reduce.AllReduce, statics=statics, inputs={"x": operand("tensor", "x")},
                 outputs={"out": operand("return", "y")},
                 rows=range(tokens(invocation))),)),)


@dataclass(frozen=True, kw_only=True)
class AllReduceRmsNorm:
    """The all-reduce fused with the residual add and RMS norm after it, where FlashInfer takes the launch's rows: its
    routine and cluster the node's captured route at the rows (`all_reduce_routes`). Past them, the all-reduce, then
    ``add_norm`` (the fused add and norm) at the launch."""

    PINS: ClassVar[tuple[Pin, ...]] = (NCCL_ALGORITHM,)
    add_norm: Kernel

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        world, h, m = _world(model, "a fused all-reduce norm"), model.hidden, invocation.launch_tokens
        if world > all_reduce_routes.FUSED_MAX_WORLD:
            raise Refused("kernel-missing", f"fused all-reduce norm over {world} ranks: vLLM's budget is stated to "
                                            f"{all_reduce_routes.FUSED_MAX_WORLD}")
        node = (configuration.card.capability, configuration.card.sms, world)
        if m > all_reduce_routes.fused_max_rows(h, *node):
            b = Builder()
            reduced = b.add(AllReduce().launches(invocation, model, configuration))
            b.add(self.add_norm.launches(invocation, model, configuration), {"x": reduced["out"]})
            return b.done()
        route = all_reduce_routes.fused_route(m, h, *node)
        if route is None:
            raise Refused("kernel-missing", f"fused all-reduce norm of {m} rows of {h} over {world} ranks: no capture on "
                                       f"{configuration.card.sku} in mode {configuration.mode.value}")
        statics = all_reduce.launch(route["routine"], world, m, h, rows=1, node=route["node"], fused="rms_norm",
                                    eps=model.eps, sm_count=configuration.card.sms)
        return (Launch(signature=Signature("vllm.flashinfer_trtllm_fused_allreduce_norm.default", Entry.DISPATCHER,
                                           writes=("allreduce_in", "norm_out")), calls=(
            Call(definition=all_reduce.AllReduce, statics=statics,
                 inputs={"x": operand("allreduce_in", "x"), "residual": operand("residual", "residual"),
                         "weight": parameter("rms_gamma", "weight")},
                 outputs={"out": operand("norm_out", "y"), "res": operand("allreduce_in", "residual")}, rows=range(tokens(invocation))),)),)


@dataclass(frozen=True, kw_only=True)
class AllGather:
    """A rank's launch of the gather of every rank's slice of the logits' rows."""

    PINS: ClassVar[tuple[Pin, ...]] = (NCCL_ALGORITHM,)

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        world = _world(model, "an all-gather")
        return (Launch(signature=Signature("vllm.all_gather.default", Entry.DISPATCHER, writes=(),
                                           constants={"dim": -1, "group_name": TP_GROUP, "world_size": world}), calls=(
            Call(definition=all_reduce.AllGather, statics={"world": world, "width": model.vocab_rows, "tail": None},
                 inputs={"x": operand("tensor", "x")}, outputs={"out": operand("return", "y")},
                 rows=range(tokens(invocation))),)),)

"""The collectives across ranks: all-reduce alone, fused with the norm after it, and the all-gather of the logits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from op_circuits.registry import b1_tp2
from op_circuits.registry import tp_allreduce as AR
from op_circuits.registry import tp_allreduce_trtllm as TT

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model
from ..pins import NCCL_ALGORITHM, Pin
from .kernel import Builder, Call, Entry, Kernel, Launch, Invocation, Signature, tokens
from .single_launch import operand, parameter

SETTING = "defaults"
"""The library's name for the setting its fused all-reduce captures ran at: the default mode's (batch invariance turns
the fused all-reduce off)."""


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
        f = b1_tp2.all_reduce(world, model.hidden)
        return (Launch(signature=Signature("vllm.all_reduce.default", Entry.DISPATCHER, writes=(),
                                           constants={"group_name": TP_GROUP}), calls=(
            Call(definition=f.defn, statics=f.bindings, inputs={"parts": operand("tensor", "x")}, outputs={"out": operand("return", "y")},
                 rows=range(tokens(invocation))),)),)


@dataclass(frozen=True, kw_only=True)
class AllReduceRmsNorm:
    """The all-reduce fused with the residual add and RMS norm after it, where FlashInfer takes the launch's rows: its
    shot and cluster read from the library's captures of the card at the rows. Past them, the all-reduce, then
    ``add_norm`` (the fused add and norm) at the launch."""

    PINS: ClassVar[tuple[Pin, ...]] = (NCCL_ALGORITHM,)
    add_norm: Kernel

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        world, h, m = _world(model, "a fused all-reduce norm"), model.hidden, invocation.launch_tokens
        device = (configuration.card.capability, configuration.card.sms)
        if m > AR.fused_max_tokens(h, world, device):
            b = Builder()
            reduced = b.add(AllReduce().launches(invocation, model, configuration))
            b.add(self.add_norm.launches(invocation, model, configuration), {"x": reduced["out"]})
            return b.done()
        found = AR.covered(SETTING, h, "fused", m, world=world, device=device)
        if found is None:
            raise Refused("kernel-missing", f"fused all-reduce norm of {m} rows of {h} over {world} ranks: no capture on "
                                       f"{configuration.card.sku} in mode {configuration.mode.value}")
        definition, statics = TT.fused_binding(found, world, m, h, model.eps, configuration.card.sms)
        return (Launch(signature=Signature("vllm.flashinfer_trtllm_fused_allreduce_norm.default", Entry.DISPATCHER,
                                           writes=("allreduce_in", "norm_out")), calls=(
            Call(definition=definition, statics=statics,
                 inputs={"parts": operand("allreduce_in", "x"), "res": operand("residual", "residual"), "w": parameter("rms_gamma", "weight")},
                 outputs={"out": operand("norm_out", "y"), "res": operand("allreduce_in", "residual")}, rows=range(tokens(invocation))),)),)


@dataclass(frozen=True, kw_only=True)
class AllGather:
    """A rank's launch of the gather of every rank's slice of the logits' rows."""

    PINS: ClassVar[tuple[Pin, ...]] = (NCCL_ALGORITHM,)

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        world = _world(model, "an all-gather")
        f = b1_tp2.all_gather(world, model.vocab_rows)
        return (Launch(signature=Signature("vllm.all_gather.default", Entry.DISPATCHER, writes=(),
                                           constants={"dim": -1, "group_name": TP_GROUP, "world_size": world}), calls=(
            Call(definition=f.defn, statics=f.bindings, inputs={"parts": operand("tensor", "x")}, outputs={"out": operand("return", "y")},
                 rows=range(tokens(invocation))),)),)

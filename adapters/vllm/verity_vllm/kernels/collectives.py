"""The collectives across ranks: all-reduce alone, fused with the norm after it, and the all-gather of the logits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from op_circuits.registry import tp_allreduce as AR
from operations.collective import all_reduce

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model
from ..pins import NCCL_ALGORITHM, Pin
from .kernel import Builder, Entry, Invocation, Kernel, Launch, Signature, one_call, operand, parameter, tokens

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
    """A rank's launch of the sum over ranks of its tokens' rows, on NCCL's tree; the slices it receives from other
    ranks are wired by the plan, not computed here."""

    PINS: ClassVar[tuple[Pin, ...]] = (NCCL_ALGORITHM,)

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        world = _world(model, "an all-reduce")
        statics = all_reduce.launch("nccl_tree", world, 1, model.hidden, node={"chain": tuple(range(world))})
        return (one_call(Signature("vllm.all_reduce.default", Entry.DISPATCHER, writes=(), constants={"group_name": TP_GROUP}),
                         all_reduce.AllReduce, statics, {"x": operand("tensor", "x")}, {"out": operand("return", "y")},
                         range(tokens(invocation))),)


FUSED_ROUTINES = {"AllReduceRmsNormMnnvl_v1": "mnnvl", "AllReduceRmsNormTrtllm_v1": "trtllm"}
"""The library's captured fused route, by the Definition it records, and `AllReduce_v1`'s routine for it."""


def fused_statics(found: AR.Captured, world: int, rows: int, hidden: int, eps: float, sms: int) -> dict:
    """`AllReduce_v1`'s statics for one row of a captured fused all-reduce norm of ``rows`` rows: MNNVL's, or trtllm's at
    the cluster its capture states, at the route's FMA."""
    routine = FUSED_ROUTINES.get(found.definition)
    if found.route != "fused" or routine is None:
        raise Refused("kernel-missing", f"fused all-reduce norm: no circuit of the captured {found.definition}")
    node = {"fma": bool(found.statics["FMA"])}
    if routine == "trtllm":
        node["cluster"] = int(found.statics["CLUSTER"])
    return all_reduce.launch(routine, world, rows, hidden, rows=1, node=node, fused="rms_norm", eps=eps, sm_count=sms)


@dataclass(frozen=True, kw_only=True)
class AllReduceRmsNorm:
    """The all-reduce fused with the residual add and RMS norm after it, where FlashInfer takes the launch's rows: no
    communicator's all-reduce, its order of summation the routine, shot and cluster the library's captures of the card
    state at the rows. Past them, ``reduce``, then ``add_norm`` (the fused add and norm) at the launch."""

    add_norm: Kernel
    reduce: Kernel = AllReduce()

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        world, h, m = _world(model, "a fused all-reduce norm"), model.hidden, invocation.launch_tokens
        device = (configuration.card.capability, configuration.card.sms)
        limit = AR.fused_max_tokens(h, world, device)
        if m > limit:
            b = Builder()
            reduced = b.add(self.reduce.launches(invocation, model, configuration))
            b.add(self.add_norm.launches(invocation, model, configuration), {"x": reduced["out"]})
            return b.done()
        found = AR.covered(SETTING, h, "fused", m, world=world, device=device)
        if found is None:
            raise Refused("kernel-missing", f"fused all-reduce norm of {m} rows of {h} over {world} ranks: no capture on "
                                       f"{configuration.card.sku} in mode {configuration.mode.value}")
        statics = fused_statics(found, world, m, h, model.eps, configuration.card.sms)
        return (one_call(Signature("vllm.flashinfer_trtllm_fused_allreduce_norm.default", Entry.DISPATCHER,
                                   writes=("allreduce_in", "norm_out"),
                                   constants={"fp32_acc": True, "launch_with_pdl": True, "max_token_num": limit,
                                              "pattern_code": 1, "rms_eps": repr(float(model.eps)), "world_size": world}),
                         all_reduce.AllReduce, statics,
                         {"x": operand("allreduce_in", "x"), "residual": operand("residual", "residual"),
                          "weight": parameter("rms_gamma", "weight")},
                         {"out": operand("norm_out", "y"), "res": operand("allreduce_in", "residual")},
                         range(tokens(invocation))),)


@dataclass(frozen=True, kw_only=True)
class AllGather:
    """A rank's launch of the gather of every rank's slice of the logits' rows: a copy, which no order changes."""

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        world = _world(model, "an all-gather")
        return (one_call(Signature("vllm.all_gather.default", Entry.DISPATCHER, writes=(),
                                   constants={"dim": -1, "group_name": TP_GROUP, "world_size": world}),
                         all_reduce.AllGather, {"world": world, "width": model.vocab_rows, "tail": None},
                         {"x": operand("tensor", "x")}, {"out": operand("return", "y")}, range(tokens(invocation))),)

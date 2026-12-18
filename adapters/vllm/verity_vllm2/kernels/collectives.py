"""The collectives across ranks: all-reduce alone, fused with the norm after it, and the all-gather of the logits."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import ClassVar

from op_circuits.registry import b1_tp2
from op_circuits.registry import tp_allreduce as AR
from op_circuits.registry import tp_allreduce_trtllm as TT

from ..configuration import Configuration, Mode
from ..errors import Refused
from ..model.describe import Model
from .kernel import Builder, Call, Canonical, Entry, Kernel, Launch, Shape, Signature, tokens
from .single import o, p

COLLECTIVE_PIN = "nccl-algorithm"
"""The serving pin that fixes NCCL's algorithm and protocol, so a sum over ranks is in the order its Definition states."""
SETTINGS = {Mode.DEFAULT: "defaults"}
"""The library's name for the setting its fused all-reduce captures ran at, by mode."""


TP_GROUP = "tp:0"
"""The name vLLM gives the tensor-parallel group of a single engine, which its collectives carry."""


def _sig(symbol: str, writes: tuple[str, ...], order: Canonical | None,
         constants: dict[str, int | bool | str] | None = None) -> Signature:
    return Signature(symbol=symbol, entry=Entry.DISPATCHER, constants=constants or {}, warps=None, grid=(),
                     writes=writes, scratch=(), hardware_order=order)


def capability(configuration: Configuration) -> tuple[int, int]:
    """The card's compute capability, from its architecture ``sm_<major><minor>[a|f]``."""
    m = re.fullmatch(r"sm_(\d+)(\d)[af]?", configuration.card.arch)
    if m is None:
        raise Refused("configuration-malformed", f"card {configuration.card.sku}: architecture {configuration.card.arch!r}")
    return int(m[1]), int(m[2])


def _world(model: Model, what: str) -> int:
    if model.world < 2:
        raise Refused("no-kernel", f"{what} at one rank")
    return model.world


@dataclass(frozen=True, kw_only=True)
class AllReduce:
    """A rank's launch of the sum over ranks of its tokens' rows; the slices it receives from other ranks are wired by
    the plan, not computed here."""

    PINS: ClassVar[tuple[str, ...]] = (COLLECTIVE_PIN,)

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        world = _world(model, "an all-reduce")
        f = b1_tp2.all_reduce(world, model.hidden)
        return (Launch(signature=_sig("vllm.all_reduce.default", (), Canonical(pin=COLLECTIVE_PIN),
                                      {"group_name": TP_GROUP}), calls=(
            Call(definition=f.defn, statics=f.bindings, inputs={"parts": o("tensor", "x")}, outputs={"out": o("return", "y")},
                 rows=range(tokens(shape))),)),)


@dataclass(frozen=True, kw_only=True)
class AllReduceRmsNorm:
    """The all-reduce fused with the residual add and RMS norm after it, where FlashInfer takes the launch's rows: its
    shot and cluster read from the library's captures of the card at the rows. Past them, the all-reduce, then
    ``add_norm`` (the fused add and norm) at the launch."""

    PINS: ClassVar[tuple[str, ...]] = (COLLECTIVE_PIN,)
    add_norm: Kernel

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        world, h, m = _world(model, "a fused all-reduce norm"), model.hidden, shape.launch_tokens
        device = (capability(configuration), configuration.card.sms)
        if m > AR.fused_max_tokens(h, world, device):
            b = Builder()
            reduced = b.add(AllReduce().launches(shape, model, configuration))
            b.add(self.add_norm.launches(shape, model, configuration), {"x": reduced["out"]})
            return b.done()
        setting = SETTINGS.get(configuration.mode)
        found = None if setting is None else AR.covered(setting, h, "fused", m, world=world,
                                                        device=(capability(configuration), configuration.card.sms))
        if found is None:
            raise Refused("no-kernel", f"fused all-reduce norm of {m} rows of {h} over {world} ranks: no capture on "
                                       f"{configuration.card.sku} in mode {configuration.mode.value}")
        definition, statics = TT.fused_binding(found, world, m, h, model.eps, configuration.card.sms)
        return (Launch(signature=_sig("vllm.flashinfer_trtllm_fused_allreduce_norm.default", ("allreduce_in", "norm_out"), None), calls=(
            Call(definition=definition, statics=statics,
                 inputs={"parts": o("allreduce_in", "x"), "res": o("residual", "residual"), "w": p("rms_gamma", "weight")},
                 outputs={"out": o("norm_out", "y"), "res": o("allreduce_in", "residual")}, rows=range(tokens(shape))),)),)


@dataclass(frozen=True, kw_only=True)
class AllGather:
    """A rank's launch of the gather of every rank's slice of the logits' rows."""

    PINS: ClassVar[tuple[str, ...]] = (COLLECTIVE_PIN,)

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        world = _world(model, "an all-gather")
        f = b1_tp2.all_gather(world, model.vocab_rows)
        return (Launch(signature=_sig("vllm.all_gather.default", (), Canonical(pin=COLLECTIVE_PIN),
                                      {"dim": -1, "group_name": TP_GROUP, "world_size": world}), calls=(
            Call(definition=f.defn, statics=f.bindings, inputs={"parts": o("tensor", "x")}, outputs={"out": o("return", "y")},
                 rows=range(tokens(shape))),)),)

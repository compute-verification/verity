"""The adapter's one exception and the closed list of reasons it is raised for."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Literal

Reason = Literal[
    "configuration-unsupported",
    "configuration-malformed",
    "card-mismatch",
    "build-mismatch",
    "setting-mismatch",
    "pin-missing",
    "hook-site-missing",
    "model-undescribed",
    "width-indivisible",
    "memory-exceeded",
    "parameter-unmapped",
    "kernel-missing",
    "program-missing",
    "advice-malformed",
    "sampling-unseeded",
    "sampling-unrecorded",
    "advice-too-long",
    "wiring-inexpressible",
    "prefix-unattributed",
    "circuit-malformed",
    "launch-diverged",
    "replay-diverged",
    "boundary-unrecordable",
    "epoch-open",
    "values-unavailable",
    "values-unreleased",
]

REASONS: Mapping[Reason, str] = {
    "configuration-unsupported": "supported.toml has no configuration of this name",
    "configuration-malformed": "a field of supported.toml or of a card's data sheet is missing, unknown or of the wrong type",
    "card-mismatch": "the device that served is not the configuration's card",
    "build-mismatch": "the vLLM build or a kernel library that served is not the configuration's",
    "setting-mismatch": "the mode, ranks, KV format, drafting, capture sizes, an engine setting or the environment that served "
                        "differs from the configuration's",
    "pin-missing": "an engine pin the configuration needs was not armed while serving, or in the replay",
    "hook-site-missing": "the installed vLLM lacks a site the adapter hooks at this build",
    "model-undescribed": "config.json states a structure no architecture describes, or is not the checkpoint's",
    "width-indivisible": "a width of the model does not divide among the configuration's ranks",
    "memory-exceeded": "what the configuration states the engine holds on a card (weights, KV pool, indexer buffers) is "
                       "more than the card's memory, or it states no KV pool and the indexer's decode logits are "
                       "more than vLLM's memory profile leaves outside the pool it sizes",
    "parameter-unmapped": "a checkpoint parameter maps to no region of the registered weights",
    "kernel-missing": "no kernel computes an operation the model needs on this configuration",
    "program-missing": "the plan has no program for a layer of this structure, or no drafter for the drafting method",
    "advice-malformed": "an advice line is not one record in its one spelling, or the records are out of order",
    "sampling-unseeded": "a request that samples arrived without a seed",
    "sampling-unrecorded": "a request sets a sampling parameter the store does not hold away from vLLM's default",
    "advice-too-long": "the epoch's advice is longer than the registered compiler's cap",
    "wiring-inexpressible": "the plan cannot state where a port's value comes from: a value or rows no call computed, a column "
                            "cut of a strided cut, ranks predicting different launches, or a registered region read at "
                            "another leaf width, which needs a conversion",
    "prefix-unattributed": "a prefix-cache hit reads cache rows another request computed, which the advice does not name",
    "circuit-malformed": "the plan's Program fails the language's check: a port's sources do not make its type, or read "
                         "no earlier call",
    "launch-diverged": "a launch the second engine made differs from the one the plan names at that place",
    "replay-diverged": "the second engine emitted tokens serving did not",
    "boundary-unrecordable": "serving reached a boundary whose KV state the store cannot hold",
    "epoch-open": "the epoch was asked for its circuit or values, or a next epoch begun, before serving closed it",
    "values-unavailable": "a block's values cannot be supplied",
    "values-unreleased": "the store did not delete an epoch's values",
}


class Refused(Exception):
    """The adapter's one refusal: ``reason`` is a key of `REASONS`, ``detail`` names the object refused (a field, a
    step, a rank, a launch, a parameter)."""

    reason: Reason
    detail: str

    def __init__(self, reason: Reason, detail: str) -> None:
        if reason not in REASONS:
            raise ValueError(f"{reason!r} is not one of the adapter's reasons (errors.REASONS)")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail

    def __reduce__(self) -> tuple[type[Refused], tuple[Reason, str]]:
        return Refused, (self.reason, self.detail)


@contextmanager
def where(place: str) -> Iterator[None]:
    """A refusal inside names ``place`` before its detail."""
    try:
        yield
    except Refused as e:
        e.detail = f"{place}: {e.detail}"
        e.args = (f"{e.reason}: {e.detail}",)
        raise

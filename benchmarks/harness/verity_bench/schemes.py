"""A benchmark's useful-work scheme, given by its registered name (`verity.protocols.accounting.scheme`), and
the PoUW kernel scheme it runs on a card, given by the card's short name (`kit.card_short`).

- `useful_work(name)`: the registered compute scheme ``name``; ValueError naming the registered ones otherwise.
- `attached(name, weights, given)`: ``name`` attached to a benchmark's exchange with no engine, its run opened.
- `served(scheme)`: ``scheme`` where an adapter entry attaches it to a served run; `NotImplementedError` otherwise.
- `kernel_scheme(name, card, pinned)`: the PoUW kernel scheme ``name`` runs on ``card``.
- `arch(short)`: the build target of the GPU card whose ``short`` is ``short`` (`verity.site.device.gpu_card_called`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from verity.protocols.accounting import scheme as registry

__all__ = ["arch", "attached", "kernel_scheme", "served", "useful_work"]


def useful_work(name: str) -> registry.Scheme:
    """The compute scheme declared under ``name`` (`run.schemes.get`); ValueError naming the declared compute schemes
    otherwise, every declaration loaded only to name them (`run.schemes.load`)."""
    from verity.protocols.run import schemes

    try:
        found = schemes.get(name)
    except KeyError as e:
        unknown = e
    else:
        if found.resource == "compute":
            return found
        unknown = None
    compute = sorted(n for n, s in schemes.load().items() if s.resource == "compute")
    raise ValueError(f"--protocol {name!r} is no registered compute scheme; registered: {', '.join(compute)}") from unknown


class _Exchange:
    """A benchmark's exchange with no engine: each hook's subscribers in order, and the requests filed."""

    def __init__(self) -> None:
        self.subscribers: dict[str, list[Callable[[Any], None]]] = defaultdict(list)
        self.requests: list[tuple[str, Any]] = []

    def subscribe(self, name: str, hook: str, fn: Callable[[Any], None], takes: object = None) -> None:
        self.subscribers[hook].append(fn)

    def request(self, name: str, request: Any) -> None:
        self.requests.append((name, request))

    def emit(self, event: Any) -> None:
        for fn in tuple(self.subscribers[event.hook]):
            fn(event)


def attached(name: str, weights: dict, given: dict) -> object:
    """What scheme ``name``'s ``attach`` returned on an exchange with no engine: ``weights`` registered by key, phase 0 open."""
    from verity import hooks as H
    from verity.protocols.run import schemes as declarations

    scheme = declarations.get(name)
    exchange = _Exchange()
    ctx = {"settings": registry.settings(scheme, given), "gate": None, "private": None}
    on = scheme.attach(exchange, ctx)
    for r in scheme.requests(ctx):
        if (scheme.name, r) not in exchange.requests:
            exchange.request(scheme.name, r)
    exchange.emit(H.RegisteredValues(tuple((str(k), w) for k, w in weights.items()), operands={str(k): k for k in weights}))
    exchange.emit(H.PhaseOpened(0, 0))
    return on


def served(scheme: registry.Scheme) -> registry.Scheme:
    """``scheme``, where an adapter entry attaches it to a served run (`Scheme.option`); `NotImplementedError` naming
    what it lacks otherwise."""
    if not scheme.option:
        raise NotImplementedError(
            f"{scheme.name} is not served: no adapter entry attaches it to a served run, so no kernel computes its "
            f"workload's products while serving and no verifier ({scheme.protocol}) answers for a served run of it")
    return scheme


def arch(short: str) -> str:
    """The ``arch`` of the GPU card whose ``short`` is ``short`` (`verity.site.device.gpu_card_called`)."""
    from verity.site.device import gpu_card_called

    from verity_bench.kit import cards_directory

    return gpu_card_called(short, directory=cards_directory())["arch"]


def kernel_scheme(name: str, card: str, pinned: bool) -> str:
    """The PoUW kernel scheme the served useful-work scheme ``name`` runs on the card ``card`` (its short name, its
    architecture `arch`), with registration pinning the weights or not (its declared ``kernels``, whose `LookupError`
    names the cards it runs on)."""
    return registry.declared(served(useful_work(name)), "kernels")(card, pinned=pinned, arch=arch(card))

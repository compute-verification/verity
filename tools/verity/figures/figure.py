"""A figure: a guarantee's bound evaluated at named parameters, over a scope of compute and a span of time."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from verity.protocol import MONITORING_PERIODS

ROOT = Path(__file__).resolve().parents[3]
CENSUS = ROOT / "calibration" / "census"


@dataclass(frozen=True)
class Param:
    value: Fraction
    source: str


@dataclass(frozen=True)
class Scope:
    """Compute the figure is pooled over: machines audited one window at a time."""
    name: str
    machines: int
    gpus: int
    window_s: int


@dataclass(frozen=True)
class Figure:
    """``value(params, scope, seconds)`` is the figure over ``seconds`` of ``scope``'s compute, in ``unit``."""
    name: str
    unit: str
    guarantee: str
    params: Callable[[], dict[str, Param]]
    value: Callable[[dict[str, Param], Scope, int], float]


def scopes(census: Path = CENSUS) -> tuple[Scope, ...]:
    """The census's reference datacenter, and the world's compute (its reference adversary) as machines of that size."""
    (dc,) = [d for d in json.loads((census / "deployments.json").read_text()) if d.get("role") == "reference"]
    (world,) = [d for d in json.loads((census / "adversary.json").read_text()) if d.get("role") == "reference"]
    per, gpus = dc["gpus_per_machine"], int(world["h100_equivalents"])
    return (Scope("datacenter", dc["machines"], dc["machines"] * per, dc["window_s"]),
            Scope("world", gpus // per, gpus, dc["window_s"]))


def spans(scope: Scope) -> tuple[tuple[str, int], ...]:
    """One window, then each monitoring period, in seconds."""
    return (("window", scope.window_s), *MONITORING_PERIODS)


def table(figure: Figure, census: Path = CENSUS) -> list[dict]:
    """The figure over each scope and span."""
    p = figure.params()
    return [{"figure": figure.name, "scope": s.name, "span": span, "value": figure.value(p, s, secs), "unit": figure.unit}
            for s in scopes(census) for span, secs in spans(s)]

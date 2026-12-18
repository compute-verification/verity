"""The mixture-of-experts kernels: the router, the routed experts and the shared experts."""

from __future__ import annotations

from dataclasses import dataclass

from ..model.describe import Model
from .kernel import Launch, Shape


@dataclass(frozen=True, kw_only=True)
class Router:
    """The router's logits, biased top-k and weights."""

    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class RoutedExperts:
    """The input's group quantization, the routing table's alignment and the experts, one launch each over the same
    tokens; the alignment's atomics order is stated in its signature, canonical or advice."""

    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class SharedExperts:
    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError

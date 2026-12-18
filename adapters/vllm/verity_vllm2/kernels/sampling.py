"""The samplers: greedy, seeded and rejection sampling, and the selection of a draft pass's tokens."""

from __future__ import annotations

from dataclasses import dataclass

from ..model.describe import Model
from .kernel import Launch, Shape


@dataclass(frozen=True, kw_only=True)
class GreedySample:
    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class SeededSample:
    """Sampling under each request's seed: several launches whose one call selects the token, reading the logits
    from the first and writing from the last."""

    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class RejectionSample:
    """Verifying a step's drafted tokens against the target's probabilities."""

    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class DraftSelect:
    """The token a draft pass proposes for each request it continues."""

    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError

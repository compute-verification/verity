"""The samplers: greedy, seeded and rejection sampling, and the selection of a draft pass's tokens. A sampler's shape
has one span a request, as long as the rows of logits it samples."""

from __future__ import annotations

from dataclasses import dataclass

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model
from .kernel import Launch, Shape
from .single import ACCEPT, TOKEN_SELECT


@dataclass(frozen=True, kw_only=True)
class GreedySample:
    """The first largest logit of each row."""

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        return TOKEN_SELECT.launches(shape, model, configuration)


@dataclass(frozen=True, kw_only=True)
class SeededSample:
    """Sampling under each request's seed: refused, since no op circuit computes the sampler's chain of launches."""

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        raise Refused("no-kernel", "seeded sampling: no op circuit computes the temperature, top-k, top-p and Gumbel chain")


@dataclass(frozen=True, kw_only=True)
class RejectionSample:
    """Verifying each request's drafted tokens against the target's greedy tokens: one call a request."""

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        return ACCEPT.launches(shape, model, configuration)


@dataclass(frozen=True, kw_only=True)
class DraftSelect:
    """The token a draft pass proposes for each request it continues: the first largest of its logits."""

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        if shape.draft_pass < 1 and configuration.drafting is None:
            raise Refused("no-kernel", "a draft token without drafting")
        return TOKEN_SELECT.launches(shape, model, configuration)

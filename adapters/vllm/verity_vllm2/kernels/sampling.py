"""The samplers: greedy sampling and the selection of a draft pass's tokens, one token a row of logits."""

from __future__ import annotations

from dataclasses import dataclass

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model
from .kernel import Launch, Shape
from .single import TOKEN_SELECT


@dataclass(frozen=True, kw_only=True)
class GreedySample:
    """The first largest logit of each row."""

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        return TOKEN_SELECT.launches(shape, model, configuration)


@dataclass(frozen=True, kw_only=True)
class DraftSelect:
    """The token a draft pass proposes for each request it continues: the first largest of its logits."""

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        if shape.draft_pass < 1 and configuration.drafting is None:
            raise Refused("no-kernel", "a draft token without drafting")
        return TOKEN_SELECT.launches(shape, model, configuration)

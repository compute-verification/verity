"""The attention kernels that make several launches: sparse MLA with its indexer, ragged and masked attention."""

from __future__ import annotations

from dataclasses import dataclass

from ..model.describe import Model
from .kernel import Launch, Shape


@dataclass(frozen=True, kw_only=True)
class SparseMla:
    """Sparse MLA decode and prefill over a paged latent cache: the query's quantization, then the attention over the
    keys the indexer selected, wired between them."""

    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class SparseMlaIndexer:
    """The indexer's query quantization, logits, top-k and mask; a layer that reuses an earlier layer's selection
    launches nothing."""

    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class RaggedAttention:
    """Attention over the step's spans packed without padding."""

    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class MaskedAttention:
    """Attention over a padded batch under a mask."""

    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError

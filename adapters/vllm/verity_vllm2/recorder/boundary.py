"""The KV state at a boundary: its copy-out while serving, its file format, and its one reader."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True, kw_only=True)
class KvState:
    """Rank ``rank``'s KV cache at boundary ``boundary``: each layer's cache bytes, and each open request's pages in
    order."""

    boundary: int
    rank: int
    layers: Mapping[str, bytes]
    pages: Mapping[int, tuple[int, ...]]


def copy_out(caches: Mapping[str, torch.Tensor], pages: Mapping[int, tuple[int, ...]], directory: Path, boundary: int,
             rank: int) -> Path:
    """Write the pages ``pages`` name of each layer's cache in ``caches`` to a new file in ``directory``; its path."""
    raise NotImplementedError


def read_boundary(path: Path) -> KvState:
    """The state `copy_out` wrote to ``path``. Refused ``unsupplied`` for a file that is not one whole."""
    raise NotImplementedError

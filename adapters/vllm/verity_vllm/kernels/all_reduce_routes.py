"""Which FlashInfer kernel computes vLLM's fused all-reduce and norm at its default settings, by node: the routes its
captures showed (`all_reduce_routes.json`)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

FUSED_MAX_BYTES = 512 * 1024
"""vLLM's `_max_token_num` budget where a node states no ``max_bytes``: the fused call takes a launch of up to this many
bytes of bf16."""

FUSED_MAX_WORLD = 8
"""The most ranks vLLM's budget is stated for."""

NODES = json.loads(Path(__file__).with_suffix(".json").read_text())
"""A node is ``world`` ranks of a device of a compute capability and SM count; each of its routes is the launches of
``rows`` [fewest, most] rows of ``hidden`` bf16, which ``routine`` computes at what the ``node`` decides
(`all_reduce.launch`)."""


def _node(capability: tuple[int, int], sms: int, world: int) -> Mapping[str, Any]:
    key = (list(capability), sms, world)
    return next((n for n in NODES if (n["compute_capability"], n["sms"], n["world"]) == key), {})


def fused_max_rows(hidden: int, capability: tuple[int, int], sms: int, world: int) -> int:
    """The most rows of a launch vLLM hands FlashInfer's fused all-reduce and norm."""
    return _node(capability, sms, world).get("max_bytes", FUSED_MAX_BYTES) // (hidden * 2)


def fused_route(rows: int, hidden: int, capability: tuple[int, int], sms: int, world: int) -> Mapping[str, Any] | None:
    """The captured route of a fused launch of ``rows`` rows on the node, or None where no capture holds it."""
    return next((r for r in _node(capability, sms, world).get("routes", ())
                 if r["hidden"] == hidden and r["rows"][0] <= rows <= r["rows"][1]), None)

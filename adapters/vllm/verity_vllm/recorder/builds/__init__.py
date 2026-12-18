"""Data: the vLLM API of each build, by its full commit."""

from __future__ import annotations

from collections.abc import Mapping

from ..api import VllmApi
from .v2_runner import V2Runner

BUILDS: Mapping[str, VllmApi] = {"d9105ea8001e0a6d77a96327d17515bb5791fb36": V2Runner()}

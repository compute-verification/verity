"""Data: what each vLLM model class reads from config.json and runs, each key with the vLLM source it comes from."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, kw_only=True)
class Key:
    """A config.json key: ``fallback`` is the value vLLM's model class takes where config.json omits it, None where it
    requires the key; ``source`` is the vLLM path and line at the configuration's build."""

    key: str
    fallback: int | float | str | bool | None
    source: str


@dataclass(frozen=True, kw_only=True)
class Architecture:
    """A model type as its vLLM class runs it: ``keys`` by `describe`'s field, ``parameters`` from a vLLM parameter
    name pattern to the region it is registered in."""

    model_type: str
    vllm_class: str
    attention: Literal["gqa", "sparse_mla"]
    keys: Mapping[str, Key]
    parameters: Mapping[str, str]


ARCHITECTURES: Mapping[str, Architecture] = {}
"""Every architecture `describe` knows, by config.json's ``model_type``."""

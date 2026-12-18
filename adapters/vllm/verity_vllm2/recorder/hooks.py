"""Data: every site where the adapter hooks vLLM, per build, and the one way to install them."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True, kw_only=True)
class HookSite:
    """Attribute ``attribute`` of module ``module`` at vLLM build ``build``, hooked for ``role``: wrapped while serving
    (``around``), replaced by an engine pin (``pin``), or in the replay: a step's part whose launches are observed
    (``phase``), a Python entry observed as one launch (``entry``), or the registered body of dispatcher op ``role``,
    re-entered so its launches are observed (``reenter``)."""

    build: str
    role: str
    module: str
    attribute: str
    kind: Literal["around", "pin", "phase", "entry", "reenter"]


SITES: tuple[HookSite, ...] = ()
"""Every site; no two share a build and a role."""


def install(build: str, wrappers: Mapping[str, Callable[..., Any]]) -> Callable[[], None]:
    """Wrap the site of each role of ``wrappers`` at ``build``; the returned function restores them. Refused
    ``hook-site-missing`` naming the module and attribute before anything is wrapped. Nothing is hooked at import."""
    raise NotImplementedError

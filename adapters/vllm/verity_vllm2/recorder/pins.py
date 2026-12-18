"""The engine pins: settings that change what vLLM computes, armed while serving and stated in the advice's header."""

from __future__ import annotations

from dataclasses import dataclass

from ..configuration import Configuration


@dataclass(frozen=True, kw_only=True)
class Pin:
    """Engine pin ``name``, armed by replacing the hook site of role ``role``."""

    name: str
    role: str
    why: str


PINS: tuple[Pin, ...] = ()


def required(configuration: Configuration) -> tuple[str, ...]:
    """The pins ``configuration``'s serving must arm, which its header must state."""
    raise NotImplementedError


def arm(configuration: Configuration) -> tuple[str, ...]:
    """Arm `required`'s pins in this process; the names armed, for the header. Refused ``hook-site-missing``."""
    raise NotImplementedError

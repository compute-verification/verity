"""The one vLLM general plugin: in the engine core's process it arms the pins, writes the header and hooks the
scheduler."""

from __future__ import annotations

from pathlib import Path

from ..configuration import Configuration


def register() -> None:
    """vLLM's entry point, called in every process that loads plugins: does nothing outside an engine core, and inside
    one serves the configuration and store `start` was given."""
    raise NotImplementedError


def start(configuration: Configuration, store: Path) -> None:
    """Arm ``configuration``'s pins, refuse a device or build that is not its own (`advice.served`), and record the
    epoch's advice, values and boundaries in ``store``."""
    raise NotImplementedError

"""The scheduler's events as advice records, written as serving runs."""

from __future__ import annotations

from typing import TYPE_CHECKING, BinaryIO

from ..advice import Arrive, Boundary, Close, Finish, Header, Step
from ..configuration import Configuration

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request


def header(configuration: Configuration, pins: tuple[str, ...]) -> Header:
    """The header of the engine serving in this process: its build, devices, settings and environment as vLLM, the
    driver and the process report them, and the ``pins`` armed."""
    raise NotImplementedError


class Trace:
    """One engine core's advice, written to ``out`` a line a record from ``first``, the header; each method writes
    its record and returns it."""

    def __init__(self, out: BinaryIO, first: Header) -> None:
        raise NotImplementedError

    def arrive(self, request: Request, before_step: int) -> Arrive:
        """Refused ``unseeded-sampling`` for a request that samples without a seed, before it is scheduled."""
        raise NotImplementedError

    def step(self, output: SchedulerOutput) -> Step:
        raise NotImplementedError

    def finish(self, request: Request, after_step: int) -> Finish:
        raise NotImplementedError

    def boundary(self, before_step: int) -> Boundary:
        raise NotImplementedError

    def close(self, before_step: int) -> Close:
        raise NotImplementedError

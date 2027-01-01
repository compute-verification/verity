"""What Verity and an integration agree on: a program, and the values of its runs.

An integration runs a workload in whatever way suits it: a server, a training loop, one machine or many. It says what the
workload computes as one program, fixed before the run. From a run it gives the program's inputs, outputs and advice, and
later the values at the edges of any calls it is asked for. It does not know why it is asked.

A call is named as it stands in the program: (("step", 2), ("row", 0), ("token", 1), ("layer", 3), ("kernel", 5)) is the sixth
kernel in the fourth layer of a token. Each name counts the calls of that name in the call around it. Values are words, in
the order of the call's ports. Only kernels' edges are on offer, since a compiled kernel does not say what is inside it. The
inside follows from the inputs and the call's own program, which Core can execute.
"""
from typing import Protocol

Call = tuple[tuple[str, int], ...]
Ports = tuple[list[int], list[int]]  # a call's inputs and its outputs


class Execution(Protocol):
    """One run of a program."""
    inputs: list[int]
    outputs: list[int]
    advice: str

    def kernels(self) -> list[Call]:
        """Every kernel call of the run, in order."""

    def materialize(self, calls: list[Call]) -> list[Ports]:
        """The values at the edges of these calls. The integration may have kept them, or compute them again."""


class Verifier(Protocol):
    def __call__(self, step: int, answers: list | None) -> list[int]:
        """The fresh words of a step, asked for once the step before has answered and this one's work is fixed."""

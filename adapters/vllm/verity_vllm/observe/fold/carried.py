"""A `fold(carried=True)`'s carried inputs: the log is of steps of a computation that began before it (a replayed
window's recorded steps), so an element a step reads that nothing in the log wrote is an input. One parameter
`carried_<bits>` per element width, after the supplied inputs and before the weights, an Array whose leaves the reads
take in issue order; each is sized when the fold finishes."""

from __future__ import annotations

from verity.circuits.refs import Affine
from verity.circuits.types import Array, Value

from verity_vllm.observe.events import ViewDesc

#: the element widths carried elements are taken of, a parameter each
CARRIED_BITS = (8, 16, 32, 64)


class CarriedInputs:
    def __init__(self, err: type[Exception] = ValueError) -> None:
        #: each width's parameter index and the leaves issued of it; ``err`` is raised for a width that has none
        self.param: dict[int, int] = {}
        self.issued: dict[int, int] = {}
        self.err = err

    def declare(self, params: list) -> None:
        """Append every width's parameter (empty until `finalise`) to `params`."""
        for bits in CARRIED_BITS:
            self.param[bits], self.issued[bits] = len(params), 0
            params.append((f"carried_{bits}", Array(0, Value(bits))))

    def leaves(self, run: ViewDesc) -> Affine:
        """Fresh leaves of the parameter of ``run``'s width, for elements the log holds no producer of."""
        if run.bits not in self.param:
            raise self.err(f"an element of {run.bits} bits read before the log wrote it: {run!r}")
        base = self.issued[run.bits]
        self.issued[run.bits] = base + run.numel
        return Affine("p", self.param[run.bits], base, run.numel)

    def finalise(self, params: tuple) -> tuple:
        """`params` with every carried parameter sized to the leaves issued of it."""
        out = list(params)
        for bits, pidx in self.param.items():
            out[pidx] = (out[pidx][0], Array(self.issued[bits], Value(bits)))
        return tuple(out)

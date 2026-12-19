"""The circuit description the compiler emits: templates of port bit lengths, instances whose input ports are ordered
concatenations of slices, the named input slots and the exposed outputs, and its structural check."""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import prod

from ..errors import Refused

Path = tuple[int, ...]


@dataclass(frozen=True, kw_only=True)
class CircuitTemplate:
    """A Definition's port bit lengths, in signature order."""

    inputs: tuple[int, ...]
    outputs: tuple[int, ...]


@dataclass(frozen=True, kw_only=True)
class Output:
    """Output port ``port`` of the instance at ``instance``."""

    instance: Path
    port: int


@dataclass(frozen=True, kw_only=True)
class Literal:
    bits: int
    value: int


@dataclass(frozen=True, kw_only=True)
class Slice:
    """``bits`` consecutive bits of ``source`` (an input slot by name, an output or a literal) from bit ``start``, bit 0
    the lowest; each axis ``(count, stride)`` repeats them ``count`` times ``stride`` bits apart, the outermost first."""

    source: str | Output | Literal
    start: int
    bits: int
    axes: tuple[tuple[int, int], ...] = ()

    def length(self, size: int) -> int:
        """The bits it reads of a source of ``size`` bits; ValueError for a read outside it."""
        last = self.start + self.bits
        if self.start < 0 or self.bits <= 0:
            raise ValueError(f"bits {self.start}+{self.bits}")
        for count, stride in self.axes:
            if count <= 0 or stride < 0:
                raise ValueError(f"axis {count}x{stride}")
            last += (count - 1) * stride
        if last > size:
            raise ValueError(f"bits to {last} of a source of {size}")
        return self.bits * prod(n for n, _ in self.axes)


Port = tuple[Slice, ...]
"""An ordered concatenation of slices, the first piece lowest."""


@dataclass(frozen=True, kw_only=True)
class Instance:
    """One application of template ``template`` (its Definition's descriptor id): application ``row`` of call ``call``
    of launch ``launch`` on rank ``rank`` in step ``step``, in replay block ``replay_block``. An instance is its path;
    ``inputs`` are its ports in signature order."""

    template: str
    replay_block: int
    step: int
    rank: int
    launch: int
    call: int
    row: int
    inputs: tuple[Port, ...] = field(compare=False, repr=False)

    @property
    def path(self) -> Path:
        return (self.step, self.rank, self.launch, self.call, self.row)


class Origin(enum.Enum):
    """Where an input slot's bits come from: a registered region, the requests' certified input, the state before the
    epoch, or advice."""

    REGISTERED = "registered"
    INGRESS = "ingress"
    PRIOR = "prior"
    ADVICE = "advice"


@dataclass(frozen=True, kw_only=True)
class CircuitDescription:
    """``inputs`` the named input slots and their bit lengths, ``origins`` where each slot's bits come from,
    ``instances`` in topological order and ``outputs`` the exposed values."""

    inputs: tuple[tuple[str, int], ...]
    origins: Mapping[str, Origin]
    instances: tuple[Instance, ...]
    outputs: tuple[Port, ...]


def check(d: CircuitDescription, catalog: Mapping[str, CircuitTemplate]) -> None:
    """Refused ``circuit-malformed`` naming the first slot, instance or port that is not well formed: every slice in
    bounds of a declared slot, a literal or an earlier instance's output, every port the template's bit length, the
    instances in contiguous replay blocks."""
    sizes = dict(d.inputs)
    if len(sizes) != len(d.inputs) or any(not name or width <= 0 for name, width in d.inputs) or set(d.origins) != set(sizes):
        raise Refused("circuit-malformed", "input slots: a name twice, empty, of no bits or without its origin")
    made: dict[Path, tuple[int, ...]] = {}

    def width(port: Port, where: str) -> int:
        if not port:
            raise Refused("circuit-malformed", f"{where}: no slice")
        total = 0
        for k, piece in enumerate(port):
            s = piece.source
            if isinstance(s, Literal):
                if s.bits <= 0 or s.value < 0 or s.value.bit_length() > s.bits:
                    raise Refused("circuit-malformed", f"{where} slice {k}: literal {s.value} of {s.bits} bits")
                size = s.bits
            elif isinstance(s, Output):
                ports = made.get(s.instance, ())
                if not 0 <= s.port < len(ports):
                    raise Refused("circuit-malformed", f"{where} slice {k}: output {s.port} of {s.instance}, no earlier "
                                                       "instance's")
                size = ports[s.port]
            elif s in sizes:
                size = sizes[s]
            else:
                raise Refused("circuit-malformed", f"{where} slice {k}: {s!r} is no input slot")
            try:
                total += piece.length(size)
            except ValueError as e:
                raise Refused("circuit-malformed", f"{where} slice {k}: {e}") from e
        return total

    block = -1
    for x in d.instances:
        where = f"{x.template} at {x.path}"
        if min(x.path) < 0 or x.path in made:
            raise Refused("circuit-malformed", f"{where}: an address twice or negative")
        if x.replay_block not in (block, block + 1):
            raise Refused("circuit-malformed", f"{where}: replay block {x.replay_block} after {block}")
        block = x.replay_block
        t = catalog.get(x.template)
        if t is None:
            raise Refused("circuit-malformed", f"{where}: no such template")
        if len(x.inputs) != len(t.inputs):
            raise Refused("circuit-malformed", f"{where}: {len(x.inputs)} ports of {len(t.inputs)}")
        for p, (port, bits) in enumerate(zip(x.inputs, t.inputs)):
            if (got := width(port, f"{where} port {p}")) != bits:
                raise Refused("circuit-malformed", f"{where} port {p}: {got} bits, the template's {bits}")
        made[x.path] = t.outputs
    for k, port in enumerate(d.outputs):
        width(port, f"output {k}")

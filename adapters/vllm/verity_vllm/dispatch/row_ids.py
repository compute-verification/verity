"""The row-id grammar: ``<model>__<dtype>__<target>__tp<N>__b<N>__i<N>__o<N>__<arrivals>__<sampling>__<execution>``, and the
fields a row id names (its device class, tensor-parallel world, batch and execution label)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

ROW_FIELDS = ("model", "dtype", "target", "world", "batch", "max_input", "max_output", "arrivals", "sampling", "execution")
_ROW_INT_PREFIX = {"world": "tp", "batch": "b", "max_input": "i", "max_output": "o"}
_TOKEN = re.compile(r"__(tp|b|i|o)(\d+)(?=__)")


@dataclass(frozen=True)
class RowId:
    """A sweep row id: ``<model>__<dtype>__<target>__tp<N>__b<N>__i<N>__o<N>__<arrivals>__<sampling>__<execution>``.

    ``str(row)`` gives the id back; ``RowId.parse`` refuses anything else.
    """

    model: str
    dtype: str
    target: str
    world: int
    batch: int
    max_input: int
    max_output: int
    arrivals: str
    sampling: str
    execution: str

    @classmethod
    def parse(cls, row: str) -> RowId:
        parts = str(row).split("__")
        if len(parts) != len(ROW_FIELDS) or not all(parts):
            raise ValueError(f"row id {row!r}: expected {len(ROW_FIELDS)} '__'-separated fields ({', '.join(ROW_FIELDS)})")
        vals: dict[str, Any] = {}
        for name, tok in zip(ROW_FIELDS, parts):
            pfx = _ROW_INT_PREFIX.get(name)
            if pfx is None:
                vals[name] = tok
            elif tok.startswith(pfx) and tok[len(pfx):].isdecimal():
                vals[name] = int(tok[len(pfx):])
            else:
                raise ValueError(f"row id {row!r}: field {name} is {tok!r}, expected {pfx}<N>")
        return cls(**vals)

    def __str__(self) -> str:
        return "__".join((self.model, self.dtype, self.target, f"tp{self.world}", f"b{self.batch}", f"i{self.max_input}",
                          f"o{self.max_output}", self.arrivals, self.sampling, self.execution))


def row_tokens(row: str) -> list[str]:
    """A row id's ``__``-separated fields as written, unvalidated (`RowId.parse` validates them)."""
    return row.split("__")


def row_int(row: str, prefix: str, default: int = 1) -> int:
    """The ``__<prefix><N>__`` field of a row id (``tp``, ``b``, ``i``, ``o``), ``default`` when the id has none."""
    for m in _TOKEN.finditer(str(row)):
        if m.group(1) == prefix:
            return int(m.group(2))
    return default


def row_world(row: str) -> int:
    """The tensor-parallel world a row id declares (``__tp<N>__``), 1 when absent."""
    return row_int(row, "tp")


def row_batch(row: str) -> int:
    """The batch a row id declares (``__b<N>__``), 1 when absent."""
    return row_int(row, "b")


def row_execution(row: str) -> str | None:
    """The last ``__`` field of a row id (its execution label), None for an id without one."""
    return str(row).rsplit("__", 1)[1] if "__" in str(row) else None


def row_target(row: str) -> str | None:
    """The device token of a row id (its third field when the fourth is ``tp<N>``), None when the id lacks the grammar."""
    parts = str(row).split("__")
    return parts[2] if len(parts) >= 4 and parts[3].startswith("tp") else None


_ROW_RE = re.compile(r"^[^_]+(?:_[^_]+)*__[^_]+__([a-z0-9]+)__tp\d+__")


def device_token_of_row(row_id: str) -> str | None:
    """`smollm2-135m__bf16__l40s__tp1__b1__...` -> `l40s`; None when the id does not carry the grammar."""
    parts = row_id.split("__")
    if len(parts) >= 4 and parts[3].startswith("tp"):
        return parts[2]
    m = _ROW_RE.match(row_id)
    return m.group(1) if m else None

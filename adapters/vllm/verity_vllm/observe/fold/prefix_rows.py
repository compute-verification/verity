"""The leading rows of a table that many gathered operands read.

A request's KV slots are a table in position order, and the row at position p reads the first p + 1 of them: a prefill
of R rows over K keys names R K slots and reads as many rows when each operand holds a copy of its own. `PrefixRows`
is such an operand's rows as a sequence that shares the table (`RowTable`), so a step's rows cost the table once, and
its read (`PrefixRows.read`) is cut from one log of the table's references (`verity.circuits.refs.PartLog`), which a
longer read extends by the rows past it.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Hashable, Iterable, Sequence
from itertools import accumulate, islice
from typing import Any

from verity.circuits.refs import Concat, PartLog, Refs

__all__ = ["PrefixRows", "RowTable"]


class RowTable:
    """Row indices in the order their readers take them (``rows``), with what every prefix of them shares: ``run``, how many
    leading rows follow one another, the largest index among the first n (`most`, -1 of none) and the table under a map
    of its indices (`mapped`, one a key)."""

    __slots__ = ("_maps", "_most", "rows", "run")

    def __init__(self, rows: Iterable[int]) -> None:
        self.rows = tuple(rows)
        self.run = next((i + 1 for i in range(len(self.rows) - 1) if self.rows[i + 1] != self.rows[i] + 1), len(self.rows))
        self._most: list[int] | None = None
        self._maps: dict[Hashable, RowTable] = {}

    def most(self, n: int) -> int:
        if self._most is None:
            self._most = list(accumulate(self.rows, max))
        return self._most[n - 1] if n else -1

    def mapped(self, key: Hashable, fn: Callable[[int], int]) -> RowTable:
        if key not in self._maps:
            self._maps[key] = RowTable(map(fn, self.rows))
        return self._maps[key]


class PrefixRows(Sequence[int]):
    """The first ``n`` rows of ``table``: equal to the tuple of them, and no larger than its two fields."""

    __slots__ = ("n", "table")

    def __init__(self, table: RowTable, n: int) -> None:
        if not 0 <= n <= len(table.rows):
            raise ValueError(f"the first {n} rows of a table of {len(table.rows)}")
        self.table, self.n = table, n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return self.table.rows[:self.n][i]
        if not -self.n <= i < self.n:
            raise IndexError(i)
        return self.table.rows[i if i >= 0 else self.n + i]

    def __iter__(self) -> Any:
        return islice(self.table.rows, self.n)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PrefixRows) and other.table is self.table:
            return other.n == self.n
        return isinstance(other, Sequence) and len(other) == self.n and all(a == b for a, b in zip(self, other))

    def __hash__(self) -> int:
        return hash(tuple(self))

    def __repr__(self) -> str:
        return repr(tuple(self))

    @property
    def one_run(self) -> bool:
        """Whether the rows follow one another."""
        return self.n <= self.table.run

    def most(self) -> int:
        """The largest row index (of at least one row)."""
        return self.table.most(self.n)

    def mapped(self, key: Hashable, fn: Callable[[int], int]) -> PrefixRows:
        """The rows under ``fn``, which ``key`` names: the same prefix of the table's map."""
        return PrefixRows(self.table.mapped(key, fn), self.n)

    def read(self, logs: dict, view: Hashable, read_rows: Callable[[Sequence[int]], Refs]) -> Refs:
        """What ``read_rows`` of these rows returns, cut from the log ``logs`` holds of this table's rows at ``view``
        (the caller empties ``logs`` when what the rows hold changes). ``read_rows`` is asked only for the rows past the
        longest read so far, and a row's references are the same count whatever the read."""
        key = (id(self.table), view)
        held = logs.get(key)
        table, log, done = held if held is not None and held[0] is self.table else (self.table, PartLog(), 0)
        if done < self.n:
            new = read_rows(self.table.rows[done:self.n])
            if new.count % (self.n - done):
                raise ValueError(f"{self.n - done} rows read as {new.count} references")
            for p in new.parts if isinstance(new, Concat) else (new,):
                if p.count:
                    log.append(p)
            done = self.n
        logs[key] = (table, log, done)      # a read that wrote its rows (rows carried in) emptied ``logs``
        if not done:
            return log.cut(0)
        leaves = log.starts[-1] // done * self.n
        j = bisect_right(log.starts, leaves) - 1
        rest = leaves - log.starts[j]
        return log.cut(j, [log.parts[j].slice(0, rest)] if rest else [])

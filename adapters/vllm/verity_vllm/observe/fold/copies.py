"""Copies that hold no value of their own.

A step's exact widenings and integer copies (`transparent.widened_source`, `SCRATCH_INT_COPIES`): the copy's readers
read the source, so the source of a copy that is still live stays as it is when the device frees it, until the copy is
freed or the step ends (a sampler's ``logits[rows].to(float32)``, whose gathered rows the device frees at once; a
verify's bonus ids, the int32 copy of an argmax's int64 output). And a constant's copies, one reference list."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from verity.circuits.refs import Affine, Refs, broadcast

from verity_vllm.observe.fold.patterns.transparent import (
    SCRATCH_F32_UPCASTS,
    SCRATCH_INT_COPIES,
)


class CopySources:
    """``free(alloc)`` frees an allocation of the fold's memory; one it does not know (KeyError) is noted in ``notes``."""

    def __init__(self, free: Callable[[int], None], notes: list[str]) -> None:
        self._mem_free, self.notes = free, notes
        #: by a source's allocation, its copies' allocations still live; and the sources the device has freed
        self.copies: dict[int, set[int]] = {}
        self.freed: set[int] = set()

    def begin(self, scratch: Mapping[str, Any]) -> None:
        """A step's copies, as its resolution recorded them."""
        self.copies = {}
        for kind in (SCRATCH_F32_UPCASTS, SCRATCH_INT_COPIES):
            for wide, (narrow, _) in scratch.get(kind, {}).items():
                if wide != narrow.alloc:
                    self.copies.setdefault(narrow.alloc, set()).add(wide)

    def free(self, alloc: int) -> None:
        """The device freed ``alloc``: it is freed now, but the source of a live copy, which is kept."""
        if self.copies.get(alloc):
            self.freed.add(alloc)
        else:
            self._release(alloc)

    def _free(self, alloc: int) -> None:
        try:
            self._mem_free(alloc)
        except KeyError:
            self.notes.append(f"StorageFree of unknown allocation {alloc}")

    def _release(self, alloc: int) -> None:
        self._free(alloc)
        for source, copies in self.copies.items():
            if alloc in copies:
                copies.discard(alloc)
                if not copies and source in self.freed:
                    self.freed.discard(source)
                    self._release(source)

    def end(self) -> None:
        """The step ended: the sources still kept are freed."""
        for alloc in sorted(self.freed):
            self._free(alloc)
        self.copies, self.freed = {}, set()


def repeated(one: Refs, k: int) -> list[Refs]:
    """``k`` copies of ``one``: of a single reference, one list that repeats it."""
    return [broadcast(one.space, one.idx, one.base, k)] if isinstance(one, Affine) and one.count == 1 else [one] * k

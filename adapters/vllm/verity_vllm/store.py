"""An epoch's directory in the store: the one layout the recorder writes and the adapter and the second engine read."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    """Epoch ``directory`` of the store, ``<store>/<n>/``, as serving writes it. The recorder holds an exclusive
    `fcntl.flock` on ``advice`` while it may append; it closes the epoch at its first boundary after ``stop`` exists,
    and releases the lock only once the next epoch's advice is locked and its boundary 0, every rank's state and its
    index, is written. So a reader that takes a shared lock on ``advice`` finds both. The values are 32-bit
    little-endian words."""

    directory: Path

    @property
    def advice(self) -> Path:
        return self.directory / "advice"

    @property
    def stop(self) -> Path:
        return self.directory / "stop"

    def prompt(self, request: int) -> Path:
        """The request's prompt token ids, written at its arrival."""
        return self.directory / "prompts" / str(request)

    def emitted(self, request: int) -> Path:
        """(step, token) pairs, one a token the request emitted; created at its arrival."""
        return self.directory / "emitted" / str(request)

    def sampling(self, request: int) -> Path:
        """The request's sampling values, written at its arrival: four words, temperature, top_k, top_p and min_p, the
        floats as IEEE 754 binary32 and top_k as a two's-complement 32-bit integer."""
        return self.directory / "sampling" / str(request)

    def boundary(self, boundary: int) -> Path:
        """The directory `recorder.boundary.copy_out` writes each rank's KV state at ``boundary`` into."""
        return self.directory / "boundaries" / str(boundary)

    @property
    def values(self) -> tuple[Path, ...]:
        return (self.directory / "prompts", self.directory / "emitted", self.directory / "sampling",
                self.directory / "boundaries")

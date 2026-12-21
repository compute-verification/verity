"""An epoch's directory in the store: the one layout the recorder writes and the adapter and the second engine read."""

from __future__ import annotations

import json
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import Refused

WORD = np.dtype("<u4")
_SAMPLING = struct.Struct("<fiff")
_EMISSION = struct.Struct("<II")


@dataclass(frozen=True)
class Layout:
    """Epoch ``directory`` of the store, ``<store>/<n>/``, as serving writes it. The recorder holds an exclusive
    `fcntl.flock` on ``advice`` while it may append; it closes the epoch at its first boundary after ``stop`` exists,
    and releases the lock only once the next epoch's advice is locked and its boundary 0, every rank's state and its
    index, is written. So a reader that takes a shared lock on ``advice`` finds both. The values are 32-bit
    little-endian words; a reader is refused ``values-unavailable`` for a file that is missing or not whole."""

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

    def write_prompt(self, request: int, tokens: Iterable[int]) -> None:
        self.prompt(request).write_bytes(_pack(tokens))

    def read_prompt(self, request: int) -> np.ndarray:
        return _words(self.prompt(request), 1).ravel()

    def emitted(self, request: int) -> Path:
        """(step, token) pairs, one a token the request emitted; created at its arrival."""
        return self.directory / "emitted" / str(request)

    def read_emitted(self, request: int) -> np.ndarray:
        """The request's (step, token) pairs, a row each."""
        return _words(self.emitted(request), 2)

    def sampling(self, request: int) -> Path:
        """The request's sampling values, written at its arrival: four words, temperature, top_k, top_p and min_p, the
        floats as IEEE 754 binary32 and top_k as a two's-complement 32-bit integer."""
        return self.directory / "sampling" / str(request)

    def write_sampling(self, request: int, temperature: float, top_k: int, top_p: float, min_p: float) -> None:
        self.sampling(request).write_bytes(_SAMPLING.pack(temperature, top_k, top_p, min_p))

    def read_sampling(self, request: int) -> np.ndarray:
        """The request's four sampling words (`sampling_values` reads them)."""
        rows = _words(self.sampling(request), 4)
        if len(rows) != 1:
            raise Refused("values-unavailable", f"{self.sampling(request)}: {rows.size} words, not four sampling values")
        return rows[0]

    def cache_salt(self, request: int) -> Path:
        """Private replay metadata. Release it with the sampling files."""
        return self.sampling(request).with_suffix(".salt")

    def write_cache_salt(self, request: int, salt: str) -> None:
        if not isinstance(salt, str) or not salt:
            raise Refused("setting-mismatch", f"request {request}: expected a nonempty cache salt")
        self.cache_salt(request).write_bytes(json.dumps(salt).encode())

    def read_cache_salt(self, request: int) -> str:
        path = self.cache_salt(request)
        try:
            salt = json.loads(path.read_bytes())
        except (OSError, ValueError):
            raise Refused("values-unavailable", f"{path}: missing or invalid cache salt") from None
        if not isinstance(salt, str) or not salt:
            raise Refused("values-unavailable", f"{path}: expected a nonempty cache salt")
        return salt

    def boundary(self, boundary: int) -> Path:
        """The directory `recorder.boundary.copy_out` writes each rank's KV state at ``boundary`` into."""
        return self.directory / "boundaries" / str(boundary)

    @property
    def values(self) -> tuple[Path, ...]:
        return (self.directory / "prompts", self.directory / "emitted", self.directory / "sampling",
                self.directory / "boundaries")


def emitted_pairs(step: int, tokens: Iterable[int]) -> bytes:
    """What `Layout.emitted` gains when its request emits ``tokens`` at step ``step``."""
    # Decode normally emits only one or a few tokens per request.
    return b"".join(_EMISSION.pack(step, token) for token in tokens)


def sampling_values(words: np.ndarray) -> tuple[float, int, float, float]:
    """Temperature, top_k, top_p and min_p of `Layout.read_sampling`'s words."""
    return _SAMPLING.unpack(words.tobytes())


def _pack(values: Iterable[int]) -> bytes:
    return np.fromiter(values, WORD).tobytes()


def _words(path: Path, width: int) -> np.ndarray:
    try:
        data = np.frombuffer(path.read_bytes(), np.uint8)
    except OSError as e:
        raise Refused("values-unavailable", f"{path}: {e}") from e
    if data.size % (WORD.itemsize * width):
        raise Refused("values-unavailable", f"{path}: {data.size} bytes, not groups of {width} words")
    return data.view(WORD).reshape(-1, width)

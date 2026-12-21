"""enwik8 training and development splits."""

import hashlib
import json

import numpy as np

from .. import require as require

SPLITS = {
    "train.txt": (
        90_000_000,
        "f8978bd9ca51fbea387d5145d310652ab39904bcbc8ab2647932c8c2e0539e64",
    ),
    "validation.txt": (
        5_000_000,
        "16b8b889f05ebeb5684d497d49383e8e55eb3634cee2f9a023dcab68cbf64f17",
    ),
}


def emit(record):
    line = json.dumps(record, separators=(",", ":"), allow_nan=False)
    require(len(line) < 2600, "metric size")
    print(line, flush=True)


def raw_splits(root):
    # The worker enforces read-only access. A sandbox can restrict a writable filesystem.
    require(not root.is_symlink() and root.is_dir(), "split directory")
    require({f.name for f in root.iterdir()} == set(SPLITS), "split names")
    for name, (size, digest) in SPLITS.items():
        f = root / name
        require(
            not f.is_symlink() and f.is_file() and f.stat().st_size == size,
            "split layout",
        )
        raw = bytearray(f.read_bytes())
        require(hashlib.sha256(raw).hexdigest() == digest, "split digest")
        yield raw


def data(root, device=None):
    return tuple(np.frombuffer(x, dtype=np.uint8) for x in raw_splits(root))


def windows(text, starts, context):
    return text[starts[..., None] + np.arange(context + 1)].astype(np.int32)


def starts(train, seed, steps, batch, context, *, continuation=False):
    lo, hi = (72_000_000, len(train)) if continuation else (0, 72_000_000)
    rng = np.random.default_rng(seed + (200 if continuation else 100))
    return rng.integers(lo, hi - context, size=(steps, batch))


class Batches:
    """Only gather bytes for the scan chunk in flight."""

    def __init__(self, text, offsets, context):
        self.text, self.offsets, self.context = text, offsets, context

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, i):
        return windows(self.text, self.offsets[i], self.context)


def batches(train, seed, steps, batch, context, *, continuation=False):
    return Batches(
        train,
        starts(train, seed, steps, batch, context, continuation=continuation),
        context,
    )


def matched_prefix(train, seed, steps, batch, context):
    length = len(train) - 72_000_000
    require(0 < length <= 72_000_000, "invalid control span")
    return Batches(
        train,
        starts(train, seed, steps, batch, context, continuation=True) - length,
        context,
    )


def panel(valid, count, batch, context):
    return windows(
        valid,
        np.linspace(0, len(valid) - context - 1, count * batch, dtype=int).reshape(
            count, batch
        ),
        context,
    )

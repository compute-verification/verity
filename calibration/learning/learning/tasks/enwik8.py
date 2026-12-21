"""enwik8 training and development splits."""

import hashlib
import json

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


def data(root, device):
    import torch

    for raw in raw_splits(root):
        yield torch.frombuffer(raw, dtype=torch.uint8).to(device)


def windows(text, starts, context):
    import torch

    offsets = torch.arange(context + 1, device=text.device)
    return text[starts[..., None] + offsets].long()


def starts(train, seed, steps, batch, context, *, continuation=False):
    lo, hi = (72_000_000, len(train)) if continuation else (0, 72_000_000)
    import torch

    gen = torch.Generator().manual_seed(seed + (200 if continuation else 100))
    return torch.randint(lo, hi - context, (steps, batch), generator=gen).to(
        train.device
    )


def batches(train, seed, steps, batch, context, *, continuation=False):
    indices = starts(train, seed, steps, batch, context, continuation=continuation)
    return (windows(train, i, context) for i in indices)


def matched_prefix(train, seed, steps, batch, context):
    """Pair continuation offsets with the equal-size suffix of the pre-training pool."""
    indices = starts(train, seed, steps, batch, context, continuation=True)
    length = len(train) - 72_000_000
    require(0 < length <= 72_000_000, "invalid control span")
    return (windows(train, i - length, context) for i in indices)


def panel(valid, count, batch, context):
    import torch

    idx = torch.linspace(
        0, len(valid) - context - 1, count * batch, dtype=torch.float64
    )
    return windows(valid, idx.long().view(count, batch).to(valid.device), context)


def samples(train, valid, seed, steps, batch, context):
    return starts(train, seed, steps, batch, context), panel(
        valid, 16 if train.is_cuda else 8, batch, context
    )


def evaluate(loss, params, validation):
    import math

    import torch

    with torch.no_grad():
        value = torch.stack(
            [loss(params, x) for x in validation]
        ).mean().item() / math.log(2)
    require(math.isfinite(value), "nonfinite validation")
    return round(value, 6)

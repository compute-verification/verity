"""Replay coded forward state from the checkpoint and a packed bit string."""

import jax.numpy as jnp
import numpy as np

from .. import require
from ..programs.functional import codes, materialize, quantization_scale
from ..programs.updates import PROGRAMS


def reconstruct(params, arm):
    rule = PROGRAMS[arm]
    bits = rule.bits
    require(bits in (2, 4), "uncoded program")
    scale = quantization_scale(rule)
    radius = 1 << (bits - 1)
    restored = {k: jnp.zeros_like(x) for k, x in params.items()}
    fields = [k for k in sorted(params) if params[k].ndim == (2 if rule.rank else 1)]
    digits = np.concatenate(
        [
            np.asarray(codes(params[k], bits, scale) + radius, np.uint8).ravel()
            for k in fields
        ]
    )
    shifts = np.arange(0, 8, bits, dtype=np.uint8)
    packed = np.bitwise_or.reduce(
        np.pad(digits, (0, -len(digits) % len(shifts))).reshape(-1, len(shifts))
        << shifts,
        axis=1,
    )
    decoded = (
        ((packed[:, None] >> shifts) & (2 * radius - 1)).astype(np.float32).ravel()
    )
    offset = 0
    for k in fields:
        x = params[k]
        restored[k] = jnp.asarray(
            (decoded[offset : offset + x.size] - radius) / scale
        ).reshape(x.shape)
        offset += x.size
    return restored, packed.nbytes * 8


def compare(model, p, f, arm, batch, sequences):
    require(sequences > 0 and len(batch) % sequences == 0, "invalid group")
    restored, bits = reconstruct(p, arm)

    def observe(params, x):
        rows = []
        model(materialize(params, f, arm), x[:, :-1], observe=rows.append)
        return rows

    expected = observe(p, batch)
    require(len(expected) >= 4 * model.depth + 1, "missing projections")

    def differences(size):
        counts = np.zeros((len(expected), 3), np.int64)
        for i in range(0, len(batch), size):
            actual = observe(restored, batch[i : i + size])
            for j, (a, b) in enumerate(zip(expected, actual, strict=True)):
                for t, (x, y) in enumerate(zip(a, b, strict=True)):
                    left = x if t == 1 else x[i : i + size]
                    require(
                        left.shape == y.shape and left.dtype == y.dtype,
                        "projection mismatch",
                    )
                    counts[j, t] += np.count_nonzero(
                        np.asarray(left).view(np.uint8) != np.asarray(y).view(np.uint8)
                    )
        return counts.ravel()

    full = differences(len(batch))
    split = differences(sequences)
    return dict(
        sequences=sequences,
        bits=bits,
        projections=len(expected),
        full_mismatch_bytes=int(full.sum()),
        mismatch_bytes=int(split.sum()),
        first=next((i for i, n in enumerate(split) if n), None),
    )

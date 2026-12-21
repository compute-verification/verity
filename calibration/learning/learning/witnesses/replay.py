"""Spot-check a replay on the last training batch without retaining any tensor."""

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .. import require
from ..programs.updates import PROGRAMS
from ..train import loss
from . import state


class Projections(TorchDispatchMode):
    """Each ATen linear projection in this decoder is a two-dimensional mm."""

    def __init__(self):
        super().__init__()
        self.rows = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.mm.default:
            self.rows.append(
                tuple(t.detach().contiguous() for t in (*args[:2], result))
            )
        return result


def observe(model, batch):
    with Projections() as trace:
        loss(model, batch)
    return trace.rows


@torch.no_grad()
def compare(model, fresh, arm, batch, sequences):
    """Compare both projection inputs and outputs bytewise. Internal sums remain unobserved."""
    rule = PROGRAMS[arm]
    deferred = rule.optimizer == "readout"
    payload = state.encode(model, deferred=deferred)
    state.restore(fresh, payload, deferred=deferred)
    expected = observe(model, batch)
    require(
        len(expected) == 4 * len(model.blocks) + 1 + 8 * rule.layers * bool(rule.rank),
        "unexpected projection count",
    )
    # A full-size replay controls for the encoding. Smaller calls can
    # select different kernels even when the restored weights are exact.
    full = differences(expected, fresh, batch, len(batch))
    split = differences(expected, fresh, batch, sequences)
    return {
        "sequences": sequences,
        "bits": payload.numel() * 8,
        "projections": len(expected),
        "full_mismatch_bytes": sum(full),
        "mismatch_bytes": sum(split),
        "first": next((i for i, n in enumerate(split) if n), None),
    }


def differences(expected, fresh, batch, sequences):
    """Return byte mismatches ordered by projection, then input, weight, output."""
    mismatches = []
    for i, x in enumerate(batch.split(sequences)):
        actual = observe(fresh, x)
        for a, b in zip(expected, actual, strict=True):
            for pos, (left, right) in enumerate(zip(a, b, strict=True)):
                if pos != 1:
                    left = left.narrow(0, i * len(right), len(right))
                require(
                    left.shape == right.shape and left.dtype == right.dtype,
                    "replay shape mismatch",
                )
                mismatches.append(
                    (
                        left.flatten().contiguous().view(torch.uint8)
                        != right.flatten().contiguous().view(torch.uint8)
                    ).sum()
                )
    counts = torch.stack(mismatches).reshape(len(batch) // sequences, -1)
    return counts.sum(0).tolist()


def check_last_batch(stream, limit, model, fresh, arm, sequences, results):
    for step, x in enumerate(stream, 1):
        if step == limit:
            results.append(compare(model, fresh, arm, x, sequences))
        yield x

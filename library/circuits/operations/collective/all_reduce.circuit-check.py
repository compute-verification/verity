"""circuit-check's bindings of `operations.collective.all_reduce`, at the smallest statics that run each reduction and fusion."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.collective import all_reduce as A

    ranks8 = A.chain(tuple(range(8)))
    balanced = (((0, 1), (2, 3)), ((4, 5), (6, 7)))
    plain = dict(flush_subnormals=False, shot=None, fusion=None)
    return [
        *[bind(A.AllReduce, world=8, width=8, reduction="lamport", order=((8, ranks8),), flush_subnormals=True, shot=s, fusion=None)
          for s in ("one_shot", "two_shot")],
        *[bind(A.AllReduce, world=4, width=8, reduction="bf16", order=((8, A.nested(c)),), **plain) for c in ((0, 1, 2, 3), (2, 0, 3, 1))],
        bind(A.AllReduceElement, world=8, reduction="bf16", tree=A.nested(tuple(range(8))), flush_subnormals=False, shot=None),
        bind(A.AllReduce, world=8, width=8, reduction="f32", order=((8, ((((((0, (1, 2)), 3), 5), 6), 4), 7)),), **plain),
        bind(A.AllReduce, world=8, width=8, reduction="f32", order=((8, balanced),), flush_subnormals=True, shot=None, fusion=None),
        *[bind(A.AllReduce, world=8, width=1, reduction="lamport", order=((1, ranks8),), flush_subnormals=True, shot=s, fusion="residual")
          for s in ("one_shot", "two_shot")],
        *[bind(A.AllReduce, world=8, width=8, reduction="lamport", order=((8, ranks8),), flush_subnormals=True, shot=s, fusion=("residual", 32, at))
          for s, at in (("one_shot", 2), ("two_shot", 3))],
        bind(A.AllReduce, world=2, width=2, reduction="lamport", order=((2, (0, 1)),), flush_subnormals=True, shot="one_shot", fusion="residual"),
        *[bind(A.AllReduce, world=8, width=8, reduction=r, order=((8, ranks8),), flush_subnormals=True, shot=s, fusion=None)
          for s in ("one_shot", "two_shot") for r in ("bf16", "f32")],
        bind(A.AllGather, world=2, width=2, tail=None),
    ]

"""circuit-check's bindings of `operations.collective.all_reduce`, at the smallest statics that run each reduction and fusion."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.collective import all_reduce as A

    ranks8 = A.chain(tuple(range(8)))
    balanced = (((0, 1), (2, 3)), ((4, 5), (6, 7)))
    plain = dict(FTZ=False, SHOT=None, FUSED=None)
    return [
        *[bind(A.AllReduce, WORLD=8, N=8, REDUCTION="lamport", ORDER=((8, ranks8),), FTZ=True, SHOT=s, FUSED=None) for s in (1, 2)],
        *[bind(A.AllReduce, WORLD=4, N=8, REDUCTION="bf16", ORDER=((8, A.nested(c)),), **plain) for c in ((0, 1, 2, 3), (2, 0, 3, 1))],
        bind(A.AllReduceElement, WORLD=8, REDUCTION="bf16", TREE=A.nested(tuple(range(8))), FTZ=False, SHOT=None),
        bind(A.AllReduce, WORLD=8, N=8, REDUCTION="f32", ORDER=((8, ((((((0, (1, 2)), 3), 5), 6), 4), 7)),), **plain),
        bind(A.AllReduce, WORLD=8, N=8, REDUCTION="f32", ORDER=((8, balanced),), FTZ=True, SHOT=None, FUSED=None),
        *[bind(A.AllReduce, WORLD=8, N=1, REDUCTION="lamport", ORDER=((1, ranks8),), FTZ=True, SHOT=s, FUSED="residual") for s in (1, 2)],
        *[bind(A.AllReduce, WORLD=8, N=8, REDUCTION="lamport", ORDER=((8, ranks8),), FTZ=True, SHOT=s, FUSED=("residual", 32, 1 + s))
          for s in (1, 2)],
        bind(A.AllReduce, WORLD=2, N=2, REDUCTION="lamport", ORDER=((2, (0, 1)),), FTZ=True, SHOT=1, FUSED="residual"),
        *[bind(A.AllReduce, WORLD=8, N=8, REDUCTION=r, ORDER=((8, ranks8),), FTZ=True, SHOT=s, FUSED=None)
          for s in (1, 2) for r in ("bf16", "f32")],
        bind(A.AllGather, WORLD=2, N=2, TAIL=None),
    ]

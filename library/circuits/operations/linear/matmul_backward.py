"""The gradients of the linear ``out = x @ weight^T`` as `Matmul_v1` rows: the input's ``dX = dY @ W`` and the weight's
``dW = dY^T @ X``.

Each is the forward's operation on other operands: one `Matmul_v1` row of the mm's first operand against the rows of its
second's transpose, which the caller hands as a copy (`Transpose`, wiring). The input's gradient takes each row of dY against
W^T's rows, the weight's each row of dY^T against X^T's; the routine is the one the device's library launched for that product,
which `launch` reads off the captured routes (`ROUTES`). No gate is new, so the file holds the launch rule alone.
"""
from __future__ import annotations

from typing import Any, Sequence

from operations.linear.matmul import TRAINING_STEP, launch_statics

__all__ = ["CAPTURED_CC", "ROLES", "ROUTES", "launch", "route"]

#: F.linear's product by the memory layouts of its mm's operands, as autograd lays them out: x @ W^T, dY @ W, dY^T @ X
ROLES = {("row", "col"): "forward", ("row", "row"): "input", ("col", "row"): "weight"}
#: F.linear's (rows of x, columns of x, rows of W) from its mm(a[m, k], b[k, n])
_DIMS = {"forward": lambda m, k, n: (m, k, n), "input": lambda m, k, n: (m, n, k), "weight": lambda m, k, n: (k, n, m)}

#: the compute capability whose cuBLAS routes `ROUTES` holds
CAPTURED_CC = (12, 0)
#: the captured linears, (columns of x, rows of W), by their steps' rows of x
_LINEARS = {(256, 4096): ((576, 576), (576, 192), (576, 1536), (1536, 576), (576, 49152)),
            (2048,): ((512, 512), (512, 1408), (1408, 512), (512, 32000))}
#: (rows of x, columns of x, rows of W, role) -> the kernel cuBLAS launches and its parameters, `launch_statics`' route
ROUTES: dict[tuple[int, int, int, str], dict[str, Any]] = {
    **{(m, k, n, role): {"kernel": "nosplit"}
       for ms, linears in _LINEARS.items() for m in ms for k, n in linears for role in _DIMS},
    (256, 576, 1536, "input"): {"kernel": "splitk", "SPLIT_K": 8, "partial": "bf16"},
    (256, 576, 49152, "input"): {"kernel": "splitk", "SPLIT_K": 17, "partial": "bf16"},
    (4096, 576, 49152, "input"): {"kernel": "serialk", "SPLIT_K": 7},
    (4096, 576, 49152, "weight"): {"kernel": "serialk", "SPLIT_K": 2},
    **{(4096, k, n, "weight"): {"kernel": "splitk", "SPLIT_K": z, "partial": "bf16", "align": 8, "tile_k": tile}
       for (k, n), (z, tile) in {(576, 576): (7, 32), (576, 192): (12, 64), (576, 1536): (3, 32), (1536, 576): (3, 32)}.items()},
    (2048, 512, 512, "weight"): {"kernel": "splitk", "SPLIT_K": 8, "partial": "bf16"},
    (2048, 512, 1408, "weight"): {"kernel": "splitk", "SPLIT_K": 4, "partial": "bf16"},
    (2048, 1408, 512, "weight"): {"kernel": "splitk", "SPLIT_K": 4, "partial": "bf16"},
    (2048, 512, 32000, "input"): {"kernel": "serialk", "SPLIT_K": 5},
}


def route(role: str, rows: int, depth: int, width: int) -> dict[str, Any]:
    """The route cuBLAS takes on `CAPTURED_CC` for F.linear's ``role`` product at x (rows, depth) and W (width, depth); refuses
    one no capture covers."""
    if (rows, depth, width, role) not in ROUTES:
        raise ValueError(f"MatmulBackward: no captured route for the {role} product at x ({rows}, {depth}), W ({width}, {depth})")
    return dict(ROUTES[(rows, depth, width, role)])


def launch(shapes: Sequence[Sequence[int]], dtypes: Sequence[str], layouts: Sequence[str], cc: Sequence[int]) -> tuple[str, dict]:
    """(the role, `Matmul_v1`'s statics of one row) for a bf16 ``aten.mm(a[m, k], b[k, n])`` of F.linear on a device of
    compute capability ``cc``: the role from the operands' ``layouts`` ("row" or "col"), the route its cuBLAS takes from the
    capture of that device's routes, each k16 step the tensor core's dot. A row is ``depth`` k against ``width`` n; the caller
    batches it over a's m rows."""
    (m, k), (k2, n) = (tuple(int(d) for d in s) for s in shapes)
    if k != k2 or any(d != "bf16" for d in dtypes):
        raise ValueError(f"MatmulBackward: a bf16 mm of [m, k] by [k, n], not {list(shapes)} in {tuple(dtypes)}")
    role = ROLES.get(tuple(layouts))
    if role is None:
        raise ValueError(f"MatmulBackward: operand layouts {tuple(layouts)} are none of F.linear's products ({ROLES})")
    if tuple(cc) != CAPTURED_CC:
        raise ValueError(f"MatmulBackward: cc {tuple(cc)} has no captured routes (only {CAPTURED_CC})")
    return role, launch_statics(route(role, *_DIMS[role](m, k, n)), depth=k, width=n, step=TRAINING_STEP, output="bf16")

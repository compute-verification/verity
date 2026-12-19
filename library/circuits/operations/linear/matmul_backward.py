"""The gradients of the linear ``out = x @ weight^T`` as `Matmul_v1` rows: the input's ``dX = dY @ W`` and the weight's
``dW = dY^T @ X``.

Each is the forward's operation on other operands: one `Matmul_v1` row of the mm's first operand against the rows of its
second's transpose, which the caller hands as a copy (`Transpose`, wiring). The input's gradient takes each row of dY against
W^T's rows, the weight's each row of dY^T against X^T's; the routine is the one the device's library launched for that product,
which `launch` reads off a captured route table. No gate is new, so the file holds the launch rule alone.
"""
from __future__ import annotations

from typing import Any, Sequence

__all__ = ["ROLES", "launch"]

#: F.linear's product by the memory layouts of its mm's operands, as autograd lays them out: x @ W^T, dY @ W, dY^T @ X
ROLES = {("row", "col"): "forward", ("row", "row"): "input", ("col", "row"): "weight"}
#: the route table's name of each role, and F.linear's (rows of x, columns of x, rows of W) from its mm(a[m, k], b[k, n])
_ROUTE_ROLE = {"forward": "fwd", "input": "dX", "weight": "dW"}
_DIMS = {"forward": lambda m, k, n: (m, k, n), "input": lambda m, k, n: (m, n, k), "weight": lambda m, k, n: (k, n, m)}


def launch(shapes: Sequence[Sequence[int]], dtypes: Sequence[str], layouts: Sequence[str], cc: Sequence[int]) -> tuple[str, dict]:
    """(the role, `Matmul_v1`'s statics of one row) for a bf16 ``aten.mm(a[m, k], b[k, n])`` of F.linear on a device of
    compute capability ``cc``: the role from the operands' ``layouts`` ("row" or "col"), the route its cuBLAS takes from the
    capture of that device's routes, each k16 step the tensor core's dot. A row is ``depth`` k against ``width`` n; the caller
    batches it over a's m rows."""
    from op_circuits.registry import cublas_bf16 as CB

    from operations.linear.matmul import launch_statics

    (m, k), (k2, n) = (tuple(int(d) for d in s) for s in shapes)
    if k != k2 or any(d != "bf16" for d in dtypes):
        raise ValueError(f"MatmulBackward: a bf16 mm of [m, k] by [k, n], not {list(shapes)} in {tuple(dtypes)}")
    role = ROLES.get(tuple(layouts))
    if role is None:
        raise ValueError(f"MatmulBackward: operand layouts {tuple(layouts)} are none of F.linear's products ({ROLES})")
    if tuple(cc) != CB.TRAIN_CC:
        raise ValueError(f"MatmulBackward: cc {tuple(cc)} has no captured routes (only {CB.TRAIN_CC})")
    route: Any = CB.train_route(_ROUTE_ROLE[role], *_DIMS[role](m, k, n))
    return role, launch_statics(route, depth=k, width=n, step=CB.TRAIN_DOT, output="bf16")

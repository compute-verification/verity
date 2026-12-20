"""Capture one functional update without persisting training values."""

import torch
from torch.fx.experimental.proxy_tensor import make_fx


def trace(step, *args):
    graph = make_fx(step)(*args)
    torch.testing.assert_close(graph(*args), step(*args), rtol=0, atol=0)

    def signature(t):
        return [list(t.shape), str(t.dtype)]

    return dict(
        format="torch.fx",
        code=graph.code,
        inputs=[signature(t) for t in torch.utils._pytree.tree_leaves(args)],
        operations=[
            str(n.target) for n in graph.graph.nodes if n.op == "call_function"
        ],
    )

"""DeepSeek-V3 main decoder, https://arxiv.org/abs/2412.19437 sections 2 and 4."""

from ..layers import MLA, MoE, SwiGLU
from ..models import Transformer

deepseek_v3 = Transformer(
    width=7168,
    vocab=129280,
    attention=MLA(
        heads=128, query_rank=1536, kv_rank=512, plain=128, rope=64, value=128
    ),
    stages=(
        (3, SwiGLU(18432)),
        (58, MoE(width=2048, experts=256, active=8, groups=8, selected_groups=4)),
    ),
    eps=1e-6,
    theta=10000.0,
)
tiny = Transformer(
    16,
    32,
    MLA(2, 8, 4, 4, 4, 4),
    ((1, SwiGLU(24)), (2, MoE(4, 8, 2, 4, 2))),
    eps=1e-6,
    theta=10000.0,
)


def exhaustive(model):
    """Same routing, computing all expert outputs before selection."""
    from dataclasses import replace

    return replace(
        model,
        stages=tuple(
            (n, replace(ff, exhaustive=True) if isinstance(ff, MoE) else ff)
            for n, ff in model.stages
        ),
    )

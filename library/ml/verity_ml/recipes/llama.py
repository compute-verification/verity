"""Llama 3 405B base architecture, https://arxiv.org/abs/2407.21783."""

from ..layers import GQA, SwiGLU
from ..models import Transformer

llama405b = Transformer(
    width=16384,
    vocab=128256,
    attention=GQA(heads=128, kv_heads=8, rope=128),
    stages=((126, SwiGLU(53248)),),
)
tiny = Transformer(16, 32, GQA(4, 2, 4), ((2, SwiGLU(24)),))

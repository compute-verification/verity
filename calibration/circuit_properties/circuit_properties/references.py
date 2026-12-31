"""The measured circuits, saved in `library/programs/kernels`, and which of their operations are the counted products.

A layer is one transformer layer as vLLM served it on an Ampere GPU, at one position, on bits. Its shape is
calibration/slowdown's for the model where that has one.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from verity_program.products import Products

#: counted products: the 16 lanes of each tensor-core dot step (a 32-bit running sum, then 16 activations and 16 weights of 16
#: bits) of a matrix product. Fan-in is read at each of its outputs. Attention's own dot steps are not counted.
GEMM_PRODUCTS = Products(op=r"AmpereBF16TcDot16_v3", x=(32, 16, 16), w=(288, 16, 16), within=r"Gemm_v\d+",
                         entries=r"GemmCoordinate_v\d+")


@dataclass(frozen=True)
class Config:
    model: str
    source: str
    eps: float  # the norm's
    bias: bool  # whether q, k and v add one
    width: int
    layers: int
    heads: int
    kv_heads: int
    head: int
    inner: int
    vocab: int

    @property
    def fed(self) -> int:
        """The widths of q, k and v together."""
        return (self.heads + 2 * self.kv_heads) * self.head


def slowdown_models() -> dict:
    """calibration/slowdown's models by name. Its directory goes last on the path: it holds a `run.py` too."""
    calculator = str(Path(__file__).resolve().parents[2] / "slowdown")
    if calculator not in sys.path:
        sys.path.append(calculator)
    from slowdown import instances
    return instances.models()


def shape(model) -> dict:
    """The shape of one of the slowdown calculator's models, which has to be a dense one with grouped-query attention."""
    from slowdown import instances
    a = model.attention
    if a.get("kind") != "gqa" or set(model.matrices) != {"attention", "dense", "head"}:
        raise ValueError(f"{model.name}: not a dense model with grouped-query attention")
    return dict(width=model.d_model, layers=model.layers, heads=a["heads"], kv_heads=a["kv_heads"], head=a["head_dim"],
                inner=instances.width(model, "dense"), vocab=model.vocab)


def configs() -> dict[str, Config]:
    models = slowdown_models()
    served, built = "a served model", "the served layer's kernels at the shape of a model we have not served"
    return {
        "smollm2-135m": Config("HuggingFaceTB/SmolLM2-135M", served, 1e-5, False, **shape(models["smollm2-135m"])),
        "smollm2-360m": Config("HuggingFaceTB/SmolLM2-360M", served, 1e-5, False, width=960, layers=32, heads=15, kv_heads=5,
                               head=64, inner=2560, vocab=49152),
        "qwen25-1b5": Config("Qwen/Qwen2.5-1.5B", served, 1e-6, True, **shape(models["qwen25-1b5"])),
        "qwen25-7b": Config("Qwen/Qwen2.5-7B", built, 1e-6, True, **shape(models["qwen25-7b"])),
        "llama3-405b": Config("meta-llama/Llama-3.1-405B", built, 1e-5, False, **shape(models["llama3-405b"])),
    }

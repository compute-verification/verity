"""circuit-check's bindings of `operations.linear.matmul_routine_words`."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations.linear import matmul as M
    from operations.linear import matmul_routine_words as W

    def row(depth: int, routine: Any, step: Any = M.TRAINING_STEP, output: str = "bf16") -> Callable[[], Any]:
        return lambda: bind(W.MatmulWords, depth=depth, width=2, step=step, routine=routine, output=output)

    return [("MatmulChainWords_v1", lambda: bind(W.MatmulChainWords, depth=32, step=M.TRAINING_STEP)),
            ("MatmulWords_v1-tiled", row(40, "tiled")),
            ("MatmulWords_v1-bf16-workspace", row(64, ("split_k", 2, "bf16"))),
            ("MatmulWords_v1-serial", row(48, ("split_k", 3, None))),
            ("MatmulWords_v1-aligned", row(64, ("split_k", 3, "f32", 8, 16))),
            ("MatmulWords_v1-tf32", row(16, "tiled", M.HopperTf32WgmmaDot8, "f32")),
            ("HopperTf32WgmmaDot8_v1", lambda: W.HopperTf32WgmmaDot8)]

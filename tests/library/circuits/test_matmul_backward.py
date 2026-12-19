"""`matmul_backward`'s launch rule: F.linear's gradients as `Matmul_v1` rows at their captured routes."""
from __future__ import annotations

import pytest

from operations.linear import matmul_backward as MB


def test_launch():
    role, s = MB.launch([(256, 1536), (1536, 576)], ("bf16",) * 2, ("row", "row"), (12, 0))
    assert role == "input" and (s["depth"], s["width"], s["routine"]) == (1536, 576, ("split_k", 8, "bf16"))
    role, s = MB.launch([(576, 4096), (4096, 576)], ("bf16",) * 2, ("col", "row"), (12, 0))
    assert role == "weight" and s["routine"] == ("split_k", 7, "bf16", 8, 32)
    role, s = MB.launch([(256, 576), (576, 192)], ("bf16",) * 2, ("row", "col"), (12, 0))
    assert role == "forward" and s["routine"] == "tiled"
    for layouts, cc in ((("col", "col"), (12, 0)), (("row", "row"), (9, 0))):
        with pytest.raises(ValueError):
            MB.launch([(256, 1536), (1536, 576)], ("bf16",) * 2, layouts, cc)



"""`matmul_backward`'s launch rule: F.linear's gradients as `Matmul_v1` rows at their captured routes, whose split-K pins are
the replaced Definitions' (the unsplit route's row is `MatmulRow_v1`'s, the replaced circuit; `Matmul_v1` shares x's gates
across the weight's rows)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from operations.linear import matmul_backward as MB

ROOT = Path(__file__).parents[3]
OLD = ROOT / "library/circuits/op_circuits/registry/torch_step.circuit-check.json"
NEW = ROOT / "library/circuits/operations/linear/matmul.circuit-check.json"
H3 = "HopperBF16WgmmaDot16_v3"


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


@pytest.mark.parametrize("old,new", [
    ("LinearTorchDx_v1{M=1,K=1,N=64,ROUTE={3278cabce5bf}}",
     f"Matmul_v1{{depth=64,width=1,batch=None,step={H3},routine=('split_k',4,'bf16'),output='bf16',bias=False}}"),
    ("LinearTorchDw_v1{M=64,K=1,N=1,ROUTE={745c0f349a3e}}",
     f"Matmul_v1{{depth=64,width=1,batch=None,step={H3},routine=('split_k',3,'bf16',8,16),output='bf16',bias=False}}"),
])
def test_pins_are_the_replaced_definitions(old, new):
    assert json.loads(NEW.read_text())["definitions"][new] == json.loads(OLD.read_text())["definitions"][old]

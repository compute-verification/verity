"""`check_identity`: a fully qualified id names one body. A body under a registered definition's id that is not the
registered body is `E_IDENTITY`, never first-wins (two bodies under one id in one program are refused at the Program's build:
`codec.IdentityConflict`). Pure `verity.circuits`: no torch."""

from __future__ import annotations

import pytest
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.program import Program
from verity.circuits.types import Array
from operations.math.words import BF16
from operations.reference import ReferenceSoftmax
from verity.circuits.ops.fp32 import Bf16Add

from verity_torch.frontend.errors import FrontendError
from verity_torch.frontend.program_identity import check_identity


SOFTMAX = 'ReferenceSoftmax_v1{width=4,format="bf16"}'


def _leaf(prim) -> CompositeDefinition:
    return CompositeDefinition("IdentityLeaf", 1, ("K",), lambda S: ((("x", Array(S.K, BF16)),), Array(S.K, BF16)),
                               lambda B, S, x: B.batch(prim, x, x, axes=(0, 0)), register=False)


def _both(first: CompositeDefinition, second: CompositeDefinition) -> Program:
    both = CompositeDefinition("IdentityBoth", 1, (), lambda S: ((("x", Array(4, BF16)),), Array(4, BF16)),
                               lambda B, S, x: B.call(bind(second, K=4), B.call(bind(first, K=4), x)), register=False)
    return Program(bind(both))


def test_two_definitions_with_one_body_under_one_id_are_one_definition():
    seen = check_identity(_both(_leaf(Bf16Add), _leaf(Bf16Add)))
    assert "IdentityLeaf_v1{K=4}" in seen and "IdentityBoth_v1" in seen


def test_another_body_under_a_registered_id_is_refused():
    not_softmax = CompositeDefinition("ReferenceSoftmax", 1, ("width", "format"),
                                      lambda S: ((("x", Array(S.width, BF16)),), Array(S.width, BF16)),
                                      lambda B, S, x: B.batch(Bf16Add, x, x, axes=(0, 0)), register=False)
    program = Program(bind(not_softmax, width=4, format="bf16"))
    with pytest.raises(FrontendError) as ei:
        check_identity(program)
    assert ei.value.code == "E_IDENTITY"
    assert f"the authored body of {SOFTMAX} differs from the registered definition's body" in ei.value.message
    assert SOFTMAX in check_identity(program, check_registry=False)


def test_the_registered_definition_itself_passes():
    assert SOFTMAX in check_identity(Program(bind(ReferenceSoftmax, width=4, format="bf16")))

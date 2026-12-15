"""Descriptor dependencies and padding for the adapter's registered circuits."""

from __future__ import annotations

import json

from verity.circuits import (
    REGISTRY,
    Program,
    bind,
    composite,
    decode_program,
    encode_program,
    program_digest,
)

from tests.verity.circuits.running_example import A2, V16, Dot
from verity_vllm.definitions.registry import b1


def _same_circuit(P, D) -> None:
    n = P.gates
    assert D.gates == n
    assert [g.prim.id for g in D.circuit[0:n]] == [g.prim.id for g in P.circuit[0:n]]
    assert [tuple(g.operands) for g in D.circuit[0:n]] == [tuple(g.operands) for g in P.circuit[0:n]]
    assert D.circuit.root_outputs() == P.circuit.root_outputs()


def test_uncalled_role_of_the_program_function_itself_is_a_definition():
    """The program function is inlined into the root, so no node names it; its binding record (`program_fn`)
    is still the program's identity and every function it references is resolved: `RowUncalled{ops=
    {dot, spare}}`, where `spare` is bound but never called."""
    @composite("RowUncalled", 1, ["ops"], lambda S: ((("x", A2), ("w", A2)), V16))
    def RowUncalled(B, S, x, w):
        return B.call(S.ops["dot"], x, w)

    P = Program(bind(RowUncalled, ops={"dot": Dot, "spare": bind(b1.Gemm, K=32, N=4)}))
    desc = encode_program(P)
    assert "Gemm_v1{K=32,N=4}" in desc["definitions"] and "Gemm_v1{K=32,N=4}" in desc["program_fn"]
    assert not any("Gemm" in _spec(n) for n in desc["definitions"][desc["root"]]["body"]["nodes"] for _spec in [lambda n: str(n["fn"])])
    D = decode_program(json.loads(json.dumps(desc)), REGISTRY)
    _same_circuit(P, D)
    assert program_digest(encode_program(D)) == program_digest(desc)


def test_attention_head_zero_padding_references_one_zero_gate():
    """The FA2 `Clear_OOB_MN` pad of `AttentionHead{T}` is D * (BN - nvis) references to the body's single
    `Const16[0]` gate (and l0/o0 to its single `Const32[0]`): one value each, broadcast, not n produced zeros."""
    from verity.circuits.refs import Strided
    sp = bind(b1.AttentionHead, T=5, D=64)
    body = sp.body
    consts = [(k, n.fn.id) for k, n in enumerate(body.nodes) if getattr(n.fn, "family", None) == "Const"]
    assert consts == [(0, "Const16[0x0000]_v1"), (1, "Const32[0x00000000]_v1")]
    blk = body.nodes[2]
    kb, vb, l0, o0 = blk.args[1].refs, blk.args[2].refs, blk.args[4].refs, blk.args[5].refs
    for pad in (kb.parts[1], vb.parts[1]):
        assert isinstance(pad, Strided) and pad.count == 64 * (b1.BN - 5) and pad[0] == pad[pad.count - 1] == ("n", 0, 0)
    assert isinstance(l0, Strided) and l0.count == 4 and l0[3] == ("n", 1, 0)
    assert isinstance(o0, Strided) and o0.count == 64 and o0[63] == ("n", 1, 0)
    # the circuit is unchanged: the pad rows resolve to the one zero gate
    P = Program(sp)
    C = P.circuit
    call = next(c for c in C.root_calls() if c.name == "AttnBlock")
    args = call.args
    q = 64
    k_rows = args[q:q + b1.BN * 64]
    assert len(set(k_rows[5 * 64:])) == 1 and C.gate(k_rows[5 * 64]).prim.id == "Const16[0x0000]_v1"

"""The descriptor codec, identity checks and reference sequences."""

from __future__ import annotations

import json
import re

import pytest

from verity.circuits import Array, Program, bind, composite, decode_program, encode_program, program_digest, REGISTRY
from verity.circuits import codec
from verity.circuits.codec import IdentityConflict
from verity.circuits.defs import CompositeDefinition, same_definition

from running_example import A2, V16, Add16, Dot, Id16, Mul16, Relu16


# -- a function bundle: `ops` is a record-valued static holding function references ----------------------------

@composite("DotSwapped", 1, [], lambda S: ((("x", A2), ("w", A2)), V16))
def DotSwapped(B, S, x, w):
    """Same function as `Dot`, different body (products added in the other order)."""
    p0 = B.call(Mul16, x[0], w[0])
    p1 = B.call(Mul16, x[1], w[1])
    return B.call(Add16, p1, p0)


@composite("RowOps", 1, ["ops"], lambda S: ((("x", A2), ("w", A2)), V16))
def RowOps(B, S, x, w):
    return B.call(S.ops["act"], B.call(S.ops["dot"], x, w))


@composite("LinearOps", 1, ["M", "ops"], lambda S: ((("x", A2), ("W", Array(S.M, A2))), Array(S.M, V16)))
def LinearOps(B, S, x, W):
    return B.batch(bind(RowOps, ops=S.ops), x, W, axes=(None, 0))


@composite("TwoLinears", 1, ["M", "opsA", "opsB"],
           lambda S: ((("x", A2), ("W", Array(S.M, A2))), Array(2, Array(S.M, V16))))
def TwoLinears(B, S, x, W):
    """`bind(Row, ops=opsA)` and `bind(Row, ops=opsB)` coexist in one program."""
    a = B.call(bind(LinearOps, M=S.M, ops=S.opsA), x, W)
    b = B.call(bind(LinearOps, M=S.M, ops=S.opsB), x, W)
    return B.call(bind(Stack2, M=S.M), a, b)


@composite("Stack2", 1, ["M"], lambda S: ((("a", Array(S.M, V16)), ("b", Array(S.M, V16))), Array(2, Array(S.M, V16))))
def Stack2(B, S, a, b):
    from verity.circuits.refs import array_of
    return array_of([a, b])


OPS_A = {"dot": Dot, "act": Relu16}
OPS_B = {"dot": DotSwapped, "act": Id16}


def _same_circuit(P, D) -> None:
    n = P.gates
    assert D.gates == n
    assert [g.prim.id for g in D.circuit[0:n]] == [g.prim.id for g in P.circuit[0:n]]
    assert [tuple(g.operands) for g in D.circuit[0:n]] == [tuple(g.operands) for g in P.circuit[0:n]]
    assert D.circuit.root_outputs() == P.circuit.root_outputs()


def test_nested_static_functions_are_definitions_and_the_bundles_coexist():
    P = Program(bind(TwoLinears, M=3, opsA=OPS_A, opsB=OPS_B))
    desc = encode_program(P)
    ids = set(desc["definitions"])
    # one definition per function, referenced from both the bundle and the body nodes (sharing preserved)
    assert {"Dot_v1", "DotSwapped_v1", "Relu16_v1", "Id16_v1"} <= ids
    rows = sorted(i for i in ids if i.startswith("RowOps_v1{"))
    assert len(rows) == 2 and all("Dot" in r and ("Relu16" in r or "Id16" in r) for r in rows)
    lins = [i for i in ids if i.startswith("LinearOps_v1{")]
    assert len(lins) == 2
    for fid in rows + lins:
        assert desc["definitions"][fid]["bindings"]["ops"]["dict"]["dot"]["fn"] in ("Dot_v1", "DotSwapped_v1")
    # the bundle's functions are resolved into `definitions`, so decoding needs nothing outside the descriptor
    D = decode_program(json.loads(json.dumps(desc)), REGISTRY)
    _same_circuit(P, D)
    assert program_digest(D) == program_digest(P)
    # the decoded bundles are dicts of definitions again
    lin = D.defs[lins[0]]
    assert set(lin.bindings["ops"]) == {"dot", "act"}
    # the two Rows compute different functions: same gate count, different primitive at the activation
    prims = [g.prim.id for g in P.circuit[0:P.gates]]
    assert prims.count("Relu16_v1") == 3 and prims.count("Id16_v1") == 3


def test_function_in_a_bundle_that_no_node_calls_is_still_resolved():
    """Discovery follows the static value, not only the body nodes: an entry of the bundle that this body never
    calls (here `unused`) is a definition of the descriptor, and decoding resolves it."""

    @composite("RowOpsPartial", 1, ["ops"], lambda S: ((("x", A2), ("w", A2)), V16))
    def RowOpsPartial(B, S, x, w):
        return B.call(S.ops["act"], B.call(S.ops["dot"], x, w))

    ops = {"dot": Dot, "act": Relu16, "unused": (Id16, DotSwapped)}

    @composite("TopPartial", 1, ["ops"], lambda S: ((("x", A2), ("w", A2)), V16))
    def TopPartial(B, S, x, w):
        return B.call(bind(RowOpsPartial, ops=S.ops), x, w)

    P = Program(bind(TopPartial, ops=ops))
    desc = encode_program(P)
    assert {"Id16_v1", "DotSwapped_v1"} <= set(desc["definitions"])
    D = decode_program(json.loads(json.dumps(desc)), REGISTRY)
    _same_circuit(P, D)
    row = next(v for k, v in D.defs.items() if k.startswith("RowOpsPartial_v1{"))
    assert [f.id for f in row.bindings["ops"]["unused"]] == ["Id16_v1", "DotSwapped_v1"]



def _dot_like(body, name="DotConflict"):
    return CompositeDefinition(name, 1, (), lambda S: ((("x", A2), ("w", A2)), V16), body, register=False)


def _dot_body_a(B, S, x, w):
    return B.call(Add16, B.call(Mul16, x[0], w[0]), B.call(Mul16, x[1], w[1]))


def _dot_body_b(B, S, x, w):
    return B.call(Add16, B.call(Mul16, x[1], w[1]), B.call(Mul16, x[0], w[0]))


def test_two_bodies_for_one_fully_qualified_specialization_are_rejected():
    """Within one program a fully qualified specialization resolves to one body; a conflicting definition is an
    `IdentityConflict` at the Program's build, never first-wins."""
    da, db = _dot_like(_dot_body_a), _dot_like(_dot_body_b)
    top = CompositeDefinition("TopConflict", 1, (), lambda S: ((("x", A2), ("w", A2)), Array(2, V16)),
                              lambda B, S, x, w: __import__("verity.circuits.refs", fromlist=["array_of"]).array_of(
                                  [B.call(da, x, w), B.call(db, x, w)]), register=False)
    with pytest.raises(IdentityConflict, match="DotConflict_v1"):
        Program(bind(top))
    # ... whichever order the two are met in
    top2 = CompositeDefinition("TopConflict2", 1, (), lambda S: ((("x", A2), ("w", A2)), Array(2, V16)),
                               lambda B, S, x, w: __import__("verity.circuits.refs", fromlist=["array_of"]).array_of(
                                   [B.call(db, x, w), B.call(da, x, w)]), register=False)
    with pytest.raises(IdentityConflict):
        encode_program(Program(bind(top2)))
    # the same body under two distinct definition objects is one definition, not a conflict
    da2 = _dot_like(_dot_body_a)
    top3 = CompositeDefinition("TopSame", 1, (), lambda S: ((("x", A2), ("w", A2)), Array(2, V16)),
                               lambda B, S, x, w: __import__("verity.circuits.refs", fromlist=["array_of"]).array_of(
                                   [B.call(da, x, w), B.call(da2, x, w)]), register=False)
    desc = encode_program(Program(bind(top3)))
    assert desc["definitions"]["DotConflict_v1"]["form"] == "composite"


def test_duplicate_definition_objects_are_identity_checked_once_per_object(monkeypatch):
    """Check each distinct decoded object once, even if many nodes call it."""
    from verity.circuits.refs import array_of

    repeats = 40
    dot_id = "DotConflict_v1"
    params = (("x", A2), ("w", A2))

    def wrapped(body):
        dot = _dot_like(body)
        root = CompositeDefinition("WrapDot", 1, (), lambda S: (params, V16),
                                   lambda B, S, x, w: B.call(dot, x, w), register=False)
        return encode_program(Program(bind(root)))

    def decoded_dot(desc):
        root = decode_program(desc, REGISTRY).root
        return next(n.fn for n in root.body.nodes if codec.descriptor_id(n.fn) == dot_id)

    source = wrapped(_dot_body_a)
    first, second = decoded_dot(source), decoded_dot(source)
    assert first is not second and codec.descriptor_id(first) == codec.descriptor_id(second) == dot_id

    def repeated(name, other):
        def body(B, S, x, w):
            return array_of([B.call(first, x, w)] + [B.call(other, x, w) for _ in range(repeats)])
        return Program(bind(CompositeDefinition(name, 1, (), lambda S: (params, Array(repeats + 1, V16)),
                                                body, register=False)))

    program = repeated("TopManyDup", second)
    original = codec._encode_definition
    v0_checks = []

    def counting(fn, *args, **kwargs):
        if not args and not kwargs and codec.descriptor_id(fn) == dot_id:
            v0_checks.append(fn)
        return original(fn, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(codec, "_encode_definition", counting)
        desc = encode_program(program)
    assert len(v0_checks) == 2  # One comparison encodes both objects.
    assert desc["definitions"][dot_id]["form"] == "composite"
    nodes = decode_program(desc, REGISTRY).root.body.nodes
    assert sum(n.form == "call" and codec.descriptor_id(n.fn) == dot_id for n in nodes) == repeats + 1
    assert program_digest(desc) == program_digest(encode_program(program))

    conflicting = decoded_dot(wrapped(_dot_body_b))
    assert first is not conflicting and codec.descriptor_id(conflicting) == dot_id
    with pytest.raises(IdentityConflict, match="DotConflict"):
        encode_program(repeated("TopManyDupConflict", conflicting))


def test_conflict_through_a_static_bundle_is_rejected_by_the_binding_cache():
    """Function-valued statics are keyed by id, so `bind(Linear, ops={"dot": da})` and `bind(Linear, ops={"dot":
    db})` hit the same cache entry; with `da`/`db` different bodies under one id the second bind is a conflict
    (not a silent reuse of the first body — that would be first-wins one level below the codec)."""
    da, db = _dot_like(_dot_body_a), _dot_like(_dot_body_b)
    with pytest.raises(IdentityConflict, match="LinearOps_v1"):
        Program(bind(TwoLinears, M=2, opsA={"dot": da, "act": Relu16}, opsB={"dot": db, "act": Relu16}))
    # the same body under two distinct objects binds to the shared specialization (M=4: a fresh cache entry)
    da2 = _dot_like(_dot_body_a)
    P = Program(bind(TwoLinears, M=4, opsA={"dot": da, "act": Relu16}, opsB={"dot": da2, "act": Relu16}))
    desc = encode_program(P)
    assert sum(1 for k in desc["definitions"] if k.startswith("LinearOps_v1{")) == 1


def test_bind_refuses_a_record_its_composite_refuses_and_caches_none():
    """`refuse` sees the statics bound so far: a partial record it has nothing against binds, the record it names a reason
    for raises before it is cached, and an admitted record binds to the same digest as the composite without `refuse`. A
    record refused for its type (M=[2, 4]) is refused after the equal-keyed M=(2, 4) binds."""
    def even(b):
        return f"M={b['M']} is odd" if b.get("M", 0) % 2 else None

    sig, body = LinearOps.signature, LinearOps.body
    Even = CompositeDefinition("EvenOps", 1, ("M", "ops"), sig, body, register=False, refuse=even)
    Plain = CompositeDefinition("EvenOps", 1, ("M", "ops"), sig, body, register=False)
    ops = {"dot": Dot, "act": Relu16}
    partial = bind(Even, ops=ops)
    for _ in range(2):
        with pytest.raises(ValueError, match=r"^EvenOps_v1 refuses this binding: M=3 is odd$"):
            partial.bind(M=3)
    assert all(dict(k).get("M") != 3 for k in Even._cache)
    assert program_digest(Program(partial.bind(M=4))) == program_digest(Program(bind(Plain, M=4, ops=ops)))
    Typed = CompositeDefinition("TypedOps", 1, ("M", "ops"), sig, body, register=False,
                                refuse=lambda b: "M is a list" if isinstance(b.get("M"), list) else None)
    bind(Typed, M=(2, 4), ops=ops)
    with pytest.raises(ValueError, match=r"^TypedOps_v1 refuses this binding: M is a list$"):
        bind(Typed, M=[2, 4], ops=ops)


def _flags(v) -> bool:
    if isinstance(v, (list, tuple)):
        return all(_flags(x) for x in v)
    return all(_flags(x) for x in v.values()) if isinstance(v, dict) else type(v) is bool


LOOKALIKES = [(True, 1), (False, 0), ((True, False), (1, 0)), ({"a": True}, {"a": 1})]


def test_bind_keys_a_bool_static_apart_from_the_int_it_equals():
    """`True == 1` and `hash(True) == hash(1)`: keyed on the raw value, `FLAG=1` would hit the entry `FLAG=True` made, so
    `refuse` never saw it and its id said whichever bind came first. Alone or nested in a tuple or a record, the lookalike
    bound after the accepted form is still refused, and where both are admitted they are two specializations and two ids."""
    sig, body = (lambda S: ((("x", V16),), V16)), (lambda B, S, x: B.call(Id16, x))
    Flag = CompositeDefinition("FlagOnly", 1, ("FLAG",), sig, body, register=False,
                               refuse=lambda b: None if _flags(b["FLAG"]) else f"FLAG={b['FLAG']!r} is not a flag")
    for accepted, lookalike in LOOKALIKES:
        assert bind(Flag, FLAG=accepted).bindings["FLAG"] == accepted
        with pytest.raises(ValueError, match=rf"^FlagOnly_v1 refuses this binding: FLAG={re.escape(repr(lookalike))} is not"):
            bind(Flag, FLAG=lookalike)
    Both = CompositeDefinition("AnyFlag", 1, ("FLAG",), sig, body, register=False)
    for a, b in LOOKALIKES + [(1.0, 1), (1.0, True)]:
        sa, sb = bind(Both, FLAG=a), bind(Both, FLAG=b)
        assert sa is not sb and sb is bind(Both, FLAG=b)
        assert sa.id != sb.id and not same_definition(sa, sb)
        assert program_digest(Program(sa)) != program_digest(Program(sb))
    assert (bind(Both, FLAG=True).id, bind(Both, FLAG=1).id) == ("AnyFlag_v1{FLAG=True}", "AnyFlag_v1{FLAG=1}")


def test_decode_refuses_a_record_its_registered_composite_refuses():
    """The decoder holds a binding record of a composite the registry holds to that composite's `refuse`, as `bind` holds a
    built one: the token feed at FIRST=1, its id, record and body otherwise well formed, is no Program's, so no reader that
    accepts by id meets it."""
    from verity_vllm.definitions.registry.io_shell import TokenFeed

    feed = bind(TokenFeed, NP=2, FIRST=True)
    sig = feed.signature()
    calls = CompositeDefinition("CallsTokenFeed", 1, (), lambda S: sig, lambda B, S, slot: B.call(feed, slot), register=False)
    text = json.dumps(encode_program(Program(calls)), separators=(",", ":"))
    assert "TokenFeed_v1{NP=2,FIRST=true}" in text
    assert program_digest(decode_program(json.loads(text), REGISTRY)) == program_digest(json.loads(text))
    lookalike = json.loads(text.replace("FIRST=true", "FIRST=1").replace('"FIRST":true', '"FIRST":1'))

    class Lookup:
        """A registry as the decoder reads one, through `in` and `[]` alone (benchmarks/one_stage/replay.py's stand-ins)."""

        def __contains__(self, fid: str) -> bool:
            return fid in REGISTRY

        def __getitem__(self, fid: str):
            return REGISTRY[fid]

    for registry in (REGISTRY, Lookup()):
        with pytest.raises(ValueError, match=r"^definition 'TokenFeed_v1\{NP=2,FIRST=1\}': TokenFeed_v1 refuses this binding: "
                                             r"NP must be at least 1 and FIRST a bool \(got NP=2, FIRST=1\)$"):
            decode_program(lookalike, registry)


def test_unbound_composite_as_a_static_value_is_not_encodable():
    @composite("NeedsK", 1, ["K"], lambda S: ((("x", Array(S.K, V16)),), V16))
    def NeedsK(B, S, x):
        return B.call(Id16, x[0])

    @composite("MidUnbound", 1, ["f"], lambda S: ((("x", A2),), V16))
    def MidUnbound(B, S, x):
        return B.call(bind(S.f, K=2), x)

    @composite("TopUnbound", 1, ["f"], lambda S: ((("x", A2),), V16))
    def TopUnbound(B, S, x):
        return B.call(bind(MidUnbound, f=S.f), x)

    # (the program function itself is inlined into the root; the unbound slot is in `MidUnbound`'s record)
    with pytest.raises(TypeError, match="unbound static parameters"):
        encode_program(Program(bind(TopUnbound, f=NeedsK)))


def test_a_self_compare_round_trips():
    """A batch whose two arguments are the same multi-part sequence (the top-p keep word's NaN test, `x == x`): its second argument
    is written out, not as an alias to its own node, which a reader cannot resolve (PROTOCOL.md §4.5)."""
    from verity.circuits.refs import Affine, Coll, concat
    from verity.circuits.ops.scalar import BIT, F32, F32Eq

    F2 = Array(2, F32)

    def body(B, S, a, b):
        x = Coll(F2, concat([Affine("p", 0, 0, 1), Affine("p", 1, 1, 1)]))
        return B.batch(F32Eq, x, x, axes=(0, 0))

    sig = lambda S: ((("a", F2), ("b", F2)), Array(2, BIT))  # noqa: E731
    fn = bind(CompositeDefinition("SelfCompare", 1, (), sig, body, register=False))
    P = Program(CompositeDefinition("CallsSelfCompare", 1, (), sig, lambda B, S, a, b: B.call(fn, a, b), register=False))
    desc = json.loads(json.dumps(encode_program(P)))
    (node,) = desc["definitions"][fn.id]["body"]["nodes"]
    assert node["args"][0]["refs"] == node["args"][1]["refs"] and "alias" not in json.dumps(node)
    _same_circuit(P, decode_program(desc, REGISTRY))


# -- zero-stride broadcasts: `[z, z, z]` compacts, `[z0, z1, z2]` does not ----------------------------------------

def test_concat_normalises_repeated_references_to_one_value_into_a_zero_stride_strided():
    from verity.circuits.refs import Affine, Concat, Strided, concat, is_broadcast
    z = Affine("n", 3, 0, 1)  # one produced value
    r = concat([z] * 64)
    assert isinstance(r, Strided) and (r.outer_stride, r.inner_stride, r.inner, r.count) == (0, 0, 1, 64)
    assert all(r[j] == ("n", 3, 0) for j in range(64)) and is_broadcast(r)
    # slicing keeps compactness; so does concatenating broadcasts of the same leaf (the FA2 pad rows)
    assert isinstance(r.slice(5, 40), Strided) and r.slice(5, 40).count == 35
    rows = concat([Affine("p", 1, 0, 128), r, r, r])
    assert isinstance(rows, Concat) and len(rows.parts) == 2 and rows.parts[1].count == 192
    assert [rows[j] for j in (0, 127, 128, 319)] == [("p", 1, 0), ("p", 1, 127), ("n", 3, 0), ("n", 3, 0)]
    # three *distinct* produced values are three references: never merged
    d = concat([Affine("n", 3, 0, 1), Affine("n", 4, 0, 1), Affine("n", 5, 0, 1)])
    assert isinstance(d, Concat) and len(d.parts) == 3
    # ... and a run of the same leaf followed by a different one keeps both
    m = concat([z, z, Affine("n", 4, 0, 1)])
    assert isinstance(m, Concat) and [type(p).__name__ for p in m.parts] == ["Strided", "Affine"]
    assert list(m) == [("n", 3, 0), ("n", 3, 0), ("n", 4, 0)]
    # contiguous references are still one affine run
    assert isinstance(concat([Affine("n", 3, 0, 1), Affine("n", 3, 1, 1)]), Affine)


def test_v1_alias_writes_a_repeated_reference_sequence_as_a_pass_through_to_the_earlier_argument():
    from types import SimpleNamespace

    from verity.circuits.codec import SCHEMA_V0, SCHEMA_V1, _BodyEncoder, _decode_refs, _Tables
    from verity.circuits.refs import Affine, Concat

    a0, a1, a2, a3 = (Affine("n", i, 0, 4) for i in range(4))
    A = Concat([a0, a1])
    Bn = Concat([A, a2, a3])  # nested, as the builder produces it for the growing KV cache
    enc = _BodyEncoder(SCHEMA_V1, _Tables())
    jA = enc.refs(A, (5, 0))
    assert jA == {"concat": [a0.to_json(), a1.to_json()]}
    jB = enc.refs(Bn, (6, 1))
    assert jB == {"concat": [{"alias": [5, 0]}, a2.to_json(), a3.to_json()]}  # flat: the nesting is not written
    assert enc.refs(Concat([a0, a1]), (7, 0)) == {"alias": [5, 0]}  # the whole sequence again: just the alias
    assert enc.refs(Concat([a0, a1, a2, a3]), None) == {"alias": [6, 1]}  # `ret` may alias; it is not a target
    assert enc.refs(Concat([a1, a2]), (8, 0)) == {"concat": [a1.to_json(), a2.to_json()]}  # not a prefix: verbatim
    assert _BodyEncoder(SCHEMA_V0).refs(Bn, (6, 1)) == Bn.to_json()  # v0 is untouched
    # decoding splices the aliased sequence back in, flat, with the same ordered references
    nodes = [SimpleNamespace(args=[SimpleNamespace(refs=None)])] * 5
    nodes.append(SimpleNamespace(args=[SimpleNamespace(refs=_decode_refs(jA, nodes, SCHEMA_V1))]))
    dB = _decode_refs(jB, nodes, SCHEMA_V1)
    assert isinstance(dB, Concat) and len(dB.parts) == 4 and list(dB) == list(Bn)
    with pytest.raises(ValueError):
        _decode_refs({"alias": [9, 0]}, nodes, SCHEMA_V1)  # aliases point backwards only


# -- the definition digest: one gate list, one digest (PROTOCOL.md §4.8) --------------------------------------------

A3, A4 = Array(3, V16), Array(4, V16)


@composite("DigestSum3", 1, [], lambda S: ((("r", A3),), V16))
def DigestSum3(B, S, r):
    return B.call(Add16, B.call(Add16, r[0], r[1]), r[2])


@composite("DigestSum4", 1, [], lambda S: ((("r", A4),), V16))
def DigestSum4(B, S, r):
    return B.call(Add16, B.call(DigestSum3, r[0:3]), r[3])


def _rows(nested: bool):
    """x_k = a_k + a_k; s = Sum3(x_0 ++ x_1 ++ x_2); Sum4(x_0 ++ x_1 ++ x_2 ++ s): the row built as (x_0 ++ x_1) ++ x_2 when
    `nested`, else flat."""
    from verity.circuits.refs import coll_concat

    def body(B, S, a):
        x = [B.call(Add16, a[k], a[k]) for k in range(3)]
        row = coll_concat(A3, [coll_concat(A2, x[:2]), x[2]] if nested else x)
        return B.call(DigestSum4, coll_concat(A4, [row, B.call(DigestSum3, row)]))

    return bind(CompositeDefinition("DigestRows", 1, (), lambda S: ((("a", A3),), V16), body, register=False))


def test_two_builds_of_one_gate_list_digest_the_same():
    """Two builds of one gate list, whose row is concatenated nested in one and flat in the other, write different v0 entries
    and one definition digest; so do their v1 descriptors, which write the second row as an alias of the first, and the
    definition decoded back from either."""
    nested, flat = _rows(True), _rows(False)
    entries = [codec.definition_entry(fn) for fn in (nested, flat)]
    assert entries[0] != entries[1] and "concat" in json.dumps(entries[0]["body"]["nodes"][3]["args"][0]["refs"]["concat"])
    digest = codec.definition_digest(entries[1])
    for fn in (nested, flat):
        P = Program(CompositeDefinition("CallsDigestRows", 1, (), lambda S: ((("a", A3),), V16),
                                        lambda B, S, a, fn=fn: B.call(fn, a), register=False))
        desc = json.loads(json.dumps(encode_program(P)))
        e = desc["definitions"][fn.id]
        assert e["body"]["nodes"][4]["args"][0]["refs"]["concat"][0] == {"alias": [3, 0]}
        assert codec.definition_digest(entries[0]) == codec.definition_digest(e, desc) == digest
        assert codec.definition_digest(codec.definition_entry(decode_program(desc, REGISTRY).defs[fn.id])) == digest
        assert codec.canonical_entry(e, desc) == codec.canonical_entry(entries[1])
    with pytest.raises(ValueError, match="an interned entry needs its descriptor's"):
        codec.definition_digest(e)




# -- the canonical JSON domain: a list of integers is checked whole ----------------------------------------------

@pytest.mark.parametrize("v", [[], [1, 2, 3], (0, -(2**53 - 1), 2**53 - 1), [1, 2**53, 3, -(2**53), 5], [True, 2**53, 1],
                               [[1, 2**53], [3, -(2**54)]], {"a": [1, 2**53], "b": [7, 2**53 + 5]}, [1, "\x7f", 2**53], [1, 1.5]])
def test_a_list_of_integers_is_checked_whole_as_item_by_item(v):
    """`jcs_domain_error` checks a list of integers in one pass (a census lists hundreds of millions) and names what checking
    each item would: the last one out of range."""
    def itemwise(v):  # a trailing null, which the domain allows, keeps a list from being checked whole
        if isinstance(v, (list, tuple)):
            return [itemwise(y) for y in v] + [None]
        return {k: itemwise(y) for k, y in v.items()} if isinstance(v, dict) else v

    assert codec.jcs_domain_error(v) == codec.jcs_domain_error(itemwise(v))

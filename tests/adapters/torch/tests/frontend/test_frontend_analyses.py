"""Pure-`verity.circuits` frontend analyses (no torch): dead gates (§8.6), correspondence across reference
encodings (§8.5), the registry version record (§8.1). Runs locally."""

from __future__ import annotations

from verity.circuits import Program, bind
from verity.circuits.defs import CompositeDefinition, SpecializedDefinition
from verity.circuits.liveness import dead_gates
from verity.circuits.refs import Coll, Concat, Strided, array_of
from verity.circuits.types import Array
from operations.attention.flash_words import AttnBlockV2
from operations.decoder_words import Serve
from operations.math.words import F32
from operations.norm.rmsnorm_words import RMSNormTriton
from verity.circuits.ops.prims import ZERO32, AmpereBF16TcDot16, HopperBF16WgmmaDot16

from verity_torch.frontend.correspond import (
    _statics_diff,
    compare_bodies,
    correspond,
    correspond_rebound,
)
from verity_torch.frontend.provenance import registry_version

TINY: dict[str, object] = {"model": "tiny", "revision": None, "H": 32, "NL": 2, "NH": 2, "KVH": 1, "D": 16, "I": 32, "V": 64,
        "QKV": 64, "GU": 64, "EPS": 1e-5, "ROPE_THETA": 1e4, "MAX_POS": 8, "BIAS": True, "tie_word_embeddings": True, "profile": {}}


def test_dead_gate_ids_are_a_prefix_under_a_limit():
    P = Program(bind(RMSNormTriton, N=32, EPS=1e-5))
    full = dead_gates(P, limit=10 ** 9)
    part = dead_gates(P, limit=10)
    assert part.total == full.total == 124  # the xor-butterfly lanes other than lane 0 at the last step
    assert part.ids == full.ids[:10] and not part.ids_complete


def test_serve_tiny_dead_gates_are_not_on_s_out():
    P = Program(bind(Serve, C=TINY, LP=3, STEPS=2))
    r = dead_gates(P, limit=10 ** 9)
    roots = set(P.circuit.root_outputs())
    assert r.total > 0 and not (set(r.ids) & roots)


# -- correspondence -----------------------------------------------------------------------------------------


def _body(fn, ret_type):
    """A tiny composite body over `Builder`, via a throwaway definition."""
    d = CompositeDefinition("Tmp", 1, (), lambda S: ((), ret_type), fn, register=False)
    return SpecializedDefinition(d, {}, ()).body


def test_compare_bodies_distinguishes_repeated_reference_from_distinct_values():
    def repeated_concat(B, S):
        z = B.call(ZERO32)
        return Coll(Array(3, F32), Concat([z.refs] * 3))  # the raw node; concat() now normalises this to the Strided (DC B.1)

    def repeated_strided(B, S):
        B.call(ZERO32)
        return Coll(Array(3, F32), Strided("n", 0, 0, 1, 0, 0, 3))

    def distinct(B, S):
        return array_of([B.call(ZERO32) for _ in range(3)])

    a, b = _body(repeated_concat, Array(3, F32)), _body(repeated_strided, Array(3, F32))
    assert compare_bodies(a, a).verdict == "identical"
    assert compare_bodies(a, b).verdict == "same-references"  # different encodings, same leaves
    c = _body(distinct, Array(3, F32))
    assert compare_bodies(a, c).verdict == "mismatch"  # three produced values are never one
    assert compare_bodies(a, b, leaf_limit=1).verdict == "unverified"


def test_correspond_counts_a_definition_in_two_encodings_as_same_references_and_lists_its_node_names():
    """One id, two encodings of one reference sequence: the programs correspond with unequal digests, the definition is counted
    and named as same-references, and a node named differently on the two sides is reported, not refused."""
    def concat(B, S):
        z = B.call(ZERO32, name="zero")
        return Coll(Array(3, F32), Concat([z.refs] * 3))

    def strided(B, S):
        B.call(ZERO32, name="nought")
        return Coll(Array(3, F32), Strided("n", 0, 0, 1, 0, 0, 3))

    def program(body) -> Program:
        leaf = CompositeDefinition("ThreeZeros", 1, (), lambda S: ((), Array(3, F32)), body, register=False)
        top = CompositeDefinition("ThreeZerosTop", 1, (), lambda S: ((), Array(3, F32)), lambda B, S: B.call(bind(leaf)), register=False)
        return Program(bind(top))

    r = correspond(program(concat), program(strided))
    assert r.corresponds and not r.digest_equal and not r.mismatches and not r.unverified
    assert r.same_references == 1 and r.same_reference_ids == ["ThreeZeros_v1"] and r.identical == r.definitions - 1
    assert r.name_differences == ["ThreeZeros_v1 node 0: 'zero' vs 'nought'"]
    doc = r.to_json()
    assert doc["corresponds"] is True and doc["digest_equal"] is False and doc["digest_left"] != doc["digest_right"]
    assert doc["same_reference_ids"] == ["ThreeZeros_v1"] and doc["name_differences"] == r.name_differences
    assert doc["mismatches"] == [] and doc["unverified"] == [] and "pairs" not in doc  # pairs are `correspond_rebound`'s
    same = correspond(program(concat), program(concat))
    assert same.corresponds and same.digest_equal and same.same_references == 0 and same.name_differences == []
    rebound = correspond_rebound(program(concat), program(strided))
    assert rebound.corresponds and rebound.to_json()["pairs"] == rebound.pairs != []


def test_a_bindings_diff_names_a_function_by_its_id():
    """What a pair of specialisations whose ids differ reports as `statics`: a function is `{"fn": id}`, any other value is
    itself, and a binding only one side has is under that side."""
    left = bind(AttnBlockV2, D=16, NVIS=16, FIRST=False, BN=16, DOT=HopperBF16WgmmaDot16)
    right = bind(AttnBlockV2, D=16, NVIS=32, FIRST=False, BN=16, DOT=AmpereBF16TcDot16)
    dot, other = {"fn": "HopperBF16WgmmaDot16_v1"}, {"fn": "AmpereBF16TcDot16_v2"}
    assert _statics_diff(left, right) == {"differ": {"NVIS": [16, 32], "DOT": [dot, other]}}
    assert _statics_diff(left, left) == {}
    assert _statics_diff(left, AttnBlockV2) == {"left_only": {"D": 16, "NVIS": 16, "FIRST": False, "BN": 16, "DOT": dot}}
    assert _statics_diff(AttnBlockV2, right) == {"right_only": {"D": 16, "NVIS": 32, "FIRST": False, "BN": 16, "DOT": other}}


# -- provenance -------------------------------------------------------------------------------------------------


def test_registry_version_is_stable_and_names_the_vocabulary():
    v1, v2 = registry_version(), registry_version()
    assert v1["digest"] == v2["digest"] and len(v1["digest"]) == 64
    assert v1["primitives"] > 20 and v1["composites"] >= 10
    assert set(v1["sources"]) == {"verity.circuits.ops.prims", "verity.circuits.ops.fp32", "verity.circuits.ops.scalar",
                                  "verity.circuits.ops.mufu", "operations.reference"}

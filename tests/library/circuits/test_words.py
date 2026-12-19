"""The word-level Definitions under their registered ids: each one's encoded definition, with every Definition it reaches,
is the recorded one (`fixtures/words.json`), each primitive gives its recorded words, and each refusal refuses."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest
from verity.circuits import boolean as BL
from verity.circuits.codec import canonical_json, definition_entry
from verity.circuits.defs import CompositeDefinition, PrimitiveDefinition, bind
from verity.circuits.ops.mufu import Fa2InvSum
from verity.circuits.ops.prims import HopperBF16WgmmaDot16

from operations import decoder_words as D
from operations import embedding_words, pointwise_words, programs, tables
from operations.activation import gated_words
from operations.attention import flash_words as A
from operations.linear import matmul_words, scaled_matmul_words
from operations.math import primitives as MP
from operations.norm import rmsnorm_words as N
from operations.position import rope_words
from operations.sample import argmax_words as T
from operations.sample import primitives as SP
from operations.select import gather_words as G

RECORDED = json.loads((Path(__file__).parent / "fixtures" / "words.json").read_text())
TINY = {"model": "tiny", "H": 32, "NL": 2, "NH": 4, "KVH": 2, "D": 16, "I": 48, "V": 20, "QKV": 128, "GU": 96, "EPS": 1e-5,
        "MAX_POS": 8, "BIAS": True}
HOPPER = {"DOT": HopperBF16WgmmaDot16, "INV": A.Fa3InvSum}
COMPOSITES = [
    bind(D.Serve, C=TINY, LP=2, STEPS=2),
    bind(D.Serve, C={**TINY, "BIAS": False}, LP=1, STEPS=1),
    *(bind(A.Attention, T=t, NH=4, KVH=2, D=16) for t in (17, 65)),
    *(bind(A.AttentionV3, T=t, NH=2, KVH=1, D=32, BN=128) for t in (33, 129)),
    *(bind(A.AttentionV2, T=t, NH=2, KVH=1, D=32, BN=128, **HOPPER) for t in (33, 129)),
    *(bind(A.AttentionV18, T=t, NH=2, KVH=1, D=32, BN=64, DOT=HopperBF16WgmmaDot16, INV=Fa2InvSum, MASKED_FROM=m)
      for t, m in ((16, 0), (33, 0), (129, 1), (200, 3))),
    *(bind(n, N=1536, EPS=1e-6) for n in (N.RMSNormTriton, N.RMSNormTritonV5, N.RMSNormFusedCuda)),
    *(bind(n, N=40, EPS=1e-5) for n in (N.RMSNormTriton, N.RMSNormTritonV5, N.RMSNormFusedCuda)),
    bind(matmul_words.Gemm, K=32, N=3),
    bind(matmul_words.BiasAdd, N=3),
    bind(pointwise_words.ResidualAdd, N=3),
    bind(pointwise_words.Bf16MulScalarTensor, N=3),
    bind(scaled_matmul_words.ScaledMmFp8BlockCoordinate, K=256, G=128),
    bind(rope_words.RoPE, NHEADS=3, D=8),
    bind(gated_words.SiluMulV1, I=5),
    bind(embedding_words.Embedding, V=9, H=4),
    bind(T.TokenSelect, V=7),
    *(bind(T.TokenSelectChunkV2, C=c) for c in (1, 64)),
    *(bind(T.TokenSelectCombineV2, V=v, C=64) for v in (64, 200)),
]
PRIMITIVES = [
    *(getattr(MP, name) for name in MP.__all__), *(getattr(SP, name) for name in SP.__all__),
    A.Fa3InvSum, rope_words.RopeOut, rope_words.RopeOutAdd, gated_words.SiluMulBf16V1,
    G.gather_bf16(8), G.gather_f32(8), G.gather_e4m3(8), G.gather_i32(8), G.bit_at(32), tables.table_read(5, 2),
]
EDGES = (0, 1, 0x7F800000, 0xFF800000, 0x7FC00000, 0x80000000, 0x3F800000, 0x7FFFFFFF, 0xFFFFFFFF, 0x00800000, 0x007FFFFF)


def reached(fn, seen: dict) -> dict:
    """``fn``'s entry and that of every Definition it reaches, by id."""
    fn = bind(fn) if isinstance(fn, CompositeDefinition) else fn
    if fn.id not in seen:
        seen[fn.id] = definition_entry(fn)
        if not isinstance(fn, PrimitiveDefinition):
            for node in fn.body.nodes:
                reached(node.fn, seen)
    return seen


def digest(fn) -> str:
    return hashlib.sha256(canonical_json(sorted(reached(fn, {}).items()))).hexdigest()


def words(p: PrimitiveDefinition) -> str:
    """The primitive's outputs on 400 operand rows, random words and the f32 edges, digested with its entry."""
    rnd = random.Random(p.id)
    widths = [w for _, t in p.params for w in BL.elements(BL.bit_type(t))]
    out = [p.evaluate(*((rnd.choice(EDGES) if rnd.random() < .3 else rnd.getrandbits(w)) & ((1 << w) - 1) for w in widths))
           for _ in range(400)]
    return hashlib.sha256(canonical_json([definition_entry(p), out])).hexdigest()


@pytest.mark.parametrize("fn", COMPOSITES, ids=lambda fn: fn.id[:60])
def test_definition_is_the_recorded_one(fn):
    assert digest(fn) == RECORDED["definitions"][fn.id]


@pytest.mark.parametrize("p", PRIMITIVES, ids=lambda p: p.id)
def test_primitive_gives_its_recorded_words(p):
    assert words(p) == RECORDED["primitives"][p.id]


@pytest.mark.parametrize("make", [
    lambda: bind(A.AttnBlockV3, D=16, NVIS=1, FIRST=True, BN=24).body,
    lambda: bind(A.AttnBlockV5, D=16, NVIS=1, FIRST=True, BN=16, DOT=HopperBF16WgmmaDot16, CHECK=False).body,
    lambda: bind(A.AttentionHeadV18, T=16, D=16, BN=16, DOT=HopperBF16WgmmaDot16, INV=Fa2InvSum, MASKED_FROM=1).body,
    lambda: bind(scaled_matmul_words.ScaledMmFp8BlockCoordinate, K=96, G=64).body,
    lambda: T.chunks(4, 5),
    lambda: tables.table_read(5, 3),
])
def test_refusals(make):
    with pytest.raises(ValueError):
        make()


def test_replayed_body_is_the_recorded_body():
    fn = bind(N.RMSNormFusedCuda, N=40, EPS=1e-5)
    params, ret = fn.signature()
    again = CompositeDefinition(fn.name, fn.version, (), lambda S: (params, ret), programs.replayer(fn.body), register=False)
    assert definition_entry(bind(again))["body"] == definition_entry(fn)["body"]

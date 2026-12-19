from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.prims import BlackwellE4m3QmmaDot32

from operations.attention import sparse_mla as M
from operations.attention import sparse_mla_reference as R

RNG = np.random.default_rng(11)
SMALL = dict(rope_width=16, latent_width=16, scale=0.0625)


def _dot(fmt: str):
    return BG.HopperBF16WgmmaDot16 if fmt == "bf16" else boolean_version(BlackwellE4m3QmmaDot32)


def _statics(routine: str, fmt: str, T: int, NH: int, BN: int, SPLIT: int) -> dict:
    return dict(keys=T, heads=NH, tile=BN, step=_dot(fmt), routine=routine, format=fmt, split=SPLIT,
                output_scale=1.75 if fmt == "e4m3" else None, **SMALL)


def _operands(S: dict, n: int | None = None):
    """Words of the query latent, query rope and the rows: bf16 of magnitude about 1, or e4m3 words of every finite value."""
    shape = (() if n is None else (n,))
    NH, T, DR, DV = S["heads"], S["keys"], S["rope_width"], S["latent_width"]
    if S["format"] == "e4m3":
        def w(*s):
            x = RNG.integers(0, 0x7F, size=shape + s)
            return (x | (RNG.integers(0, 2, size=x.shape) << 7)).astype(np.uint8)
    else:
        def w(*s):
            x = np.float32(RNG.standard_normal(shape + s)).astype(np.float32)
            return (x.view(np.uint32) >> 16).astype(np.uint16)
    return w(NH, DV), w(NH, DR), w(T, DR + DV)


@pytest.mark.slow
def test_fa3_units_are_the_reference():
    """fa3's head is one traced circuit, which takes seconds to trace at any size; its gates are its served units', a key
    block and the end, which this evaluates."""
    S = _statics("fa3", "bf16", 1, 1, 16, 1)
    qn, qr, rows = _operands(S, 2)
    blk = bind(M.SparseMlaAttentionBlock, rope_width=16, latent_width=16, visible=1, first=True, tile=16,
               step=_dot("bf16"), scale=0.0625, live=False)
    state = evaluate_words(blk, qn[:, 0], qr[:, 0], rows)
    end = bind(M.SparseMlaAttentionEnd, latent_width=16, lanes=4, routine="fa3", format="bf16", output_scale=None)
    got = evaluate_words(end, state[:, 1:5], state[:, 5:])
    want = np.stack([R.sparse_mla(S, qn[i], qr[i], rows[i])[0] for i in range(2)])
    assert np.array_equal(got, want)


@pytest.mark.parametrize("routine,fmt,T,split", [("trtllm", "bf16", 40, 1), ("trtllm", "e4m3", 40, 2)])
def test_gates_are_the_reference(routine, fmt, T, split):
    S = _statics(routine, fmt, T, 1, 16 if routine == "fa3" else 32, split)
    qn, qr, rows = _operands(S, 2)
    got = evaluate_words(bind(M.SparseMlaAttention, **S), qn, qr, rows)
    want = np.stack([R.sparse_mla(S, qn[i], qr[i], rows[i]) for i in range(2)])
    assert np.array_equal(got.reshape(want.shape), want)


def test_launch_binds_a_row_per_key_count():
    rows = M.launch("trtllm", "e4m3", [5, 3000], sms=148, heads=8, top_k=2048, rope=64, latent=512, scale=0.0625,
                    step=_dot("e4m3"), output_scale=1.0)
    assert [r["keys"] for r in rows] == [5, 2048] and {r["split"] for r in rows} == {M._trtllm_bound(2, 148, 8, 2048, 128, 512)}
    fa3 = M.launch("fa3", "bf16", [64, 2048], sms=132, heads=8, top_k=2048, rope=64, latent=512, scale=0.0625, step=_dot("bf16"))
    assert [r["split"] for r in fa3][0] <= [r["split"] for r in fa3][1] and all(r["output_scale"] is None for r in fa3)


def test_launch_split_counts():
    valid = [7, 64, 500, 2048, 1300]
    fa3 = M.launch("fa3", "bf16", valid, sms=132, heads=8, top_k=2048, rope=64, latent=512, scale=0.0625, step=_dot("bf16"))
    assert [r["split"] for r in fa3] == [1, 1, 8, 28, 21]
    assert [M._trtllm_bound(batch, 148, 8, 2048, 128, 512) for batch in (1, 3, 40)] == [8, 8, 3]


def test_refuses_what_no_kernel_runs():
    with pytest.raises(ValueError):
        bind(M.SparseMlaAttention, **{**_statics("fa3", "bf16", 5, 1, 16, 1), "format": "e4m3"}).signature()
    with pytest.raises(ValueError):
        bind(M.SparseMlaAttentionEnd, latent_width=16, lanes=4, routine="fa3", format="bf16", output_scale=1.0).signature()


#: (routine, format, split, columns) -> each unit of a 1300-key row's chain: (its Definitions, its activations)
CHAINS = {
    ("fa3", "bf16", 1, 64): {"SparseMlaAttentionBlockScores": (2, 168), "SparseMlaAttentionValues": (16, 1344),
                             "SparseMlaAttentionKeyRows": (18, 189), "SparseMlaAttentionEnd": (1, 64)},
    ("fa3", "bf16", 5, None): {"SparseMlaAttentionBlock": (3, 168), "SparseMlaAttentionSplitEnd": (8, 320),
                               "SparseMlaAttentionMerge": (1, 64)},
    ("trtllm", "e4m3", 8, None): {"SparseMlaAttentionTileScores": (2, 168), "SparseMlaAttentionTileSoftmax": (3, 88),
                                  "SparseMlaAttentionValues": (6, 176), "SparseMlaAttentionSplitEnd": (1, 96),
                                  "SparseMlaAttentionMerge": (1, 16)},
}


@pytest.mark.parametrize("routine,fmt,split,columns", CHAINS)
def test_chain(routine, fmt, split, columns):
    S = dict(keys=1300, heads=8, rope_width=64, latent_width=512, tile=64 if routine == "fa3" else 128, step=_dot(fmt),
             routine=routine, format=fmt, split=split, scale=0.0625, output_scale=1.0 if fmt == "e4m3" else None)
    census: dict = {}
    for unit, activations in M.chain(bind(M.SparseMlaAttention, **S), columns):
        count, total = census.get(unit.defn.name, (0, 0))
        census[unit.defn.name] = (count + 1, total + activations)
    assert census == CHAINS[routine, fmt, split, columns]


def test_query_gates_are_the_reference():
    rng = np.random.default_rng(4)
    x, pe, cs = ((rng.standard_normal((4, 4)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16) for _ in range(3))
    got = evaluate_words(bind(M.SparseMlaAttentionQueryHead, latent_width=4, rope_width=4, query_scale=0.5), x, pe, cs)
    assert got.tolist() == [R.attention_query_head(x[i], pe[i], cs[i], 0.5) for i in range(4)]

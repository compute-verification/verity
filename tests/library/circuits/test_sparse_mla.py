from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.evaluation.reference import evaluate
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.prims import BlackwellE4m3QmmaDot32

from operations.attention import sparse_mla as M
from operations.attention import sparse_mla_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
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


def _old(routine: str, fmt: str):
    from op_circuits.registry import hopper
    from op_circuits.registry import sparse_mla_split as W
    from op_circuits.registry import sparse_mla_trtllm as X

    if routine == "fa3":
        return lambda S: bind(W.SparseMlaSplit, T=S["keys"], NS=S["split"], NH=S["heads"], DR=S["rope_width"], DV=S["latent_width"], BN=S["tile"],
                              DOT=hopper.HopperBF16WgmmaDot16, INV=hopper.Fa3InvSum, SCALE=S["scale"])
    if fmt == "bf16":
        return lambda S: bind(X.SparseMlaTrtllm, T=S["keys"], NS=S["split"], NH=S["heads"], DR=S["rope_width"], DV=S["latent_width"], BN=S["tile"],
                              DOT=hopper.HopperBF16WgmmaDot16, SCALE=S["scale"])
    return lambda S: bind(X.SparseMlaE4m3Trtllm, T=S["keys"], NS=S["split"], NH=S["heads"], DR=S["rope_width"], DV=S["latent_width"], BN=S["tile"],
                          DOT=BlackwellE4m3QmmaDot32, SCALE=S["scale"], OSCALE=S["output_scale"])


CASES = [("fa3", "bf16", 5, 1), ("fa3", "bf16", 40, 2), ("trtllm", "bf16", 40, 1), ("trtllm", "bf16", 100, 3),
         ("trtllm", "e4m3", 70, 2)]


@pytest.mark.parametrize("routine,fmt,T,split", CASES)
def test_reference_is_the_replaced_word_definitions(routine, fmt, T, split):
    S = _statics(routine, fmt, T, 2, 16 if routine == "fa3" else 32, split)
    qn, qr, rows = _operands(S)
    want = np.array(evaluate(_old(routine, fmt)(S), qn.ravel().tolist(), qr.ravel().tolist(), rows.ravel().tolist()),
                    np.uint16).reshape(S["heads"], S["latent_width"])
    assert np.array_equal(R.sparse_mla(S, qn, qr, rows), want)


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


@pytest.mark.parametrize("routine,fmt,T,split", [("trtllm", "e4m3", 40, 2)])
def test_gates_are_the_reference(routine, fmt, T, split):
    S = _statics(routine, fmt, T, 1, 16 if routine == "fa3" else 32, split)
    qn, qr, rows = _operands(S, 2)
    got = evaluate_words(bind(M.SparseMlaAttention, **S), qn, qr, rows)
    want = np.stack([R.sparse_mla(S, qn[i], qr[i], rows[i]) for i in range(2)])
    assert np.array_equal(got.reshape(want.shape), want)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


DOT = "DOT=HopperBF16WgmmaDot16_v2"


@pytest.mark.parametrize("key,new", [
    ("SparseMlaHeadKeysWire_v2{NVIS=16,W=16,C=0}", bind(M.SparseMlaAttentionKeyRows, visible=16, columns=16, column_block=0, live=False)),
    ("SparseMlaHeadKeysWireLive_v2{NVIS=16,W=16,C=0}", bind(M.SparseMlaAttentionKeyRows, visible=16, columns=16, column_block=0, live=True)),
    (f"SparseMlaHeadValues_v2{{NVIS=5,FIRST=True,BN=16,{DOT},G=4,C=0}}",
     bind(M.SparseMlaAttentionValues, visible=5, first=True, tile=16, step=BG.HopperBF16WgmmaDot16, columns=4,
          column_block=0, routine="fa3", format="bf16")),
])
def test_lowering_is_the_replaced_definitions(key, new):
    got = L.lower(new)
    assert (got.ands, got.type) == (_pin("boolean_sparse_mla", key)["and"], _pin("boolean_sparse_mla", key)["type"])


def test_launch_binds_a_row_per_key_count():
    rows = M.launch("trtllm", "e4m3", [5, 3000], sms=148, heads=8, top_k=2048, rope=64, latent=512, scale=0.0625,
                    step=_dot("e4m3"), output_scale=1.0)
    assert [r["keys"] for r in rows] == [5, 2048] and {r["split"] for r in rows} == {M._trtllm_bound(2, 148, 8, 2048, 128, 512)}
    fa3 = M.launch("fa3", "bf16", [64, 2048], sms=132, heads=8, top_k=2048, rope=64, latent=512, scale=0.0625, step=_dot("bf16"))
    assert [r["split"] for r in fa3][0] <= [r["split"] for r in fa3][1] and all(r["output_scale"] is None for r in fa3)


def test_launch_is_the_replaced_split_counts():
    from op_circuits.registry import sparse_mla_split as W
    from op_circuits.registry import sparse_mla_trtllm as X

    valid = [7, 64, 500, 2048, 1300]
    fa3 = M.launch("fa3", "bf16", valid, sms=132, heads=8, top_k=2048, rope=64, latent=512, scale=0.0625, step=_dot("bf16"))
    assert [r["split"] for r in fa3] == W.launch_num_splits(valid, 132, 2048)
    for batch in (1, 3, 40):
        assert M._trtllm_bound(batch, 148, 8, 2048, 128, 512) == X.ctas_kv(batch, sms=148, heads=8, max_seq_len=2048, top_k=2048)


def test_refuses_what_no_kernel_runs():
    with pytest.raises(ValueError):
        bind(M.SparseMlaAttention, **{**_statics("fa3", "bf16", 5, 1, 16, 1), "format": "e4m3"}).signature()
    with pytest.raises(ValueError):
        bind(M.SparseMlaAttentionEnd, latent_width=16, lanes=4, routine="fa3", format="bf16", output_scale=1.0).signature()


_UNIT = {"SparseMlaHeadBlock": "SparseMlaAttentionBlock", "SparseMlaHeadScoresCols": "SparseMlaAttentionBlockScores",
         "SparseMlaHeadValues": "SparseMlaAttentionValues", "SparseMlaHeadKeysWire": "SparseMlaAttentionKeyRows", "SparseMlaHeadEnd": "SparseMlaAttentionEnd",
         "SparseMlaSplitEndCols": "SparseMlaAttentionSplitEnd", "SparseMlaSplitEnd": "SparseMlaAttentionSplitEnd",
         "SparseMlaCombine": "SparseMlaAttentionMerge", "SparseMlaDotsTrtllm": "SparseMlaAttentionTileScores", "SparseMlaE4m3DotsTrtllm": "SparseMlaAttentionTileScores",
         "SparseMlaSoftmaxTrtllm": "SparseMlaAttentionTileSoftmax", "SparseMlaE4m3SoftmaxTrtllm": "SparseMlaAttentionTileSoftmax",
         "SparseMlaValuesTrtllm": "SparseMlaAttentionValues", "SparseMlaE4m3ValuesTrtllm": "SparseMlaAttentionValues",
         "SparseMlaEndTrtllm": "SparseMlaAttentionEnd", "SparseMlaE4m3EndTrtllm": "SparseMlaAttentionEnd",
         "SparseMlaSplitEndTrtllm": "SparseMlaAttentionSplitEnd", "SparseMlaE4m3SplitEndTrtllm": "SparseMlaAttentionSplitEnd",
         "SparseMlaMergeTrtllm": "SparseMlaAttentionMerge", "SparseMlaE4m3MergeTrtllm": "SparseMlaAttentionMerge"}


def _census(units, rename=lambda n: n) -> dict:
    out: dict = {}
    for u, n in units:
        k = rename(u.defn.name)
        out[k] = (out.get(k, (0, 0))[0] + 1, out.get(k, (0, 0))[1] + n)
    return out


@pytest.mark.parametrize("routine,fmt,T,split,cols", [("fa3", "bf16", 1300, 1, None), ("fa3", "bf16", 1300, 1, 64),
                                                      ("fa3", "bf16", 1300, 5, None), ("fa3", "bf16", 1300, 5, 64),
                                                      ("trtllm", "bf16", 1300, 4, None), ("trtllm", "e4m3", 1300, 8, None)])
def test_chain_is_the_replaced_cut(routine, fmt, T, split, cols):
    from op_circuits.registry import hopper
    from op_circuits.registry import sparse_mla_split as W
    from op_circuits.registry import sparse_mla_trtllm as X

    S = dict(keys=T, heads=8, rope_width=64, latent_width=512, tile=64 if routine == "fa3" else 128, step=_dot(fmt),
             routine=routine, format=fmt, split=split, scale=0.0625, output_scale=1.0 if fmt == "e4m3" else None)
    new = M.chain(bind(M.SparseMlaAttention, **S), cols)
    old_kw = dict(T=T, NS=split, NH=8, DR=64, DV=512, BN=S["tile"], SCALE=0.0625)
    if routine == "fa3":
        old = W.split_chain(bind(W.SparseMlaSplit, DOT=hopper.HopperBF16WgmmaDot16, INV=hopper.Fa3InvSum, **old_kw), cols)
    elif fmt == "bf16":
        old = X.head_chain(bind(X.SparseMlaTrtllm, DOT=hopper.HopperBF16WgmmaDot16, **old_kw))
    else:
        old = X.head_chain(bind(X.SparseMlaE4m3Trtllm, DOT=BlackwellE4m3QmmaDot32, OSCALE=1.0, **old_kw))
    assert _census(new) == _census(old, lambda n: _UNIT[n])


def test_query_reference_is_the_replaced_word_definition():
    from op_circuits.registry import dsa_e4m3 as X

    rng = np.random.default_rng(3)
    nope, pe, cs = (rng.standard_normal(n).astype(np.float32).view(np.uint32) >> 16 for n in (64, 8, 8))
    want = evaluate(bind(X.DsaMqaQCuteDslHead, NOPE=64, R=8, SCALE=0.5), *(list(map(int, a)) for a in (nope, pe, cs)))
    assert tuple(R.attention_query_head(nope, pe, cs, 0.5)) == want


def test_query_gates_are_the_reference():
    rng = np.random.default_rng(4)
    x, pe, cs = ((rng.standard_normal((4, 4)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16) for _ in range(3))
    got = evaluate_words(bind(M.SparseMlaAttentionQueryHead, latent_width=4, rope_width=4, query_scale=0.5), x, pe, cs)
    assert got.tolist() == [R.attention_query_head(x[i], pe[i], cs[i], 0.5) for i in range(4)]

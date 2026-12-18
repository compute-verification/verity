"""GLM-5.3's masked MHA prefill on the B300 (vLLM d9105ea80's FA4 masked forward past TOPK keys), folded: after the q the dense
prefill stages, each new row one `MaskedMhaFa4_v1` over prefixes of its request's keys and its top-k set as bits (every key
of a row of at most TOPK keys, else the bits `DsaTopK` keeps for it), and with context one `MaskedMhaContextFa4_v1` a row at
the merge; the words vLLM scatters the indices into are read by no Call; on a target whose ``masked_mha_prefill`` is not FA4's
masked forward, every launch of the path is refused by name."""
from __future__ import annotations

import dataclasses

from tests.observe.test_fold_glm53_b300_dense_prefill import (
    GATHER,
    MERGE,
    NEW_K,
    NEW_V,
    STATICS,
    Q,
    _b300,
    _staged_context,
    _through_the_cat,
)
from tests.observe.test_fold_glm53_b300_dsa import K_SCALE
from tests.observe.test_fold_glm53_dsa_launches import _node, view
from verity_vllm.observe.fold.patterns import dsa as D
from verity_vllm.observe.fold.patterns import dsa_masked as P
from verity_vllm.observe.fold.patterns.dsa_cache import _state
from verity_vllm.observe.fold.prefix_rows import PrefixRows
from verity_vllm.observe.fold.resolver import (
    Compute,
    Const,
    GatherMany,
    Group,
    Pieces,
    Shared,
    Transparent,
    Unsupported,
    scratch_rows,
    spec_label,
)

WORDS = view(80, (1, 128, 4), "int32")
DEFAULTS = {"max_seqlen_q": 2, "max_seqlen_k": 2, "seqused_k": None, "q_v": None, "dropout_p": 0.0, "softmax_scale": 0.0625,
            "window_size": None, "softcap": 0.0, "alibi_slopes": None, "deterministic": False, "return_attn_probs": False,
            "block_table": None, "out": None, "scheduler_metadata": None, "q_descale": None, "k_descale": None, "v_descale": None,
            "num_splits": 0, "output_scale": None, "fa_version": 4, "s_aux": None, "cp_world_size": 1, "cp_rank": 0,
            "cp_tot_seqused_k": None, "mask_mod": {"$repr": "<function dense_mask_mod>"}, "block_sparse_tensors": None,
            "aux_tensors": [WORDS], "aux_tensor_leading_dims": [2], "dynamic_causal": None}


def _fa4(id_, causal, lse, k, v, outs, **over):
    kw = {"q": Q, "k": k, "v": v, "cu_seqlens_q": view(81, (2,), "int32"), "cu_seqlens_k": view(81, (2,), "int32"), "causal": causal,
          "return_softmax_lse": lse, **DEFAULTS, **over}
    return _node(id_, P.MASKED_OP, "", [], outs=outs, kwargs=kw)


def _build(id_):
    return _node(id_, P.TOPK_MASK_OP, "", [], outs=WORDS,
                 kwargs={"topk_indices_per_req": [view(82, (2, 2048), "int32")], "q_lens": [2], "max_q_len": 128, "max_seq_len": 2,
                         "out": WORDS})


def _same(op, v, n):
    return isinstance(op, GatherMany) and op.view == v and isinstance(op.indices[0], PrefixRows) and tuple(op.indices[0]) == tuple(range(n))


def test_a_chunk_without_context_is_one_masked_mha_a_row_over_prefixes_of_its_keys_and_every_key_in_its_mask():
    ctx = _b300((0, 1))
    _through_the_cat(ctx)
    built = P.DsaMaskedPrefill().match(_build(11), ctx)
    assert isinstance(built, Transparent) and built.effect == "noop", "no Call reads the words the indices are scattered into"
    r = P.DsaMaskedPrefill().match(_fa4(12, True, False, NEW_K, NEW_V, view(66, (2, 8, 256), "bfloat16")), ctx)
    assert isinstance(r, Group) and r.pattern == "dsa.masked_prefill"
    assert [spec_label(p.spec) for p in r.parts] == [f"MaskedMhaFa4_v1{{T={t},{STATICS},LSE=False}}" for t in (1, 2)]
    second = r.parts[1]
    q, k, v, mask = second.operands
    assert q == Shared(view(62, (8, 256), "bfloat16", offset=2048, strides=(256, 1))) and _same(k, NEW_K, 2) and _same(v, NEW_V, 2)
    assert k.indices[0].table is r.parts[0].operands[1].indices[0].table, "a request's rows read prefixes of one table"
    assert mask == Pieces(((Const(1, 1, "mask", shared=True, count=2),),))
    assert second.outputs == (Shared(view(66, (8, 256), "bfloat16", offset=2048, strides=(256, 1))),) and second.attribution == (("a", 1),)
    assert D.DsaDensePrefill().match(_fa4(13, True, False, NEW_K, NEW_V, view(66, (2, 8, 256), "bfloat16")), ctx) is None, "done"


def test_a_chunk_with_context_is_one_masked_context_mha_a_row_at_the_merge():
    ctx = _b300((3, 4))
    _through_the_cat(ctx)
    assert isinstance(P.DsaMaskedPrefill().match(_build(11), ctx), Transparent)
    new_lse, ctx_lse = view(67, (8, 2)), view(70, (8, 2))
    staged = P.DsaMaskedPrefill().match(_fa4(12, True, True, NEW_K, NEW_V, [view(66, (2, 8, 256), "bfloat16"), new_lse]), ctx)
    assert isinstance(staged, Transparent) and staged.effect == "noop"
    gather = _node(14, "_C_cache_ops.gather_and_maybe_dequant_cache.default", GATHER,
                   [view(77, (2, 64, 576), "float8_e4m3fn"), view(69, (16384, 576), "bfloat16"), view(52, (1, 4), "int32"),
                    view(53, (2,), "int32"), view(54, (3,), "int32"), 3, "fp8", K_SCALE, None])
    assert P.DsaMaskedPrefill().match(gather, ctx) is None, "the context's rows are the dense prefill's gather"
    rows = D.DsaDensePrefill().match(gather, ctx)
    assert isinstance(rows, Compute) and spec_label(rows.spec) == "Fp8KvDequantRow_v1{N=576}" and rows.rows == 3
    ck, cv = view(71, (3, 8, 256), "bfloat16"), view(72, (3, 8, 256), "bfloat16", strides=(3584, 448, 1))
    staged = P.DsaMaskedPrefill().match(_fa4(15, False, True, ck, cv, [view(73, (2, 8, 256), "bfloat16"), ctx_lse]), ctx)
    pk, pv = _staged_context(staged, ck, cv, 15)
    out = view(75, (2, 8, 256), "bfloat16")
    merged = P.DsaMaskedPrefill().match(_node(17, "_C.merge_attn_states.default", MERGE,
                                              [out, None, view(73, (2, 8, 256), "bfloat16"), ctx_lse,
                                               view(66, (2, 8, 256), "bfloat16"), new_lse, None, None]), ctx)
    assert isinstance(merged, Group) and merged.pattern == "dsa.masked_prefill"
    assert [spec_label(p.spec) for p in merged.parts] == [f"MaskedMhaContextFa4_v1{{C=3,T={t},{STATICS}}}" for t in (1, 2)]
    q, kc, vc, k, v, mask = merged.parts[1].operands
    assert q == Shared(view(62, (8, 256), "bfloat16", offset=2048, strides=(256, 1)))
    assert _same(kc, pk, 3) and _same(vc, pv, 3) and _same(k, NEW_K, 2) and _same(v, NEW_V, 2)
    assert mask == Pieces(((Const(1, 1, "mask", shared=True, count=5),),)), "the context's keys and the row's first new rows"
    assert merged.parts[1].outputs == (Shared(view(75, (8, 256), "bfloat16", offset=2048, strides=(256, 1))),)
    assert merged.parts[1].attribution == (("a", 4),)


def test_a_row_past_topk_keys_reads_the_first_keys_of_the_mask_its_top_k_kept_and_is_refused_without_one():
    ctx = _b300((0, 1))
    rule = P.DsaMaskedPrefill()
    assert "no canonical selection" in rule._mask(ctx, 1, 2049)
    bits = scratch_rows(view(90, (2, 2048), "int32"), 7, 0, 4096, 1, 4096)
    _state(ctx)["long_masks"] = {1: (4096, bits)}
    got = rule._mask(ctx, 1, 2049)
    assert got == Pieces(((dataclasses.replace(bits, shape=(1, 2049)),),))
    assert "no canonical selection" in rule._mask(ctx, 1, 4097), "a mask at another size class is not the row's"


def test_a_context_read_in_two_chunks_and_a_step_mixing_prefills_with_and_without_context_are_refused():
    ctx = _b300((3, 4))
    _through_the_cat(ctx)
    lse = view(67, (8, 2))
    assert isinstance(P.DsaMaskedPrefill().match(_fa4(12, True, True, NEW_K, NEW_V, [view(66, (2, 8, 256), "bfloat16"), lse]), ctx),
                      Transparent)
    ck, cv = view(71, (2, 8, 256), "bfloat16"), view(72, (2, 8, 256), "bfloat16", strides=(3584, 448, 1))
    off = P.DsaMaskedPrefill().match(_fa4(15, False, True, ck, cv, [view(73, (2, 8, 256), "bfloat16"), view(70, (8, 2))]), ctx)
    assert isinstance(off, Unsupported) and off.reason == "a masked prefill's context read in more than one chunk"


def test_on_a_target_whose_masked_prefill_is_not_fa4s_each_launch_is_refused_by_name():
    ctx = _b300((0, 1))
    _through_the_cat(ctx)
    ctx.header = dataclasses.replace(ctx.header, profile={"gpu": {"compute_capability": "9.0", "multi_processor_count": 132}})
    for node in (_build(11), _fa4(12, True, False, NEW_K, NEW_V, view(66, (2, 8, 256), "bfloat16"))):
        off = P.DsaMaskedPrefill().match(node, ctx)
        assert isinstance(off, Unsupported) and off.reason.startswith("MLA masked prefill") and "attention.masked_prefill" in off.reason

"""GLM-5.3's dense MHA prefill on the B300 (vLLM d9105ea80's TRT-LLM ragged backend over the FP8 cache), folded: q_pe rotated in place
a head at a time, q concatenated, each new row one `RaggedMhaTrtllm_v1` over its request's first T new rows, and with context the
context's rows read back from the e4m3 cache under k_scale and each row one `RaggedMhaContextTrtllm_v1` at the merge; on a target
whose ``dense_mha_prefill`` is not TRT-LLM's ragged MHA, every launch of the path is refused by name."""
from __future__ import annotations

import dataclasses

from verity.circuits.refs import Affine

from tests.observe.test_fold_glm53_b300_dsa import (
    B300,
    K_SCALE,
    ROWS,
    _decode,
    _fp8_norm,
)
from tests.observe.test_fold_glm53_dsa_launches import (
    CS,
    LAYER,
    _ctx,
    _node,
    _share,
    view,
)
from verity_vllm.definitions.registry.sparse_mla_trtllm import ctas_kv
from verity_vllm.observe.fold.memory import MemoryModel
from verity_vllm.observe.fold.patterns import dsa as D
from verity_vllm.observe.fold.patterns import dsa_decode_quant as Q8
from verity_vllm.observe.fold.patterns import dsa_dense as P
from verity_vllm.observe.fold.patterns import dsa_trtllm as T
from verity_vllm.observe.fold.patterns.draft import SCRATCH_DRAFT, Draft
from verity_vllm.observe.fold.resolver import (
    Compute,
    Gather,
    GatherMany,
    Group,
    PerRow,
    Shared,
    Transparent,
    Unsupported,
    scratch_view,
    spec_label,
)

ROTARY = "_C::rotary_embedding(Tensor positions, Tensor(a!) query, Tensor(b!)? key, int head_size, Tensor cos_sin_cache, bool is_neox) -> ()"
GATHER = ("_C_cache_ops::gather_and_maybe_dequant_cache(Tensor src_cache, Tensor(a!) dst, Tensor block_table, Tensor cu_seq_lens, "
          "Tensor token_to_seq, int num_tokens, str kv_cache_dtype, Tensor scale, Tensor? seq_starts) -> ()")
MERGE = ("_C::merge_attn_states(Tensor(a!) output, Tensor(b!)? output_lse, Tensor prefix_output, Tensor prefix_lse, Tensor suffix_output, "
         "Tensor suffix_lse, int? prefill_tokens_with_context, Tensor? output_scale) -> ()")
STATICS = "NH=8,DN=192,DR=64,DV=256,BN=128,DOT=HopperBF16WgmmaDot16_v1,SCALE=0.0625"
DEFAULTS = {"bmm1_scale": 0.0625, "bmm2_scale": 1.0, "o_sf_scale": 1.0, "window_left": -1, "attention_sinks": None, "lse": None,
            "skip_softmax_threshold_scale_factor": None, "backend": "trtllm-gen", "sage_attn_sfs": [None] * 4,
            "use_fp16_softmax": None, "uses_spcompress": None}
Q = view(62, (2, 8, 256), "bfloat16")


def _b300(positions):
    ctx = _ctx([("a", list(positions))], slots=tuple(positions))
    ctx.header = dataclasses.replace(ctx.header, profile=B300)
    return ctx


def _rotary():
    return _node(10, "_C.rotary_embedding.default", ROTARY, [view(63, (2,), "int64"),
                 view(61, (2, 8, 64), "bfloat16", offset=192, strides=(2048, 256, 1)), None, 64, CS, False])


def _cat():
    return _node(11, "aten.cat.default", "aten::cat(Tensor[] tensors, int dim=0) -> Tensor",
                 [[view(61, (2, 8, 192), "bfloat16", strides=(2048, 256, 1)), view(61, (2, 8, 64), "bfloat16", offset=192, strides=(2048, 256, 1))],
                  -1], outs=Q)


def _ragged(id_, causal, lse, k, v, outs):
    kw = {"query": Q, "key": k, "value": v, "is_causal": causal, "return_lse": lse, **DEFAULTS}
    return _node(id_, P.RAGGED_OP, "", [], outs=outs, kwargs=kw)


def _mul(id_, lse, out):
    return _node(id_, "aten.mul.Tensor", "aten::mul.Tensor(Tensor self, Tensor other) -> Tensor", [lse, P.LN2], outs=out)


NEW_K, NEW_V = view(64, (2, 8, 256), "bfloat16"), view(65, (2, 8, 256), "bfloat16", strides=(3584, 448, 1))


def _staged_context(staged, ck, cv, event):
    """The context call's copies of its k and v into row-major fold-private storage, which the merge reads: vLLM frees the
    context's k and v before the merge launches."""
    assert isinstance(staged, Group) and [(m.effect, m.src) for m in staged.parts] == [("move", Shared(ck)), ("move", Shared(cv))]
    pk, pv = (m.dst.view for m in staged.parts)
    assert (pk.alloc, pv.alloc) == (scratch_view(ck, event, 0, 1).alloc, scratch_view(cv, event, 1, 1).alloc) and pk.alloc < 0
    assert all(p.shape == c.shape and p.offset == 0 and p.strides == (2048, 256, 1) for p, c in ((pk, ck), (pv, cv)))
    return pk, pv


def _through_the_cat(ctx):
    assert isinstance(D.DsaNormRope().match(_fp8_norm(), ctx), Group)
    rot = D.DsaDensePrefill().match(_rotary(), ctx)
    assert isinstance(rot, Group) and [spec_label(p.spec) for p in rot.parts] == ["RoPEHeadGptJ_v2{D=64}"] * 8
    assert rot.parts[1].operands == (PerRow(view(61, (2, 64), "bfloat16", offset=192 + 256, strides=(2048, 1))),
                                     Gather(CS, tuple(p for _r, p in ctx.start.rows)))
    assert rot.parts[1].outputs == (PerRow(rot.parts[1].operands[0].view),), "q_pe is rotated in place"
    cat = D.DsaDensePrefill().match(_cat(), ctx)
    assert isinstance(cat, Group) and [(m.effect, m.dst) for m in cat.parts] == [
        ("move", PerRow(view(62, (2, 8, 192), "bfloat16", strides=(2048, 256, 1)))),
        ("move", PerRow(view(62, (2, 8, 64), "bfloat16", offset=192, strides=(2048, 256, 1))))]


def test_a_chunk_without_context_is_one_ragged_mha_a_row_over_its_first_t_new_rows():
    ctx = _b300((0, 1))
    _through_the_cat(ctx)
    r = D.DsaDensePrefill().match(_ragged(12, True, False, NEW_K, NEW_V, view(66, (2, 8, 256), "bfloat16")), ctx)
    assert isinstance(r, Group) and r.pattern == "dsa.dense_prefill"
    assert [spec_label(p.spec) for p in r.parts] == [f"RaggedMhaTrtllm_v1{{T={t},{STATICS},LSE=False}}" for t in (1, 2)]
    second = r.parts[1]
    assert second.operands == (Shared(view(62, (8, 256), "bfloat16", offset=2048, strides=(256, 1))),
                               GatherMany(NEW_K, ((0, 1),)), GatherMany(NEW_V, ((0, 1),))) and second.attribution == (("a", 1),)
    assert second.operands[1].indices[0].table is r.parts[0].operands[1].indices[0].table, "a request's rows read prefixes of one table"
    assert second.outputs == (Shared(view(66, (8, 256), "bfloat16", offset=2048, strides=(256, 1))),)


def test_a_chunk_with_context_reads_its_context_from_the_e4m3_cache_and_is_one_ragged_context_mha_a_row_at_the_merge():
    ctx = _b300((3, 4))
    _through_the_cat(ctx)
    new_lse, ctx_lse = view(67, (2, 8)), view(70, (2, 8))
    staged = D.DsaDensePrefill().match(_ragged(12, True, True, NEW_K, NEW_V, [view(66, (2, 8, 256), "bfloat16"), new_lse]), ctx)
    assert isinstance(staged, Transparent) and staged.effect == "noop"
    assert isinstance(D.DsaDensePrefill().match(_mul(13, view(67, (8, 2), strides=(1, 8)), view(68, (8, 2))), ctx), Transparent)
    dst = view(69, (16384, 576), "bfloat16")
    rows = D.DsaDensePrefill().match(_node(14, "_C_cache_ops.gather_and_maybe_dequant_cache.default", GATHER,
                                           [view(77, (2, 64, 576), "float8_e4m3fn"), dst, view(52, (1, 4), "int32"), view(53, (2,), "int32"),
                                            view(54, (3,), "int32"), 3, "fp8", K_SCALE, None]), ctx)
    assert isinstance(rows, Compute) and spec_label(rows.spec) == "Fp8KvDequantRow_v1{N=576}" and rows.rows == 3
    assert rows.operands == (Gather(ROWS, (0, 1, 2)), Shared(K_SCALE)) and rows.outputs == (PerRow(view(69, (3, 576), "bfloat16")),)
    ck, cv = view(71, (3, 8, 256), "bfloat16"), view(72, (3, 8, 256), "bfloat16", strides=(3584, 448, 1))
    staged = D.DsaDensePrefill().match(_ragged(15, False, True, ck, cv, [view(73, (2, 8, 256), "bfloat16"), ctx_lse]), ctx)
    pk, pv = _staged_context(staged, ck, cv, 15)
    assert isinstance(D.DsaDensePrefill().match(_mul(16, view(70, (8, 2), strides=(1, 8)), view(74, (8, 2))), ctx), Transparent)
    out = view(75, (2, 8, 256), "bfloat16")
    merged = D.DsaDensePrefill().match(_node(17, "_C.merge_attn_states.default", MERGE,
                                             [out, None, view(73, (2, 8, 256), "bfloat16"), view(74, (8, 2)),
                                              view(66, (2, 8, 256), "bfloat16"), view(68, (8, 2)), None, None]), ctx)
    assert isinstance(merged, Group)
    assert [spec_label(p.spec) for p in merged.parts] == [
        f"RaggedMhaContextTrtllm_v1{{C=3,T={t},{STATICS}}}" for t in (1, 2)]
    assert merged.parts[0].operands == (Shared(view(62, (8, 256), "bfloat16", strides=(256, 1))),
                                        GatherMany(pk, ((0, 1, 2),)), GatherMany(pv, ((0, 1, 2),)),
                                        GatherMany(NEW_K, ((0,),)), GatherMany(NEW_V, ((0,),)))
    assert merged.parts[1].outputs == (Shared(view(75, (8, 256), "bfloat16", offset=2048, strides=(256, 1))),)
    assert merged.parts[1].attribution == (("a", 4),)


def test_a_merge_without_its_staged_partials_is_refused():
    ctx = _b300((3, 4))
    _through_the_cat(ctx)
    off = D.DsaDensePrefill().match(_node(17, "_C.merge_attn_states.default", MERGE, [view(75, (2, 8, 256), "bfloat16"), None,
                                    *(view(a, (2, 8, 256), "bfloat16") for a in (73, 74, 66, 68)), None, None]), ctx)
    assert isinstance(off, Unsupported) and off.reason == "merge_attn_states without both staged ragged calls and the context rows"


def test_a_launch_in_a_module_whose_rotary_the_step_did_not_run_is_not_the_dense_prefill():
    ctx = _b300((0, 1))
    assert isinstance(D.DsaDensePrefill().match(_rotary(), ctx), Group)
    node = _cat()
    node.enter = dataclasses.replace(node.enter, module=LAYER.removesuffix(".self_attn") + ".mlp")
    assert D.DsaDensePrefill().match(node, ctx) is None


def test_on_a_target_whose_dense_prefill_is_not_trtllms_ragged_mha_each_launch_is_refused_by_name():
    ctx = _b300((0, 1))
    ctx.header = dataclasses.replace(ctx.header, profile={"gpu": {"compute_capability": "9.0", "multi_processor_count": 132}})
    for node in (_rotary(), _cat()):
        off = D.DsaDensePrefill().match(node, ctx)
        assert isinstance(off, Unsupported) and off.reason.startswith("MLA dense prefill") and "attention.dense_prefill" in off.reason


def test_a_launch_of_the_path_before_its_module_s_rotary_is_not_the_dense_prefill():
    node = _cat()
    node.enter = dataclasses.replace(node.enter, module=LAYER.removesuffix(".self_attn") + ".mlp")
    assert D.DsaDensePrefill().match(node, _b300((0, 1))) is None


def _two(positions_a, positions_b):
    ctx = _ctx([("a", list(positions_a)), ("b", list(positions_b))], slots=(*positions_a, *(64 + p for p in positions_b)))
    ctx.header = dataclasses.replace(ctx.header, profile=B300)
    return ctx


def test_a_chunk_of_two_requests_with_context_reads_each_request_s_context_in_order_and_merges_each_row_over_its_own():
    ctx = _two((3,), (2,))
    _through_the_cat(ctx)
    staged = D.DsaDensePrefill().match(_ragged(12, True, True, NEW_K, NEW_V, [view(66, (2, 8, 256), "bfloat16"), view(67, (2, 8))]), ctx)
    assert isinstance(staged, Transparent)
    assert isinstance(D.DsaDensePrefill().match(_mul(13, view(67, (8, 2), strides=(1, 8)), view(68, (8, 2))), ctx), Transparent)
    dst = view(69, (16384, 576), "bfloat16")
    rows = D.DsaDensePrefill().match(_node(14, "_C_cache_ops.gather_and_maybe_dequant_cache.default", GATHER,
                                           [view(77, (2, 64, 576), "float8_e4m3fn"), dst, view(52, (2, 4), "int32"), view(53, (3,), "int32"),
                                            view(54, (5,), "int32"), 5, "fp8", K_SCALE, None]), ctx)
    assert isinstance(rows, Compute) and rows.rows == 5
    assert rows.operands == (Gather(ROWS, (0, 1, 2, 64, 65)), Shared(K_SCALE)) and rows.outputs == (PerRow(view(69, (5, 576), "bfloat16")),)
    ck, cv = view(71, (5, 8, 256), "bfloat16"), view(72, (5, 8, 256), "bfloat16", strides=(3584, 448, 1))
    staged = D.DsaDensePrefill().match(_ragged(15, False, True, ck, cv, [view(73, (2, 8, 256), "bfloat16"), view(70, (2, 8))]), ctx)
    pk, pv = _staged_context(staged, ck, cv, 15)
    assert isinstance(D.DsaDensePrefill().match(_mul(16, view(70, (8, 2), strides=(1, 8)), view(74, (8, 2))), ctx), Transparent)
    merged = D.DsaDensePrefill().match(_node(17, "_C.merge_attn_states.default", MERGE,
                                             [view(75, (2, 8, 256), "bfloat16"), None, view(73, (2, 8, 256), "bfloat16"), view(74, (8, 2)),
                                              view(66, (2, 8, 256), "bfloat16"), view(68, (8, 2)), None, None]), ctx)
    assert isinstance(merged, Group)
    assert [spec_label(p.spec) for p in merged.parts] == [f"RaggedMhaContextTrtllm_v1{{C={c},T=1,{STATICS}}}" for c in (3, 2)]
    second = merged.parts[1]
    assert second.operands[1:3] == (GatherMany(view(pk.alloc, (2, 8, 256), "bfloat16", offset=3 * 2048), ((0, 1),)),
                                    GatherMany(view(pv.alloc, (2, 8, 256), "bfloat16", offset=3 * 2048), ((0, 1),)))
    assert second.operands[3] == GatherMany(view(64, (1, 8, 256), "bfloat16", offset=2048), ((0,),))
    assert second.attribution == (("b", 2),) and second.outputs == (Shared(view(75, (8, 256), "bfloat16", offset=2048, strides=(256, 1))),)


def test_a_request_without_context_in_a_dense_prefill_step_with_context_is_refused_by_name():
    ctx = _two((3,), (0,))
    _through_the_cat(ctx)
    D.DsaDensePrefill().match(_ragged(12, True, True, NEW_K, NEW_V, [view(66, (2, 8, 256), "bfloat16"), view(67, (2, 8))]), ctx)
    off = D.DsaDensePrefill().match(_node(14, "_C_cache_ops.gather_and_maybe_dequant_cache.default", GATHER,
                                          [view(77, (2, 64, 576), "float8_e4m3fn"), view(69, (16384, 576), "bfloat16"),
                                           view(52, (2, 4), "int32"), view(53, (3,), "int32"), view(54, (3,), "int32"), 3, "fp8", K_SCALE,
                                           None]), ctx)
    assert isinstance(off, Unsupported) and off.reason == "a request without context in a dense prefill step with context"


def test_the_merge_reads_the_context_s_k_and_v_after_vllm_frees_them():
    ctx = _two((3,), (2,))
    _through_the_cat(ctx)
    D.DsaDensePrefill().match(_ragged(12, True, True, NEW_K, NEW_V, [view(66, (2, 8, 256), "bfloat16"), view(67, (2, 8))]), ctx)
    D.DsaDensePrefill().match(_mul(13, view(67, (8, 2), strides=(1, 8)), view(68, (8, 2))), ctx)
    D.DsaDensePrefill().match(_node(14, "_C_cache_ops.gather_and_maybe_dequant_cache.default", GATHER,
                                    [view(77, (2, 64, 576), "float8_e4m3fn"), view(69, (16384, 576), "bfloat16"), view(52, (2, 4), "int32"),
                                     view(53, (3,), "int32"), view(54, (5,), "int32"), 5, "fp8", K_SCALE, None]), ctx)
    ck, cv = view(71, (5, 8, 256), "bfloat16"), view(72, (5, 8, 256), "bfloat16", strides=(3584, 448, 1))
    staged = D.DsaDensePrefill().match(_ragged(15, False, True, ck, cv, [view(73, (2, 8, 256), "bfloat16"), view(70, (2, 8))]), ctx)
    D.DsaDensePrefill().match(_mul(16, view(70, (8, 2), strides=(1, 8)), view(74, (8, 2))), ctx)
    merged = D.DsaDensePrefill().match(_node(17, "_C.merge_attn_states.default", MERGE,
                                             [view(75, (2, 8, 256), "bfloat16"), None, view(73, (2, 8, 256), "bfloat16"), view(74, (8, 2)),
                                              view(66, (2, 8, 256), "bfloat16"), view(68, (8, 2)), None, None]), ctx)
    m = MemoryModel()
    m.write(ck, Affine("k", 0, 0, ck.numel))
    m.write(cv, Affine("v", 0, 0, cv.numel))
    for move in staged.parts:
        m.write(move.dst.view, m.read(move.src.view))
    m.free(ck.alloc)
    m.free(cv.alloc)
    for part in merged.parts:
        for op, src in zip(part.operands[1:3], (ck, cv)):
            off = op.view.offset // 2048
            assert list(m.read(op.view)) == [("k" if src is ck else "v", 0, off * 2048 + i) for i in range(op.view.numel)]


def _wide(alloc, rows, last, **kw):
    return view(alloc, (rows, 8, last), "bfloat16", strides=(2048, 256, 1), **kw)


def _launches(ctx, launch, module=LAYER):
    """The rotation and the concatenation of a launch of `launch` rows, resolved: the rotation's parts and the concatenated q; the
    concatenation's node under `module`."""
    rot = D.DsaDensePrefill().match(_node(10, "_C.rotary_embedding.default", ROTARY,
                                          [view(63, (launch,), "int64"), _wide(61, launch, 64, offset=192), None, 64, CS, False]), ctx)
    q = view(62, (launch, 8, 256), "bfloat16")
    cat = _node(11, "aten.cat.default", "aten::cat(Tensor[] tensors, int dim=0) -> Tensor",
                [[_wide(61, launch, 192), _wide(61, launch, 64, offset=192)], -1], outs=q)
    cat.enter = dataclasses.replace(cat.enter, module=module)
    assert isinstance(D.DsaDensePrefill().match(cat, ctx), Group)
    return rot, q


def test_a_launch_at_a_graphs_size_rotates_the_steps_rows_and_its_ragged_call_reads_them():
    ctx = _b300((0, 1))
    ctx.start = dataclasses.replace(ctx.start, num_tokens_padded=4)
    rot, q = _launches(ctx, 4)
    assert isinstance(rot, Group) and {p.rows for p in rot.parts} == {2} and rot.parts[0].attribution == (("a", 0), ("a", 1))
    assert rot.parts[1].operands[0] == PerRow(view(61, (2, 64), "bfloat16", offset=192 + 256, strides=(2048, 1)))
    kw = {"query": view(62, (2, 8, 256), "bfloat16"), "key": NEW_K, "value": NEW_V, "is_causal": True, "return_lse": False, **DEFAULTS}
    r = D.DsaDensePrefill().match(_node(12, P.RAGGED_OP, "", [], outs=view(66, (2, 8, 256), "bfloat16"), kwargs=kw), ctx)
    assert isinstance(r, Group) and [spec_label(p.spec) for p in r.parts] == [
        f"RaggedMhaTrtllm_v1{{T={t},{STATICS},LSE=False}}" for t in (1, 2)]
    off = D.DsaDensePrefill().match(_node(10, "_C.rotary_embedding.default", ROTARY,
                                          [view(63, (3,), "int64"), _wide(61, 3, 64, offset=192), None, 64, CS, False]), ctx)
    assert isinstance(off, Unsupported) and off.reason == "dense prefill rotary does not run over the step's rows"


def test_the_ragged_call_of_a_step_with_decode_rows_reads_the_steps_last_rows():
    ctx = _two((7,), (0, 1))
    rot, q = _launches(ctx, 3)
    assert {p.rows for p in rot.parts} == {3}
    kw = {"key": NEW_K, "value": NEW_V, "is_causal": True, "return_lse": False, **DEFAULTS}
    off = D.DsaDensePrefill().match(_node(12, P.RAGGED_OP, "", [], outs=view(66, (2, 8, 256), "bfloat16"),
                                          kwargs={**kw, "query": view(62, (2, 8, 256), "bfloat16")}), ctx)
    assert isinstance(off, Unsupported) and off.reason == "ragged MHA does not read the step's last rows of the concatenated q"
    r = D.DsaDensePrefill().match(_node(12, P.RAGGED_OP, "", [], outs=view(66, (2, 8, 256), "bfloat16"),
                                        kwargs={**kw, "query": view(62, (2, 8, 256), "bfloat16", offset=2048)}), ctx)
    assert isinstance(r, Group) and [p.attribution for p in r.parts] == [(("b", 0),), (("b", 1),)]
    assert r.parts[1].operands[0] == Shared(view(62, (8, 256), "bfloat16", offset=2 * 2048, strides=(256, 1)))
    assert D.DsaDensePrefill().match(_cat(), ctx) is None, "the path ends at the call that writes its output"


def test_a_draft_passs_launches_carry_no_module_but_the_rotations():
    ctx = _b300((0, 1))
    ctx.scratch[SCRATCH_DRAFT] = Draft(ctx.start, passes=1)
    rot, q = _launches(ctx, 2, module=None)
    assert isinstance(rot, Group)
    kw = {"query": q, "key": NEW_K, "value": NEW_V, "is_causal": True, "return_lse": False, **DEFAULTS}
    node = _node(12, P.RAGGED_OP, "", [], outs=view(66, (2, 8, 256), "bfloat16"), kwargs=kw)
    node.enter = dataclasses.replace(node.enter, module=None)
    assert isinstance(D.DsaDensePrefill().match(node, ctx), Group)


QUANT = "_C::static_scaled_fp8_quant(Tensor(a!) result, Tensor input, Tensor scale, int[]? group_shape) -> ()"


def _decode_cat(rows=1, out=None):
    """`_DecodeConcatQuantFP8`'s cat over the step's `rows` decode rows: the absorbed NoPE heads, a transposed [8, rows, 512], and
    q's rotated half."""
    node = _node(20, "aten.cat.default", "aten::cat(Tensor[] tensors, int dim=0) -> Tensor",
                 [[view(84, (rows, 8, 512), "bfloat16", strides=(512, 512 * rows, 1)), _wide(61, rows, 64, offset=192)], -1],
                 outs=view(85, (rows, 8, 576), "bfloat16") if out is None else out)
    node.enter = dataclasses.replace(node.enter, module=LAYER + "._decode_concat_quant_fp8_op")
    return node


def _decode_quant(x, out=None):
    return _node(21, "_C.static_scaled_fp8_quant.default", QUANT,
                 [view(86, x.shape, "float8_e4m3fn") if out is None else out, x, K_SCALE, [-1, -1]])


def test_the_decode_rows_beside_a_dense_prefill_are_concatenated_quantized_converted_and_decoded_alone():
    """One decode row before a prefill of two: vLLM sends the prefill through forward_mha, then the decode row's query through the
    cat and the CUDA quantisation, and its conversion and decode launch over that row alone."""
    ctx = _two((7,), (0, 1))
    cat = Q8.DsaDecodeConcatQuant().match(_decode_cat(), ctx)
    assert isinstance(cat, Group) and cat.pattern == "dsa.decode_concat_quant" and [(m.effect, m.src, m.dst) for m in cat.parts] == [
        ("move", PerRow(view(84, (1, 8, 512), "bfloat16", strides=(512, 512, 1))),
         PerRow(view(85, (1, 8, 512), "bfloat16", strides=(4608, 576, 1)))),
        ("move", PerRow(_wide(61, 1, 64, offset=192)), PerRow(view(85, (1, 8, 64), "bfloat16", offset=512, strides=(4608, 576, 1))))]
    quant = Q8.DsaDecodeConcatQuant().match(_decode_quant(view(85, (1, 4608), "bfloat16")), ctx)
    assert isinstance(quant, Compute) and spec_label(quant.spec) == "Fp8StaticQuantCudaRow_v1{N=4608}" and quant.rows == 1
    assert quant.operands == (PerRow(view(85, (1, 4608), "bfloat16")), Shared(K_SCALE))
    assert quant.outputs == (PerRow(view(86, (1, 4608), "float8_e4m3fn")),) and quant.attribution == (("a", 7),)
    assert isinstance(D.DsaIndexShare().match(_share(rows=1), ctx), Transparent)
    r = T.DsaTrtllmSparseMla().match(_decode(rows=1), ctx)
    assert isinstance(r, Group) and [(spec_label(p.spec).split(",")[0], p.attribution) for p in r.parts] == [
        ("SparseMlaE4m3Trtllm_v1{T=8", (("a", 7),))]
    assert f"NS={ctas_kv(1)}," in spec_label(r.parts[0].spec)


def test_a_cat_or_a_quantisation_that_is_not_the_decode_rows_query_is_left_or_refused():
    ctx = _two((7,), (0, 1))
    assert Q8.DsaDecodeConcatQuant().match(_decode_cat(rows=2), ctx) is None, "two rows where the step decodes one"
    assert Q8.DsaDecodeConcatQuant().match(_cat(), ctx) is None, "the dense prefill's own cat"
    assert isinstance(Q8.DsaDecodeConcatQuant().match(_decode_cat(rows=3), ctx), Group), "a launch over all the step's rows"
    assert isinstance(Q8.DsaDecodeConcatQuant().match(_decode_cat(), ctx), Group)
    for x, out in ((view(87, (1, 4608), "bfloat16"), None), (view(85, (1, 4608), "bfloat16"), view(86, (1, 4608), "bfloat16"))):
        ctx = _two((7,), (0, 1))
        Q8.DsaDecodeConcatQuant().match(_decode_cat(), ctx)
        off = Q8.DsaDecodeConcatQuant().match(_decode_quant(x, out), ctx)
        assert isinstance(off, Unsupported) and off.reason.startswith("static fp8 quantisation is not of the decode rows' concatenated")
    for launch in (_share(rows=2), _decode(rows=2)):
        pattern = D.DsaIndexShare() if launch.is_triton else T.DsaTrtllmSparseMla()
        assert isinstance(pattern.match(launch, _two((7,), (0, 1))), Unsupported), "neither the step's rows nor its decode rows"


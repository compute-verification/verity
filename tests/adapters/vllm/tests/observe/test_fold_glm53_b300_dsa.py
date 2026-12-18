"""GLM-5.3's DSA launches on the B300's FP8 cache (`--kv-cache-dtype fp8`), folded as vLLM d9105ea80 issues them on cc 10.3:

* the fused norm/RoPE launch under ``MLA_CACHE_FP8`` is the q norm, one `DsaLatentRowFp8_v1` a token into a fold-private bf16 row
  copied to kv_out and kpe_out and into the token's e4m3 cache slot, and the index-K row; its kv and k_pe must be one row's adjacent
  words and its strides the cache's;
* `fused_q_cutedsl`, recorded at its Python entry, is one `DsaMqaQCuteDsl_v1` and, on an indexer layer, one `DsaIndexerQCuteDsl_v1` a
  token, and names the index-Q views the logits read;
* the decode top-k `persistent_topk` is one `DsaTopKShortRow_v1` a row;
* FlashInfer's trtllm-gen decode, recorded at its Python entry, is one `SparseMlaE4m3Trtllm_v1` a row over the request's latent
  rows at the launch's CTA bound and scales, held to its layer's latent cache and page table and to the target's registered kernel.
"""
from __future__ import annotations

import dataclasses

import pytest

from tests.observe.test_fold_glm53_dsa_launches import (
    CS,
    LAYER,
    TOPK_ALLOC,
    TWO,
    _ctx,
    _node,
    _norm,
    _share,
    view,
)
from verity_vllm.definitions.registry.dsa_topk_mask import butterfly_switches
from verity_vllm.definitions.registry.sparse_mla_trtllm import ctas_kv
from verity_vllm.observe.fold.patterns import dsa as D
from verity_vllm.observe.fold.patterns import dsa_trtllm as T
from verity_vllm.observe.fold.resolver import (
    Compute,
    Const,
    Gather,
    GatherMany,
    Group,
    PerRow,
    Pieces,
    Shared,
    Transparent,
    Unsupported,
    spec_label,
)

B300 = {"gpu": {"name": "NVIDIA B300 SXM6 AC", "compute_capability": [10, 3], "multi_processor_count": 148},
        "target": {"compute_capability": [10, 3], "num_sms": 148, "batch_invariant": False}}
CACHE = view(77, (2, 64, 576), "float8_e4m3fn")
ROWS = view(77, (128, 576), "float8_e4m3fn")


def _b300(requests=TWO, slots=(5, 70)):
    ctx = _ctx(requests, slots=slots)
    ctx.header = dataclasses.replace(ctx.header, profile=B300)
    return ctx


K_SCALE = view(92, (), "float32")


def _fp8_norm(rows=2, **args):
    bound = {"kv_ptr": view(73, (rows, 512), "bfloat16", strides=(576, 1)),
             "kpe_ptr": view(73, (rows, 64), "bfloat16", offset=512, strides=(576, 1)),
             "kv_out_ptr": view(90, (rows, 512), "bfloat16"), "kpe_out_ptr": view(91, (rows, 64), "bfloat16"),
             "mla_cache_ptr": CACHE, "mla_cache_block_stride": 64 * 576, "mla_cache_entry_stride": 576,
             "mla_cache_scale_ptr": K_SCALE, **args}
    return _norm(rows=rows, consts={"MLA_CACHE_FP8": True}, **bound)


def test_the_fp8_caches_norm_rope_is_the_q_norm_one_e4m3_latent_row_a_token_its_bf16_copies_and_the_index_k_row():
    ctx = _b300()
    r = D.DsaNormRope().match(_fp8_norm(), ctx)
    assert isinstance(r, Group), r
    q_norm, latent, kv_out, kpe_out, index_k = r.parts
    assert [spec_label(p.spec) for p in (q_norm, latent, index_k)] == [
        "DsaRMSNorm_v1{N=2048,EPS=1e-06}", "DsaLatentRowFp8_v1{KVL=512,R=64,EPS=1e-05}",
        "DsaIndexerKRow_v1{D=128,ROPE=64,EPS=0.0001}"]
    assert isinstance(latent, Compute) and latent.operands == (
        PerRow(view(73, (2, 576), "bfloat16", strides=(576, 1))), Shared(view(74, (512,), "bfloat16")), Gather(CS, (5, 9)),
        Shared(K_SCALE)), "the cache scale is the layer's k_scale as the kernel reads it"
    row = latent.outputs[0].view
    assert latent.outputs[1] == Gather(ROWS, (5, 70)) and (row.shape, row.dtype) == ((2, 576), "bfloat16")
    assert [(m.effect, m.dst) for m in (kv_out, kpe_out)] == [("move", PerRow(view(90, (2, 512), "bfloat16"))),
                                                               ("move", PerRow(view(91, (2, 64), "bfloat16")))]
    assert D._state(ctx)["modules"][LAYER]["latent"] == ROWS


@pytest.mark.parametrize("kw,reason", [
    ({"kpe_ptr": view(75, (2, 64), "bfloat16")}, "kv and k_pe are not adjacent words of one row"),
    ({"mla_cache_entry_stride": 656}, "fp8 cache block and entry strides are not the cache's"),
    ({"kv_out_ptr": None}, "fp8 cache norm/RoPE outputs or k_scale are not bound"),
    ({"mla_cache_scale_ptr": None}, "fp8 cache norm/RoPE outputs or k_scale are not bound"),
    ({"mla_cache_scale_ptr": view(92, (2,), "float32")}, "fp8 cache k_scale is not one f32"),
    ({"mla_cache_ptr": view(77, (2, 64, 576), "bfloat16")}, "fused norm/RoPE is not bf16 over an e4m3 cache"),
], ids=["kpe-apart", "entry-stride", "kv-out", "k-scale", "k-scale-shape", "bf16-cache"])
def test_an_fp8_caches_norm_rope_off_its_row_or_cache_is_refused(kw, reason):
    off = D.DsaNormRope().match(_fp8_norm(**kw), _b300())
    assert isinstance(off, Unsupported) and off.reason == reason


def _cute_q(rows=2, indexer=True, **args):
    kw = {"positions": view(63, (rows,), "int64"), "q_pe": view(60, (rows, 8, 64), "bfloat16", strides=(2048, 256, 1)),
          "rope_cache": CS, "ql_nope": view(61, (rows, 8, 512), "bfloat16", strides=(512, rows * 512, 1)),
          "q_scale": view(62, (1,)), "mqa_output": view(64, (rows, 8, 576), "float8_e4m3fn"),
          "idx_q": view(65, (rows, 32, 128), "bfloat16"), "idx_rope_cache": CS, "idx_weights": view(66, (rows, 32), "bfloat16"),
          "idx_weights_softmax_scale": 128 ** -0.5, "idx_weights_head_scale": 32 ** -0.5,
          "idx_q_fp8": view(67, (rows, 32, 128), "float8_e4m3fn"), "idx_weights_out": view(68, (rows, 32)),
          "has_indexer": indexer, "index_rope_interleave": True, **args}
    return _node(33, T.CUTE_Q_OP, "", [], outs=None, kwargs=kw)


def test_the_cute_dsl_fused_q_is_the_mqa_query_and_the_index_query_a_token_and_names_the_index_q_views():
    ctx = _b300()
    r = T.DsaQCuteDsl().match(_cute_q(), ctx)
    assert isinstance(r, Group) and r.pattern == "dsa.fused_q_cutedsl"
    mqa, idx = r.parts
    assert spec_label(mqa.spec) == "DsaMqaQCuteDsl_v1{NH=8,NOPE=512,R=64,SCALE=1.0}" and mqa.rows == 2
    assert mqa.operands == (PerRow(view(61, (2, 8, 512), "bfloat16", strides=(512, 1024, 1))),
                            PerRow(view(60, (2, 8, 64), "bfloat16", strides=(2048, 256, 1))), Gather(CS, (5, 9)))
    assert mqa.outputs == (PerRow(view(64, (2, 8, 576), "float8_e4m3fn")),) and mqa.consumed == (33,)
    assert spec_label(idx.spec) == "DsaIndexerQCuteDsl_v1{H=32,D=128,ROPE=64}"
    assert idx.outputs == (PerRow(view(67, (2, 32, 128), "float8_e4m3fn")), PerRow(view(68, (2, 32))))
    ms = D._state(ctx)["modules"][LAYER]
    assert (ms["index_q"], ms["index_weights"], ms["mqa_after"], ms["mqa_q"]) == (
        view(67, (2, 32, 128), "float8_e4m3fn"), view(68, (2, 32)), 33, view(64, (2, 8, 576), "float8_e4m3fn"))
    share = T.DsaQCuteDsl().match(_cute_q(indexer=False), _b300())
    assert isinstance(share, Group) and len(share.parts) == 1


def test_a_launch_at_a_graphs_size_states_the_steps_rows_of_the_norm_rope_and_of_both_queries():
    ctx = _b300()
    ctx.start = dataclasses.replace(ctx.start, num_tokens_padded=4)
    norm = D.DsaNormRope().match(_fp8_norm(rows=4), ctx)
    assert isinstance(norm, Group) and {p.rows for p in norm.parts if isinstance(p, Compute)} == {2}
    r = T.DsaQCuteDsl().match(_cute_q(rows=4), ctx)
    assert isinstance(r, Group) and [p.rows for p in r.parts] == [2, 2]
    mqa, idx = r.parts
    assert mqa.operands[2] == Gather(CS, (5, 9)) and mqa.outputs == (PerRow(view(64, (2, 8, 576), "float8_e4m3fn")),)
    assert idx.outputs == (PerRow(view(67, (2, 32, 128), "float8_e4m3fn")), PerRow(view(68, (2, 32))))
    assert D._state(ctx)["modules"][LAYER]["index_q"] == view(67, (2, 32, 128), "float8_e4m3fn")
    off = T.DsaQCuteDsl().match(_cute_q(rows=3), ctx)
    assert isinstance(off, Unsupported), "three rows are neither the step's two nor its graph's four"


@pytest.mark.parametrize("kw,reason", [
    ({"mqa_output": view(64, (2, 8, 576), "bfloat16")}, "CuTe DSL fused-q views differ"),
    ({"index_rope_interleave": False}, "CuTe DSL fused-q views differ"),
    ({"idx_weights_out": view(68, (2, 32), "bfloat16")}, "CuTe DSL index-Q views differ"),
    ({"idx_weights_head_scale": 0.25}, "index-Q scales differ"),
], ids=["mqa-dtype", "interleave", "weights-dtype", "head-scale"])
def test_a_cute_dsl_fused_q_off_glm53s_views_or_scales_is_refused(kw, reason):
    off = T.DsaQCuteDsl().match(_cute_q(**kw), _b300())
    assert isinstance(off, Unsupported) and off.reason.startswith(reason)


def test_the_persistent_decode_top_k_is_one_short_row_a_row():
    ctx = _b300([("a", [19])], slots=(19,))
    node = _node(7, "_C.persistent_topk.default", "_C::persistent_topk(Tensor a, Tensor b, Tensor(a!) c, Tensor d, int e, int f) -> ()",
                 [view(30, (1, 32), strides=(512, 1)), view(3, (1,), "int32"), view(TOPK_ALLOC, (1, 2048), "int32"),
                  view(4, (1048576,), "uint8"), 2048, 32])
    r = D.DsaTopK().match(node, ctx)
    assert isinstance(r, Group) and [(spec_label(p.spec), p.kernels, p.attribution) for p in r.parts] == [
        ("DsaTopKShortRow_v1{TOPK=2048}", ("persistent_topk",), (("a", 19),))]


def _decode(rows=2, q_dtype="float8_e4m3fn", **kw):
    args = {"query": view(64, (rows, 1, 8, 576), q_dtype, strides=(4608, 4608, 576, 1)),
            "kv_cache": view(77, (2, 1, 64, 576), q_dtype, strides=(64 * 576, 64 * 576, 576, 1)),
            "workspace_buffer": view(69, (1 << 20,), "uint8"), "qk_nope_head_dim": 192, "kv_lora_rank": 512, "qk_rope_head_dim": 64,
            "block_tables": view(52, (rows, 1, 2048), "int32", strides=(2048, 2048, 1)), "seq_lens": view(53, (rows,), "int32"),
            "max_seq_len": 2048, "sparse_mla_top_k": 2048, "out": None, "bmm1_scale": 0.0625, "bmm2_scale": 1.0, **T.TRTLLM_PINS, **kw}
    return _node(45, T.TRTLLM_MLA_OP, "", [], outs=view(80, (rows, 1, 8, 512), "bfloat16"), kwargs=args)


def _before_its_decode():
    ctx = _b300()
    assert isinstance(D.DsaNormRope().match(_fp8_norm(), ctx), Group)
    assert isinstance(D.DsaIndexShare().match(_share(), ctx), Transparent)
    return ctx


def test_the_trtllm_decode_is_one_e4m3_sparse_mla_a_row_over_its_requests_latent_rows_at_the_launchs_ctas_and_scales():
    r = T.DsaTrtllmSparseMla().match(_decode(), _before_its_decode())
    assert isinstance(r, Group) and r.pattern == "dsa.trtllm_sparse_mla"
    ns = ctas_kv(2)
    assert [spec_label(p.spec) for p in r.parts] == [
        f"SparseMlaE4m3Trtllm_v1{{T={n},NS={ns},NH=8,DR=64,DV=512,BN=128,DOT=BlackwellE4m3QmmaDot32_v1,SCALE=0.0625,OSCALE=1.0}}"
        for n in (6, 10)]
    for i, (part, slots) in enumerate(zip(r.parts, [tuple(range(6)), tuple(range(64, 74))])):
        assert part.operands == (PerRow(view(64, (1, 8, 512), "float8_e4m3fn", offset=i * 4608, strides=(4608, 576, 1))),
                                 PerRow(view(64, (1, 8, 64), "float8_e4m3fn", offset=i * 4608 + 512, strides=(4608, 576, 1))),
                                 GatherMany(ROWS, (slots,)))
        assert part.outputs == (PerRow(view(80, (1, 8, 512), "bfloat16", offset=i * 4096, strides=(4096, 512, 1))),)
        assert part.consumed == ((45,) if i == 0 else ())


def test_a_trtllm_decode_row_past_topk_reads_the_rows_the_concentrator_lists_at_the_steps_settings_for_it():
    """A row of 2,101 keys: its 2,048 selected latent rows are the concentrator's outputs at the settings the step's top-k kept for
    the row (its size class 4,096 keys), over its history and the class's zero rows, in fold-private rows of the cache's bytes."""
    ctx = _b300([("a", [2100])], slots=(2100,))
    args = {"kv_cache": view(77, (33, 1, 64, 576), "float8_e4m3fn", strides=(64 * 576, 64 * 576, 576, 1))}
    assert isinstance(D.DsaIndexShare().match(_share(rows=1), ctx), Transparent)
    off = T.DsaTrtllmSparseMla().match(_decode(rows=1, **args), ctx)
    assert isinstance(off, Unsupported) and off.reason.startswith("trtllm-gen MLA row past TOPK keys has no canonical selection")
    sw = view(-58, (1, butterfly_switches(4096, 2048)), "bool")
    D._state(ctx)["long_rows"] = {0: (4096, sw)}
    r = T.DsaTrtllmSparseMla().match(_decode(rows=1, **args), ctx)
    assert isinstance(r, Group) and len(r.parts) == 2
    rows, mla = r.parts
    kept = view(-(8 * 45) - 1, (1, 2048 * 576), "float8_e4m3fn")
    assert (spec_label(rows.spec), rows.consumed, rows.attribution) == (
        "DsaButterflyRowsPad_v1{T=2101,N=4096,K=2048,W=576,E=8}", (45,), (("a", 2100),))
    assert rows.operands == (PerRow(sw), GatherMany(view(77, (33 * 64, 576), "float8_e4m3fn"), (tuple(range(2101)),)),
                             Pieces(((Const(8, 0, "pad", shared=True, count=1995 * 576),),)))
    assert rows.outputs == (PerRow(kept),)
    assert spec_label(mla.spec).startswith(f"SparseMlaE4m3Trtllm_v1{{T=2048,NS={ctas_kv(1)},")
    assert (mla.operands[2], mla.consumed) == (PerRow(kept), ())
    # a row whose keys are its class's whole reads no pad
    whole = T.long_row_rows((4096, sw), 4096, GatherMany(ROWS, (tuple(range(4096)),)), kept, ())
    assert spec_label(whole.spec) == "DsaButterflyRows_v1{N=4096,K=2048,W=576,E=8}" and len(whole.operands) == 2


@pytest.mark.parametrize("kw,reason", [
    ({"return_lse": True}, "trtllm-gen MLA arguments differ from GLM-5.3's sparse decode"),
    ({"bmm1_scale": view(70, (1,))}, "trtllm-gen MLA scales are not static floats"),
    ({"block_tables": view(53, (2, 1, 2048), "int32", strides=(2048, 2048, 1))}, "trtllm-gen MLA page table is not the conversion's output"),
    ({"kv_cache": view(88, (2, 1, 64, 576), "float8_e4m3fn", strides=(64 * 576, 64 * 576, 576, 1))},
     "trtllm-gen MLA does not read the latent cache fused_norm_rope wrote"),
    ({"q_dtype": "bfloat16"}, "trtllm-gen MLA does not read the latent cache fused_norm_rope wrote"),
], ids=["lse", "scale", "page-table", "latent", "bf16-over-the-fp8-cache"])
def test_a_trtllm_decode_off_its_pins_or_its_layers_caches_is_refused(kw, reason):
    off = T.DsaTrtllmSparseMla().match(_decode(**kw), _before_its_decode())
    assert isinstance(off, Unsupported) and off.reason == reason


def test_a_trtllm_decode_on_a_target_that_registers_no_trtllm_kernel_is_refused_by_name():
    ctx = _before_its_decode()
    ctx.header = dataclasses.replace(ctx.header, profile={"gpu": {"compute_capability": "9.0", "multi_processor_count": 132}})
    off = T.DsaTrtllmSparseMla().match(_decode(), ctx)
    assert isinstance(off, Unsupported) and "attention.sparse_mla fp8_kv" in off.reason

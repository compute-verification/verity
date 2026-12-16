"""GLM-5.3's served-default kernels on cc 9.0, folded as the Build binds them:

* FlashInfer's fused all-reduce + residual + RMSNorm is one collective Compute (`AllReduceRmsNormMnnvl_v1`), its new residual written
  back into the partial's buffer; another pattern code, quantisation or world is refused;
* vLLM's CUDA rms_norm / fused_add_rms_norm off batch invariance fold to `RMSNormCudaVector8_v1` / `RMSNormFusedCudaVector8_v3`;
* an unbiased bf16 `aten.linear` folds to cuBLAS's captured route, and a shape without one is refused;
* MLA's absorb `bmm` folds to `BatchedGemmWord_v1` per token over permuted views, the `out=` variant included, named by the Root
  (W_UK_T or W_UV of kv_b's one allocation) its weight view lies in;
* none of them claims another op.
"""
from __future__ import annotations

import dataclasses

import pytest

from verity_vllm.observe.events import (
    DispatchEnter,
    DispatchExit,
    Root,
    RunHeader,
    StepStart,
    ViewDesc,
)
from verity_vllm.observe.fold.patterns.collectives import TpFusedAllReduceRmsNorm
from verity_vllm.observe.fold.patterns.cublas import CublasLinear, MlaAbsorbBmm
from verity_vllm.observe.fold.patterns.norms import CudaFusedAddRmsNorm, CudaRmsNorm
from verity_vllm.observe.fold.patterns.target import target_of_header
from verity_vllm.observe.fold.profiles import profile_for_case
from verity_vllm.observe.fold.resolver import (
    Collective,
    Compute,
    PerRow,
    Shared,
    StepContext,
    Unsupported,
    spec_label,
)
from verity_vllm.observe.fold.tree import build_trees

CUDA, H = "cuda:0", 6144
#: the served GLM-5.3 engine's declared target: cc 9.0, off batch invariance (vLLM's default kernels)
H200 = dataclasses.replace(target_of_header(None)[0], compute_capability=(9, 0), num_sms=132, batch_invariant=False)


def view(alloc, shape, dtype="bfloat16", strides=None, offset=0):
    if strides is None:
        out, acc = [], 1
        for s in reversed(shape):
            out.append(acc)
            acc *= s
        strides = tuple(reversed(out))
    return ViewDesc(alloc, offset, tuple(shape), tuple(strides), dtype, CUDA)


def _ctx(M, roots=()):
    p = profile_for_case("QWEN3_4B_FP8")
    hdr = RunHeader("verity-capture/log/v1", "2026-10-15T00:00:00Z", "pid",
                    {"gpu": {"name": "NVIDIA H200", "compute_capability": [9, 0], "multi_processor_count": 132,
                             "tuned_gemm_arch_family": "hopper"}, "backends": {}, "target": H200.to_json()},
                    {"repo": "zai-org/GLM-5.3", "config": {}}, {"requests": []})
    rows = [("r0", i) for i in range(M)]
    start = StepStart(0, rows, list(range(M)), list(range(M)), {"r0": M}, {"r0": 0}, {"r0": [0]}, 16, list(range(M)), [("r0", M - 1)],
                      [M - 1], 1, M, M)
    rmap: dict[int, list[Root]] = {}
    for r in roots:
        rmap.setdefault(r.view.alloc, []).append(r)
    return StepContext(hdr, start, None, [], rmap, p.config, p)


def _node(op, schema, args, kwargs=None, outs=None, module="model.layers.0"):
    ev = [DispatchEnter(1, None, 0, "forward", op, schema, list(args), kwargs or {}, 7, module), DispatchExit(1, outs)]
    return build_trees(ev)[0][0]


FAR_SCHEMA = ("vllm::flashinfer_trtllm_fused_allreduce_norm(Tensor(a0!) allreduce_in, Tensor(a1!) residual, Tensor rms_gamma, float rms_eps, "
              "SymInt world_size, bool launch_with_pdl, bool fp32_acc, SymInt max_token_num, SymInt pattern_code, Tensor(a9!)? norm_out=None, "
              "Tensor(a10!)? quant_out=None, Tensor(a11!)? scale_out=None, Tensor? scale_factor=None, float weight_bias=0.) -> ()")


def _far(M=1, world=8, code=1, fp32=True):
    return _node("vllm.flashinfer_trtllm_fused_allreduce_norm.default", FAR_SCHEMA,
                 [view(5623, (M, H)), view(5594, (M, H)), view(23, (H,)), 1e-05, world, True, fp32, 42, code, view(5624, (M, H))])


def test_the_fused_allreduce_norm_is_one_collective_compute_writing_the_residual_in_place():
    r = TpFusedAllReduceRmsNorm(world=8).match(_far(), _ctx(1))
    assert isinstance(r, Compute), r
    assert spec_label(r.spec) == "AllReduceRmsNormMnnvl_v1{WORLD=8,N=6144,SHOT=1,CLUSTER=8,EPS=1e-05,FMA=True}" and r.rows == 1
    coll, res, w = r.operands
    assert isinstance(coll, Collective) and coll.kind == "fused_allreduce_rms_norm" and coll.site == "model.layers.0" and coll.own.alloc == 5623
    assert isinstance(res, PerRow) and res.view.alloc == 5594 and isinstance(w, Shared) and w.view.alloc == 23
    assert [o.view.alloc for o in r.outputs] == [5624, 5623]


def test_the_norms_name_their_weight_root_so_the_match_maps_each_layer_apart():
    gamma = Root(view(23, (H,)), "weight", "model.layers.3.post_attention_layernorm.weight")
    r = TpFusedAllReduceRmsNorm(world=8).match(_far(), _ctx(1, roots=(gamma,)))
    assert isinstance(r, Compute) and r.roots == (None, None, gamma.name)
    fa = _node("_C.fused_add_rms_norm.default",
               "_C::fused_add_rms_norm(Tensor($0! -> ) input, Tensor($1! -> ) residual, Tensor? weight, float epsilon) -> ()",
               [view(2315, (256, H)), view(2284, (256, H)), view(23, (H,)), 1e-05], module="")
    r = CudaFusedAddRmsNorm().match(fa, _ctx(256, roots=(gamma,)))
    assert isinstance(r, Compute) and r.hint == gamma.name


@pytest.mark.parametrize("kw", [{"world": 4}, {"code": 2}, {"fp32": False}])
def test_another_fused_allreduce_norm_configuration_is_refused(kw):
    assert isinstance(TpFusedAllReduceRmsNorm(world=8).match(_far(**kw), _ctx(1)), Unsupported)


@pytest.mark.parametrize("world", [2, 4])
def test_the_fused_allreduce_norm_binds_at_the_profiles_world_where_a_capture_ran_there_and_is_refused_where_none_did(world, monkeypatch):
    """The route's shot and cluster are trtllm's dispatch at the world, so an entry captured at eight ranks binds no call at two or four."""
    from verity_vllm.definitions.registry import tp_allreduce as T
    from verity_vllm.observe.fold.profiles.generic import _tp_rank_patterns

    (pattern,) = [p for p in _tp_rank_patterns([TpFusedAllReduceRmsNorm()], {"vocab_size": 8}, world) if isinstance(p, TpFusedAllReduceRmsNorm)]
    assert pattern.world == world
    r = pattern.match(_far(world=world), _ctx(1))
    assert isinstance(r, Unsupported) and "a world needs a capture of its own" in r.reason
    eight = [c for c in T.CAPTURED if c.route == "fused" and c.world == 8]
    monkeypatch.setattr(T, "CAPTURED", tuple(c._replace(world=world) for c in eight), raising=False)
    r = pattern.match(_far(world=world), _ctx(1))
    assert isinstance(r, Compute) and spec_label(r.spec).startswith(f"AllReduceRmsNormMnnvl_v1{{WORLD={world},N=6144,SHOT=")
    assert isinstance(TpFusedAllReduceRmsNorm(world=8).match(_far(), _ctx(1)), Unsupported)


def test_the_cuda_rms_norms_fold_to_the_vector8_definitions():
    rn = _node("_C.rms_norm.default", "_C::rms_norm(Tensor($0! -> ) result, Tensor input, Tensor? weight, float epsilon) -> ()",
               [view(2285, (256, H)), view(2284, (256, H)), view(22, (H,)), 1e-05], module="model.layers.0.input_layernorm")
    r = CudaRmsNorm().match(rn, _ctx(256))
    assert isinstance(r, Compute) and spec_label(r.spec).startswith("RMSNormCudaVector8_v1{N=6144,EPS=1e-05,BLOCK=")
    assert [o.view.alloc for o in r.operands] == [2284, 22] and [o.view.alloc for o in r.outputs] == [2285]
    fa = _node("_C.fused_add_rms_norm.default",
               "_C::fused_add_rms_norm(Tensor($0! -> ) input, Tensor($1! -> ) residual, Tensor? weight, float epsilon) -> ()",
               [view(2315, (256, H)), view(2284, (256, H)), view(23, (H,)), 1e-05], module="model.layers.0.post_attention_layernorm")
    r = CudaFusedAddRmsNorm().match(fa, _ctx(256))
    assert isinstance(r, Compute) and spec_label(r.spec).startswith("RMSNormFusedCudaVector8_v3{N=6144,EPS=1e-05,BLOCK=")
    assert [o.view.alloc for o in r.outputs] == [2315, 2284]
    assert CudaRmsNorm().match(fa, _ctx(256)) is None and CudaFusedAddRmsNorm().match(rn, _ctx(256)) is None


LIN_SCHEMA = "aten::linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor"
WK = Root(view(7, (160, H)), "weight", "model.layers.0.self_attn.indexer.wk_weights_proj.weight")


def test_an_unbiased_linear_folds_to_its_captured_cublas_route():
    node = _node("aten.linear.default", LIN_SCHEMA, [view(2285, (1, H)), view(7, (160, H))], outs=view(2288, (1, 160)),
                 module="model.layers.0.self_attn.indexer.wk_weights_proj")
    r = CublasLinear().match(node, _ctx(1, [WK]))
    assert isinstance(r, Compute) and spec_label(r.spec).startswith("CublasSplitKGemm_v1{K=6144,N=160,SPLIT_K=4,")
    assert [type(o).__name__ for o in r.operands] == ["PerRow", "Shared"] and r.outputs[0].view.alloc == 2288


def test_a_linear_without_a_captured_route_or_weight_root_is_refused():
    odd = _node("aten.linear.default", LIN_SCHEMA, [view(2285, (1, 128)), view(9, (96, 128))], outs=view(2288, (1, 96)))
    assert isinstance(CublasLinear().match(odd, _ctx(1, [Root(view(9, (96, 128)), "weight", "w")])), Unsupported)
    node = _node("aten.linear.default", LIN_SCHEMA, [view(2285, (1, H)), view(7, (160, H))], outs=view(2288, (1, 160)))
    assert isinstance(CublasLinear().match(node, _ctx(1)), Unsupported)


def test_a_linear_on_a_record_device_with_no_route_pin_is_refused_naming_the_pin():
    node = _node("aten.linear.default", LIN_SCHEMA, [view(2285, (1, H)), view(7, (160, H))], outs=view(2288, (1, 160)))
    ctx = _ctx(1, [WK])
    ctx.header = dataclasses.replace(ctx.header, profile={**ctx.header.profile, "gpu": {**ctx.header.profile["gpu"], "name": "NVIDIA H100"}})
    off = CublasLinear().match(node, ctx)
    assert isinstance(off, Unsupported) and off.reason.startswith("no cuBLAS route pin of the record's device") and "NVIDIA_H100" in off.reason


def test_a_linear_under_a_header_with_no_device_document_reads_the_pin_of_its_declared_cards_device():
    """A replayed block's recording is folded under a header that declares the target's card and holds no device document: the
    route is the pin of the device that card reports, whatever card the fold itself runs on."""
    from verity_vllm.observe.fold.patterns.target import record_device

    V = 154880
    head = Root(view(11, (V, H)), "weight", "lm_head.weight")
    node = _node("aten.linear.default", LIN_SCHEMA, [view(2285, (6, H)), head.view], outs=view(2288, (6, V)), module="lm_head")
    ctx = _ctx(6, [head])
    b300 = dataclasses.replace(H200, card="b300-sxm-270gb", compute_capability=None, num_sms=None)
    ctx.header = dataclasses.replace(ctx.header, profile={"backends": {}, "target": b300.to_json()})
    assert record_device(ctx) == "NVIDIA B300 SXM6 AC"
    r = CublasLinear().match(node, ctx)
    assert isinstance(r, Compute) and f"K={H},N={V}" in spec_label(r.spec)
    ctx.header = dataclasses.replace(ctx.header, profile={"backends": {}})
    assert record_device(ctx) is None


BMM_SCHEMA = "aten::bmm(Tensor self, Tensor mat2) -> Tensor"
BMM_OUT_SCHEMA = "aten::bmm.out(Tensor self, Tensor mat2, *, Tensor(a!) out) -> Tensor(a!)"
W_UK_T = Root(view(2, (8, 192, 512), strides=(448, 1, 3584)), "weight", "model.layers.0.self_attn.W_UK_T")


@pytest.mark.parametrize("M", [1, 256])
def test_the_mla_absorb_bmm_folds_per_token_over_permuted_views(M):
    x = view(5604, (8, M, 192), strides=(256, 2048, 1))
    node = _node("aten.bmm.default", BMM_SCHEMA, [x, W_UK_T.view], outs=view(5605, (8, M, 512)), module="model.layers.0.self_attn")
    r = MlaAbsorbBmm().match(node, _ctx(M, [W_UK_T]))
    assert isinstance(r, Compute) and r.rows == M
    assert spec_label(r.spec).startswith("BatchedGemm_v1{B=8,K=192,N=512,")
    xv, wv, ov = r.operands[0].view, r.operands[1].view, r.outputs[0].view
    assert (xv.shape, xv.strides) == ((M, 8, 192), (2048, 256, 1))
    assert (wv.shape, wv.strides) == ((8, 512, 192), (448, 3584, 1))
    assert ov.shape == (M, 8, 512)


def test_the_bmm_out_variant_writes_its_out_view():
    w_uv = Root(view(2, (8, 512, 256), strides=(448, 3584, 1), offset=192), "weight", "model.layers.0.self_attn.W_UV")
    node = _node("aten.bmm.out", BMM_OUT_SCHEMA, [view(5618, (8, 1, 512), strides=(512, 4096, 1)), w_uv.view],
                 kwargs={"out": view(5599, (8, 1, 256), strides=(256, 2048, 1))}, module="model.layers.0.self_attn")
    r = MlaAbsorbBmm().match(node, _ctx(1, [w_uv]))
    assert isinstance(r, Compute) and r.outputs[0].view.alloc == 5599 and r.outputs[0].view.shape == (1, 8, 256)


def test_each_absorb_bmm_is_named_by_the_root_its_weight_view_lies_in():
    """W_UK_T and W_UV are two Roots of kv_b's one allocation: each absorb is hinted by the one its view lies in (the allocation's first
    Root named both, so the Match's weight map spanned W_UV's reads under W_UK_T)."""
    w_uv = Root(view(2, (8, 512, 256), strides=(448, 3584, 1), offset=192), "weight", "model.layers.0.self_attn.W_UV")
    roots = [W_UK_T, w_uv]
    uv = _node("aten.bmm.out", BMM_OUT_SCHEMA, [view(5618, (8, 1, 64), strides=(64, 2048, 1)),
                                                view(2, (8, 64, 256), strides=(448, 3584, 1), offset=192 + 3584)],
               kwargs={"out": view(5599, (8, 1, 256), strides=(256, 2048, 1))}, module="")
    uk = _node("aten.bmm.default", BMM_SCHEMA, [view(5604, (8, 1, 192), strides=(256, 2048, 1)), W_UK_T.view], outs=view(5605, (8, 1, 512)))
    assert MlaAbsorbBmm().match(uv, _ctx(1, roots)).hint.rpartition("/")[2] == w_uv.name
    assert MlaAbsorbBmm().match(uk, _ctx(1, roots)).hint.rpartition("/")[2] == W_UK_T.name
    straddling = _node("aten.bmm.default", BMM_SCHEMA, [view(5604, (8, 1, 300), strides=(256, 2048, 1)),
                                                        view(2, (8, 300, 512), strides=(448, 1, 3584))], outs=view(5605, (8, 1, 512)))
    assert isinstance(MlaAbsorbBmm().match(straddling, _ctx(1, roots)), Unsupported)


def test_a_bmm_whose_weight_is_no_parameter_view_is_refused():
    node = _node("aten.bmm.default", BMM_SCHEMA, [view(5604, (8, 1, 192), strides=(256, 2048, 1)), W_UK_T.view],
                 outs=view(5605, (8, 1, 512)))
    assert isinstance(MlaAbsorbBmm().match(node, _ctx(1)), Unsupported)


def test_a_transposed_weight_root_writes_one_run_per_inner_row_with_its_leaves_unchanged():
    """`memory.address_ordered`: W_UK_T's (448, 1, 3584)-strided view as 4,096 address runs, not one per element."""
    from verity.circuits.refs import Affine

    from verity_vllm.observe.fold.memory import address_ordered
    from verity_vllm.observe.fold.views import element_runs

    v = W_UK_T.view
    r = Affine("p", 0, 1000, 8 * 192 * 512)
    pv, pr = address_ordered(v, r)
    assert len(element_runs(pv)) == 8 * 512 and len(element_runs(v)) == 8 * 192 * 512
    for b, k, n in ((0, 0, 0), (7, 191, 511), (3, 17, 300)):
        assert pv.offset + n * pv.strides[0] + b * pv.strides[1] + k * pv.strides[2] == b * 448 + k + n * 3584
        assert pr[n * 8 * 192 + b * 192 + k] == r[b * 192 * 512 + k * 512 + n]
    contiguous, refs = view(7, (160, H)), Affine("p", 0, 0, 160 * H)
    assert address_ordered(contiguous, refs) == (contiguous, refs)


def test_a_permuted_weight_root_answers_its_transposed_reads_from_its_own_map():
    """`MemoryModel.write_root`: W_UK_T and W_UV interleave in one allocation; a read of `W_UV^T` (one element run per element) or of
    W_UK_T comes from the root's address -> leaf map, equal leaf for leaf to the interval scan, until a write over it."""
    from verity.circuits.refs import Affine, runs

    from verity_vllm.observe.fold.memory import MemoryModel

    def slow(m, v):
        a = m._allocs[v.alloc]
        keep, a.root_maps = a.root_maps, []
        try:
            return runs(m.read(v))
        finally:
            a.root_maps = keep

    w_uv = view(2, (8, 512, 256), strides=(448, 3584, 1), offset=192)
    m = MemoryModel()
    m.write_root(W_UK_T.view, Affine("p", 3, 0, 8 * 192 * 512))
    m.write_root(w_uv, Affine("p", 4, 0, 8 * 512 * 256))
    assert len(m._allocs[2].root_maps) == 2
    w_uv_t = view(2, (8, 256, 512), strides=(448, 1, 3584), offset=192)
    uk, uv_t = m.read(W_UK_T.view), m.read(w_uv_t)
    for h, k, n in ((0, 0, 0), (7, 191, 511), (3, 17, 300)):
        assert uk[(h * 192 + k) * 512 + n] == ("p", 3, (h * 192 + k) * 512 + n)
    for h, r, c in ((0, 0, 0), (7, 255, 511), (5, 100, 33)):
        assert uv_t[(h * 256 + r) * 512 + c] == ("p", 4, (h * 512 + c) * 256 + r)
    boxes = [view(2, (2, 16, 24), strides=(448, 1, 3584), offset=192 + 5 * 448 + 7 * 3584),
             view(2, (8, 24, 4), strides=(448, 3584, 1)), view(2, (4, 100, 7), strides=(448, 1, 3584), offset=448 + 3 + 3584 * 9)]
    for v in boxes:
        before = m.stats().extra["fast_reads"]
        assert runs(m.read(v)) == slow(m, v)
        assert m.stats().extra["fast_reads"] == before + 1
    straddling = view(2, (8, 300, 512), strides=(448, 1, 3584))       # W_UK_T's 192 columns and 108 of W_UV's
    assert m._root_map_read(m._allocs[2], straddling) is None
    m.write(view(2, (4,), offset=192 + 5 * 448 + 7 * 3584), Affine("n", 9, 0, 4))
    assert len(m._allocs[2].root_maps) == 0
    assert runs(m.read(boxes[0])) == slow(m, boxes[0])
    assert m.read(boxes[0])[0] == ("n", 9, 0)


AR_SCHEMA = "vllm::all_reduce(Tensor tensor, str group_name) -> Tensor"
DEFAULTS = {"custom_all_reduce": True, "symmetric_memory": True, "flashinfer": True}


def _ar(M, N=H):
    return _node("vllm.all_reduce.default", AR_SCHEMA, [view(5630, (M, N)), "tp:0"], outs=view(5631, (M, N)), module="model.layers.0.mlp")


def _ar_ctx(M, notes=None, flags=None):
    ctx = _ctx(M)
    profile = {**ctx.header.profile, **({"engine_flags": flags} if flags is not None else {})}
    return dataclasses.replace(ctx, header=dataclasses.replace(ctx.header, notes=notes or {}, profile=profile))


def _build_kind(settings, M, N=H, rows=None):
    """The Definition the Build's `AllReduceRule` emits for the same call (`vllm_bindings.collectives._allreduce_kind`), over `rows` of
    the launch's M (one request's)."""
    from types import SimpleNamespace

    from verity_vllm.definitions.registry import tp_allreduce as T
    from verity_vllm.program.frontend.rules.vllm_bindings import collectives as BC
    from verity_vllm.program.frontend.rules.vocab import vocabulary_for

    setting, route = T.served_route(settings, M, N)
    plan = {"captured": T.covered(setting, N, route, M), "M": M, "rows_n": rows or M, "N": N}
    voc = vocabulary_for("profile", "b1-eager-v3")
    return BC._allreduce_kind(SimpleNamespace(kind=lambda role, node, **st: voc.kind(role, **st)), None, plan, 8)


@pytest.mark.parametrize("custom", [True, False], ids=["defaults", "custom-off"])
@pytest.mark.parametrize("M,spec", [(256, "AllReduceMultimem_v1{WORLD=8,SIZE=1572864,"), (1, "AllReduceMnnvl_v1{WORLD=8,N=6144,SHOT=1}")])
def test_a_covered_tp8_all_reduce_is_the_build_s_one_call_over_the_flattened_partial(custom, M, spec):
    """vLLM's route at the capture's settings, as `AllReduceRule` binds it: one Compute over `Array<8, Array<M*N>>`."""
    from verity_vllm.observe.fold.patterns.collectives import TpCollective

    settings = {**DEFAULTS, "custom_all_reduce": custom}
    r = TpCollective(world=8).match(_ar(M), _ar_ctx(M, {"allreduce_settings": settings}))
    assert isinstance(r, Compute), r
    assert spec_label(r.spec).startswith(spec) and r.spec.id == _build_kind(settings, M).id and r.rows == 1
    (coll,), (out,) = r.operands, r.outputs
    assert isinstance(coll, Collective) and coll.flat and coll.own == view(5630, (M, H)) and coll.site == "model.layers.0.mlp"
    assert isinstance(out, PerRow) and out.view == view(5631, (1, M * H)) and len(r.attribution) == M


def test_the_capture_s_settings_are_its_recorded_engine_switches_else_no_route():
    """A header without `allreduce_settings` reads the rank's `disable_custom_all_reduce` and the manifest's engine flags; with neither,
    or on a route no capture covers, the all-reduce stays one `AllReduce_v2` per row."""
    from verity_vllm.observe.fold.patterns.collectives import (
        TpCollective,
        allreduce_settings,
    )

    facts = {"tp2": {"facts": {"parallel_config": {"disable_custom_all_reduce": True}}}}
    assert allreduce_settings(_ar_ctx(1, facts).header) == {"custom_all_reduce": False, "symmetric_memory": True, "flashinfer": True,
                                                            "batch_invariant": False, "nccl_transport": None}
    assert allreduce_settings(_ar_ctx(1, facts, {"VLLM_ALLREDUCE_USE_SYMM_MEM": "0"}).header)["symmetric_memory"] is False
    assert allreduce_settings(_ar_ctx(1).header) is None
    pat = TpCollective(world=8)
    assert pat.match(_ar(256), _ar_ctx(256, facts)).spec.id.startswith("AllReduceMultimem_v1{WORLD=8,SIZE=1572864,")
    for M, ctx, node in ((256, _ar_ctx(256), _ar(256)),                                             # no recorded settings
                         (4, _ar_ctx(4, {"allreduce_settings": DEFAULTS}), _ar(4, 4096)),           # N=4096: no capture covers it
                         (4, _ar_ctx(4, facts, {"VLLM_ALLREDUCE_USE_SYMM_MEM": "0"}), _ar(4))):      # custom off, symmetric memory off
        r = pat.match(node, ctx)
        assert spec_label(r.spec) == f"AllReduce_v2{{WORLD=8,N={node.enter.args[0].shape[1]}}}" and r.rows == M
        assert not r.operands[0].flat


def _requests_ctx(counts, notes=None):
    """A step whose token rows are each request's run of `counts[j]` rows, in request order."""
    ctx = _ar_ctx(sum(counts), notes)
    rows = [(f"r{j}", i) for j, n in enumerate(counts) for i in range(n)]
    return dataclasses.replace(ctx, start=dataclasses.replace(ctx.start, rows=rows))


@pytest.mark.parametrize("counts", [(1, 1), (1, 255), (3, 1, 4)], ids=["decode", "mixed", "three"])
def test_a_multi_request_tp8_all_reduce_is_the_build_s_one_call_per_request(counts):
    """The Build reduces each request's rows as its own flat call on the route the launch's M picks (`route_binding(c, 8, M, N, rows)`):
    the fold states the same calls, each over its request's run of the partial and named as a part of the one call."""
    from verity_vllm.observe.fold.patterns.collectives import TpCollective
    from verity_vllm.observe.fold.resolver import Group

    M = sum(counts)
    r = TpCollective(world=8).match(_ar(M), _requests_ctx(counts, {"allreduce_settings": DEFAULTS}))
    assert isinstance(r, Group) and len(r.parts) == len(counts)
    lo = 0
    for j, (n, p) in enumerate(zip(counts, r.parts)):
        assert p.spec.id == _build_kind(DEFAULTS, M, rows=n).id and p.rows == 1
        (coll,), (out,) = p.operands, p.outputs
        assert coll.flat and coll.call == view(5630, (M, H)) and coll.own == view(5630, (n, H), offset=lo * H)
        assert out.view == view(5631, (1, n * H), offset=lo * H) and p.attribution == tuple((f"r{j}", i) for i in range(n))
        lo += n


def test_a_per_request_all_reduce_is_refused_where_the_route_reduces_by_offset_or_a_request_is_split():
    from verity_vllm.observe.fold.patterns.collectives import TpCollective

    switch = {**DEFAULTS, "symmetric_memory": False}           # the custom all-reduce's two-stage kernel at 43..682 tokens
    r = TpCollective(world=8).match(_ar(64), _requests_ctx((1, 63), {"allreduce_settings": switch}))
    assert isinstance(r, Unsupported) and "offset" in r.reason
    assert isinstance(TpCollective(world=8).match(_ar(64), _requests_ctx((64,), {"allreduce_settings": switch})), Compute)
    ctx = _requests_ctx((2, 1), {"allreduce_settings": DEFAULTS})
    ctx = dataclasses.replace(ctx, start=dataclasses.replace(ctx.start, rows=[("r0", 0), ("r1", 0), ("r0", 1)]))
    r = TpCollective(world=8).match(_ar(3), ctx)
    assert isinstance(r, Unsupported) and "apart from its run" in r.reason


def _tp8_fold(counts):
    from verity_vllm.observe.fold.fold import _Fold

    f = _Fold(profile_for_case("QWEN3_4B_FP8"), strict=True)
    n = len(counts)
    f.tp, f.tp_peer_ranks = {"rank": 3, "world": 8}, [0, 1, 2, 4, 5, 6, 7]
    f.cur_step, f.cur_start, f.cur_event = 0, _requests_ctx(counts).start, 1
    f.requests, f.req_index = [{"request_id": f"r{j}"} for j in range(n)], {f"r{j}": j for j in range(n)}
    f.peers_param, f.peers_fields, f.peers_leaves = {j: 10 + j for j in range(n)}, {j: [] for j in range(n)}, {j: 0 for j in range(n)}
    return f


def _prepare(f, c):
    (pname, ptype), = c.spec.signature()[0]
    return f._collective_prepare(c, c.operands[0], ptype, pname)


def test_the_per_request_parts_of_one_all_reduce_keep_its_one_step_k_and_record():
    """The capture records the call once (`partial_source` and the cross-rank check key it by (step, k)): its parts continue one record
    over the call's rows, each request with its own peers fields, and the next call takes the next k."""
    from verity_vllm.observe.fold.fold import FoldError
    from verity_vllm.observe.fold.patterns.collectives import TpCollective

    counts = (1, 255)
    f, pat = _tp8_fold(counts), TpCollective(world=8)
    parts = pat.match(_ar(256), _requests_ctx(counts, {"allreduce_settings": DEFAULTS})).parts
    preps = [_prepare(f, p) for p in parts]
    assert [(p["step"], p["k"], p["M"]) for p in preps] == [(0, 0, 1), (0, 0, 255)]
    assert [p["row_map"][0][2] for p in preps] == [0, 0] and preps[1]["row_map"][254][2] == 254
    (rec,) = f.collectives
    assert (rec["k"], rec["rows"], rec["own_view"], rec["flat"]) == (0, 256, view(5630, (256, H)), True)
    assert [(x["request"], x["rows"], x["peer_rank"]) for x in rec["fields"]] == [(f"r{j}", n, pr) for j, n in enumerate(counts) for pr in f.tp_peer_ranks]
    assert [len(f.peers_fields[j]) for j in (0, 1)] == [7, 7] and f.peers_leaves == {0: 7 * H, 1: 7 * 255 * H}
    nxt = pat.match(_ar(256), _requests_ctx(counts, {"allreduce_settings": DEFAULTS})).parts
    assert _prepare(f, nxt[0])["k"] == 1 and len(f.collectives) == 2
    with pytest.raises(FoldError, match="follow no open part"):
        _prepare(_tp8_fold(counts), parts[1])


def _tp4_ctx(M, *, gpu=("12.0", 188), p2p_off=True):
    """A batch-invariant world-4 capture's header as the TP4 rank worker records it: the rank's NCCL environment, the manifest's
    engine flags and the capture's GPU."""
    ctx = _ar_ctx(M, {"tp2": {"facts": {"parallel_config": {"disable_custom_all_reduce": True},
                                        "nccl_env": {"NCCL_P2P_DISABLE": "1"} if p2p_off else {}}}}, {"VLLM_BATCH_INVARIANT": "1"})
    profile = {**ctx.header.profile, "gpu": {"compute_capability": gpu[0], "multi_processor_count": gpu[1]}}
    return dataclasses.replace(ctx, header=dataclasses.replace(ctx.header, profile=profile))


def test_a_batch_invariant_tp4_all_reduce_on_the_rtx_pro_6000_over_shm_folds_to_nccl_s_tree():
    """The TP4 capture's all-reduce (pynccl, SHM, 4 RTX PRO 6000) is the Build's one `AllReduceNcclTree_v1` call; another GPU, P2P on
    or another world stays one `AllReduce_v2` per row."""
    from verity_vllm.observe.fold.patterns.collectives import (
        TpCollective,
        allreduce_settings,
        capture_device,
    )

    N = 8192
    assert allreduce_settings(_tp4_ctx(1).header) == {"custom_all_reduce": False, "symmetric_memory": True, "flashinfer": True,
                                                      "batch_invariant": True, "nccl_transport": "shm"}
    assert capture_device(_tp4_ctx(1).header) == ("12.0", 188) and capture_device(_ctx(1).header) == ("9.0", 132)
    for M in (1, 256):
        r = TpCollective(world=4).match(_ar(M, N), _tp4_ctx(M))
        assert isinstance(r, Compute) and r.spec.id == f"AllReduceNcclTree_v1{{WORLD=4,SIZE={M * N},CHAIN=(0,1,2,3)}}", r
        assert r.rows == 1 and r.operands[0].flat and len(r.attribution) == M
    for world, ctx in ((4, _tp4_ctx(4, gpu=("9.0", 132))), (4, _tp4_ctx(4, p2p_off=False)), (8, _tp4_ctx(4))):
        r = TpCollective(world=world).match(_ar(4, N), ctx)
        assert spec_label(r.spec) == f"AllReduce_v2{{WORLD={world},N={N}}}" and r.rows == 4 and not r.operands[0].flat

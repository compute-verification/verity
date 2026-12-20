"""The real kernels on GLM-5.3 at eight B300 ranks: rank 0's plan of a step of two requests, six rows each, deep in
their prompts, with five drafts. The frozen op circuits are made by ``fixtures/make_kernels.py``."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from verity.circuits.defs import bind
from verity_vllm import advice as A
from verity_vllm.compiler.plan import EMPTY, Carry, Constant, plan_step
from verity_vllm.configuration import Checkpoint, Configuration, Hub, load
from verity_vllm.errors import Refused
from verity_vllm.extensions import DEFAULT
from verity_vllm import pins
from verity_vllm.kernels.kernel import Argument, Invocation, ViewRule
from verity_vllm.model.architectures import ARCHITECTURES
from verity_vllm.model.describe import Model, describe


def pinned(data: bytes) -> Checkpoint:
    """A hub checkpoint whose config.json is ``data``."""
    return Checkpoint(config_sha512=hashlib.sha512(data).hexdigest(), source=Hub(repo="r", revision="0" * 40))


FIXTURES = Path(__file__).resolve().parent / "fixtures"
OLD = set(json.loads((FIXTURES / "kernels.json").read_text()))


def plan(world: int = 8, layers: int | None = None, environment: dict[str, str] | None = None):
    data = (FIXTURES / "configs" / "GLM53.config.json").read_bytes()
    if layers is not None:
        data = json.dumps(json.loads(data) | {"num_hidden_layers": layers}).encode()
    c = load("glm53-fp8-b300-tp8-mtp5")
    c = dataclasses.replace(c, world=world, capture_sizes=(), environment={**c.environment, **(environment or {})},
                            checkpoint=dataclasses.replace(
        c.checkpoint, config_sha512=hashlib.sha512(data).hexdigest()))
    requests = {r: A.Arrive(request=r, before_step=0, prompt_tokens=64, sampling=A.Sampling.GREEDY, seed=None)
                for r in (0, 1)}
    starts = {0: 76598, 1: 44886}
    step = A.Step(step=0, spans=tuple(A.Span(request=r, start=s, length=6) for r, s in starts.items()), cached={},
                  preempted=(), launch_tokens=12, accepted={0: 5, 1: 3})
    tokens = {(rank, r): {q: Constant(words=(0,), bits=32) for q in range(s, s + 6)}
              for rank in range(c.world) for r, s in starts.items()}
    dispatch = DEFAULT.resolve(c, data)
    return plan_step(dispatch, requests, step, 0, Carry(tokens=tokens, caches=EMPTY.caches))[0], dispatch


PLAN, DISPATCH = plan()
CALLS = [call for planned in PLAN.launches[0] for call in planned.launch.calls]


def test_glm53_embedding_shards_name_the_ranges_launched_on_all_eight_ranks() -> None:
    assert len(PLAN.launches) == 8
    for rank, launches in enumerate(PLAN.launches):
        shards = [p.launch.signature for p in launches if p.launch.signature.symbol == "_C.vocab_parallel_embedding.default"]
        assert shards
        for shard in shards:
            assert dict(shard.constants) == {
                "org_vocab_start_index": 19360 * rank, "org_vocab_end_index": 19360 * (rank + 1),
                "num_org_vocab_padding": 0, "added_vocab_start_index": 154880, "added_vocab_end_index": 154880,
            }


def test_only_draft_embeddings_compare_the_copied_token_ids_by_value() -> None:
    from verity_vllm.replay.values import keep

    for step in (PLAN, plan(world=1, layers=7)[0]):
        reads = keep(step, ())
        for rank, launches in enumerate(step.launches):
            embeddings = [(i, p.launch.calls[0].inputs["token"]) for i, p in enumerate(launches)
                          if p.operation.startswith("embedding")]
            assert len(embeddings) == 6
            for draft, (i, arg) in enumerate(embeddings):
                assert isinstance(arg, Argument)
                assert arg.carried == (draft > 0)
                assert ((i, arg.argument, False) in reads[rank]) == (draft > 0)


def test_every_call_binds_its_definition_at_its_ports() -> None:
    """Each call's statics complete its Definition and its input ports are the Definition's parameters."""
    for call in CALLS:
        specialized = bind(call.definition, **call.statics)
        assert set(call.inputs) == {name for name, _ in specialized.signature()[0]}, specialized.id


def test_every_called_definition_is_one_the_circuit_library_binds_as_served() -> None:
    """circuit-check holds the families a served Program calls to the partition's size class, and learns them from the
    library's package sidecar (`_vocabulary_bindings`): a kernel calling a Definition it doesn't name would go unheld."""
    import importlib.util

    import operations

    spec = importlib.util.spec_from_file_location("operations_circuit_check",
                                                  Path(operations.__file__).with_name("__init__.circuit-check.py"))
    assert spec is not None and spec.loader is not None
    sidecar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sidecar)
    served = {fn.base_id for _label, fn in sidecar._vocabulary_bindings() if not isinstance(fn, str)}
    one, _ = plan(world=1, layers=4)
    calls = CALLS + [call for planned in one.launches[0] for call in planned.launch.calls]
    assert {call.definition.id for call in calls} - served == set()


FAMILIES = {"Accept_v1": "SpeculativeAccept_v1", "AllGather_v1": "AllGather_v1", "AllReduce_v2": "AllReduce_v1",
            "AllReduceRmsNormTrtllm_v1": "AllReduce_v1", "BatchedGemm_v1": "Matmul_v1", "CublasSplitKGemm_v1": "Matmul_v1",
            "LlBf16SplitKGemm_v1": "Matmul_v1", "DsaButterflyRowsPad_v1": "GatherRows_v1",
            "DsaButterflySettings_v1": "GatherSettings_v1", "DsaIndexerKRow_v1": "IndexerKey_v1",
            "DsaIndexerQCuteDsl_v1": "IndexerQuery_v1", "DsaLatentRowFp8_v1": "LatentCacheRow_v1",
            "DsaMqaLogitsBlackwell_v1": "IndexerLogits_v1", "DsaMqaQCuteDsl_v1": "SparseMlaAttentionQuery_v1",
            "DsaRMSNorm_v1": "RmsNorm_v1", "RMSNormCudaVector8_v1": "RmsNorm_v1", "DsaTopKMask_v1": "TopK_v1",
            "DsaTopKRow_v1": "TopK_v1", "EmbeddingShard_v1": "TokenEmbedding_v1", "Fp8GroupQuantUe8m0_v1": "Quantize_v1",
            "Fp8GroupQuantUe8m0Byte_v1": "Quantize_v1", "MoeFfnTrtllm_v1": "ExpertFfn_v1",
            "MtpEhNorm_v1": "DraftEmbeddingNorm_v1", "ResidualAdd_v1": "Pointwise_v1",
            "ScaledMmMxf8Rows_v1": "ScaledMatmul_v1", "SiluMul_v2": "GatedActivation_v1",
            "SparseMlaE4m3Trtllm_v1": "SparseMlaAttention_v1", "TokenSelect_v1": "ArgmaxIndex_v1"}
"""The old compiler's Definition families and the library's that take their place."""


def test_the_calls_are_the_old_compilers_family_by_family_but_for_named_differences() -> None:
    """Each family the old compiler planned for this step has the library's in its place, with as many bindings, but
    for the draft passes' token, which they select by torch's argmax, and the selections of the rows past the
    selection's width, which share their size class's template where the old compiler had one a row. The later draft
    passes attend to the keys the first pass selected, so their gathers are the step's rows' own."""
    ours = Counter(bind(call.definition, **call.statics).id.split("{")[0]
                   for call in {bind(c.definition, **c.statics).id: c for c in CALLS}.values())
    theirs = Counter(FAMILIES[i.split("{")[0]] for i in OLD)
    assert ours - theirs == Counter({"ArgmaxIndex_v1": 1}) and theirs - ours == Counter({"TopK_v1": 10})


def test_a_launch_that_writes_no_argument_hands_its_outputs_back() -> None:
    """The observer names what a launch returns `return`; a launch with no written argument has nowhere else for an
    output to be."""
    for launches in PLAN.launches.values() if isinstance(PLAN.launches, dict) else PLAN.launches:
        for planned in launches:
            signature = planned.launch.signature
            if not signature.writes and not signature.scratch:
                for call in planned.launch.calls:
                    assert all(a.argument.startswith("return") for a in call.outputs.values() if isinstance(a, Argument)), \
                        signature.symbol


def test_the_step_keeps_its_launches_and_calls() -> None:
    assert (len(PLAN.launches[0]), len(CALLS)) == (2068, 4941)


def test_one_rank_plans_a_glm_step_whose_calls_all_bind() -> None:
    """GLM-5.3 on one rank, its layers cut to four (three dense, one MoE): every call binds."""
    one, _ = plan(world=1, layers=4)
    calls = [call for planned in one.launches[0] for call in planned.launch.calls]
    assert len(calls) > 300
    for call in calls:
        bind(call.definition, **call.statics)


def test_one_rank_gathers_and_norms_each_embedding_in_one_launch() -> None:
    """Where the rank holds the whole table, the embedding and the norm after it are one launch, the draft's too."""
    one, _ = plan(world=1, layers=4)
    fused = [x.launch for x in one.launches[0] if "fused_embed" in x.launch.signature.symbol]
    assert [x.signature.symbol.rsplit(".", 1)[1] for x in fused[:2]] == ["_fused_embed_norm_kernel",
                                                                          "_fused_embed_eh_norm_kernel"]
    assert all([c.definition.id for c in x.calls][0] == "TokenEmbedding_v1" for x in fused)


def test_the_dispatch_names_the_pins_its_kernels_need() -> None:
    assert DISPATCH.pins == {pins.NCCL_ALGORITHM, pins.CANONICAL_DSA_TOPK}
    assert not DISPATCH.pins & set(pins.ENGINE) and DISPATCH.pins | set(pins.ENGINE) == set(pins.PINS)


def test_a_kernel_declares_its_own_and_its_held_kernels_pins_variables_and_layouts() -> None:
    from verity_vllm.kernels import kernel as K
    from verity_vllm.kernels import moe
    from verity_vllm.kernels.collectives import AllGather, AllReduceRmsNorm
    from verity_vllm.kernels.single_launch import ADD_RMSNORM_CUDA, EMBEDDING, MXF8_LINEAR, SILU_MUL, UE8M0_ROWS
    from verity_vllm.model.weights import F32_BLOCKS

    fused = AllReduceRmsNorm(add_norm=ADD_RMSNORM_CUDA)
    assert K.pins(fused) == {pins.NCCL_ALGORITHM} and not K.pins(dataclasses.replace(fused, reduce=ADD_RMSNORM_CUDA))
    assert not K.pins(AllGather())
    shared = moe.SharedExperts(linear=MXF8_LINEAR, activation=SILU_MUL)
    assert K.variables(shared) == {moe.SHARED_STREAM} and K.layouts(shared) == {UE8M0_ROWS}
    assert K.layouts(moe.RoutedExperts()) == {F32_BLOCKS} and not K.reuses(shared)
    assert list(K.within(EMBEDDING))[1:] == list(EMBEDDING.among)



def test_a_route_kind_without_a_circuit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from verity_vllm.kernels import single_launch

    monkeypatch.setattr(single_launch.bf16_gemm_check, "default_cublas_route", lambda *a: ("streamk", {}))
    with pytest.raises(Refused, match="kernel-missing: cuBLAS linear: route kind 'streamk'"):
        single_launch.cublas_route("linear", NS(launch_tokens=1), load("glm53-fp8-b300-tp8-mtp5"), 1, 1)  # type: ignore[arg-type]


def test_a_card_with_no_recorded_route_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from verity_vllm.kernels import single_launch

    def unrecorded(*a: object) -> None:
        raise KeyError(a)
    monkeypatch.setattr(single_launch.bf16_gemm_check, "default_cublas_route", unrecorded)
    with pytest.raises(Refused, match="kernel-missing: cuBLAS linear 1x1x1: no recorded route on b300"):
        single_launch.cublas_route("linear", NS(launch_tokens=1), load("glm53-fp8-b300-tp8-mtp5"), 1, 1)  # type: ignore[arg-type]


MODEL, C8 = DISPATCH.models[0], DISPATCH.configuration


def shape(*spans: tuple[int, int]) -> Invocation:
    """Layer 0's attention at the requests' spans, each (start, length)."""
    s = tuple(A.Span(request=r, start=start, length=n) for r, (start, n) in enumerate(spans))
    return Invocation(layer=0, spans=s, launch_tokens=sum(n for _, n in spans), module="model.layers.0.self_attn",
                 features=(MODEL.hidden, MODEL.hidden), operands=frozenset())


def llama(**rope: object) -> Model:
    data = (FIXTURES / "configs" / "LLAMA32_1B.config.json").read_bytes()
    m = describe(data, pinned(data), 1, 0,
                 ARCHITECTURES, {kind: b.describe for kind, b in DEFAULT.blocks.items()})
    return dataclasses.replace(m, rope=dataclasses.replace(m.rope, **rope))


ONE_MIB = dataclasses.replace(C8, environment={**C8.environment, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "1"})
"""The indexer's prefill logits budget at its smallest, 262,144 words: a prefill of more than 512 rows is split."""


@pytest.mark.parametrize(("spans", "c", "chunks"), [
    pytest.param(((0, 11585),), C8, [(range(0, 1), range(0, 11585))], id="the-longest-prompt-of-one-launch"),
    pytest.param(((0, 8000), (0, 8000)), C8, [(range(0, 1), range(0, 8000)), (range(1, 2), range(0, 8000))],
                 id="a-chunk-a-prefill"),
    pytest.param(((0, 16384),), C8, [(range(0, 1), range(0, 8192)), (range(0, 1), range(8192, 16384))], id="rows-cut"),
    pytest.param(((1032192, 16384),), C8, [(range(0, 1), range(q, q + 128)) for q in range(0, 16384, 128)],
                 id="the-last-rows-of-a-full-context"),
    pytest.param(((0, 200), (0, 200), (0, 600)), ONE_MIB,
                 [(range(0, 2), range(0, 400)), (range(2, 3), range(0, 436)), (range(2, 3), range(436, 600))],
                 id="budget-of-the-environment"),
    pytest.param(((0, 30), (0, 30)), dataclasses.replace(C8, engine={**C8.engine, "max_model_len": 1}),
                 [(range(0, 1), range(0, 30)), (range(1, 2), range(0, 30))], id="workspace"),
])
def test_the_indexer_s_prefill_chunks_are_vllm_s(spans: tuple[tuple[int, int], ...], c: Configuration,
                                                 chunks: list[tuple[range, range]]) -> None:
    from verity_vllm.kernels.attention import indexer_split, prefill_chunks

    assert prefill_chunks(indexer_split(shape(*spans), c), c) == chunks


def test_a_split_prefill_is_planned_as_vllm_launches_it() -> None:
    """A decode, two prefills of one chunk and a third whose rows are cut: a chunk gathers its prefills' keys once, from
    the workspace's first row, and each of its launches scores and selects its own rows, counted from its first, over
    them. The calls are those of the unsplit step."""
    at = shape((100, 1), (0, 200), (0, 200), (0, 600))
    launches = DISPATCH.kernel(("indexer", "fp8")).launches(at, MODEL, ONE_MIB)
    assert [(x.signature.symbol.split(".")[-2], len(x.calls), x.signature.constants.get("numRows")) for x in launches] == [
        ("cp_gather_indexer_k_quant_cache", 0, None), ("sparse_attn_indexer", 400, None), ("top_k_per_row_prefill", 400, 400),
        ("cp_gather_indexer_k_quant_cache", 0, None), ("sparse_attn_indexer", 436, None), ("top_k_per_row_prefill", 436, 436),
        ("sparse_attn_indexer", 164, None), ("top_k_per_row_prefill", 164, 164),
        ("sparse_attn_indexer", 1, None), ("persistent_topk", 1, None)]

    def places(launch: int, call: int) -> tuple[range, dict[str, tuple[tuple[int, ...], tuple[int, ...]]]]:
        c = launches[launch].calls[call]
        return c.rows, {n: (p.rows[0].start, p.rows[0].size) for n, p in (c.inputs | c.outputs).items()
                        if isinstance(p, Argument) and isinstance(p.rows, tuple)}

    # the first chunk's second prefill, its row 5: the step's token 206, the launch's row 205, keys from row 200
    assert places(1, 205) == (range(206, 207), {
        "query": ((205, 0, 0), (1, 32, 128)), "weights": ((205, 0), (1, 32)), "keys": ((200, 0), (6, 128)),
        "scales": ((200,), (6,)), "logits": ((205, 200), (1, 6))})
    assert places(2, 205) == (range(206, 207), {"indices": ((205, 0), (1, 2048))})
    # the third prefill's row 436: the first row of its second launch, its keys from the row its chunk gathered them at
    assert places(6, 0) == (range(837, 838), {
        "query": ((0, 0, 0), (1, 32, 128)), "weights": ((0, 0), (1, 32)), "keys": ((0, 0), (437, 128)),
        "scales": ((0,), (437,)), "logits": ((0, 0), (1, 437))})
    assert places(7, 0) == (range(837, 838), {"indices": ((0, 0), (1, 2048))})

    def calls(found: tuple) -> list[tuple]:
        return sorted(((c.rows.start, c.definition.id, sorted(c.statics.items())) for x in found for c in x.calls), key=repr)
    assert calls(launches) == calls(DISPATCH.kernel(("indexer", "fp8")).launches(at, MODEL, C8))


@pytest.mark.parametrize(("kernel", "at", "model", "c", "match"), [
    pytest.param(("sparse_mla", "fp8"), shape((100, 1), (0, 200)), MODEL, C8,
                 "decodes beside a dense prefill quantize the query at a static scale", id="decode-beside-prefill"),
    pytest.param(("sparse_mla", "fp8"), shape((0, 200), (100, 1)), MODEL, C8,
                 "a prefill before a decode in the batch's order", id="prefill-before-decode"),
    pytest.param(("sparse_mla", "fp8"), shape((100, 200)), MODEL, C8, "a dense prefill with context",
                 id="dense-prefill-with-context"),
    pytest.param(("sparse_mla", "fp8"), shape((100, 1)), MODEL, dataclasses.replace(C8, kv_cache_dtype="bf16"),
                 "sparse MLA over a bf16 latent cache", id="bf16-cache"),
    pytest.param(("all_reduce_rmsnorm", "bfloat16"), shape((0, 1)), MODEL,
                 dataclasses.replace(C8, card=dataclasses.replace(C8.card, sms=1)), "no capture on b300",
                 id="no-capture"),
])
def test_a_launch_the_kernel_has_no_circuit_for_is_refused(kernel: tuple[str, str], at: Invocation, model: Model,
                                                      c: Configuration, match: str) -> None:
    with pytest.raises(Refused, match=f"kernel-missing: .*{match}"):
        DISPATCH.kernel(kernel).launches(at, model, c)


NORM_ROPE_SEEN = {
    "HAS_INDEXER": True, "INDEX_K_BLOCK_SIZE": 128, "INDEX_K_DIM": 128, "INDEX_K_HALF_ROT_DIM": 32,
    "INDEX_ROPE_INTERLEAVE": True, "KPE_HALF_ROT_DIM": 32, "KV_DIM": 512, "MLA_CACHE_BLOCK_SIZE": 64,
    "MLA_CACHE_DS_MLA": False, "MLA_CACHE_FP8": True, "MLA_NUM_TILES": 1, "MLA_TILE_DIM": 1, "Q_BLOCK_SIZE": 2048,
    "Q_DIM": 2048, "TOPK": 2048, "TOPK_BLOCK_SIZE": 1024, "USE_PDL": True, "index_k_layer_norm_eps": "1e-06",
    "index_k_out_stride": 0, "index_k_rope_cos_sin_cache_stride": 64, "index_k_stride": 160,
    "indexer_cache_block_size": 64, "indexer_cache_stride": 132, "kpe_out_stride": 64,
    "kpe_rope_cos_sin_cache_stride": 64, "kpe_stride": 2624, "kv_out_stride": 512, "kv_rms_eps": "1e-05",
    "kv_stride": 2624, "mla_cache_block_stride": 36864, "mla_cache_entry_stride": 576, "q_c_out_stride": 2048,
    "q_c_stride": 2624, "q_rms_eps": "1e-05", "topk_indices_stride": 2048}
SHARED = {"HAS_INDEXER": False, "INDEX_K_BLOCK_SIZE": 1, "INDEX_K_DIM": 1, "index_k_stride": 1,
          "indexer_cache_block_size": 1, "indexer_cache_stride": 0}


@pytest.mark.parametrize(("operands", "rows", "differs"), [
    pytest.param({"wk"}, 8, {}, id="indexer"),
    pytest.param(set(), 8, SHARED, id="shared-indexer"),
    pytest.param(set(), 1, {**SHARED, "q_c_out_stride": 2624, "kv_out_stride": 2624, "kpe_out_stride": 2624},
                 id="one-row"),
])
def test_the_norm_rope_launch_states_the_constants_vllm_passes(operands: set[str], rows: int, differs: dict) -> None:
    """GLM-5.3's three forms of `_fused_norm_rope_kernel` as a B300 launched them."""
    from verity_vllm.kernels.attention import NormRope

    at = dataclasses.replace(shape((0, rows)), operands=frozenset(operands))
    (launch,) = NormRope().launches(at, MODEL, C8)
    assert dict(launch.signature.constants) == NORM_ROPE_SEEN | differs


@pytest.mark.parametrize(("operands", "seen"), [
    pytest.param({"iq"}, {"has_indexer": True, "idx_weights_head_scale": "0.1767766952966369",
                          "idx_weights_softmax_scale": "0.08838834764831845", "index_rope_interleave": True},
                 id="indexer"),
    pytest.param(set(), {"has_indexer": False, "idx_weights_head_scale": "0.0", "idx_weights_softmax_scale": "0.0",
                         "index_rope_interleave": True}, id="shared-indexer"),
])
def test_the_fused_query_entry_states_the_constants_vllm_passes(operands: set[str], seen: dict) -> None:
    from verity_vllm.kernels.attention import FusedQ

    (launch,) = FusedQ().launches(dataclasses.replace(shape((0, 8)), operands=frozenset(operands)), MODEL, C8)
    assert dict(launch.signature.constants) == seen


@pytest.mark.parametrize(("at", "made", "arguments"), [
    pytest.param(shape((0, 8)), ["cp_gather_indexer_k_quant_cache", "fp8_fp4_mqa_logits", "top_k_per_row_prefill"],
                 {"q.0", "kv.0", "kv.1", "weights", "cu_seqlen_ks", "cu_seqlen_ke", "return"}, id="prefill"),
    pytest.param(shape((100, 1)), ["fp8_fp4_paged_mqa_logits", "persistent_topk"],
                 {"q.0", "kv_cache", "weights", "context_lens", "block_tables", "schedule_metadata", "return"},
                 id="decode"),
])
def test_the_indexer_names_the_logits_entries_where_the_replay_observes_them(at: Invocation, made: list[str],
                                                                             arguments: set[str]) -> None:
    """A prefill gathers its keys out of the paged cache before its logits; the logits' ports are arguments of the
    DeepGEMM function the indexer calls, observed at the hook site that binds it."""
    from verity_vllm.recorder.hooks import SITES

    launches = DISPATCH.kernel(("indexer", "fp8")).launches(at, MODEL, C8)
    assert [x.signature.symbol.split(".")[-2 if x.signature.entry.value == "dispatcher" else -1]
            for x in launches] == made
    logits = launches[-2]
    assert logits.signature.symbol in {f"{s.module}.{s.attribute}" for s in SITES if s.kind == "entry"}
    assert {p.argument for c in logits.calls for p in (*c.inputs.values(), *c.outputs.values())} <= arguments


def test_a_row_past_the_selections_width_keeps_its_mask_and_settings_in_no_argument() -> None:
    """A prefill of 3,000 keys and a decode over 3,000: each row past 2,048 keys is masked and its settings read, and
    neither selector has an argument that holds them (`top_k_per_row_prefill` has no workspace at all)."""
    launches = DISPATCH.kernel(("indexer", "fp8")).launches(shape((3000, 1), (0, 3000)), MODEL, C8)
    selectors = [x for x in launches if x.signature.symbol.split(".")[-2] in ("top_k_per_row_prefill", "persistent_topk")]
    assert {x.signature.symbol.split(".")[-2] for x in selectors} == {"top_k_per_row_prefill", "persistent_topk"}
    seen = set()
    for x in selectors:
        for c in x.calls:
            for port, p in c.outputs.items():
                if port in ("mask", "settings"):
                    seen.add(port)
                    assert p.view is ViewRule.UNSTORED, (x.signature.symbol, port)
                else:
                    assert p.argument in ("indices", "output")
    assert seen == {"mask", "settings"}


def test_the_rows_of_a_size_class_share_their_selections_templates() -> None:
    """A prefill of 3,000 keys: each of its 952 rows past 2,048 keys is masked at 4,096 keys, counted, and its indices
    are the mask's members."""
    launches = DISPATCH.kernel(("indexer", "fp8")).launches(shape((0, 3000)), MODEL, C8)
    long = Counter((c.statics["output"], c.statics["keys"], c.statics["counted"], tuple(c.inputs))
                   for x in launches for c in x.calls if c.statics.get("output") in ("row", "mask", "members"))
    assert long == {("mask", 4096, True, ("x", "x_length")): 952, ("members", 4096, False, ("mask",)): 952}


def test_the_decodes_selector_states_its_width_and_writes_its_output() -> None:
    """`persistent_topk(logits, lengths, output, workspace, k, max_seq_len)`, the logits max_model_len wide."""
    selector = DISPATCH.kernel(("indexer", "fp8")).launches(shape((100, 1)), MODEL, C8)[-1]
    assert (dict(selector.signature.constants), selector.signature.writes) == ({"k": 2048, "max_seq_len": 1 << 20},
                                                                               ("output",))
    assert {p.argument for c in selector.calls for p in (*c.inputs.values(), *c.outputs.values())
            if hasattr(p, "argument")} <= {"logits", "lengths", "output", "workspace"}


def test_the_sparse_attention_maps_its_selection_to_slots_and_absorbs_into_the_layers_buffer() -> None:
    """vLLM's FlashInfer sparse backend maps the top-k to cache slots (one tile a row, compacted, counted) before its
    attention, which returns its output; the value absorption writes into the layer's output (`bmm(..., out=)`)."""
    launches = DISPATCH.kernel(("sparse_mla", "fp8")).launches(shape((100, 1)), MODEL, C8)
    slots, attention, absorbed = (x.signature for x in launches)
    assert (slots.symbol.rsplit(".", 2)[1], slots.grid, slots.warps, launches[0].calls) == (
        "ConvertReqIndexToGlobalIndexKernel", (1, 1), 8, ())
    assert {k: slots.constants[k] for k in ("BLOCK_N", "BLOCK_SIZE", "SINGLE_TILE", "bt_stride0")} == {
        "BLOCK_N": 2048, "BLOCK_SIZE": 64, "SINGLE_TILE": True, "bt_stride0": (1 << 20) // 64}
    assert ({k: attention.constants[k] for k in ("bmm1_scale", "max_seq_len", "uses_shared_paged_kv_idx")},
            attention.writes) == ({"bmm1_scale": "0.0625", "max_seq_len": 2048, "uses_shared_paged_kv_idx": True}, ())
    assert (absorbed.symbol, absorbed.writes, launches[2].calls[0].outputs["out"].argument) == ("aten.bmm.out",
                                                                                              ("out",), "out")


def test_the_routed_experts_state_what_vllm_passes_flashinfer() -> None:
    """`trtllm_fp8_block_scale_moe`'s constants on GLM-5.3 as a B300 launched them, and the router's f32 output."""
    at = dataclasses.replace(shape((0, 6)), layer=3, module="model.layers.3.mlp")
    moe = DISPATCH.kernel(("routed_experts", "fp8_block128")).launches(at, MODEL, C8)[-1].signature
    assert dict(moe.constants) == {
        "activation_type": 3, "do_finalize": True, "fp8_quantization_type": 1, "intermediate_size": 256,
        "local_expert_offset": 0, "local_num_experts": 256, "n_group": 1, "norm_topk_prob": True, "num_experts": 256,
        "routed_scaling_factor": "2.5", "routing_method_type": 2, "top_k": 8, "topk_group": 1,
        "tune_max_num_tokens": 16384, "use_shuffled_weight": True, "weight_layout": 2}


def test_a_cuda_norm_states_the_models_epsilon() -> None:
    from verity_vllm.kernels.single_launch import ADD_RMSNORM_CUDA, RMSNORM_CUDA

    for kernel in (ADD_RMSNORM_CUDA, RMSNORM_CUDA):
        (launch,) = kernel.launches(shape((0, 6)), MODEL, C8)
        assert launch.signature.constants == {"epsilon": "1e-05"}


def test_a_rotation_or_a_sum_the_kernel_does_not_compute_is_refused() -> None:
    from verity_vllm.kernels.attention import Rotary
    from verity_vllm.kernels.collectives import AllReduce

    one = dataclasses.replace(shape((0, 1)), module="model.layers.0.self_attn.rotary_emb")
    with pytest.raises(Refused, match="a rotation of 64 of 64 dimensions pairing adjacent ones"):
        Rotary().launches(one, llama(interleaved=True), C8)
    with pytest.raises(Refused, match="kernel-missing: an all-reduce at one rank"):
        AllReduce().launches(one, llama(), C8)


def test_a_draft_pass_selects_its_token_by_torchs_argmax() -> None:
    """A draft pass's token is `compute_logits(h).argmax(dim=-1)` over bf16 logits: torch's argmax, which takes a row's
    first NaN, at the one argument the dispatcher shows."""
    selects = [p for p in PLAN.launches[0] if p.operation == "draft_select"]
    assert len(selects) == 5
    for p in selects:
        assert (p.launch.signature.symbol, p.launch.signature.constants) == ("aten.argmax.default", {"dim": -1})
        assert [(c.definition.name, c.statics["nan"]) for c in p.launch.calls] == [("ArgmaxIndex", "selected")]


def test_the_passes_name_the_engines_wiring_launches_where_vllm_makes_them() -> None:
    """The target's and the first draft pass's row gathers before the logits; the first draft pass's positions before
    its embedding; each later draft pass's input update after its token. The selection's compaction runs outside the
    draft pass (`on_prefill_end`), so no pass names it. None computes: each is wiring."""
    named = [(p.operation, p.launch.signature.symbol.rsplit(".", 1)[-1]) for p in PLAN.launches[0]
             if p.operation in ("rows", "draft_positions", "draft_inputs")]
    assert named == [("rows", "Tensor"), ("draft_positions", "Tensor"), ("draft_positions", "Tensor"),
                     ("rows", "Tensor"), *[("draft_inputs", "_update_draft_inputs_kernel")] * 4]
    ops = [p.operation for p in PLAN.launches[0]]
    assert ops[ops.index("draft_positions") + 2].startswith("embedding")
    first, logits = ops.index("draft_select"), [k for k, o in enumerate(ops) if o == "logits"]
    assert all(ops[k - 1] == "rows" for k in logits[:2]) and ops[logits[2] - 1] != "rows"
    assert ops[first + 1] != "rows"
    assert all(ops[k - 1] == "draft_select" for k, o in enumerate(ops) if o == "draft_inputs")
    assert all(not p.launch.calls for p in PLAN.launches[0] if p.operation in ("rows", "draft_positions", "draft_inputs"))
    updates = [p.launch.copies for p in PLAN.launches[0] if p.operation == "draft_inputs"]
    assert all(len(c) == 1 for c in updates[:-1]) and updates[-1] == ()


def test_the_rejection_sampler_states_each_rows_token_and_each_requests_acceptance_where_v2_holds_them() -> None:
    """V2's eight launches; a request's argmax reads the logits at the statistics kernel and writes its slots of
    `sampled` at the insertion, the low word of each int64, live up to `num_sampled`; its acceptance reads the drafts at the
    rejection kernel, its count accepted there, and keeps no verdict."""
    group = [(k, p) for k, p in enumerate(PLAN.launches[0]) if p.operation == "accept"]
    assert [p.launch.signature.symbol.rsplit(".", 1)[-1] for _, p in group] == [
        "Tensor", "Tensor", "Tensor", "_compute_local_logits_stats_kernel", "_rejection_kernel", "_resample_kernel",
        "_insert_resampled_kernel", "_get_num_sampled_and_rejected_kernel"]
    (first, _), (insert, selects), (_, accepts) = group[0], group[6], group[7]
    assert [c.definition.name for c in selects.launch.calls] == ["ArgmaxIndex"] * 2
    assert [c.definition.name for c in accepts.launch.calls] == ["SpeculativeAccept"] * 2
    for call in selects.launch.calls:
        logits, token = call.inputs["logits"], call.outputs["token"]
        assert isinstance(logits, Argument) and (logits.argument, logits.launch) == ("target_logits_ptr", first + 3)
        assert (token.argument, token.launch, token.live, token.bits) == ("sampled_ptr", insert, "num_sampled_ptr", 32)
    for call in accepts.launch.calls:
        assert call.outputs["accepted"].launch == first + 4 and call.outputs["verdict"].view.value == "unstored"


def test_glm53_tp8_norm_launch_constants() -> None:
    signatures = {p.launch.signature.symbol: p.launch.signature for p in PLAN.launches[0]}
    reduce = signatures["vllm.flashinfer_trtllm_fused_allreduce_norm.default"]
    assert dict(reduce.constants) == {
        "fp32_acc": True, "launch_with_pdl": True, "max_token_num": 341, "pattern_code": 1,
        "rms_eps": "1e-05", "world_size": 8,
    }
    draft = signatures["vllm.models.deepseek_v32.common.kernels._fused_eh_norm_kernel"]
    assert dict(draft.constants) == {
        "BLOCK": 8192, "H": 6144, "embeds_stride": 6144, "eps": "1e-05", "out_stride": 12288, "prev_stride": 6144,
    }

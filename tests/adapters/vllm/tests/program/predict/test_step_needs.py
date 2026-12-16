"""`predict.step_needs`: what `dsa` calls for one engine step, counted without building the Program, each refusal in its place."""
from __future__ import annotations

import json
from collections import Counter

import pytest

from verity_vllm.commit import capture_map as CM
from verity_vllm.config import row_file
from verity_vllm.definitions.registry import bf16_gemm_check as BC
from verity_vllm.engine.profiles.engine_classes import DSA_TOPK_ENV
from verity_vllm.program.predict import step_needs
from verity_vllm.program.predict.common import Unexpressible
from verity_vllm.program.predict.phi import Phi
from verity_vllm.program.predict.step_needs import StepNeeds, workload_phi

CLASS_G_ROW = "glm53__fp8__h200__tp8__b8__i256__o32__mixed-arrivals__greedy__eager"


@pytest.fixture(scope="module")
def S():
    return StepNeeds(workload_phi(CLASS_G_ROW, "GLM53"))


def _gaps(need):
    return {(n.route, n.id.split("{")[0], n.gap.split(":")[0]) for n in need if n.gap}


def test_class_g_steps_need_no_refusal(S):
    """Eight greedy decodes at short contexts (class G's step) and one request's 256-row chunk need only Definitions."""
    assert not _gaps(S.step(8, 8, [], [100 + i for i in range(8)], 8, {"greedy": 8}, True))
    assert not _gaps(S.step(256, 256, [(256, 1024)], [], 1, {"greedy": 1}, False))


def test_a_row_that_pins_no_revision_has_no_snapshot_dir_to_write(tmp_path, monkeypatch):
    """`workload_phi` writes the pinned config.json where `score.phi_of` looks for it, under the row's revision: a row whose
    engine block pins none names no dir, which is `os.path.join`'s TypeError."""
    w = json.loads(row_file(CLASS_G_ROW).read_text())
    (bare := tmp_path / "row.json").write_text(json.dumps({**w, "engine": {k: v for k, v in w["engine"].items() if k != "revision"}}))
    monkeypatch.setattr(step_needs, "row_file", lambda row: bare)
    monkeypatch.setattr(step_needs.tempfile, "mkdtemp", lambda prefix: str(tmp_path))
    with pytest.raises(TypeError, match="NoneType"):
        workload_phi(CLASS_G_ROW, "GLM53")


def test_a_target_that_names_no_card_names_no_tuned_file(S):
    """The cuBLAS route pin and the tuned fused-MoE file a step's GEMMs take their routes and tiles from are named by the
    target's card's `device_name`: a target that names no card has no name to put in either, and `dsa.Net` refuses it by
    name before any step."""
    doc = S.phi.to_json()
    uncarded = Phi.from_json({**doc, "target": {k: v for k, v in doc["target"].items() if k != "card"}})
    with pytest.raises(Unexpressible, match="a target without a device name"):
        StepNeeds(uncarded)


def test_a_cublas_gemm_reads_the_pin_of_the_device_phi_names(S, monkeypatch):
    """A step's cuBLAS GEMMs take their routes from the pin of the device φ names.  On the H200, the route scan's device, a
    step needs what a call naming no device gives; an H100 has no capture map, so its needs are refused whole, and under the
    H200's map, where it has no pin either, each GEMM is refused by name in its place and the step needs none of the H200's
    routes."""
    steps = ((8, 8, [], [100 + i for i in range(8)], 8, {"greedy": 8}, True), (256, 256, [(256, 1024)], [], 1, {"greedy": 1}, False))
    named = [S.step(*st) for st in steps]
    real = BC.default_cublas_route
    monkeypatch.setattr(BC, "default_cublas_route", lambda phase, M, K, N, device=None: real(phase, M, K, N))
    assert [StepNeeds(S.phi).step(*st) for st in steps] == named
    monkeypatch.undo()
    doc = S.phi.to_json()
    h100_phi = Phi.from_json({**doc, "target": {**doc["target"], "card": "h100-sxm-80gb"}})
    with pytest.raises(Unexpressible, match="no capture map of zai-org/GLM-5.3 at TP8 on 'NVIDIA H100 80GB HBM3'"):
        StepNeeds(h100_phi)
    h200_map = CM.of_checkpoint("zai-org/GLM-5.3", 8, S.net.device)
    monkeypatch.setattr(CM, "of_checkpoint", lambda repo, world, device=None, maps=None: h200_map)
    h100 = StepNeeds(h100_phi)
    need = h100.step(*steps[0])
    assert ("cublas-bf16-gemm", "cublas-linear", "no route pin") in _gaps(need)
    cublas = [n for n in need if n.id.startswith("cublas-")]
    assert cublas and {n.gap for n in cublas} == {"no route pin: no device pin NVIDIA_H100_80GB_HBM3.json in device_pins/"}
    h200 = {S._cublas(8, (L, "wk_w")).id for L in range(3)} | {S._cublas(8, "lm_head").id}
    assert all(S._cublas(8, (L, "wk_w")).gap is None for L in range(3)) and not h200 & {n.id for n in need}


def test_sizes_past_class_g_refuse_by_name(S):
    """Past class G's limits each refusal `dsa` would raise is its own Need, and the step's other calls are still counted: a row
    past INDEX_TOPK keys under an engine that states no canonical top-k refuses its top-k (the kernels' own order) but keeps
    its logits, a 2,000-row prefill takes the dense-MHA backend and one past INDEX_TOPK keys the sparse-MQA one, and the
    unseeded and top-k requests have no select (a seeded request in the batch keeps FlashInfer's sampler off)."""
    need = S.step(8192, 8192, [(2000, 0), (4000, 16000)], [5000] + [100] * 191, 194,
                  {"greedy": 180, "seeded": 4, "random": 10, "top_k": 2}, True)
    assert _gaps(need) == {
        ("dsa-topk", "radix-topk", "radix top-k"), ("fa3-prefill-attention", "prefill-call", "dense-MHA prefill"), ("dsa-sparse-prefill", "prefill-call", "sparse-MQA prefill"),
        ("token-select", "select-random", "unseeded sampling"), ("token-select", "select-top_k", "top-k sampling")}
    ids = Counter({n.id: c for n, c in need.items()})
    assert ids["DsaMqaLogits_v3{N=5000,H=32,D=128}"] == 21 and ids["radix-topk{TOPK=2048,KEYS=5000}"] == 21
    assert not any("Butterfly" in i or "DsaTopKMask" in i for i in ids)
    assert ids["prefill-call{ROWS=2000,KEYS=2000}"] == 78 * 2000
    assert ids["MoeRouterSigmoidBias_v1{E=256,TOPK=8,SCALE=2.5,KERNEL='warp'}"] == 75 * 8192


def test_a_row_past_index_topk_under_the_canonical_row_needs_its_selection(S):
    """Under an engine whose environment states the canonical top-k (`engine_classes.DSA_TOPK_ENV`), a decode row past
    INDEX_TOPK keys needs what `dsa` writes for it alone, with no refusal: at each indexer layer its mask and the
    concentrator's settings at the row's class, and at every layer the rows the concentrator lists (padded below the class,
    whole at it) under the sparse MLA over INDEX_TOPK rows."""
    doc = S.phi.to_json()
    canonical = StepNeeds(Phi.from_json({**doc, "engine": {**doc["engine"], "env": {**doc["engine"]["env"], **DSA_TOPK_ENV}}}))
    assert canonical.net.long_rows is None and S.net.long_rows
    need = canonical.step(8, 8, [], [5000, 4096, 2049] + [100] * 5, 8, {"greedy": 8}, True)
    assert not _gaps(need)
    ids = Counter({n.id: c for n, c in need.items()})
    assert ids["DsaTopKMask_v1{N=6144,TOPK=2048}"] == ids["DsaButterflySettings_v1{N=6144,K=2048}"] == 21
    assert ids["DsaTopKMask_v1{N=4096,TOPK=2048}"] == ids["DsaButterflySettings_v1{N=4096,K=2048}"] == 2 * 21
    assert ids["DsaButterflyRowsPad_v1{T=5000,N=6144,K=2048,W=576,E=16}"] == 78
    assert ids["DsaButterflyRowsPad_v1{T=2049,N=4096,K=2048,W=576,E=16}"] == ids["DsaButterflyRows_v1{N=4096,K=2048,W=576,E=16}"] == 78
    assert ids["DsaTopKShortRow_v1{TOPK=2048}"] == 5 * 21 and not any(i.startswith("radix-topk") for i in ids)
    short = Counter({n.id: c for n, c in canonical.step(8, 8, [], [100] * 8, 8, {"greedy": 8}, True).items()})
    assert short == Counter({n.id: c for n, c in S.step(8, 8, [], [100] * 8, 8, {"greedy": 8}, True).items()})


def test_flashinfer_samples_only_unseeded_filtered_steps(S):
    """vLLM's FlashInfer sampler takes a step's unseeded requests only when one filters by top-k or top-p and none is seeded; each
    unseeded request's select is refused once, and a seeded one's is the stochastic select's Definition."""
    def refused(sampling, on=True):
        return {n.id.split("{")[0]: c for n, c in S.step(8, 8, [], [100] * 8, 8, sampling, on).items() if n.gap}

    assert refused({"greedy": 2, "random": 6, "top_p": 6}) == {"flashinfer-sampler": 6}
    assert refused({"greedy": 2, "random": 6, "top_p": 6}, on=False) == {"select-random": 6}
    assert refused({"seeded": 1, "random": 5, "top_p": 6}) == {"select-random": 5}
    assert refused({"random": 8}) == {"select-random": 8}
    assert refused({"seeded": 8, "top_p": 8}) == {}


@pytest.mark.slow
@pytest.mark.parametrize("M", [8, 64])
def test_a_step_counts_the_decoders_calls(M, S):
    """`dsa`'s own Program for one engine step of M rows (`build_program(..., "step")`: one call of M rows with no history, the
    last row sampled greedily) calls each Definition exactly as often as `step` counts for that step: the FlashInfer linears and
    the fused all-reduce + norm at 8, DeepGEMM, the multimem all-reduce and the fused norm at 64. This is what holds `step_needs`
    to `dsa`; no cheaper test compares the two. About 20 s, nearly all of it the decoder's build."""
    from verity_vllm.program.predict import dsa
    from verity_vllm.program.predict.build import build_program
    seen: Counter[str] = Counter()
    orig = dsa._Calls.call

    def call(self, fn, *refs):
        seen[fn.id] += 1
        return orig(self, fn, *refs)

    dsa._Calls.call = call
    try:
        build_program(S.phi, "step", M=M, pos0=8)
    finally:
        dsa._Calls.call = orig
    need = S.step(M, M, [(M, 0)], [], 1, {"greedy": 1}, False)
    assert not _gaps(need)
    assert Counter({n.id: c for n, c in need.items()}) == Counter({k: v for k, v in seen.items() if not k.startswith("Const")})

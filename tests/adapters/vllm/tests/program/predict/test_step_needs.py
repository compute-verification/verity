"""`predict.step_needs`: what `dsa` calls for one engine step, counted without building the Program, each refusal in its place."""
from __future__ import annotations

import json
import tempfile
from collections import Counter

import pytest

from verity_vllm.check import workloads
from verity_vllm.check.workloads import row_file
from verity_vllm.engine.profiles.engine_classes import DSA_TOPK_ENV
from verity_vllm.program.predict.phi import Phi, workload_phi
from verity_vllm.program.predict.step_needs import StepNeeds, Unexpressible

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
    """`workload_phi` writes the pinned config.json where `phi_of` looks for it, under the row's revision: a row whose
    engine block pins none names no dir, which is `os.path.join`'s TypeError."""
    w = json.loads(row_file(CLASS_G_ROW).read_text())
    (bare := tmp_path / "row.json").write_text(json.dumps({**w, "engine": {k: v for k, v in w["engine"].items() if k != "revision"}}))
    monkeypatch.setattr(workloads, "row_file", lambda row: bare)
    monkeypatch.setattr(tempfile, "mkdtemp", lambda prefix: str(tmp_path))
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



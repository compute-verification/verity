"""The GLM-5.3 and DeepSeek-V4-Pro bf16 GEMM capture without a GPU: its comparison jobs over operands and words made here (the
kernels' words stood in for by the models), a dotprod whose K loop ends in a tail tile and a ragged round, a flipped word found and
located, the dotprod's contraction decided by the stress rows, the gate's kernel record at each model's gate, each model's cases,
the absorb weights' served layout, the environment and the configuration read back, vLLM's own process groups, the bindings, the verdict per case and per model, the second process
under the default configuration, and `main` end to end (the GPU run is `tests/properties/glm53_bf16_gemm_capture_gpu.py --out ...`
on an H200)."""
from __future__ import annotations

import contextlib
import copy
import json
import os
import re
from typing import Any

import numpy as np
import pytest
import torch

from tests import fake_vllm
from tests.properties import glm53_bf16_gemm_capture_gpu as X
from verity_vllm.definitions.registry import bf16_gemm_check as BC
from verity_vllm.definitions.registry import mla_check as MK
from verity_vllm.engine.env import SERVED_DEFAULTS
from verity_vllm.records.property_record import REGISTRY, digest_of, seal

DOTPROD = {"kind": "dotprod", "BS": 32, "VEC": 8}
SPLITK = {"kind": "splitk", "SPLIT_K": 2, "TILE_K": 128, "WARPS": 2}
CUBLAS = {"kind": "cublas"}
#: at BS 32: one main tile (8 x 32), one tail tile at half width (4 x 32) and two scalar rounds, the last ragged, as DeepSeek-V4-Pro's
#: K 7168 at BS 256 ends in a tail tile
TAIL_K = 8 * 32 + 4 * 32 + 37


def _words(rng, shape, scale: float) -> np.ndarray:
    return (MK.u32(rng.standard_normal(shape).astype(np.float32) * np.float32(scale)) >> 16).astype(np.uint16)


def _x(rng, M: int, K: int, stress: str = "row3") -> np.ndarray:
    """The capture's activation: normal rows, and 2^-122 times a normal row at row 3 (`row3`), at every row (`all`) or nowhere."""
    x = _words(rng, (M, K), 1.0)
    if stress == "all":
        return _words(rng, (M, K), X.STRESS_SCALE)
    if stress == "row3" and M > 3:
        x[3] = _words(rng, (K,), X.STRESS_SCALE)
    return x


def _job(tmp_path, kind: str, *, M: int = 5, fma: int = 1, stress: str = "row3", flip: tuple | None = None) -> dict:
    """One launch's job with the kernel's words made by the model it binds: a GLM-5.3 gate launch on `DOTPROD` / `SPLITK` /
    `CUBLAS`, a DeepSeek-V4-Pro one on `DOTPROD` at `TAIL_K` (`tail`), a linear, a DeepSeek-V4-Pro compressor GEMM (`f32out`), or
    a two-head bmm."""
    rng = np.random.default_rng(3)
    d = tmp_path / f"{kind}_{M}_{fma}_{stress}_{flip}"
    if kind == "bmm":
        a, b = _x(rng, 2 * M, 32, stress).reshape(2, M, 32), _words(rng, (2, 32, 3), 2.0 ** -5)
        out = BC.bmm_rows(a, b)
        if flip:
            out[flip] ^= 1
        return {"model": "glm53", "phase": "bmm", "case": "v_absorb", "M": M, "K": 32, "N": 3, "kernel": None,
                "paths": X._save(d, a=a, b=b, out=out)}
    K, N = {"splitk": (512, 16), "tail": (TAIL_K, 16)}.get(kind, (256, 16))
    x, w = _x(rng, M, K, stress), _words(rng, (N, K), 2.0 ** -6)
    dot = lambda: BC.dotprod_rows(x, w, BS=32, VEC=8, FMA=fma)                    # noqa: E731
    out = {"dotprod": dot, "tail": dot, "splitk": lambda: BC.splitk_rows(x, w, 2, 128, 2), "cublas": lambda: BC.f32out_rows(x, w),
           "f32out": lambda: BC.f32out_rows(x, w), "linear": lambda: BC.linear_rows(x, w)}[kind]()
    if flip:
        out[flip] ^= 1
    phase = kind if kind in ("linear", "f32out") else "router"
    return {"model": "dsv4-pro" if kind in ("tail", "f32out") else "glm53", "phase": phase,
            "case": {"linear": "lm_head.shard", "f32out": "compressor.kv_score.c4"}.get(kind, "mlp.gate"), "M": M, "K": K, "N": N,
            "kernel": {"dotprod": DOTPROD, "tail": DOTPROD, "splitk": SPLITK, "cublas": CUBLAS}.get(kind),
            "paths": X._save(d, x=x, w=w, out=out)}


def _total(results: list[dict]) -> dict:
    assert not [r for r in results if "error" in r], results
    return {k: sum(r[k] for r in results) for k in X.TOTALS}


def _sampled(M: int, cols: int) -> int:
    return sum(len({0, cols - 1, (r * 7919) % cols}) for r in sorted({0, 3, M - 1}))


@pytest.mark.parametrize("kind", ["dotprod", "tail", "splitk", "cublas", "linear", "f32out", "bmm"])
def test_each_launch_kind_takes_the_kernel_words(tmp_path, kind: str) -> None:
    jobs = X.jobs_of(_job(tmp_path, kind))
    assert sorted(r for j in jobs for r in j["reference_rows"]) == [0, 3, 4]
    t = _total([X.compare(j) for j in jobs])
    cols = 6 if kind == "bmm" else 16
    per_model = 2 if kind in ("dotprod", "tail") else 1
    assert t["twin_mismatch"] == 0 and t["reference_coords"] == per_model * _sampled(5, cols)
    if kind in ("dotprod", "tail"):
        assert (t["words"], t["dotprod_words"], t["fma1_mismatch"]) == (0, 5 * cols, 0) and t["fma0_mismatch"] == t["fma_differ"] > 0
    else:
        assert (t["words"], t["mismatch"], t["dotprod_words"]) == (5 * cols, 0, 0)
    if kind == "tail":
        assert len(BC.dotprod_rounds(TAIL_K, 32, 8)) == 8 + 4 + 2


@pytest.mark.parametrize("kind,flip,where", [("linear", (2, 4), (2, 4)), ("splitk", (4, 15), (4, 15)), ("f32out", (0, 3), (0, 3)),
                                             ("bmm", (1, 2, 1), (2, 4))])
def test_a_flipped_word_is_found_and_located(tmp_path, kind: str, flip: tuple, where: tuple) -> None:
    res = [X.compare(j) for j in X.jobs_of(_job(tmp_path, kind, flip=flip))]
    assert _total(res)["mismatch"] == 1
    first = next(r["first_mismatch"] for r in res if r["first_mismatch"])
    assert (first["row"], first["column"]) == where


@pytest.mark.parametrize("fma", [0, 1])
def test_the_stress_rows_decide_the_dotprod_contraction(tmp_path, fma: int) -> None:
    for stress in ("row3", "all"):
        t = _total([X.compare(j) for j in X.jobs_of(_job(tmp_path, "dotprod", fma=fma, stress=stress))])
        assert t[f"fma{fma}_mismatch"] == 0 and t[f"fma{1 - fma}_mismatch"] == t["fma_differ"] > 0 and X.fma_of(t) == fma
    t = _total([X.compare(j) for j in X.jobs_of(_job(tmp_path, "dotprod", fma=fma, stress="none"))])
    assert t["fma_differ"] == 0 and X.fma_of(t) is None                        # normal rows can't tell the two apart
    assert X.fma_of({**t, "fma_differ": 3, "fma0_mismatch": 1, "fma1_mismatch": 2}) is None


@pytest.mark.parametrize(("K", "splits"), [(6144, 3), (6144, 4), (7168, 2), (7168, 3), (7168, 4), (7168, 5), (12288, 2)])
@pytest.mark.parametrize("output", ["f32", "bf16"])
def test_the_splitk_probe_distinguishes_every_served_hypothesis(K: int, splits: int, output: str) -> None:
    x, w, differ = X.splitk_probe_words(K, splits, output)
    models = BC.cublas_splitk_hypotheses(x[None], w, splits, out=output)
    candidate = models[BC.CUBLAS_SPLITK_HYPOTHESIS]
    assert set(differ) == set(models)
    assert all(not np.array_equal(candidate, words) for name, words in models.items()
               if name != BC.CUBLAS_SPLITK_HYPOTHESIS)
    assert differ[BC.CUBLAS_SPLITK_HYPOTHESIS] == 0
    assert all(v > 0 for k, v in differ.items() if k != BC.CUBLAS_SPLITK_HYPOTHESIS)
    assert ("contiguous-f32-reverse" in models) == (splits > 2)
    assert ("contiguous-f32-tree" in models) == (splits > 3)


def test_the_splitk_probe_unwraps_the_router_output() -> None:
    tensor = object()
    assert X._primary_output(tensor) is tensor
    assert X._primary_output((tensor, {"metadata": True})) is tensor


def test_the_profiler_record_pins_grid_split_count_and_reduction() -> None:
    trace = {"traceEvents": [
        {"cat": "kernel", "name": "nvjet_bz_splitK_TNT",
         "args": {"gridX": 4, "gridY": 3, "gridZ": 8, "blockX": 256, "blockY": 1, "blockZ": 1}},
        {"cat": "kernel", "name": "void cublasLt::splitKreduce_kernel<32>()", "args": {"grid": [12, 1, 1]}},
    ]}
    got = X._profile_record(trace)
    assert got["ok"] and got["split_k"] == 8
    assert got["launches"][0]["grid"] == [4, 3, 8] and got["launches"][0]["block"] == [256, 1, 1]
    assert got["reduction_kernels"][0]["name"].startswith("void cublasLt::splitKreduce")
    assert not X._profile_record({"traceEvents": trace["traceEvents"][:1]})["ok"]


def test_a_trace_with_no_kernels_fails_the_launch() -> None:
    """The scan's in-process profiler sessions left Kineto returning empty traces to all 77 later
    per-launch sessions, and the empty profile passed `ok` while silently dropping the served split-K override, so the
    comparisons modeled serial chains against split-K kernels.  Every GEMM launches at least one kernel: an empty trace is a
    broken profiler and fails the launch, never a quiet model downgrade."""
    empty = X._profile_record({"traceEvents": []})
    assert empty == {"launches": [], "split_k": None, "reduction_kernels": [], "ok": False}
    assert not X._launch_ok({"deterministic": True, "operands_ok": True, "profile": empty})


def test_cutedsl_splitk_is_not_a_profiled_cublas_split() -> None:
    trace = {"traceEvents": [
        {"cat": "kernel", "name": "kernel_cutlass_kernel_vllmmodel_executorkernelslinearcute_dsl_ll_bf16_splitkLLBf16SplitK",
         "args": {"grid": [1, 16, 6]}},
    ]}
    got = X._profile_record(trace)
    assert got["ok"] and got["split_k"] is None and got["reduction_kernels"] == []


def test_cutedsl_dispatch_wins_over_legacy_profile_split_count(tmp_path) -> None:
    job = _job(tmp_path, "splitk")
    job["split_k"] = SPLITK["SPLIT_K"]              # v3 used to mistake this profiler field for a cuBLAS route
    assert X._cublas_split_k(job) is None
    t = _total([X.compare(j) for j in X.jobs_of(job)])
    assert (t["words"], t["mismatch"], t["twin_mismatch"]) == (5 * 16, 0, 0)


def test_the_default_cublas_split_counts_are_pinned_by_shape_and_m() -> None:
    assert [BC.default_cublas_split_k("router", M, 6144, 256) for M in (17, 32, 128, 256)] == [4, 4, 4, 3]
    assert [BC.default_cublas_split_k("router", M, 7168, 384) for M in (17, 32, 128, 256)] == [5, 5, 4, 4]
    assert [BC.default_cublas_split_k("linear", M, 6144, 160) for M in X.LINEAR_M] == [4] * len(X.LINEAR_M)
    assert [BC.default_cublas_split_k("linear", M, 7168, 64) for M in X.LINEAR_M] == [5] * len(X.LINEAR_M)
    assert BC.default_cublas_split_k("f32out", 256, 7168, 2048) is None       # c4 M256 is the non-split kernel
    assert [BC.default_cublas_split_k("f32out", M, 7168, 2048) for M in (1, 4, 16, 128)] == [3, 3, 3, 2]
    assert [BC.default_cublas_split_k("f32out", M, 7168, 1024) for M in X.LINEAR_M] == [5, 5, 5, 3, 2]
    assert [BC.default_cublas_split_k("f32out", M, 7168, 512) for M in X.LINEAR_M] == [5, 5, 5, 3, 3]


def test_the_route_table_covers_every_decode_batch_once() -> None:
    """Each shape's runs tile its scanned M range (the router's from 17, past the ll_bf16 tier) with no gap or overlap."""
    top = BC.CUBLAS_ROUTES["m_max"]
    for key, runs in BC.CUBLAS_ROUTES["routes"].items():
        lo = 17 if key.startswith("router") else 1
        assert [r[0] for r in runs] == [lo] + [r[1] + 1 for r in runs[:-1]] and runs[-1][1] == top, key
        assert all(r[0] <= r[1] and (r[2] is None or 1 < r[2] <= int(key.split()[1]) // 16) for r in runs), key


def _table_scans(cut: int = 700) -> list[dict]:
    """The committed route table as `--scan-run` processes write it: one served-default scan.json document per model and tabled
    phase, the linear ones cut again at M = `cut` (a run across it ends in one document and resumes in the next), and a bmm
    case beside them, which the table does not hold."""
    cond = BC.ROUTE_CONDITIONS
    config = {k: cond[k] for k in ("torch", "cublas_version", *X.REDUCED, "preferred_blas_library", "env")} | {"ok": True}
    device = {k: cond[k] for k in ("device", "compute_capability", "multiprocessors")}
    docs: list[dict[str, Any]] = []
    for model, m in X.MODELS.items():
        for phase in X.TABLED:
            names = ["mlp.gate"] if phase == "router" else [n for n, _, _ in getattr(m, phase)]
            for lo, hi in ([(1, cut), (cut + 1, None)] if phase == "linear" else [(1, None)]) if names else []:
                cases = {f"{model}/{phase}/{n}": {"ok": True, "routes": [
                    [max(r[0], lo), r[1] if hi is None else min(r[1], hi), r[2]]
                    for r in BC.CUBLAS_ROUTES["routes"][X.route_key(model, phase, n)] if r[1] >= lo and (hi is None or r[0] <= hi)]}
                    for n in names}
                docs.append({"ok": True, "served_default": True, "errors": {}, "switch": dict(config), "switch_after": dict(config),
                             "device": dict(device), "cases": cases})
    docs[0]["cases"]["glm53/bmm/q_nope_absorb"] = {"ok": True, "routes": [[1, 3, None]]}
    return docs


def _of_run_record() -> dict[str, Any]:
    """The committed route table less the shapes other runs scanned (`route_records`): what its scans write."""
    others = BC.CUBLAS_ROUTES["route_records"]
    return {**{k: v for k, v in BC.CUBLAS_ROUTES.items() if k != "route_records"},
            "routes": {k: v for k, v in BC.CUBLAS_ROUTES["routes"].items() if k not in others}}


def test_the_route_writer_rebuilds_the_committed_table_from_its_scans() -> None:
    docs = _table_scans()
    assert len(docs) == 7 and sum("/linear/" in k for d in docs for k in d["cases"]) == 8
    assert X.route_table(docs, BC.CUBLAS_ROUTES["run_record"]) == _of_run_record()
    assert X.route_table(docs[::-1], BC.CUBLAS_ROUTES["run_record"]) == _of_run_record()


def _router_runs(docs):
    (case,) = [d["cases"][k] for d in docs for k in d["cases"] if k == "dsv4-pro/router/mlp.gate"]
    return case["routes"]


def _drop_a_run(docs):
    del _router_runs(docs)[1]


def _router_from_1(docs):
    _router_runs(docs)[0][0] = 1


def _one_shape_short(docs):
    _router_runs(docs)[-1][1] -= 1


@pytest.mark.parametrize("break_it, why", [
    (_drop_a_run, "a gap or an overlap"),
    (lambda d: d.append(copy.deepcopy(d[0])), "a gap or an overlap"),
    (_router_from_1, "router 7168 384: a run starts at M=1 where M=17 is next"),
    (_one_shape_short, "the shapes' runs stop at different M"),
    (lambda d: d[2].update(ok=False), "scan 2 is not ok"),
    (lambda d: d[2].update(served_default=False), "split-K-off switch"),
    (lambda d: d[3]["switch"].update(torch="2.14.0+cu130") or d[3]["switch_after"].update(torch="2.14.0+cu130"), "scan 3 ran under"),
    (lambda d: d[1]["switch_after"].update(cublas_version=120902), "configuration moved during the scan"),
    (lambda d: d.clear(), "no scan holds"),
])
def test_the_route_writer_refuses_scans_that_are_not_one_tiling_under_one_set_of_conditions(break_it, why) -> None:
    docs = _table_scans()
    break_it(docs)
    with pytest.raises(ValueError, match=why.replace("(", r"\(")):
        X.route_table(docs, BC.CUBLAS_ROUTES["run_record"])


def test_write_routes_writes_the_table_the_loader_reads(tmp_path) -> None:
    paths = []
    for i, doc in enumerate(_table_scans(cut=1200)):
        (p := tmp_path / f"s{i}" / "scan.json").parent.mkdir()
        p.write_text(json.dumps(doc))
        paths.append(str(p))
    rr = BC.CUBLAS_ROUTES["run_record"]
    assert X.main(["--write-routes", *paths, "--run-record", rr, "--out", str(tmp_path)]) == 0
    text = (tmp_path / "cublas_routes.json").read_text()
    assert json.loads(text) == _of_run_record() and len(text.splitlines()) == 8 + len(_of_run_record()["routes"])
    with pytest.raises(ValueError, match="not an art: id"):
        X.main(["--write-routes", *paths, "--run-record", "r20261107-000000-0000", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        X.main(["--write-routes", *paths, "--out", str(tmp_path)])


def test_a_scan_with_no_case_is_refused_before_it_starts(tmp_path) -> None:
    """DeepSeek-V4-Pro has no absorb bmm: a scan process of that model and phase alone is refused, rather than writing a
    scan of no case that the route writer then refuses as not ok."""
    with pytest.raises(SystemExit):
        X.main(["--scan-run", "--served-default", "--models", "dsv4-pro", "--only", "bmm", "--out",
                str(tmp_path / "s")])
    assert not (tmp_path / "s").exists()


def test_the_default_cublas_route_does_not_confuse_unrecorded_with_non_split() -> None:
    for M in X.LINEAR_M:
        assert BC.default_cublas_route("linear", M, 6144, 160) == ("splitk", {"SPLIT_K": 4})
        assert BC.default_cublas_route("linear", M, 6144, 19360) == BC.default_cublas_route("linear", M, 7168, 16160) == ("non_split", {})
    assert BC.default_cublas_route("linear", 393, 6144, 160) == ("splitk", {"SPLIT_K": 3})
    assert BC.default_cublas_route("linear", BC.CUBLAS_ROUTES["m_max"] + 1, 6144, 19360) is None
    assert BC.default_cublas_route("router", 16, 6144, 256) is None
    assert BC.default_cublas_route("linear", 1, 6144, 161) is None
    assert BC.default_cublas_route("f32out", 256, 7168, 2048) == ("non_split", {})
    assert BC.default_cublas_route("f32out", 128, 7168, 2048) == ("splitk", {"SPLIT_K": 2})


#: GLM-5.3's MTP eh_proj (K 12288, N 6144): the M runs at which its capture's scan saw cuBLAS split K in two; serial elsewhere
EH_PROJ_SPLIT_2 = ((105, 111), (129, 159), (161, 223), (272, 272), (288, 288), (336, 336))


def test_eh_proj_s_route_is_its_capture_s_at_every_m_to_m_max() -> None:
    """Every M a draft step launches eh_proj at, 1 to m_max, has its route, split K in two exactly on the capture's split runs,
    under the run record that scanned it; past m_max none."""
    m_max = BC.CUBLAS_ROUTES["m_max"]
    split = {m for lo, hi in EH_PROJ_SPLIT_2 for m in range(lo, hi + 1)}
    got = {M: BC.default_cublas_route("linear", M, 12288, 6144) for M in range(1, m_max + 1)}
    assert {M for M, r in got.items() if r == ("splitk", {"SPLIT_K": 2})} == split
    assert {M for M, r in got.items() if r == ("non_split", {})} == set(range(1, m_max + 1)) - split
    assert BC.default_cublas_route("linear", m_max + 1, 12288, 6144) is None
    (record,) = [r for k, r in BC.CUBLAS_ROUTES["route_records"].items() if k == "linear 12288 6144"]
    assert re.fullmatch(r"art:[0-9a-f]{64}", record) and record != BC.CUBLAS_ROUTES["run_record"]


def test_scan_routes_merges_adjacent_regimes_of_one_model() -> None:
    regimes: list[dict[str, Any]] = [{"m0": 1, "m1": 3, "split": 4}, {"m0": 4, "m1": 9, "split": 4},
                                     {"m0": 10, "m1": 10, "split": None}, {"m0": 11, "m1": 12, "split": 4}]
    assert X.scan_routes(regimes) == [[1, 9, 4], [10, 10, None], [11, 12, 4]]


def test_the_fit_reads_the_split_count_out_of_the_words() -> None:
    """Past the pins the scan has only the words: over `splitk_count_probe`'s boundary rows and an all-ones activation row the
    fit names exactly the split whose modeled route computes them (bf16 rounding hides the reassociation noise random rows
    leave, so the crafted 1-against-0 differences carry the whole signal there), and names none for a route outside the
    hypothesis family."""
    rng = np.random.default_rng(11)
    K = 512
    probe = BC.splitk_count_probe(K, max_rows=64)
    x = np.vstack([np.full((1, K), 0x3F80, np.uint16), _words(rng, (1, K), 1.0), _words(rng, (2, K), X.STRESS_SCALE)])
    w = np.vstack([probe, _words(rng, (24, K), 2.0 ** -6)])
    for out in ("f32", "bf16"):
        for true in (2, 3, 8, 16):
            got = BC.cublas_splitk_rows(x, w, true, out=out)
            assert BC.fit_cublas_split_k(x, w, got, out=out) == [true], (out, true)
        assert BC.fit_cublas_split_k(x, w, (BC.f32out_rows if out == "f32" else BC.linear_rows)(x, w), out=out) == []
    assert BC.fit_cublas_split_k(x, w, BC.cublas_splitk_rows(x, w, 2, out="f32"), out="f32", candidates=range(40, 50)) == []
    # without the probe, bf16 rounding leaves every candidate fitting these rows: the crafted rows are what decide
    got = BC.cublas_splitk_rows(x[1:], w[len(probe):], 3, out="bf16")
    assert len(BC.fit_cublas_split_k(x[1:], w[len(probe):], got, out="bf16")) > 1


def test_the_count_probe_separates_every_candidate_pair_at_the_served_widths() -> None:
    """The greedy boundary cover stays within the narrowest case's W (N = 64) at both hidden widths, and refuses a row budget
    it cannot meet."""
    for K in (6144, 7168):
        probe = BC.splitk_count_probe(K, max_rows=64)
        assert 0 < probe.shape[0] <= 16
        nonzero = [sorted(np.nonzero(r)[0]) for r in probe.astype(np.uint16)]
        assert all(len(c) == 3 and c[1] - c[0] == 16 and c[2] - c[1] == 16 for c in nonzero)
    with pytest.raises(ValueError, match="rows"):
        BC.splitk_count_probe(7168, max_rows=2)


def test_the_scan_splits_the_trace_on_markers() -> None:
    k = lambda name, ts: {"cat": "kernel", "name": name, "ts": ts, "args": {"grid": [1, 1, 1], "blockX": 32, "blockY": 1, "blockZ": 1}}  # noqa: E731
    mark = lambda ts: k(f"vectorized_elementwise_kernel<4, at::native::{X.MARKER}<float> >", ts)                                         # noqa: E731
    trace = {"traceEvents": [mark(0), k("nvjet_tst_a", 1), mark(2), k("nvjet_bz_splitK_b", 4),
                             k("void cublasLt::splitKreduce_kernel<32>()", 5), mark(6), k("after_the_last_marker", 7)]}
    segments = X.scan_segments(trace, 2)
    assert [[q["name"] for q in s] for s in segments] == [["nvjet_tst_a"], ["nvjet_bz_splitK_b", "void cublasLt::splitKreduce_kernel<32>()"]]
    sigs = [X.scan_signature(s) for s in segments]
    assert [s["reduce"] for s in sigs] == [False, True] and sigs[0]["kernels"] == [{"name": "nvjet_tst_a", "block": [32, 1, 1]}]
    with pytest.raises(ValueError, match="markers"):
        X.scan_segments(trace, 3)


def test_scan_regimes_end_where_the_signature_or_the_words_change() -> None:
    """A kernel switch shows in the signature; a split-count switch is invisible there (grid.z reads 1) and shows only in the
    kept words; either ends a regime."""
    a = {"kernels": [{"name": "a", "block": [128, 1, 1]}], "reduce": True}
    b = {"kernels": [{"name": "b", "block": [128, 1, 1]}], "reduce": False}
    w1: np.ndarray = np.full((2, 4), 7, np.uint32)
    w2: np.ndarray = np.full((2, 4), 9, np.uint32)
    Ms = [256, 257, 258, 259, 260]
    regimes = X.scan_regimes(Ms, [a, a, a, b, b], [w1, w1, w2, w2, w2])
    assert [(r["m0"], r["m1"], r["reduce"]) for r in regimes] == [(256, 257, True), (258, 258, True), (259, 260, False)]
    rec = {"regimes": regimes}
    r257, r259 = X.regime_of(rec, 257), X.regime_of(rec, 259)
    assert r257 is not None and r259 is not None and X.regime_of(rec, 1) is None
    assert (r257["m0"], r259["m0"]) == (256, 259)


def test_the_sweep_takes_one_case_per_model_class_plus_the_envelope() -> None:
    """The box cycles through tens of kernel regimes across 256..1024 (114 on the glm53 gate), but
    their words follow four models (splits 2, 3 and 4, and the serial chain).  The sweep takes each class's first M past the
    covered 256, not both sides of all 113 boundaries, plus the endpoint."""
    regimes: list[dict[str, Any]] = [
        {"m0": 256, "m1": 256, "split": 3}, {"m0": 257, "m1": 400, "split": 4}, {"m0": 401, "m1": 500, "split": 3},
        {"m0": 501, "m1": 980, "split": None}, {"m0": 981, "m1": 1024, "split": 2}]
    assert X.scan_sweep(regimes) == [257, 401, 501, 981, 1024]
    assert X.scan_sweep(regimes[:1]) == [1024]                                  # the covered M 256 adds nothing
    assert [(c["split"], c["m0"], c["regimes"], c["ms"]) for c in X.scan_classes(regimes)] == \
        [(3, 256, 2, 101), (4, 257, 1, 144), (None, 501, 1, 480), (2, 981, 1, 44)]


def test_scan_analyze_reads_each_regimes_model_out_of_the_kept_words(monkeypatch) -> None:
    """Over a synthetic trace: a reduce regime's split count comes from the fit over the probe rows, a reduce-less regime must
    equal the serial chain, matching neither (a bmm reduce among them) fails, and the sweep is one case per class plus the
    endpoint, however many kernel regimes serve each class."""
    rng = np.random.default_rng(5)
    K = 512
    monkeypatch.setattr(X, "SCAN_M", range(256, 262))
    probe = BC.splitk_count_probe(K, max_rows=16)
    xw = np.vstack([np.full((1, K), 0x3F80, np.uint16), _words(rng, (3, K), 1.0)])
    ww = np.vstack([probe, _words(rng, (16 - len(probe), K), 2.0 ** -6)])
    op = {"output": "bf16", "xw": xw, "ww": ww, "serial": BC.linear_rows(xw, ww)}
    split2, split3 = (BC.cublas_splitk_rows(xw, ww, s, out="bf16") for s in (2, 3))
    k = lambda name, reduce: [{"name": name, "block": [128, 1, 1]}] + ([{"name": "splitKreduce", "block": [32, 1, 1]}] if reduce else [])  # noqa: E731
    segments = [k("a", True), k("b", True), k("b", True), k("c", False), k("c", False), k("a", True)]
    rows = [split2, split2, split3, op["serial"], op["serial"], split2]
    rec = X.scan_analyze(op, segments, rows)
    assert [(r["m0"], r["m1"], r["split"], r["modeled"]) for r in rec["regimes"]] == \
        [(256, 256, 2, True), (257, 257, 2, True), (258, 258, 3, True), (259, 260, None, True), (261, 261, 2, True)]
    assert [c["split"] for c in rec["classes"]] == [2, 3, None]
    assert rec["ok"] and rec["sweep"] == [257, 258, 259, X.ENVELOPE]
    bad = X.scan_analyze(op, segments[:5] + [k("a", True)], rows[:5] + [op["serial"]])
    assert not bad["ok"] and not bad["regimes"][-1]["modeled"]                  # a reduce whose words fit no candidate
    monkeypatch.setattr(X, "SCAN_M", range(256, 257))
    bmm = X.scan_analyze({"output": "bf16", "xw": None, "ww": None, "serial": split2}, segments[:1], rows[:1])
    assert not bmm["ok"] and not bmm["regimes"][0]["modeled"]                   # a bmm reduce has no probe to fit
    monkeypatch.setattr(X, "SCAN_M", range(256, 256 + 9))
    churn = X.scan_analyze(op, [k("a", True)] * 9, [BC.cublas_splitk_rows(xw, ww, s, out="bf16") for s in range(2, 11)])
    assert len(churn["classes"]) == 9 > X.MAX_CLASSES                           # more models than the family should ever serve
    assert not churn["ok"] and churn["sweep"] == [X.ENVELOPE]
    monkeypatch.setattr(X, "SCAN_M", range(1, 4))                               # below SCAN_FIT_ROWS a launch keeps only its M rows
    small = X.scan_analyze(op, [k("a", True), k("a", True), k("c", False)], [split2[:1], split2[:2], op["serial"][:3]])
    assert small["ok"] and [(r["m0"], r["m1"], r["split"]) for r in small["regimes"]] == [(1, 1, 2), (2, 2, 2), (3, 3, None)]


def test_the_served_split_prefers_the_pin_and_falls_back_to_the_scan() -> None:
    top = BC.CUBLAS_ROUTES["m_max"]
    assert X.served_split("router", 256, 6144, 256, scan_split=9) == 3         # pinned M: the pin wins
    assert X.served_split("router", top + 1, 6144, 256, scan_split=2) == 2     # past the pins: the scan's fit
    assert X.served_split("router", top + 1, 6144, 256) is None                # neither: the launch fails visibly


def test_the_default_operand_dump_keeps_reduction_routes_and_deduplicates_weights(tmp_path) -> None:
    profile = {"launches": [{"name": "main_splitK", "grid": [4, 8, 1]}],
               "reduction_kernels": [{"name": "splitKreduce_kernel", "grid": [8, 2, 1]}]}
    jobs, launches = [], []
    for M in (1, 4):
        paths = X._save(tmp_path / "scratch" / f"M{M}", x=np.full((M, 8), M, np.uint16),
                        w=np.arange(24, dtype=np.uint16).reshape(3, 8), out=np.full((M, 3), M, np.uint32))
        jobs.append({"model": "glm53", "phase": "linear", "case": "indexer.wk_weights_proj", "M": M, "K": 8, "N": 3,
                     "kernel": None, "paths": paths})
        launches.append({"model": "glm53", "phase": "linear", "case": "indexer.wk_weights_proj", "M": M, "profile": profile})
    out = tmp_path / "out"
    got = X.dump_default_operands(out, jobs, launches)
    manifest = json.loads((out / got["manifest"]).read_text())
    a, b = (manifest["cases"][f"glm53/linear/indexer.wk_weights_proj/M{M}"] for M in (1, 4))
    assert got["cases"] == 2 and a["paths"]["w"] == b["paths"]["w"]
    assert np.array_equal(np.load(out / b["paths"]["x"]), np.full((4, 8), 4, np.uint16))
    assert len(list((out / "default_operands").rglob("w.npy"))) == 1


def test_the_gate_kernel_record_is_dispatch_sm90s() -> None:
    assert X._kernel_of([]) == {"kind": "cublas"}
    dot = {"backend": "dotprod", "bs": 128, "split_k": 0, "num_stages": 0}
    split = {"backend": "splitk", "bs": 0, "split_k": 8, "num_stages": 2}
    assert X._kernel_of([dot]) == X.expected_kernel(1) == X.expected_kernel(4) == X.expected_kernel(3, "dsv4-pro") == \
        {"kind": "dotprod", "BS": 128, "VEC": 8}
    assert X._kernel_of([{**dot, "bs": 256}]) == X.expected_kernel(2, "dsv4-pro") == {"kind": "dotprod", "BS": 256, "VEC": 8}
    assert X._kernel_of([split]) == X.expected_kernel(9) == X.expected_kernel(11) == X.expected_kernel(6, "dsv4-pro") == \
        {"kind": "splitk", "SPLIT_K": 8, "TILE_K": 256, "WARPS": 4}
    assert X.expected_kernel(5)["SPLIT_K"] == X.expected_kernel(16)["SPLIT_K"] == X.expected_kernel(5, "dsv4-pro")["SPLIT_K"] == 6
    assert X.expected_kernel(7, "dsv4-pro")["SPLIT_K"] == X.expected_kernel(16, "dsv4-pro")["SPLIT_K"] == 7
    assert X.expected_kernel(17) == X.expected_kernel(17, "dsv4-pro") == {"kind": "cublas"}
    assert [X.expected_kernel(M, "glm53", 10).get("BS", X.expected_kernel(M, "glm53", 10).get("SPLIT_K")) for M in range(1, 17)] == \
        [256, 128, 256, 256, 6, 6, 6, 6, 8, 6, 6, 8, 6, 6, 6, 8]
    for model, m in X.MODELS.items():                     # each model's router M, quick or not, launch every kernel its gate has
        every = {json.dumps(X.expected_kernel(M, model), sort_keys=True) for M in range(1, BC.LL_MAX_M + 2)}
        for ms in (m.router_m, m.quick_router_m):
            assert {json.dumps(X.expected_kernel(M, model), sort_keys=True) for M in ms} == every


def test_each_model_runs_its_own_gemms() -> None:
    every = X.cases(False, set(X.PHASES), list(X.MODELS))
    keys = [X.case_key(*c) for c in every]
    assert len(keys) == len(set(keys)) == sum(len(m.router_m) + 1 + len(X.LINEAR_M) * (len(m.linear) + len(m.f32out) + len(m.bmm))
                                              for m in X.MODELS.values())
    assert {(m, p) for m, p, _, _ in every} == {("glm53", "router"), ("glm53", "linear"), ("glm53", "bmm"), ("dsv4-pro", "router"),
                                                 ("dsv4-pro", "linear"), ("dsv4-pro", "f32out")}
    assert [c for c in every if c[2] == X.PROBE] == [("glm53", "router", X.PROBE, 1), ("dsv4-pro", "router", X.PROBE, 1)]
    assert X.cases(True, {"f32out"}, ["dsv4-pro"]) == [("dsv4-pro", "f32out", n, M) for n, _, _ in X.MODELS["dsv4-pro"].f32out
                                                      for M in X.QUICK_M]


def test_the_base_cases_and_their_word_counts_are_conserved() -> None:
    """The scan only adds cases: the unswept expected set and each case's compared words stay the base capture's, pinned to
    a GO run (0 of 18,734,624 words different, 7,040 dotprod words), so a collection refactor that
    drops, shrinks or re-models a previously-GO case fails here without a GPU."""
    words: dict[str, int] = {}
    dotprod: dict[str, int] = {}
    for model, phase, case, M in X.cases(False, set(X.PHASES), list(X.MODELS)):
        m = X.MODELS[model]
        key = X.case_key(model, phase, case, M)
        if phase == "router":
            N, dot = m.experts, X.expected_kernel(M, model)["kind"] == "dotprod"
        else:
            N, dot = next(n for nm, _, n in getattr(m, phase) if nm == case), False
        (dotprod if dot else words)[key] = M * N * (X.NHL if phase == "bmm" else 1)
    assert len(words) + len(dotprod) == 76 and sum(words.values()) == 18_734_624 and sum(dotprod.values()) == 7_040
    assert words["glm53/linear/indexer.wk_weights_proj/M16"] == 2_560          # the words the NO-GO run miscompared
    assert words["glm53/router/mlp.gate/M17"] == 4_352
    assert words["glm53/bmm/q_nope_absorb/M256"] == 1_048_576
    assert words["dsv4-pro/f32out/compressor.kv_score.c4/M1"] == 2_048
    assert dotprod[f"glm53/router/{X.PROBE}/M1"] == 256 and dotprod["dsv4-pro/router/mlp.gate/M4"] == 1_536


def test_an_unknown_model_or_phase_is_refused(tmp_path) -> None:
    for flag, value in (("--models", "glm53,qwen3"), ("--only", "router,attention")):
        with pytest.raises(SystemExit, match="unknown"):
            X.main(["--out", str(tmp_path / "out"), "--scratch", str(tmp_path), flag, value])


def test_the_absorb_weights_are_the_served_views() -> None:
    P, V, L = X.QK_NOPE, X.V_HEAD, X.KV_LORA
    kv_b = torch.arange(X.NHL * (P + V) * L, dtype=torch.float32).reshape(X.NHL * (P + V), L)
    uk_t, uv = X.absorb_weights(kv_b)
    assert list(uk_t.shape) == [X.NHL, P, L] and list(uv.shape) == [X.NHL, L, V]
    assert [list(uk_t.stride()), list(uv.stride())] == [X.SERVED_STRIDE["q_nope_absorb"], X.SERVED_STRIDE["v_absorb"]]
    h, p, v, ll = 5, 17, 200, 301
    assert uk_t[h, p, ll] == kv_b[h * (P + V) + p, ll] and uv[h, ll, v] == kv_b[h * (P + V) + P + v, ll]


def _stub_envs(monkeypatch, batch_invariant: bool = False) -> None:
    fake_vllm.install(monkeypatch)["vllm.envs"].VLLM_BATCH_INVARIANT = batch_invariant


def _inherit(monkeypatch) -> dict[str, str]:
    """Every served-default switch and the variant's workspace variables inherited set, the run's own variables touched first so
    the test undoes what `environment` sets."""
    inherited = {**{k: "0" for k in SERVED_DEFAULTS}, **{k: "x" for k in X.SWITCH_ENV}}
    for k, v in inherited.items():
        monkeypatch.setenv(k, v)
    for k in ("TRITON_CACHE_DIR", "VLLM_ENABLE_V1_MULTIPROCESSING"):
        monkeypatch.delenv(k, raising=False)
    return inherited


def test_the_environment_clears_every_switch_and_sets_the_variants(tmp_path, monkeypatch) -> None:
    inherited = _inherit(monkeypatch)
    env, cleared = X.environment(True, tmp_path)
    assert cleared == inherited and not set(X.SWITCH_ENV) & set(env)
    assert not any(k in os.environ for k in inherited) and os.environ["TRITON_CACHE_DIR"] == str(tmp_path)
    inherited = _inherit(monkeypatch)
    env, cleared = X.environment(False, tmp_path)
    assert cleared == inherited and {k: env[k] for k in X.SWITCH_ENV} == {k: os.environ[k] for k in X.SWITCH_ENV} == X.SWITCH_ENV
    assert not any(k in os.environ for k in SERVED_DEFAULTS)


def test_the_configuration_read_back_is_the_served_default_or_the_variant(monkeypatch) -> None:
    """torch's defaults (CPU torch's flags are the same globals), no workspace variable and vLLM not batch invariant: the served
    configuration and not the variant's; any one switch away from it fails the served read-back, and the variant's variables and
    flags together pass the variant's, batch invariance failing both."""
    m = torch.backends.cuda.matmul
    _stub_envs(monkeypatch)
    monkeypatch.setattr(X, "cublas_version", lambda: 130101)
    for k in X.SWITCH_ENV:
        monkeypatch.delenv(k, raising=False)
    rec = X.configuration(True)
    assert rec["ok"] and rec["cublas_version"] == 130101 and rec["env"] == dict.fromkeys(X.SWITCH_ENV)
    assert {k: rec[k] for k in X.REDUCED} == dict.fromkeys(X.REDUCED, "True") and not X.configuration(False)["ok"]
    lt = lambda: "_BlasBackend.Cublaslt"                                                  # noqa: E731
    away = (lambda mp: mp.setenv("CUBLASLT_WORKSPACE_SIZE", "1"), lambda mp: mp.setattr(m, X.REDUCED[0], False),
            lambda mp: mp.setattr(m, X.REDUCED[1], False), lambda mp: mp.setattr(torch.backends.cuda, "preferred_blas_library", lt),
            lambda mp: _stub_envs(mp, batch_invariant=True))
    for i, change in enumerate(away):
        with monkeypatch.context() as mp:
            change(mp)
            assert not X.configuration(True)["ok"], i
    with monkeypatch.context() as mp:
        for k, v in X.SWITCH_ENV.items():
            mp.setenv(k, v)
        for k in X.REDUCED:
            mp.setattr(m, k, False)
        mp.setattr(torch.backends.cuda, "preferred_blas_library", lt)
        assert X.configuration(False)["ok"] and not X.configuration(True)["ok"]
        _stub_envs(mp, batch_invariant=True)
        assert not X.configuration(False)["ok"]


def test_the_process_groups_are_vllms_own_at_world_size_one(tmp_path, monkeypatch) -> None:
    seen = []
    fake = fake_vllm.install(monkeypatch)
    fake.set("vllm.distributed:init_distributed_environment", lambda **kw: seen.append(kw))
    fake.set("vllm.distributed:ensure_model_parallel_initialized", lambda tp, pp: seen.append((tp, pp)))
    X.distributed(tmp_path)
    assert seen == [{"world_size": 1, "rank": 0, "distributed_init_method": f"file://{tmp_path / 'dist_store'}", "local_rank": 0,
                     "backend": "gloo"}, (1, 1)]


def test_the_cublas_version_is_read_from_the_library_torch_mapped(tmp_path, monkeypatch) -> None:
    """A node can carry a system libcublas.so.13 that the linker's search finds while torch runs its wheel's libcublas.so.12."""
    torch_lib = "/venv/site-packages/nvidia/cublas/lib/libcublas.so.12"
    maps = tmp_path / "maps"
    maps.write_text(f"7f00-7f01 r-xp 00000000 08:01 1 /venv/site-packages/nvidia/cublas/lib/libcublasLt.so.12\n"
                    f"7f02-7f03 r-xp 00000000 08:01 2 {torch_lib}\n7f04-7f05 r--p 00001000 08:01 2 {torch_lib}\n"
                    f"7f06-7f07 rw-p 00000000 00:00 0\n")
    assert X.loaded_cublas(str(maps)) == [torch_lib] and X.loaded_cublas(str(tmp_path / "absent")) == []
    opened: list[str] = []
    system_lib = str(tmp_path / "toolkit/lib/libcublas.so.13")
    monkeypatch.setattr(X.ctypes.util, "find_library", lambda name: system_lib)
    monkeypatch.setattr(X, "_load_library", lambda p: opened.append(p))
    assert X.cublas_version(str(maps)) is None and opened == [torch_lib]
    opened.clear()
    X.cublas_version(str(tmp_path / "absent"))
    assert opened[0] == system_lib


def test_the_programs_bind_at_every_models_shapes() -> None:
    """GLM-5.3: the gate, the dotprod at BS 128 and (on cc 10.x) 256 at each FMA, split-K at 6 and 8, two linears and two absorbs;
    DeepSeek-V4-Pro: the gate, the dotprod at BS 128 and 256 at each FMA, split-K at 6, 7 and 8, two linears and three compressor
    GEMMs."""
    got = X.bind_check()
    assert got["ok"] and len(got["bindings"]) == 11 + 13 and len(X.bind_check(["glm53"])["bindings"]) == 11
    hop = "DOT=HopperBF16WgmmaDot16_v1"
    for key in (f"Gemm_v2{{K=6144,N=19360,{hop}}}", f"LlBf16SplitKGemm_v1{{N=256,K=6144,SPLIT_K=8,TILE_K=256,WARPS=4,{hop}}}",
                f"BatchedGemm_v1{{B=8,K=512,N=256,{hop}}}", "LlBf16DotprodGemm_v1{N=384,K=7168,BS=256,VEC=8,FMA=1}",
                f"LlBf16SplitKGemm_v1{{N=384,K=7168,SPLIT_K=7,TILE_K=256,WARPS=4,{hop}}}", f"GemmF32Out_v1{{K=7168,N=2048,{hop}}}",
                f"Gemm_v2{{K=7168,N=16160,{hop}}}", f"Gemm_v2{{K=7168,N=64,{hop}}}"):
        assert got["bindings"][key], key


TOTALS = {"words": 14, "mismatch": 0, "dotprod_words": 4, "fma1_mismatch": 0, "fma0_mismatch": 2, "fma_differ": 2,
          "reference_coords": 4, "twin_mismatch": 0}
NONE = {k: 0 for k in TOTALS}
F32OUT = "dsv4-pro/f32out/compressor.kv_score.c4/M1"


def _doc() -> dict:
    ok = {"deterministic": True, "operands_ok": True}
    g, d = {"model": "glm53"}, {"model": "dsv4-pro"}
    launches = [{**ok, **g, "phase": "router", "case": "mlp.gate", "M": 1, "kernel": {"kind": "dotprod"}, "dispatch_ok": True, "us": 4.0},
                {**ok, **g, "phase": "linear", "case": "lm_head.shard", "M": 1, "us": 9.0},
                {**ok, **g, "phase": "bmm", "case": "v_absorb", "M": 1, "us": 3.0},
                {**ok, **d, "phase": "f32out", "case": "compressor.kv_score.c4", "M": 1, "us": 5.0}]
    comps = [{**g, "phase": "router", "case": "mlp.gate", "M": 1, **NONE, "dotprod_words": 4, "fma0_mismatch": 2, "fma_differ": 2,
              "reference_coords": 1},
             {**g, "phase": "linear", "case": "lm_head.shard", "M": 1, **NONE, "words": 6, "reference_coords": 1},
             {**g, "phase": "bmm", "case": "v_absorb", "M": 1, **NONE, "words": 4, "reference_coords": 1},
             {**d, "phase": "f32out", "case": "compressor.kv_score.c4", "M": 1, **NONE, "words": 4, "reference_coords": 1}]
    doc: dict[str, Any]
    doc = {"schema": X.SCHEMA, "models": list(X.MODELS), "expected": [X._case(x) for x in launches], "gate": {"ok": True}, "errors": {},
           "switch": {"ok": True, "cublas_version": 120900}, "switch_after": {"ok": True},
           "selection": {m: {"ok": True} for m in X.MODELS}, "bind": {"ok": True}, "scan": {"enabled": False, "cases": {}, "ok": True},
           "launches": launches,
           "comparisons": comps, "totals": dict(TOTALS)}
    doc["fma"] = X.fma_of(doc["totals"])
    doc["cases"] = X.case_verdicts(doc)
    return doc


@pytest.mark.parametrize("path,value", [(("gate", "ok"), False), (("errors", "glm53/router/x"), "boom"), (("switch", "ok"), False),
                                        (("switch_after", "ok"), False), (("selection", "dsv4-pro", "ok"), False), (("selection",), {}), (("bind", "ok"), False),
                                        (("totals", "mismatch"), 1), (("totals", "reference_coords"), 0),
                                        (("totals", "twin_mismatch"), 1), (("fma",), None), (("launches", 0, "dispatch_ok"), False),
                                        (("launches", 1, "deterministic"), False), (("launches", 3, "operands_ok"), False),
                                        (("scan", "ok"), False)])
def test_the_verdict_needs_every_check(path: tuple, value) -> None:
    assert X._verdict(_doc())
    doc = copy.deepcopy(_doc())
    node = doc
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    assert not X._verdict(doc)
    assert not X._verdict({**_doc(), "launches": _doc()["launches"][:3]})      # a run without an expected case is not a GO


def test_each_case_has_its_own_verdict() -> None:
    doc = _doc()
    assert {k: c["ok"] for k, c in doc["cases"].items()} == {"glm53/router/mlp.gate/M1": True, "glm53/linear/lm_head.shard/M1": True,
                                                             "glm53/bmm/v_absorb/M1": True, F32OUT: True}
    doc["comparisons"][1]["mismatch"] = 1
    doc["errors"]["glm53/bmm/q_nope_absorb/M4/compare"] = "boom"
    doc["errors"]["glm53/bmm/v_absorb/M16"] = "boom"                            # M16's error is not M1's
    doc["errors"]["selection/dsv4-pro"] = "boom"                                # not a case
    doc["fma"] = 0                                                              # a dotprod launch whose words are not the run's fma
    got = X.case_verdicts(doc)
    assert {k: c["ok"] for k, c in got.items()} == {"glm53/router/mlp.gate/M1": False, "glm53/linear/lm_head.shard/M1": False,
                                                    "glm53/bmm/v_absorb/M1": True, F32OUT: True, "glm53/bmm/q_nope_absorb/M4": False,
                                                    "glm53/bmm/v_absorb/M16": False}


def test_each_model_has_its_own_verdict() -> None:
    doc = _doc()
    assert X.model_verdicts(doc) == {"glm53": True, "dsv4-pro": True}
    doc["cases"][F32OUT]["ok"] = False
    assert X.model_verdicts(doc) == {"glm53": True, "dsv4-pro": False} and not X._verdict(doc)
    doc = _doc()
    doc["expected"].append("glm53/bmm/q_nope_absorb/M1")                       # expected and never launched
    assert X.model_verdicts(doc) == {"glm53": False, "dsv4-pro": True} and not X._verdict(doc)


def test_the_default_run_is_a_second_process(tmp_path, monkeypatch) -> None:
    """The second process gets `--served-default --no-default`, the same models and its own out directory; its cases that are not
    GO are the cases the default configuration changes, its configuration read back before and after its launches and the
    switches it cleared come back into the outer record, and the switch's cost is each case's time over the default's."""
    seen = {}
    lm, va = "glm53/linear/lm_head.shard/M1", "glm53/bmm/v_absorb/M1"
    served, after = {"cublas_version": 120900, "ok": True}, {"cublas_version": 120900, "ok": False}

    def fake_run(argv, capture_output, text, cwd):
        seen["argv"] = argv
        sub = tmp_path / "served_default"
        sub.mkdir()
        cases = {lm: {"ok": False, "us": 6.0}, va: {"ok": True, "us": 3.0}}
        (sub / X.RECORD).write_text(json.dumps({"ok": False, "digest": "d", "errors": {}, "cases": cases, "launches": [],
                                                "switch": served, "switch_after": after,
                                                "env_cleared": {"VLLM_BATCH_INVARIANT": "1"}, "model_verdicts": {"glm53": False},
                                                "splitk_hypotheses": {}}))
        return type("P", (), {"returncode": 1, "stdout": "out", "stderr": ""})()

    monkeypatch.setattr(X.subprocess, "run", fake_run)
    a = X.argparse.Namespace(workers=3, only="linear,bmm", models="glm53", min_driver=575, want_cc="9.0", want_sms=132, scratch=None,
                             quick=True, dump_operands=True, no_scan=True)
    got = X.default_run(a, tmp_path)
    argv = seen["argv"]
    assert {"--served-default", "--no-default", "--quick", "--dump-operands", "--no-scan"} <= set(argv)
    assert argv[argv.index("--out") + 1] == str(tmp_path / "served_default") and argv[argv.index("--models") + 1] == "glm53"
    assert got["changed"] == [lm] and got["us"][va] == 3.0
    assert (got["switch"], got["switch_after"], got["env_cleared"]) == (served, after, {"VLLM_BATCH_INVARIANT": "1"})
    doc = {"served_default": got, "cases": {lm: {"us": 9.0}, va: {"us": 3.0}}}
    assert X._cost(doc) == {lm: 1.5, va: 1.0}


def test_main_end_to_end_on_stubbed_launches(tmp_path, monkeypatch, capsys) -> None:
    """`main` with the GPU's pieces stood in for (gate, switch, selection, the launches as kernel words made here, the default run)
    and vLLM's config module stubbed: the comparison jobs through the spawned worker pool, the decided fma, the per-case and
    per-model verdicts, `--models`, the sealed record and the exit status, so a slip in the orchestration shows here and not in the
    H200's hour."""
    fake = fake_vllm.install(monkeypatch, extra=["vllm.config:CompilationConfig", "vllm.config:VllmConfig"])
    fake.set("vllm.config:CompilationConfig", lambda **kw: kw)
    fake.set("vllm.config:VllmConfig", lambda **kw: kw)
    fake.set("vllm.config:set_current_vllm_config", lambda cfg: contextlib.nullcontext())
    inherited = _inherit(monkeypatch)
    monkeypatch.setattr(X.C, "gate", lambda *a: {"ok": True})
    monkeypatch.setattr(X.G, "_environment", lambda: {})
    monkeypatch.setattr(X, "switch", lambda served_default: {"ok": True, "cublas_version": 120900})
    after = {"ok": True}

    def configuration(served_default):
        assert not served_default and not any(k in os.environ for k in SERVED_DEFAULTS)
        return after

    monkeypatch.setattr(X, "configuration", configuration)
    monkeypatch.setattr(X, "distributed", lambda work: None)
    monkeypatch.setattr(X, "make_gate", lambda model: object())
    monkeypatch.setattr(X, "selection", lambda gate: {"ok": True})
    todo = [("glm53", "router", "mlp.gate", 5), ("glm53", "router", "mlp.gate", 6), ("glm53", "linear", "lm_head.shard", 5),
            ("glm53", "bmm", "v_absorb", 5), ("dsv4-pro", "router", "mlp.gate", 5), ("dsv4-pro", "f32out", "compressor.kv_score.c4", 5)]
    monkeypatch.setattr(X, "cases", lambda quick, only, models: [c for c in todo if c[0] in models])
    jobs = {("glm53", "router", 5): _job(tmp_path, "dotprod", fma=0), ("glm53", "router", 6): _job(tmp_path, "splitk", M=6),
            ("glm53", "linear", 5): _job(tmp_path, "linear", flip=(1, 2)), ("glm53", "bmm", 5): _job(tmp_path, "bmm"),
            ("dsv4-pro", "router", 5): _job(tmp_path, "tail", fma=0), ("dsv4-pro", "f32out", 5): _job(tmp_path, "f32out")}

    def launch(work, weights, gates, model, phase, name, M, seed, served_default, scan_split=None):
        job = jobs[(model, phase, M)]
        rec = {"model": model, "phase": phase, "case": name, "M": M, "K": job["K"], "N": job["N"], "deterministic": True,
               "operands_ok": True, "us": 2.0}
        if phase == "router":
            rec.update(kernel=job["kernel"], dispatch_ok=True)
        return rec, {**job, "case": name}

    monkeypatch.setattr(X, "launch", launch)
    monkeypatch.setattr(X, "default_run", lambda a, outdir: {"ok": False, "changed": ["glm53/router/mlp.gate/M6"],
                                                             "us": {"glm53/router/mlp.gate/M5": 1.0}})
    out = tmp_path / "out"
    assert X.main(["--out", str(out), "--scratch", str(tmp_path), "--workers", "1", "--no-scan"]) == 1
    doc = json.loads((out / X.RECORD).read_text())
    assert doc["digest"] == digest_of(doc) and doc["ok"] is False and not doc["errors"] and doc["fma"] == 0
    assert {k: c["ok"] for k, c in doc["cases"].items()} == {"glm53/router/mlp.gate/M5": True, "glm53/router/mlp.gate/M6": True,
                                                             "glm53/linear/lm_head.shard/M5": False, "glm53/bmm/v_absorb/M5": True,
                                                             "dsv4-pro/router/mlp.gate/M5": True,
                                                             "dsv4-pro/f32out/compressor.kv_score.c4/M5": True}
    assert doc["model_verdicts"] == {"glm53": False, "dsv4-pro": True} and doc["expected"] == [X.case_key(*c) for c in todo]
    assert doc["totals"]["mismatch"] == 1 and doc["switch_cost"] == {"glm53/router/mlp.gate/M5": 2.0}
    assert doc["env"]["CUBLAS_WORKSPACE_CONFIG"] == ":16:8" and "VLLM_BATCH_INVARIANT" not in doc["env"]
    assert doc["env_cleared"] == inherited and doc["switch_after"] == after
    printed = capsys.readouterr().out
    assert "case glm53/linear/lm_head.shard/M5" in printed and "GLM53-BF16-GEMM NO-GO" in printed and "fma=0" in printed
    assert "glm53=NO-GO dsv4-pro=GO" in printed
    assert X.main(["--out", str(out), "--scratch", str(tmp_path), "--workers", "1", "--no-default", "--no-scan",
                   "--models", "dsv4-pro"]) == 0
    doc = json.loads((out / X.RECORD).read_text())
    assert doc["models"] == ["dsv4-pro"] and doc["model_verdicts"] == {"dsv4-pro": True} and len(doc["cases"]) == 2
    assert "GLM53-BF16-GEMM GO" in capsys.readouterr().out
    jobs[("glm53", "linear", 5)] = _job(tmp_path, "linear")
    monkeypatch.setattr(X, "default_run", lambda a, outdir: {"ok": True, "changed": [],
                                                             "us": {"glm53/router/mlp.gate/M5": 1.0}})
    assert X.main(["--out", str(out), "--scratch", str(tmp_path), "--workers", "1", "--no-default", "--no-scan"]) == 0
    assert "GLM53-BF16-GEMM GO" in (printed := capsys.readouterr().out) and "glm53=GO dsv4-pro=GO" in printed
    after["ok"] = False                                     # something the launches imported set a switch back
    assert X.main(["--out", str(out), "--scratch", str(tmp_path), "--workers", "1", "--no-default", "--no-scan"]) == 1
    doc = json.loads((out / X.RECORD).read_text())
    assert doc["switch_after"] == {"ok": False} and all(c["ok"] for c in doc["cases"].values()) and doc["ok"] is False


def test_the_scan_extends_the_sweep_through_main(tmp_path, monkeypatch) -> None:
    """The scan's boundary Ms join the expected cases, each extended launch gets the scan's fitted split for its regime (None
    past the reduce regime), and the scan record is sealed into the document."""
    fake = fake_vllm.install(monkeypatch, extra=["vllm.config:CompilationConfig", "vllm.config:VllmConfig"])
    fake.set("vllm.config:CompilationConfig", lambda **kw: kw)
    fake.set("vllm.config:VllmConfig", lambda **kw: kw)
    fake.set("vllm.config:set_current_vllm_config", lambda cfg: contextlib.nullcontext())
    _inherit(monkeypatch)
    monkeypatch.setattr(X.C, "gate", lambda *a: {"ok": True})
    monkeypatch.setattr(X.G, "_environment", lambda: {})
    monkeypatch.setattr(X, "switch", lambda served_default: {"ok": True, "cublas_version": 120900})
    monkeypatch.setattr(X, "configuration", lambda served_default: {"ok": True})
    monkeypatch.setattr(X, "distributed", lambda work: None)
    monkeypatch.setattr(X, "make_gate", lambda model: object())
    monkeypatch.setattr(X, "selection", lambda gate: {"ok": True})
    monkeypatch.setattr(X, "cases", lambda quick, only, models: [("glm53", "linear", "lm_head.shard", 5)])
    rec = {"m": [256, 1024], "output": "bf16", "ok": True, "sweep": [613, 614, 1024],
           "classes": [{"split": 4, "m0": 256, "regimes": 1, "ms": 358}, {"split": None, "m0": 614, "regimes": 1, "ms": 411}],
           "regimes": [{"m0": 256, "m1": 613, "reduce": True, "kernels": [], "split_fits": [4], "split": 4},
                       {"m0": 614, "m1": 1024, "reduce": False, "kernels": [], "split_fits": [], "split": None}]}
    scan_doc = {"ok": True, "returncode": 0, "switch": {"ok": True}, "switch_after": {"ok": True}, "env_cleared": {}, "errors": {},
                "cases": {"glm53/linear/lm_head.shard": rec}}
    monkeypatch.setattr(X, "scan_subprocess", lambda a, outdir: scan_doc)
    seen = {}

    def launch(work, weights, gates, model, phase, name, M, seed, served_default, scan_split=None):
        seen[M] = scan_split
        job = {**_job(tmp_path, "linear", M=M), "case": name}
        return {"model": model, "phase": phase, "case": name, "M": M, "K": job["K"], "N": job["N"], "deterministic": True,
                "operands_ok": True, "us": 2.0}, job

    monkeypatch.setattr(X, "launch", launch)
    out = tmp_path / "out"
    X.main(["--out", str(out), "--scratch", str(tmp_path), "--workers", "1", "--no-default", "--models", "glm53"])
    doc = json.loads((out / X.RECORD).read_text())
    keys = [f"glm53/linear/lm_head.shard/M{M}" for M in (5, 613, 614, 1024)]
    assert doc["expected"] == keys and sorted(doc["cases"]) == sorted(keys)
    assert seen == {5: None, 613: 4, 614: None, 1024: None}
    assert doc["scan"] == {"enabled": True, "cases": {"glm53/linear/lm_head.shard": rec}, "ok": True,
                           "switch": {"ok": True}, "switch_after": {"ok": True}, "env_cleared": {}, "returncode": 0}
    assert all(c["ok"] for c in doc["cases"].values()) and not doc["errors"]
    assert doc["digest"] == digest_of(doc)
    scan_doc["ok"] = False
    scan_doc["errors"] = {"glm53/bmm/v_absorb": "boom"}
    X.main(["--out", str(out), "--scratch", str(tmp_path), "--workers", "1", "--no-default", "--models", "glm53"])
    doc = json.loads((out / X.RECORD).read_text())
    assert doc["scan"]["ok"] is False and doc["errors"]["scan/glm53/bmm/v_absorb"] == "boom" and doc["ok"] is False


def test_the_scan_runs_in_its_own_process(tmp_path, monkeypatch) -> None:
    """The scan's profiler sessions in the capture process left every later per-launch session an empty
    trace.  The scan process gets `--scan-run`, the variant flag and the same models and phases, and its scan.json comes back
    with the subprocess's exit code; a process that left no scan.json is a failed scan, never a quiet pass."""
    seen = {}

    def fake_run(argv, capture_output, text, cwd):
        seen["argv"] = argv
        sub = tmp_path / "scan"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "scan.json").write_text(json.dumps({"ok": True, "cases": {"glm53/linear/lm_head.shard": {"sweep": [1024]}},
                                                   "errors": {}, "switch": {"ok": True}}))
        return type("P", (), {"returncode": 0, "stdout": "scanned", "stderr": ""})()

    monkeypatch.setattr(X.subprocess, "run", fake_run)
    a = X.argparse.Namespace(models="glm53", only="linear", scratch=str(tmp_path), served_default=True)
    got = X.scan_subprocess(a, tmp_path)
    argv = seen["argv"]
    assert {"--scan-run", "--served-default"} <= set(argv) and "--quick" not in argv
    assert argv[argv.index("--out") + 1] == str(tmp_path / "scan") and argv[argv.index("--models") + 1] == "glm53"
    assert got["ok"] is True and got["returncode"] == 0 and (tmp_path / "scan.log").read_text() == "scanned"
    monkeypatch.setattr(X.subprocess, "run",
                        lambda *args, **kw: type("P", (), {"returncode": 1, "stdout": "", "stderr": "died"})())
    got = X.scan_subprocess(X.argparse.Namespace(models="glm53", only="linear", scratch=None, served_default=False), tmp_path)
    assert got["ok"] is False and got["returncode"] == 1 and got["cases"] == {} and "scan" in got["errors"]
    assert not (tmp_path / "scan" / "scan.json").exists()                       # the first call's record never stands in


def test_the_scan_targets_cover_every_gemm_case() -> None:
    got = X.scan_targets(set(X.PHASES), list(X.MODELS))
    assert got == [("glm53", "router", "mlp.gate"), ("glm53", "linear", "lm_head.shard"), ("glm53", "linear", "indexer.wk_weights_proj"),
                   ("glm53", "bmm", "q_nope_absorb"), ("glm53", "bmm", "v_absorb"),
                   ("dsv4-pro", "router", "mlp.gate"), ("dsv4-pro", "linear", "lm_head.shard"),
                   ("dsv4-pro", "linear", "indexer.weights_proj"),
                   ("dsv4-pro", "f32out", "compressor.kv_score.c4"), ("dsv4-pro", "f32out", "compressor.kv_score.c128"),
                   ("dsv4-pro", "f32out", "indexer.compressor.kv_score")]
    assert X.scan_targets({"f32out"}, ["dsv4-pro"]) == [("dsv4-pro", "f32out", n) for n, _, _ in X.MODELS["dsv4-pro"].f32out]


def test_the_record_is_a_registered_property() -> None:
    doc = seal(_doc(), X._verdict(_doc()))
    assert REGISTRY["glm53_bf16_gemm_capture"].schema == X.SCHEMA and doc["ok"] and doc["digest"] == digest_of(doc)

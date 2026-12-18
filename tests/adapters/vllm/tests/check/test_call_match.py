from __future__ import annotations

import json

import pytest

from verity_vllm.check.match import call_match as CM
from verity_vllm.options import UsageError
from verity_vllm.pipeline import cli


def _shard(tmp_path, i, of, exact, reasons):
    d = tmp_path / f"s{i}"
    d.mkdir()
    row = {"exact": exact, "mismatched": 0, "not_evaluated": sum(reasons.values()), "refused": 0, "words": 8 * exact,
           "words_off": 0, "specs": ["RmsNorm_v1"], "reasons": reasons}
    doc = {"capture": "LOG", "shard": [i, of], "fold": {"calls": 9}, "evaluated": exact + sum(reasons.values()),
           "by_launch": [{"step": 0, "layer": 0, "launch": "rms_norm", **row}], "by_role": {"norm.rms": row}}
    (d / "table.json").write_text(json.dumps(doc))
    return str(d)


def test_merge_sums_every_shard_of_one_k(tmp_path):
    shards = [_shard(tmp_path, 0, 2, 3, {"no output snapshot": 1}), _shard(tmp_path, 1, 2, 4, {"no output snapshot": 1})]
    assert cli.main(["call-match", "merge", "--out", str(tmp_path / "m"), *shards]) == 0
    doc = json.loads((tmp_path / "m" / "table.json").read_text())
    assert doc["by_role"]["norm.rms"]["exact"] == 7 and doc["by_role"]["norm.rms"]["reasons"] == {"no output snapshot": 2}
    assert doc["by_launch"][0]["words"] == 56 and doc["evaluated"] == 9


def test_merge_refuses_a_missing_shard(tmp_path):
    with pytest.raises(UsageError, match="every shard"):
        CM.merge(CM.MergeOptions(out=str(tmp_path / "m"), shards=[_shard(tmp_path, 1, 2, 1, {})]))


def test_check_refuses_a_shard_outside_k(tmp_path):
    with pytest.raises(UsageError, match="I/K"):
        CM.check(CM.CheckOptions(capture=str(tmp_path), out=str(tmp_path / "o"), shard="2/2"))


def test_calls_of_one_definition_go_to_a_child_together_and_a_call_evaluated_alone_goes_by_itself():
    from types import SimpleNamespace
    ms = [{"_spec": SimpleNamespace(id=s), "n": i} for i, s in enumerate("AABAAEAB")]
    got = CM.units(ms, 2, lambda m: m["_spec"].id == "E")
    assert [[m["n"] for m in u] for u in got] == [[0, 1], [3, 4], [5], [2, 7], [6]]


def test_a_batch_whose_child_dies_is_evaluated_again_in_halves_and_its_definition_goes_no_larger():
    from types import SimpleNamespace
    ms = [{"_spec": SimpleNamespace(id="A"), "n": i} for i in range(8)]
    largest: dict = {}
    assert CM.halves(ms, {"ok": []}, largest) == [] and CM.halves(ms[:1], {"error": "died (signal 9)"}, largest) == []
    assert CM.halves(ms, {"error": "ValueError: outside the domain"}, largest) == [] and largest == {}
    assert [[m["n"] for m in u] for u in CM.halves(ms, {"error": "died (signal 9)"}, largest)] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert [[m["n"] for m in u] for u in CM.pieces(ms[:6], largest)] == [[0, 1, 2, 3], [4, 5]]
    CM.halves(ms[:4], {"error": "over 64 GiB"}, largest)
    CM.halves(ms, {"error": "died (signal 9)"}, largest)
    assert largest == {"A": 2}


def test_a_childs_room_is_the_least_its_cgroup_and_its_ancestors_may_still_take(tmp_path):
    proc, root = tmp_path / "cgroup", tmp_path / "fs"
    step = root / "slurm" / "job_7" / "step_batch"
    step.mkdir(parents=True)
    for d, limit, used in ((root / "slurm", "max", 50), (root / "slurm" / "job_7", "1000", 300), (step, "max", 100)):
        (d / "memory.max").write_text(limit + "\n")
        (d / "memory.current").write_text(f"{used}\n")
    proc.write_text("0::/slurm/job_7/step_batch\n")
    assert CM._room(proc, root) == 700
    (step / "memory.max").write_text("400\n")
    assert CM._room(proc, root) == 300
    proc.write_text("0::/\n")
    assert CM._room(proc, root) is None
    assert CM._room(tmp_path / "absent", root) is None


def test_a_batch_is_evaluated_in_groups_of_its_operand_bytes_and_an_error_stays_with_its_own_call():
    import numpy as np
    ms = [{"n": i} for i in range(5)]
    groups = []

    def operands(m):
        if m["n"] == 1:
            raise LookupError("operand 0: no snapshot")
        return [np.zeros(4, np.uint64)]

    def run(group, args):
        groups.append([m["n"] for m in group])
        if any(m["n"] == 3 for m in group):
            raise ValueError("outside the domain")
        return [{"agree": True, "n": m["n"]} for m in group]

    got = CM.evaluate_many(ms, operands, run, 64)
    assert groups == [[0, 2], [3, 4], [3], [4]]
    assert got[1] == {"error": "LookupError: operand 0: no snapshot"} and got[3] == {"error": "ValueError: outside the domain"}
    assert [got[i]["ok"]["n"] for i in (0, 2, 4)] == [0, 2, 4]


def test_a_constant_gate_is_no_call():
    from types import SimpleNamespace
    call = {"pattern": "dsa.topk_short_row", "output_views": ["indices"]}
    const = {"pattern": "dsa.topk_short_row", "output_views": [], "const": {"width": 32, "bits": "0x00000021"}}
    assert CM.calls(SimpleNamespace(instances=[const, call])) == [call]


class _Words:
    """Snapshots as one word array per allocation, read through row-major views."""

    def __init__(self, allocs: dict) -> None:
        self.allocs = allocs

    def find(self, view, at=None, before=None):
        return view.alloc if view.alloc in self.allocs else None

    def extract(self, s, view):
        import numpy as np
        return np.asarray(self.allocs[s][view.offset:view.offset + view.numel])


def test_a_wide_gemm_is_held_on_its_argmax_row_and_a_seeded_sample_of_its_rows():
    import numpy as np
    from verity.circuits.defs import bind
    from verity.circuits.evaluation import evaluate_batch

    from verity_vllm.check.match import call_eval
    from verity_vllm.definitions.registry import cublas_bf16 as CB
    from verity_vllm.definitions.registry import hopper
    from verity_vllm.observe.events import ViewDesc
    K, N = 64, 12
    spec = bind(CB.CublasSplitKGemmWord, K=K, N=N, SPLIT_K=4, DOT=hopper.HopperBF16WgmmaDot16)
    assert call_eval.gemm_rows(spec)
    g = np.random.default_rng(1)
    x = (g.integers(0x3C00, 0x3F80, K) | (g.integers(0, 2, K) << 15)).astype(np.uint64)
    w = (g.integers(0x3C00, 0x3F80, N * K) | (g.integers(0, 2, N * K) << 15)).astype(np.uint64)
    y = np.asarray(evaluate_batch(spec, x.reshape(1, -1), w.reshape(1, -1))).reshape(-1).astype(np.uint64)
    m = {"_spec": spec, "event": 5, "output_views": [ViewDesc(3, 0, (N,), (1,), "bfloat16", "cuda:0")],
         "operand_views": [ViewDesc(1, 0, (K,), (1,), "bfloat16", "cuda:0"), ViewDesc(2, 0, (N, K), (K, 1), "bfloat16", "cuda:0")]}
    tw = call_eval.gemm_rows_twin(_Words({2: w, 3: y}), m, x, 4, 0)
    assert tw["agree"] is True and tw["of"] == N and tw["argmax"] in tw["rows"] and 4 <= len(tw["rows"]) <= 5
    bad = y.copy()
    bad[tw["rows"][0]] ^= 1
    assert call_eval.gemm_rows_twin(_Words({2: w, 3: bad}), m, x, 4, 0)["first_diff"] == [tw["rows"][0]]


def test_the_mtp_arms_dry_run_writes_its_plugins_and_drafts_five_tokens_a_step_with_the_draft_phase_recorded(tmp_path, capsys):
    site = tmp_path / "site"
    site.mkdir()
    (site / "dsa_topk.py").write_text("")
    out = tmp_path / "capture"
    assert cli.main(["call-match", "capture", "--out", str(out), "--plugin-site", str(site), "--arm", "served-mtp",
                     "--prompt", "32", "--decode", "1", "--dry-run"]) == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    args = doc["args"]
    assert "--draft" in args and args[args.index("--snapshot-steps") + 1] == "0,1"
    assert 'speculative_config={"method": "mtp", "num_speculative_tokens": 5}' in args and 'kv_cache_dtype="fp8"' in args
    assert doc["env"]["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    ep = (site / "verity_captured_kv_writes-0.0.dist-info" / "entry_points.txt").read_text()
    assert "verity_captured_kv_writes = verity_vllm.engine.captured_kv_writes:register" in ep
    assert json.loads((out / "workload.json").read_text())["requests"][0]["max_tokens"] == 2
    assert not (out / "checkpoint" / "tokenizer.json").exists()


def test_the_triton_arm_records_no_draft_phase_and_writes_no_plugin(tmp_path, capsys):
    site = tmp_path / "site"
    site.mkdir()
    (site / "dsa_topk.py").write_text("")
    assert cli.main(["call-match", "capture", "--out", str(tmp_path / "capture"), "--plugin-site", str(site), "--dry-run"]) == 0
    args = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["args"]
    assert "--draft" not in args and not any("speculative_config" in x for x in args)
    assert [p.name for p in site.iterdir()] == ["dsa_topk.py"]

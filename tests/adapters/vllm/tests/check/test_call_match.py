from __future__ import annotations

import json

import pytest

from verity_vllm.check.match import call_match as CM
from verity_vllm.config import UsageError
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


def test_a_constant_gate_is_no_call():
    from types import SimpleNamespace
    call = {"pattern": "dsa.topk_short_row", "output_views": ["indices"]}
    const = {"pattern": "dsa.topk_short_row", "output_views": [], "const": {"width": 32, "bits": "0x00000021"}}
    assert CM.calls(SimpleNamespace(instances=[const, call])) == [call]

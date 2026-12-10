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


class _Store:
    """Snapshots of one 4-word allocation: none at the writing Call's event, later ones at the given events."""

    def __init__(self, later: dict[int, list[int]]) -> None:
        self.by_alloc = {7: [_Snap(e, w) for e, w in later.items()]}

    def find(self, view, at):
        return None

    def covers(self, s, view) -> bool:
        return True

    def extract(self, s, view):
        return s.words


class _Snap:
    def __init__(self, event: int, words: list[int]) -> None:
        self.event, self.words = event, words


def _write_call():
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import b1
    from verity_vllm.observe.events import ViewDesc
    spec = bind(b1.Embedding, V=2, H=4)
    out = ViewDesc(7, 0, (4,), (1,), "bfloat16", "cuda:0")
    return {"_spec": spec, "event": 10, "output_views": [out], "operand_views": []}


def test_a_call_with_no_snapshot_at_its_event_is_held_to_the_next_before_another_write():
    from verity_vllm.check.match.call_eval import call_twin
    m = _write_call()
    assert call_twin(_Store({12: [1, 2, 3, 4]}), m, [1, 2, 3, 4], {7: [10, 15]}) == {
        "compared": 4, "of": 4, "components": [0], "of_components": 1, "agree": True, "first_diff": [], "late": {0: 12}}
    assert call_twin(_Store({12: [1, 2, 3, 5]}), m, [1, 2, 3, 4], {7: [10, 15]})["agree"] is False
    assert call_twin(_Store({16: [1, 2, 3, 4]}), m, [1, 2, 3, 4], {7: [10, 15]})["why"] == "no output snapshot"

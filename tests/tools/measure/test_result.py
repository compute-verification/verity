from __future__ import annotations

import pytest

from verity_measure import hardware
from verity_measure import result as R


def test_a_record_is_written_whole_and_reads_back(tmp_path):
    numbers = [R.value("rate", "AND gates/s", [1.0, 3.0]), R.Value("share", "of the step", 0.5)]
    r = R.record(tmp_path / "out", "probe", "one-card", {"n": 2}, R.Guard(True, "the sum against a second count"), numbers)
    assert R.Result.from_json((tmp_path / "out" / R.FILE).read_text()) == r
    assert [v.name for v in r.numbers] == ["rate", "share"] and r.numbers[0].n == 2
    assert r.numbers[0].low < 2.0 < r.numbers[0].high and r.numbers[1].low is None
    assert not list((tmp_path / "out").glob("*.tmp.*"))
    assert "guard held" in R.report(r, tmp_path / "out") and "rate = 2" in R.report(r, tmp_path / "out")


def test_a_failed_guard_drops_the_numbers_and_never_computes_them(tmp_path):
    def numbers():
        raise AssertionError("computed")
        yield

    r = R.record(tmp_path, "probe", "one-card", {}, R.Guard(False, "the outputs differ"), numbers())
    assert r.numbers == () and "guard FAILED" in R.report(r, tmp_path)


def test_the_commit_is_the_runs_where_research_shipped_one(monkeypatch):
    monkeypatch.setenv("RESEARCH_SOURCE_SHA", "a" * 40)
    assert R.commit() == ("a" * 40, False)


def test_a_host_with_no_gpu_has_no_card_and_gpus_of_two_cards_are_refused(monkeypatch):
    monkeypatch.setattr(hardware, "gpus", lambda: ((), None))
    assert hardware.card() is None
    with pytest.raises(SystemExit, match="no GPU here"):
        hardware.run_card_sku()
    monkeypatch.setattr(hardware, "gpus", lambda: (("NVIDIA H200", "NVIDIA H200"), "570.1"))
    assert hardware.card() == "NVIDIA H200" and hardware.run_card_sku() == hardware.card_sku("NVIDIA H200")
    monkeypatch.setattr(hardware, "gpus", lambda: (("NVIDIA H200", "NVIDIA H100 80GB HBM3"), "570.1"))
    with pytest.raises(SystemExit, match="several cards"):
        hardware.card()


@pytest.mark.parametrize("name, node", [("NVIDIA H200", "local/h200-sxm-141gb-x1/0"),
                                        ("NVIDIA H100 80GB HBM3", "local/h100-sxm-80gb-x1/0"), (None, "local/cpu/0")])
def test_a_session_registers_its_cards_node_file(name, node):
    assert hardware.session_node(name, 0) == node

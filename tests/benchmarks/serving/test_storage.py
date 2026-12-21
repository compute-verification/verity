"""Storage diagnostics stay independent of job success and never enumerate artifacts."""
import json
import threading

import pytest

from benchmarks.serving import storage


def test_space_retains_peak_and_reports_errors(monkeypatch, tmp_path):
    readings = iter([(100, 20, 75), (100, 60, 35), (100, 10, 85)])

    def usage(path):
        if path == tmp_path:
            return next(readings)
        raise FileNotFoundError

    monkeypatch.setattr(storage.shutil, "disk_usage", usage)
    space = storage.Space()
    space.sample(tmp_path / "missing")
    assert space.initial_available_bytes is None
    for _ in range(3):
        space.sample(tmp_path)
    assert space == storage.Space(samples=3, errors=1, total_bytes=100, initial_available_bytes=75,
                                  minimum_available_bytes=35, peak_used_bytes=60, peak_available_drop_bytes=40)


def test_storage_sample_and_cleanup_on_failure(monkeypatch, tmp_path):
    sampled = threading.Event()
    parent = threading.current_thread()

    def usage(path):
        if parent is not threading.current_thread():
            sampled.set()
        return 1000, 100, 900

    monkeypatch.setattr(storage.shutil, "disk_usage", usage)
    with pytest.raises(RuntimeError, match="phase failed"):
        with storage.monitor(tmp_path, tmp_path, interval=0.01):
            assert sampled.wait(3)
            raise RuntimeError("phase failed")
    result = (tmp_path / "storage.json").read_text()
    assert str(tmp_path) not in result
    mounts = json.loads(result)["mounts"]
    assert set(mounts) == {"scratch", "shm", "output"}
    assert all(row["samples"] >= 3 and row["errors"] == 0 for row in mounts.values())


def test_no_space_does_not_replace_session_error(tmp_path, monkeypatch):
    def full(*args):
        raise OSError("no room")

    monkeypatch.setattr(storage, "write_json", full)
    with pytest.raises(ValueError, match="record failed"):
        with storage.monitor(tmp_path, tmp_path):
            raise ValueError("record failed")


@pytest.mark.parametrize("enabled", [True, False])
def test_session_storage_opt_in(monkeypatch, tmp_path, enabled):
    from benchmarks.serving import session

    def fake_job(self, env):
        assert self.require_decode_batch and self.resume_every == 4 and self.workloads == "1x62x20/4"
        return 7

    monkeypatch.setattr(session.Job, "__call__", fake_job)
    flags = ["--sample-storage"] if enabled else []
    assert session.main(["job", "--job", "example", "--out", str(tmp_path), "--checkpoint", str(tmp_path),
                         "--phases", "record close replay", "--resume-every", "4", "--require-decode-batch",
                         "--workloads", "1x62x20", "--configuration", "glm53-7l-fp8-b300-tp1-mtp5", *flags]) == 7
    assert (tmp_path / "storage.json").exists() is enabled

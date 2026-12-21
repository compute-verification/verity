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


def test_private_peak_counts_allocated_blocks_once_and_ignores_links(tmp_path):
    scratch = tmp_path / "staged"
    scratch.mkdir()
    data = scratch / "data"
    data.write_bytes(bytes(65536))
    (scratch / "second").hardlink_to(data)
    (scratch / "outside").symlink_to(tmp_path)
    (scratch / "alias").symlink_to(data)
    expected = data.stat().st_blocks * 512
    usage = storage.DirectoryUsage()
    usage.sample(scratch)
    data.write_bytes(b"")
    usage.sample(scratch)
    assert usage == storage.DirectoryUsage(samples=2, peak_allocated_bytes=expected)


def test_worker_placement_uses_assigned_device_and_never_publishes_identifiers(tmp_path, monkeypatch):
    import hashlib
    import sys
    import uuid
    from types import SimpleNamespace

    from verity_vllm.recorder import placement, trace
    from verity_vllm.replay import engine

    ident = uuid.uuid4()
    worker = SimpleNamespace(device="cuda:1", rank=0)
    queried = []

    def properties(device):
        queried.append(device)
        return SimpleNamespace(uuid="GPU-" + str(ident))

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(get_device_properties=properties)))
    monkeypatch.setattr(placement.os, "sched_getaffinity", lambda pid: set(range(12)))
    monkeypatch.setattr(placement, "memory_limit", lambda: 96 << 30)
    monkeypatch.setattr(trace.arming, "armed", lambda _: ())
    monkeypatch.delenv(placement.DIRECTORY, raising=False)
    api = SimpleNamespace(device=lambda _: "device", rank=lambda _: 0)
    serving = SimpleNamespace(api=api)
    assert trace.rank_facts(worker, serving) == (0, "device", ())
    assert queried == []
    with storage.monitor(tmp_path, tmp_path, stage=tmp_path) as env:
        monkeypatch.setenv(placement.DIRECTORY, env[placement.DIRECTORY])
        for _ in range(2):
            assert trace.rank_facts(worker, serving) == (0, "device", ())
            assert engine._armed_in(worker, api, serving) == ()
        (tmp_path / "placement" / "junk.json").write_text(json.dumps({"role": "record", "gpu_uuid_sha256": str(ident)}))
    assert queried == ["cuda:1", "cuda:1"]
    raw = (tmp_path / "storage.json").read_text()
    assert str(ident) not in raw and str(tmp_path) not in raw and "cuda:" not in raw
    doc = json.loads(raw)
    assert doc["workers"] == [dict(role=role, rank=0, gpu_uuid_sha256=hashlib.sha256(ident.bytes).hexdigest(),
                                   affinity_cpus=12, memory_limit_bytes=96 << 30) for role in ("record", "replay")]
    assert set(doc["private_directories"]) == {"scratch", "checkpoint"}
    assert placement.device_digest(ident.bytes) == doc["workers"][0]["gpu_uuid_sha256"]
    assert all(placement.device_digest(x) is None for x in (None, "cuda:0", "GPU-?", bytes(16)))


def test_effective_memory_limit_includes_ancestors_and_rejects_missing_hierarchy(tmp_path):
    from verity_vllm.recorder.placement import memory_limit

    membership = tmp_path / "self"
    membership.write_text("0::/job/step\n")
    step = tmp_path / "job/step"
    step.mkdir(parents=True)
    assert memory_limit(membership, tmp_path) is None
    (step / "memory.max").write_text("max")
    (step.parent / "memory.max").write_text("100")
    assert memory_limit(membership, tmp_path) == 100
    (step / "memory.max").write_text("80")
    assert memory_limit(membership, tmp_path) == 80
    (tmp_path / "memory.max").write_text("60")
    assert memory_limit(membership, tmp_path) == 60
    for invalid in ("0::/../job", "1:memory:/job", "0::/gone"):
        membership.write_text(invalid)
        assert memory_limit(membership, tmp_path) is None


def test_existing_placement_directory_is_never_reused(tmp_path):
    directory = tmp_path / "placement"
    directory.mkdir()
    marker = directory / "marker"
    marker.write_text("untouched")
    with storage.monitor(tmp_path, tmp_path) as env:
        assert env == {}
    assert marker.read_text() == "untouched"
    assert not json.loads((tmp_path / "storage.json").read_text())["workers"]

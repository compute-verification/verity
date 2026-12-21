"""Exercise staging without a network, GPU, or model."""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import pytest

from benchmarks.serving import hub


@pytest.fixture
def snapshot(tmp_path):
    (tmp_path / "config.json").write_bytes(b"config")
    return {"config_sha256": hashlib.sha256(b"config").hexdigest(),
            "safetensors_sha256": {str(i): hashlib.sha256(str(i).encode()).hexdigest() for i in range(141)}}


@pytest.mark.parametrize("defect", ["digest", "download", "read"])
def test_first_failure_stops_queued_transfers(snapshot, tmp_path, monkeypatch, defect):
    # Serialize the fixture to distinguish queued work from in-flight calls.
    monkeypatch.setattr(hub, "ThreadPoolExecutor", lambda _: ThreadPoolExecutor(1))
    calls = []

    def download(name):
        calls.append(name)
        if defect == "download":
            raise OSError("transfer failed")
        (tmp_path / name).write_bytes(b"corrupt")

    def read_error(*args):
        raise OSError("read failed")

    if defect == "read":
        monkeypatch.setattr(hub, "check_shard", read_error)
    monkeypatch.setattr(hub, "transfer", lambda *_: download)
    with pytest.raises(ValueError if defect == "digest" else OSError):
        hub.stage(tmp_path, snapshot, present=False)
    assert calls == ["0"]


def test_incomplete_local_inventory_avoids_full_read(snapshot, tmp_path, monkeypatch):
    (tmp_path / "0").write_bytes(b"0")
    monkeypatch.setattr(hub, "check_shard", lambda *_: pytest.fail("read a shard"))
    with pytest.raises(ValueError, match="shards not the pin"):
        hub.stage(tmp_path, snapshot, present=True)


def test_recheck_config_after_all_shards(snapshot, tmp_path, monkeypatch):
    def download(name):
        (tmp_path / name).write_bytes(name.encode())
        if name == "140":
            (tmp_path / "config.json").write_bytes(b"changed")

    monkeypatch.setattr(hub, "transfer", lambda *_: download)
    with pytest.raises(ValueError, match="config.json"):
        hub.stage(tmp_path, snapshot, present=False)
    assert all((tmp_path / name).exists() for name in snapshot["safetensors_sha256"])


def test_parallel_staging_bounds_transfers_and_verifies_every_file(snapshot, tmp_path, monkeypatch):
    from threading import Event, Lock

    active = peak = 0
    full = Event()
    lock = Lock()
    checked = []
    verify = hub.check_shard

    def download(name):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 8:
                full.set()
        try:
            assert full.wait(5)
            (tmp_path / name).write_bytes(name.encode())
        finally:
            with lock:
                active -= 1

    def check(path, digest):
        with lock:
            checked.append(path.name)
        return verify(path, digest)

    monkeypatch.setattr(hub, "transfer", lambda *_: download)
    monkeypatch.setattr(hub, "check_shard", check)
    hub.stage(tmp_path, snapshot, present=False)
    assert peak == 8 and active == 0
    assert sorted(checked) == sorted(snapshot["safetensors_sha256"])

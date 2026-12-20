"""Inspect the published store without relying on an engine or a model."""
from pathlib import Path

import pytest

from benchmarks.serving import artifacts


def test_only_public_files_and_no_private_traversal(tmp_path, monkeypatch):
    store, out = tmp_path / "store", tmp_path / "out"
    public = {"0/advice", "0/stop", "0/emitted/14", "1/boundaries/0/index.json", "launches/0.jsonl",
              "config.json", "record.json", "close.json", "replay.json"}
    private = {"0/prompts/0", "1/boundaries/0/kv/0", "1/boundaries/1/index.json", "0/emitted/tmp",
               "0/weights", "launches/private.jsonl", "other/advice"}
    for name in public | private:
        path = store / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    (store / "0/emitted/1").symlink_to(store / "0/weights")
    (store / "1/emitted").symlink_to(store / "0/prompts")
    (store / "2").symlink_to(store / "other")
    iterdir = Path.iterdir

    def checked(path):
        assert str(path.relative_to(store)) in {".", "0/emitted", "launches"}
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", checked)
    artifacts.posted(store, out)
    assert {p.read_text() for p in out.rglob("*") if p.is_file()} == public


def test_copy_cache_is_session_local_and_checks_both_files(tmp_path, monkeypatch):
    store, out = tmp_path / "store", tmp_path / "out"
    store.mkdir()
    source, target = store / "record.json", out / "record.json"
    source.write_text("one")
    copies = []
    copy = artifacts.shutil.copyfile

    def counted(src, dst):
        copies.append(src)
        return copy(src, dst)

    monkeypatch.setattr(artifacts.shutil, "copyfile", counted)
    publisher = artifacts.Publisher(store, out)
    publisher.publish()
    publisher.publish()
    assert copies == [source]
    replacement = store / "tmp"
    replacement.write_text("two")
    replacement.replace(source)
    publisher.publish()
    assert target.read_text() == "two"
    target.write_text("damaged")
    publisher.publish()
    assert target.read_text() == "two"
    target.unlink()
    publisher.publish()
    artifacts.posted(store, out)
    assert copies == [source] * 5


def test_failed_copy_retains_last_complete_file_and_can_retry(tmp_path, monkeypatch):
    store, out = tmp_path / "store", tmp_path / "out"
    store.mkdir()
    source = store / "record.json"
    source.write_text("first")
    publisher = artifacts.Publisher(store, out)
    publisher.publish()
    source.write_text("second")

    def fail(src, dst):
        dst.write_text("part")
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(artifacts.shutil, "copyfile", fail)
        with pytest.raises(OSError, match="interrupted"):
            publisher.publish()
    assert [p.read_text() for p in out.iterdir()] == ["first"]
    publisher.publish()
    assert (out / "record.json").read_text() == "second"


def test_refuse_same_directory(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        artifacts.posted(tmp_path, tmp_path)

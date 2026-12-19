import subprocess
from pathlib import Path

import pytest

from verity_bench import jobs
from verity_bench.cli import main

ROOT = Path(__file__).resolve().parents[3]
NAME = "llama32-1b-1gpu-pouw-protocol-served@h100"
SHIPPED = "c" * 40


def _no_git(monkeypatch):
    """A shipped tree, as a Slurm job of VCF's cluster runs it: git can name no commit, and research run's --tree-sha
    exported the shipped one."""

    for name in ("run", "check_output"):
        real = getattr(subprocess, name)

        def refuse(argv, *args, _real=real, _name=name, **kwargs):
            if list(argv)[:1] != ["git"]:
                return _real(argv, *args, **kwargs)
            if _name == "check_output":
                raise subprocess.CalledProcessError(128, argv)
            return subprocess.CompletedProcess(argv, 128, "", "fatal: not a git repository")

        monkeypatch.setattr(subprocess, name, refuse)
    monkeypatch.setenv("RESEARCH_SOURCE_SHA", SHIPPED)
    monkeypatch.setattr(jobs, "lease_host", lambda: False)


@pytest.mark.parametrize("argv", [["--here"], ["--direct", "vy-h100-1"], ["--card", "0"], ["--cores", "0-15"],
                                  ["--end", "2026-11-18T07:13Z"]])
def test_run_takes_no_flag_of_the_launches_it_replaced(monkeypatch, capsys, argv):
    _no_git(monkeypatch)
    monkeypatch.chdir(ROOT)
    with pytest.raises(SystemExit):
        main(["run", NAME, *argv])
    assert "unrecognized arguments" in capsys.readouterr().err


def test_a_tree_git_cant_name_refuses_naming_the_variable_unless_research_run_set_it(tmp_path, monkeypatch):
    monkeypatch.delenv("RESEARCH_SOURCE_SHA", raising=False)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    with pytest.raises(ValueError, match="RESEARCH_SOURCE_SHA is unset, so nothing says which commit this tree is"):
        jobs._commit(tmp_path)
    monkeypatch.setenv("RESEARCH_SOURCE_SHA", SHIPPED)
    assert jobs._commit(tmp_path) == SHIPPED

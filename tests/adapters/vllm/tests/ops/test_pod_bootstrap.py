"""adapters/vllm/ops/pod_bootstrap.sh: the mode switch (gpu / cpu), the staging marker step 3 writes, and the readiness record.

The script is infra (venv, wheels, checkpoints, native taps) and cannot run here; what CAN be checked mechanically is that it parses,
that `--dry-run` resolves the mode the way the header promises (nvidia-smi on PATH -> gpu; absent -> cpu; `--cpu` forces), that a
dry run touches nothing, that step 3 marks a checkpoint staged only when it downloaded and checked it, and that the step-5 readiness
heredoc is valid Python that, in cpu mode, writes a `verity-vllm/readiness/v1` record with `mode: cpu`, `cuda_available`, the CPU
checks and no GPU check, so a GPU-less pod gets its readiness.json instead of dying at step 4 with BOOTSTRAP_FAIL_CUDA."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

VLLM = (Path(__file__).resolve().parents[5] / "adapters" / "vllm")
SCRIPT = VLLM / "verity_vllm" / "ops" / "pod_bootstrap.sh"
TREE = VLLM.parents[1]
BASH = shutil.which("bash") or "/bin/bash"


def _bin(tmp_path: Path, *, nvidia_smi: bool) -> Path:
    """A PATH with only what the argument-parsing prologue needs (`dirname`), plus an optional fake `nvidia-smi`."""
    b = tmp_path / "bin"
    b.mkdir()
    dirname = shutil.which("dirname")
    assert dirname, "dirname not found"
    os.symlink(dirname, b / "dirname")
    if nvidia_smi:
        (b / "nvidia-smi").write_text("#!/bin/sh\necho fake\n")
        (b / "nvidia-smi").chmod(0o755)
    return b


def _dry_run(tmp_path: Path, *args: str, nvidia_smi: bool) -> subprocess.CompletedProcess:
    env = {"PATH": str(_bin(tmp_path, nvidia_smi=nvidia_smi)), "WORK": str(tmp_path / "work"), "HOME": str(tmp_path)}
    return subprocess.run([BASH, str(SCRIPT), "--dry-run", "--out", str(tmp_path / "out"), *args], capture_output=True, text=True, env=env)


def test_script_parses() -> None:
    r = subprocess.run([BASH, "-n", str(SCRIPT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_dry_run_auto_selects_gpu_when_nvidia_smi_present(tmp_path: Path) -> None:
    r = _dry_run(tmp_path, nvidia_smi=True)
    assert r.returncode == 0, r.stderr
    assert "mode=gpu" in r.stdout and "4 native taps (fa2_tap" in r.stdout and r.stdout.rstrip().endswith("BOOTSTRAP-DRY-RUN")
    assert "no nvidia-smi" not in r.stdout


def test_dry_run_auto_selects_cpu_without_nvidia_smi(tmp_path: Path) -> None:
    r = _dry_run(tmp_path, nvidia_smi=False)
    assert r.returncode == 0, r.stderr
    assert "no nvidia-smi on PATH: cpu mode" in r.stdout and "mode=cpu" in r.stdout and "4 native taps SKIPPED (cpu mode)" in r.stdout


def test_cpu_flag_forces_cpu_mode_even_with_a_gpu(tmp_path: Path) -> None:
    r = _dry_run(tmp_path, "--cpu", "--cases", "B0,B1", nvidia_smi=True)
    assert r.returncode == 0, r.stderr
    assert "mode=cpu cases=B0,B1" in r.stdout and "SKIPPED (cpu mode)" in r.stdout


def test_gpu_flag_forces_gpu_mode_without_nvidia_smi(tmp_path: Path) -> None:
    r = _dry_run(tmp_path, "--gpu", nvidia_smi=False)
    assert r.returncode == 0, r.stderr
    assert "mode=gpu" in r.stdout and "no nvidia-smi" not in r.stdout


def test_dry_run_touches_nothing(tmp_path: Path) -> None:
    _dry_run(tmp_path, "--cpu", nvidia_smi=False)
    assert not (tmp_path / "out").exists() and not (tmp_path / "work").exists()


def test_unknown_argument_exits_2(tmp_path: Path) -> None:
    env = {"PATH": str(_bin(tmp_path, nvidia_smi=False)), "HOME": str(tmp_path)}
    r = subprocess.run([BASH, str(SCRIPT), "--tpu"], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "unknown arg --tpu" in r.stderr


def _readiness_source() -> str:
    """The step-5 Python heredoc, as the script feeds it to $PY."""
    text = SCRIPT.read_text()
    m = re.search(r'\$PY - "\$ROOT" "\$CORE" "\$OUT/readiness\.json" "\$CC" "\$RESEARCH" "\$MODE" <<\'EOF\'.*?\n(.*?)\nEOF\n', text, re.S)
    assert m, "step-5 readiness heredoc not found (argument list or heredoc marker changed)"
    return m.group(1)


def test_readiness_heredoc_is_python() -> None:
    compile(_readiness_source(), "adapters/vllm/ops/pod_bootstrap.sh#readiness", "exec")


def test_readiness_cpu_mode_record(tmp_path: Path) -> None:
    """Run the readiness Python in cpu mode against this tree.  Environment checks (vllm, Python 3.12) may fail here -- the record is
    written regardless (that is the invariant) and its shape is what is asserted; `ok` must equal the AND of the checks."""
    pytest.importorskip("torch")
    src = tmp_path / "readiness.py"
    src.write_text(_readiness_source())
    out = tmp_path / "readiness.json"
    root, core, research = VLLM, TREE, TREE / "tools" / "research" / "src"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in (root, core, research)),
               https_proxy="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9")   # the network probe fails fast, recorded as an error
    r = subprocess.run([sys.executable, str(src), str(root), str(core), str(out), "", str(research), "cpu"],
                       capture_output=True, text=True, env=env)
    assert out.exists(), f"readiness.json not written\nstdout: {r.stdout}\nstderr: {r.stderr}"
    rec = json.loads(out.read_text())
    assert rec["schema"] == "verity-vllm/readiness/v1" and rec["mode"] == "cpu"
    assert rec["cuda_available"] is False or rec["cuda_available"] is True   # recorded from torch, not assumed
    checks = rec["checks"]
    assert "torch_cpu" in checks and checks["torch_cpu"]["ok"], checks["torch_cpu"]
    assert checks["torch_cpu"]["value"]["cuda_available"] == rec["cuda_available"]
    assert not {"torch_cuda", "fa2_tap_so", "fa3_tap_so"} & set(checks), "GPU checks must not appear in cpu mode"
    for name in ("python_3_12", "vllm_import", "vllm_commit_d9105ea80", "verity_from_tree", "verity_vllm_from_tree",
                 "research_telemetry_from_tree", "spot_from_tree", "distributions_from_tree", "numpy_import",
                 "no_old_tree_on_path"):
        assert name in checks, name
    for name in ("verity_from_tree", "verity_vllm_from_tree", "research_telemetry_from_tree", "spot_from_tree", "distributions_from_tree",
                 "numpy_import"):
        assert checks[name]["ok"], (name, checks[name])
    assert set(checks["distributions_from_tree"]["value"]) == {"catalog", "kernels", "core"}
    assert rec["ok"] == all(c["ok"] for c in checks.values())
    assert (r.returncode == 0) == rec["ok"]
    meas = rec["measurements"]
    assert set(meas) == {"network", "disk", "memory", "cpu"}
    assert meas["cpu"]["nproc"] == os.cpu_count()
    assert "total_bytes" in meas["memory"] and "cgroup_max_bytes" in meas["memory"]
    assert rec["identities"]["torch"] == checks["torch_cpu"]["value"] and rec["identities"]["native"] == {}
    assert rec["identities"]["tree"] == {"integration_root": str(root), "verity_core": str(core), "research": str(research)}


def test_gpu_mode_record_shape_is_unchanged() -> None:
    """The gpu-mode record carries no `mode` key and the GPU check names (readers treat 'no mode' as gpu)."""
    src = _readiness_source()
    assert 'if not gpu:\n    r["mode"] = mode' in src
    for name in ("torch_cuda", "fa2_tap_so", "fa3_tap_so"):
        assert f'check("{name}"' in src, name


HUB_STUB = """import os
from pathlib import Path
def snapshot_download(repo, revision, allow_patterns, cache_dir):
    d = Path(os.environ["STUB_LOCAL"]); d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text("{}"); (d / "model.safetensors").write_text(os.environ["STUB_BYTES"])
    return str(d)
"""


def test_step3_stages_a_checkpoint_it_downloads_and_checks_and_no_other(tmp_path: Path) -> None:
    """The step-3 heredoc writes the staging marker (repo, revision, UTC time, dir) that the step records with `verity-vllm records
    staged` only when this run downloaded the weights and every shard's sha256 checked."""
    m = re.search(r'\$PY - "\$CASE" manifests/checkpoints\.json "\$OUT/staged-\$CASE" <<\'EOF\'.*?\n(.*?)\nEOF\n', SCRIPT.read_text(), re.S)
    assert m, "step-3 checkpoint heredoc not found (argument list or heredoc marker changed)"
    (tmp_path / "step3.py").write_text(m.group(1))
    (tmp_path / "hub" / "huggingface_hub").mkdir(parents=True)
    (tmp_path / "hub" / "huggingface_hub" / "__init__.py").write_text(HUB_STUB)
    local, rev = tmp_path / "ck", "a" * 40
    (tmp_path / "ckpts.json").write_text(json.dumps({"checkpoints": [{"role": "T", "repo": "o/m", "revision": rev, "local_path": str(local),
        "safetensors_sha256": {"model.safetensors": "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"}}]}))
    marker = tmp_path / "staged-T"

    def step3(stub_bytes: str) -> int:
        marker.unlink(missing_ok=True)
        env = dict(os.environ, PYTHONPATH=str(tmp_path / "hub"), HF_HOME=str(tmp_path / "hf"), STUB_LOCAL=str(local), STUB_BYTES=stub_bytes)
        return subprocess.run([sys.executable, str(tmp_path / "step3.py"), "T", str(tmp_path / "ckpts.json"), str(marker)],
                              capture_output=True, text=True, env=env).returncode

    assert step3("hello") == 0
    repo, revision, at, where = marker.read_text().split()
    assert (repo, revision, where) == ("o/m", rev, str(local)) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", at)
    assert step3("hello") == 0 and not marker.exists(), "weights already on the host are not a staging"
    (local / "model.safetensors").unlink()
    assert step3("tampered") == 1 and not marker.exists(), "a shard whose sha256 fails is not staged"


def test_gpu_readiness_reads_the_taps_under_fa2_and_the_disk_of_work(tmp_path: Path) -> None:
    """Step 5 checks the tap builds where steps 4 put them ($FA2) and measures $WORK's disk: a bootstrap with its WORK and FA2 outside
    /workspace never reads a host's /workspace/cp builds instead of its own."""
    so = tmp_path / "fa2" / "build" / "fa3_matReq" / "verity_fa3_matReq.so"
    so.parent.mkdir(parents=True)
    so.write_bytes(b"fa3 tap")
    src = tmp_path / "readiness.py"
    src.write_text(_readiness_source())
    out = tmp_path / "readiness.json"
    b = _bin(tmp_path, nvidia_smi=True)
    root, core, research = VLLM, TREE, TREE / "tools" / "research" / "src"
    env = dict(os.environ, PATH=f"{b}{os.pathsep}{os.environ.get('PATH', '')}", FA2=str(tmp_path / "fa2"), WORK=str(tmp_path),
               PYTHONPATH=os.pathsep.join(str(p) for p in (root, core, research)),
               https_proxy="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9")
    r = subprocess.run([sys.executable, str(src), str(root), str(core), str(out), "9.0", str(research), "gpu"],
                       capture_output=True, text=True, env=env)
    assert out.exists(), f"readiness.json not written\nstdout: {r.stdout}\nstderr: {r.stderr}"
    rec = json.loads(out.read_text())
    assert rec["checks"]["fa3_tap_so"] == {"ok": True, "value": {"path": str(so), "sha256": hashlib.sha256(b"fa3 tap").hexdigest()}}
    assert rec["measurements"]["disk"]["path"] == str(tmp_path)


FAKE_PY = "#!/bin/sh\n[ \"$1\" = - ] && exit 1\nexit 0\n"            # steps 1-2's checks pass; step 3's heredoc stops the run
# every call fills the caches it is given, as an install does, and records which they were
FAKE_UV = ("#!/bin/sh\necho \"$UV_CACHE_DIR $PIP_CACHE_DIR\" >> \"${0%/*}/caches.log\"\nmkdir -p \"$UV_CACHE_DIR\" \"$PIP_CACHE_DIR\" && touch \"$UV_CACHE_DIR/filled\" \"$PIP_CACHE_DIR/filled\"\n"
           "[ \"$1 $2\" = \"pip show\" ] && echo \"Version: 0.16.0+cu129\"\nexit 0\n")


def _through_step2(tmp_path: Path, before: tuple[str, ...] = (), **env: str) -> dict[str, Path]:
    """Run the script through step 2 (venv, install, cache cleanup) with a fake venv python and `uv`, a HOME and a WORK of
    its own; the caches under HOME, any the caller names in env and those in `before` hold an entry beforehand. Step 3
    then fails, which ends the run."""
    home, work, fake = tmp_path / "home", tmp_path / "work", tmp_path / "fake"
    for d, text in ((work / "venv312" / "bin" / "python", FAKE_PY), (fake / "uv", FAKE_UV)):
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text(text)
        d.chmod(0o755)
    caches = {"home_uv": home / ".cache" / "uv", "home_pip": home / ".cache" / "pip", "work_uv": work / ".cache" / "uv",
              "work_pip": work / ".cache" / "pip", **{k: Path(v) for k, v in env.items()}}
    for k, d in caches.items():
        if k.startswith("home_") or k in env or k in before:
            d.mkdir(parents=True, exist_ok=True)
            (d / "entry").write_text("cached")
    r = subprocess.run([BASH, str(SCRIPT), "--cpu", "--out", str(tmp_path / "out")], capture_output=True, text=True,
                       env={"PATH": f"{fake}{os.pathsep}/usr/bin{os.pathsep}/bin", "HOME": str(home), "WORK": str(work), **env})
    assert "BOOTSTRAP_FAIL_CHECKPOINT" in r.stderr, f"the run did not reach step 3\nstdout: {r.stdout}\nstderr: {r.stderr}"
    assert (caches["home_uv"] / "entry").exists() and (caches["home_pip"] / "entry").exists(), "a cache under HOME was touched"
    return caches


def test_bootstrap_removes_only_the_caches_it_made_under_work(tmp_path: Path) -> None:
    """With no cache named by the caller, the install fills $WORK/.cache/{uv,pip} and step 2 removes exactly those: the
    caches under HOME, which on a shared node every other user's `uv sync` reads, are left as they were."""
    c = _through_step2(tmp_path)
    used = set((tmp_path / "fake" / "caches.log").read_text().splitlines())
    assert used == {f"{c['work_uv']} {c['work_pip']}"}, f"the install's caches were {used}, not those under $WORK"
    assert not c["work_uv"].exists() and not c["work_pip"].exists()


def test_bootstrap_records_its_environment_for_launches_that_name_none(tmp_path: Path) -> None:
    """Once vLLM is installed, the environment's path is this user's record (benchmarks/harness/env.sh reads it)."""
    _through_step2(tmp_path)
    record = tmp_path / "home" / ".local" / "state" / "verity-bench" / "venv"
    assert record.read_text() == f"{(tmp_path / 'work' / 'venv312').resolve()}\n"


def test_record_venv_records_an_environment_and_touches_nothing_else(tmp_path: Path) -> None:
    """`--record-venv PATH` records an environment a machine bootstrapped before the record already has, and builds
    nothing; one that holds no Python is refused by name and recorded nowhere."""
    venv, home, work = tmp_path / "old" / "venv312", tmp_path / "home", tmp_path / "work"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text(FAKE_PY)
    (venv / "bin" / "python").chmod(0o755)
    env = {"PATH": f"{_bin(tmp_path, nvidia_smi=False)}{os.pathsep}/usr/bin{os.pathsep}/bin", "HOME": str(home), "WORK": str(work)}
    r = subprocess.run([BASH, str(SCRIPT), "--record-venv", str(venv)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert (home / ".local/state/verity-bench/venv").read_text() == f"{venv.resolve()}\n"
    assert not work.exists(), "--record-venv built something"
    r = subprocess.run([BASH, str(SCRIPT), "--record-venv", str(tmp_path / "none")], capture_output=True, text=True,
                       env={**env, "XDG_STATE_HOME": str(tmp_path / "state")})
    assert r.returncode == 3 and "BOOTSTRAP_FAIL_VENV_RECORD" in r.stderr and not (tmp_path / "state").exists()


def test_bootstrap_leaves_a_cache_the_caller_named(tmp_path: Path) -> None:
    """A UV_CACHE_DIR the caller set is the caller's: step 2 leaves it, and removes only the pip cache it made under $WORK."""
    c = _through_step2(tmp_path, UV_CACHE_DIR=str(tmp_path / "callers-uv"))
    assert (c["UV_CACHE_DIR"] / "entry").exists() and (c["UV_CACHE_DIR"] / "filled").exists()
    assert not c["work_uv"].exists(), "the script made no uv cache under $WORK"
    assert not c["work_pip"].exists()


def test_bootstrap_leaves_a_cache_already_under_work(tmp_path: Path) -> None:
    """A $WORK/.cache/uv that exists before the script runs (another job's, on a shared WORK) is used and left; the pip
    cache this run created beside it is removed."""
    c = _through_step2(tmp_path, before=("work_uv",))
    assert (c["work_uv"] / "entry").exists() and (c["work_uv"] / "filled").exists()
    assert not c["work_pip"].exists()


def _headers_step(tmp_path: Path, wheels: bool) -> tuple[subprocess.CompletedProcess, Path, Path]:
    """Run the script in gpu mode through step 2 with a toolkit holding only cuBLAS's headers and a venv whose NVIDIA wheels
    hold cuSPARSE's and cuSOLVER's (or none); step 3 then fails, which ends a run the header step let through."""
    work, fake, toolkit, purelib = tmp_path / "work", tmp_path / "fake", tmp_path / "cuda", tmp_path / "site-packages"
    py = "#!/bin/sh\ncase \"$2\" in *sysconfig*) echo " + str(purelib) + " ;; esac\n" + FAKE_PY.split("\n", 1)[1]
    for d, text in ((work / "venv312" / "bin" / "python", py), (fake / "uv", FAKE_UV)):
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text(text)
        d.chmod(0o755)
    (toolkit / "include").mkdir(parents=True)
    for header in ("cublas_v2.h", "cublasLt.h"):
        (toolkit / "include" / header).touch()
    for lib, header in (("cusparse", "cusparse.h"), ("cusolver", "cusolverDn.h")) if wheels else ():
        (purelib / "nvidia" / lib / "include").mkdir(parents=True)
        (purelib / "nvidia" / lib / "include" / header).touch()
    r = subprocess.run([BASH, str(SCRIPT), "--gpu", "--out", str(tmp_path / "out")], capture_output=True, text=True,
                       env={"PATH": f"{fake}{os.pathsep}/usr/bin{os.pathsep}/bin", "HOME": str(tmp_path / "home"),
                            "WORK": str(work), "CUDA_HOME": str(toolkit)})
    return r, toolkit, purelib


def test_the_header_step_names_the_wheels_directories_a_toolkit_lacks(tmp_path: Path) -> None:
    """A toolkit without cuSPARSE's and cuSOLVER's headers (as a CUDA install of nvcc and the runtime is) builds the taps
    with those headers from the venv's NVIDIA wheels: the bootstrap says so in one line, before any tap, and goes on."""
    r, _, purelib = _headers_step(tmp_path, wheels=True)
    assert "BOOTSTRAP_FAIL_CHECKPOINT" in r.stderr, f"the run did not reach step 3\nstdout: {r.stdout}\nstderr: {r.stderr}"
    said = [line for line in r.stdout.splitlines() if "cuda_headers:" in line]
    assert len(said) == 1, r.stdout
    assert sorted(said[0].split(":")[-1].split()) == sorted(str(purelib / "nvidia" / lib / "include") for lib in ("cusparse", "cusolver"))


def test_a_header_in_neither_the_toolkit_nor_the_wheels_fails_before_any_build(tmp_path: Path) -> None:
    r, toolkit, purelib = _headers_step(tmp_path, wheels=False)
    line = f"BOOTSTRAP_FAIL_HEADERS: cuda_headers: cusparse.h is in neither {toolkit}/include nor the NVIDIA wheels at {purelib}/nvidia/*/include"
    assert r.returncode == 3 and r.stderr.splitlines() == [line], f"stdout: {r.stdout}\nstderr: {r.stderr}"
    assert (tmp_path / "out" / "bootstrap.fail").read_text().splitlines() == [line]


NEEDS = "BOOTSTRAP_FAIL_CURL: the bootstrap needs curl 7.66.0 or later on PATH, whose --retry waits out a 429: "


@pytest.mark.parametrize(("printed", "refused"), [
    ("curl version 7.81.0", True), ("curl v7.81.0 (x86_64-pc-linux-gnu)", True), ("", True), ("\x01\x02 not curl", True),
    ("curl 7.66 (x86_64-pc-linux-gnu)", True), ("curl 7.65.3 (x86_64-pc-linux-gnu) libcurl/7.65.3", True),
    ("curl 7.9.1 (x86_64-pc-linux-gnu)", True), ("curl 7.66.0 (x86_64-pc-linux-gnu) libcurl/7.66.0", False),
    ("curl 8.5.0-DEV (x86_64-pc-linux-gnu) libcurl/8.5.0-DEV", False), (None, True)])
def test_curl_is_refused_unless_its_first_line_reads_7_66_0_or_later(tmp_path: Path, printed: str | None,
                                                                      refused: bool) -> None:
    """The bootstrap's fetches rely on `curl --retry` waiting out GitHub's 429, which curl does from 7.66.0 on. The version
    is read strictly from `curl -V`'s first line, so a line it can't read, an older curl or no curl (None) is refused in one
    line quoting what was printed; a curl it accepts goes on to step 1, whose stub `uv` then fails."""
    fake = tmp_path / "fake"
    fake.mkdir()
    for tool in ("dirname", "mkdir", "tee", "awk", "date"):
        found = shutil.which(tool)
        assert found, f"{tool} not found"
        os.symlink(found, fake / tool)
    stubs = {"uv": "#!/bin/sh\nexit 1\n", **({} if printed is None else {"curl": f"#!/bin/sh\nprintf '%s\\n' '{printed}'\n"})}
    for name, body in stubs.items():
        (fake / name).write_text(body)
        (fake / name).chmod(0o755)
    r = subprocess.run([BASH, str(SCRIPT), "--cpu", "--out", str(tmp_path / "out")], capture_output=True, text=True,
                       env={"PATH": str(fake), "HOME": str(tmp_path / "home"), "WORK": str(tmp_path / "work")})
    if refused:
        why = "PATH has no curl" if printed is None else f"`curl -V` printed '{printed}'"
        assert r.returncode == 3 and r.stderr.splitlines() == [NEEDS + why], f"stdout: {r.stdout}\nstderr: {r.stderr}"
    else:
        assert "BOOTSTRAP_FAIL_CURL" not in r.stderr and "BOOTSTRAP_FAIL_VENV" in r.stderr, f"stdout: {r.stdout}\nstderr: {r.stderr}"


def test_the_launcher_it_writes_lets_a_spawned_child_start(tmp_path: Path) -> None:
    """serve-openai spawns its seal process, which imports the launcher again as `__mp_main__`: an unguarded `main()` there
    ran the CLI a second time in the child, which exited before its ready and took the server down."""
    _through_step2(tmp_path)
    cli = tmp_path / "stub" / "verity_vllm" / "pipeline"
    cli.mkdir(parents=True)
    for d in (cli.parent, cli):
        (d / "__init__.py").write_text("")
    (cli / "cli.py").write_text("import multiprocessing\n\n\ndef _child():\n    pass\n\n\ndef main():\n"
                                "    p = multiprocessing.get_context('spawn').Process(target=_child)\n"
                                "    p.start()\n    p.join()\n    return p.exitcode\n")
    r = subprocess.run([sys.executable, "-S", str(tmp_path / "work" / "venv312" / "bin" / "verity-vllm")], cwd=tmp_path,
                       capture_output=True, text=True, env={"PYTHONPATH": str(tmp_path / "stub"), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, f"the spawned child failed\n{r.stderr}"

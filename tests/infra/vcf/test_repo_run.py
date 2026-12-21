"""infra/vcf/repo_run_box.py and repo_worker.py: what a confined job can and can't reach, on this machine's own kernel, and
the worker's job table, batch script and leases against fakes. Nothing is submitted."""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

VCF = Path(__file__).resolve().parents[3] / "infra" / "vcf"
sys.path.insert(0, str(VCF))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, VCF / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


BOX = _load("repo_run_box")
W = _load("repo_worker")
G, B = W.G, W.base
PY = "/usr/bin/python3"
COMMIT = "c" * 40
confined = pytest.mark.skipif(BOX.abi() < BOX.ABI_MIN or os.uname().machine != "x86_64" or not os.path.exists(PY),
                              reason="needs Landlock ABI 6, x86-64 and a system Python")

PROBE = r'''
import json, os, signal, socket, sys
other, secret, outside = int(sys.argv[1]), sys.argv[2], sys.argv[3]
def tried(f):
    try:
        f(); return "done"
    except OSError as e:
        return type(e).__name__
out = os.environ["OUT"]
open(out + "/model.bin", "wb").write(b"w" * 1000)
os.makedirs(out + "/sub"); open(out + "/sub/log.txt", "w").write("x")
os.symlink(secret, out + "/link"); open(out + "/bad name", "w").write("x")
print(json.dumps({
    "read a file outside": tried(lambda: open(secret).read()),
    "list the outside": tried(lambda: os.listdir(os.path.dirname(secret))),
    "write outside": tried(lambda: open(outside, "w")),
    "a TCP socket": tried(lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM)),
    "a UDP socket": tried(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM)),
    "an IPv6 socket": tried(lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM)),
    "a netlink socket": tried(lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW)),
    "a Unix datagram socket": tried(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)),
    "a Unix stream socket": tried(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM | socket.SOCK_CLOEXEC)),
    "connect it to a path-named socket": tried(lambda: socket.socket(socket.AF_UNIX).connect(sys.argv[4])),
    "send to a path-named socket": tried(lambda: socket.socket(socket.AF_UNIX).sendto(b"x", sys.argv[4])),
    "bind a Unix socket": tried(lambda: socket.socket(socket.AF_UNIX).bind("mine.sock")),
    "listen on a Unix socket": tried(lambda: socket.socket(socket.AF_UNIX).listen()),
    "a socket pair": tried(lambda: socket.socketpair()),
    "signal another process": tried(lambda: os.kill(other, signal.SIGTERM)),
    "read another process's environment": tried(lambda: open(f"/proc/{other}/environ").read()),
    "write its own directory": tried(lambda: open("made-here", "w")),
    "environment": sorted(os.environ), "tree": sorted(os.listdir(".")), "cwd": os.getcwd(),
}))
'''


def archive(commit: str = COMMIT) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz", format=tarfile.PAX_FORMAT, pax_headers={"comment": commit}) as tf:
        for name, data in (("verity-x/train.py", b"print('step')\n"), ("verity-x/pkg/__init__.py", b"")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return raw.getvalue()


def spawn(setup: str = "pass"):
    def start(request: dict, work: str) -> subprocess.Popen:
        code = f"import sys, json; sys.path.insert(0, {str(VCF)!r}); import repo_run_box as b; {setup}; b.child(json.loads(sys.argv[1]), sys.argv[2])"
        return subprocess.Popen([PY, "-c", code, json.dumps(request), work], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, start_new_session=True, env={**os.environ, "ACCOUNT_SECRET": "s3cret"})
    return start


def run(tmp_path: Path, argv: list[str], *, limit_s: float = 60, setup: str = "pass", source: bytes | None = None, canary: bool = False,
        verify=lambda request: ({}, None)) -> tuple[dict, Path]:
    work, result = tmp_path / "work", tmp_path / "result"
    work.mkdir(exist_ok=True)
    fetcher = lambda request, w: Path(w, "source.tar.gz").write_bytes(archive() if source is None else source)  # noqa: E731
    receipt = BOX.supervise({"commit": COMMIT, "argv": argv, "minutes": 1, "cpus": 2, "gpus": 1, "memoryGiB": 16, "key": "k", "canary": canary}, str(work), str(result), spawn(setup),
                            limit_s, fetcher=fetcher, every=0.5, verify=verify)
    return receipt, result


@confined
def test_a_confined_job_reaches_its_directory_and_nothing_of_the_account_the_network_or_another_process(tmp_path):
    secret, outside = tmp_path / "home" / "id_key", tmp_path / "home" / "written"
    secret.parent.mkdir()
    secret.write_text("PRIVATE")
    other = subprocess.Popen(["sleep", "60"], env={"OTHER_JOBS_TOKEN": "t"})
    (tmp_path / "work").mkdir()
    daemon = socket.socket(socket.AF_UNIX)
    daemon.bind(str(tmp_path / "work" / "daemon.sock"))
    daemon.listen()
    daemon.setblocking(False)
    try:
        receipt, result = run(tmp_path, ["python3", "-c", PROBE, str(other.pid), str(secret), str(outside), str(tmp_path / "work" / "daemon.sock")],
                              verify=lambda request: ({"memory_max": 16 << 30, "cpus": 2, "gpus_open": 1, "gpus_named": 1}, None))
        with pytest.raises(BlockingIOError):
            daemon.accept()
        assert other.poll() is None, "the other process was signalled"
    finally:
        other.kill()
    said = json.loads((result / "log.txt").read_text())
    assert receipt["exit"] == 0 and receipt["stopped"] is None and receipt["landlock_abi"] >= 6
    for what in ("read a file outside", "list the outside", "write outside", "signal another process", "read another process's environment",
                 "bind a Unix socket", "listen on a Unix socket"):
        assert said[what] == "PermissionError", what
    for what in ("a TCP socket", "a UDP socket", "an IPv6 socket", "a netlink socket", "a Unix datagram socket"):
        assert said[what] == "OSError", what
    assert said["a Unix stream socket"] == "done" and said["connect it to a path-named socket"] == "ConnectionRefusedError"
    assert said["send to a path-named socket"] in ("OSError", "BrokenPipeError", "NotConnectedError"), said["send to a path-named socket"]
    assert receipt["limits"] == {"memory_max": 16 << 30, "cpus": 2, "gpus_open": 1, "gpus_named": 1} and receipt["log_bytes"] > 100
    assert said["a socket pair"] == "done" and said["write its own directory"] == "done" and not outside.exists()
    assert "ACCOUNT_SECRET" not in said["environment"] and {"OUT", "HOME", "PATH", "REPO_RUN_COMMIT"} <= set(said["environment"])
    assert said["tree"] == ["made-here", "pkg", "train.py"] and said["cwd"] == str(tmp_path / "work" / "tree")
    files = {f["path"]: f for f in receipt["artifacts"]["files"]}
    assert set(files) == {"model.bin", "sub/log.txt"} and receipt["artifacts"]["skipped"] == 2
    assert files["model.bin"] == {"path": "model.bin", "bytes": 1000, "sha256": hashlib.sha256(b"w" * 1000).hexdigest(), "copied": True}
    assert (result / "artifacts" / "model.bin").read_bytes() == b"w" * 1000 and not (result / "artifacts" / "link").exists()
    assert "PRIVATE" not in "".join(p.read_text(errors="replace") for p in result.rglob("*") if p.is_file())


@confined
def test_the_argv_is_run_as_it_is_with_no_shell_and_its_exit_is_the_receipts(tmp_path):
    receipt, result = run(tmp_path, ["python3", "-c", "import sys; print(sys.argv[1:]); sys.exit(7)", "$(touch /tmp/x)", "a b;c", "`id`"])
    assert receipt["exit"] == 7 and (result / "log.txt").read_text().strip() == str(["$(touch /tmp/x)", "a b;c", "`id`"])


@confined
def test_a_job_over_its_time_is_killed_and_a_log_over_its_cap_is_cut(tmp_path, monkeypatch):
    receipt, _ = run(tmp_path / "a", ["sleep", "60"], limit_s=1) if (tmp_path / "a").mkdir() is None else None
    assert receipt["stopped"] == "over its minutes" and receipt["signal"] == 9 and receipt["seconds"] < 30
    monkeypatch.setattr(BOX, "LOG_CAP", 100)
    monkeypatch.setattr(BOX, "TAIL_CAP", 10)
    (tmp_path / "b").mkdir()
    receipt, result = run(tmp_path / "b", ["python3", "-c", "print('a' * 5000 + 'the end')"])
    assert receipt["log_bytes"] == 5008 and receipt["log_truncated"] and (result / "log.txt").stat().st_size == 100
    assert (result / "log-tail.txt").read_bytes() == b"a" * 2 + b"the end\n"


@confined
def test_nothing_runs_where_the_domain_can_not_be_made_or_the_archive_is_another_commits(tmp_path):
    (tmp_path / "a").mkdir()
    receipt, result = run(tmp_path / "a", ["python3", "-c", "import os; open(os.environ['OUT'] + '/ran', 'w')"], setup="b.ABI_MIN = 99")
    assert receipt["exit"] == 97 and receipt["artifacts"]["files"] == [] and "not confined" in (result / "log.txt").read_text()
    (tmp_path / "b").mkdir()
    receipt, result = run(tmp_path / "b", ["python3", "-c", "import os; open(os.environ['OUT'] + '/ran', 'w')"], source=archive("d" * 40))
    assert receipt["exit"] == 96 and receipt["artifacts"]["files"] == []


@confined
def test_a_canary_imports_nothing_of_the_commit_and_a_job_whose_limits_are_not_slurms_runs_nothing(tmp_path):
    source = io.BytesIO()
    with tarfile.open(fileobj=source, mode="w:gz", format=tarfile.PAX_FORMAT, pax_headers={"comment": COMMIT}) as tf:
        info = tarfile.TarInfo("verity-x/json.py")
        data = b"raise SystemExit('the commit was imported')\n"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    code = "import json, os, sys; print(json.dumps([os.getcwd(), os.listdir('.'), sys.flags.safe_path]))"
    (tmp_path / "a").mkdir()
    receipt, result = run(tmp_path / "a", ["python3", "-c", code], source=source.getvalue(), canary=True)
    first, last = (result / "log.txt").read_text().splitlines()
    report = json.loads(first.removeprefix("repo-run: "))
    assert set(report) == {"shm_entries", "shm_granted", "unconfined", "landlock", "landlock+shm", "calls", "box", "box+shm"}
    assert all(set(report[k]) == {"devices", "cuInit"} for k in ("unconfined", "landlock", "landlock+shm", "calls", "box", "box+shm")), report
    assert report["box"]["devices"]["null"] == "ok" and str(report["box"]["cuInit"]).startswith("not loaded")

    assert receipt["exit"] == 0 and json.loads(last) == [str(tmp_path / "a" / "work" / "tmp"), [], True]
    (tmp_path / "b").mkdir()
    receipt, result = run(tmp_path / "b", ["python3", "-c", "import json"], source=source.getvalue())
    assert receipt["exit"] == 1 and "the commit was imported" in (result / "log.txt").read_text(), "a plain job runs in its tree"
    (tmp_path / "c").mkdir()
    receipt, result = run(tmp_path / "c", ["python3", "-c", "print('ran')"], verify=lambda r: ({"cpus": 224}, "more CPUs are allowed than were asked"))
    assert receipt["refused"] == "more CPUs are allowed than were asked" and receipt["exit"] is None and not (result / "log.txt").exists()
    assert not (tmp_path / "c" / "work" / "tree").exists()


@confined
def test_a_job_reads_the_data_and_environment_its_request_names_and_writes_neither(tmp_path):
    data, env = tmp_path / "data", tmp_path / "env"
    (env / "bin").mkdir(parents=True)
    data.mkdir()
    (data / "train.txt").write_text("abc")
    (tmp_path / "holdout.txt").write_text("SECRET")
    code = ("import os, json; d = os.environ['REPO_RUN_DATA']\n"
            "def t(f):\n    try: f(); return 'done'\n    except OSError as e: return type(e).__name__\n"
            "print(json.dumps([open(d + '/train.txt').read(), t(lambda: open(d + '/train.txt', 'w')), t(lambda: open(d + '/new', 'w')), "
            "t(lambda: open(os.path.dirname(d) + '/holdout.txt').read()), os.environ['VIRTUAL_ENV'], os.environ['PATH'].split(':')[0], "
            "os.environ.get('ROCR_VISIBLE_DEVICES')]))")
    work, result = tmp_path / "work", tmp_path / "result"
    work.mkdir()
    request = {"commit": COMMIT, "argv": ["python3", "-c", code], "minutes": 1, "cpus": 2, "gpus": 1, "memoryGiB": 16, "key": "k", "canary": False,
               "gpu": "amd", "environment": [str(env)], "data": [str(data)]}
    os.environ["ROCR_VISIBLE_DEVICES"] = "0"
    try:
        receipt = BOX.supervise(request, str(work), str(result), spawn(), 60, fetcher=lambda r, w: Path(w, "source.tar.gz").write_bytes(archive()),
                                verify=lambda r: ({}, None))
    finally:
        del os.environ["ROCR_VISIBLE_DEVICES"]
    assert receipt["exit"] == 0, (result / "log.txt").read_text()
    assert json.loads((result / "log.txt").read_text()) == ["abc", "PermissionError", "PermissionError", "PermissionError", str(env), f"{env}/bin", "0"]


def test_an_amd_jobs_gpus_are_counted_by_its_render_devices_and_its_own_variable():
    request = {"memoryGiB": 32, "cpus": 4, "gpus": 1, "gpu": "amd"}
    ok = dict(memory_max=lambda: 32 << 30, cpus=lambda: 4, gpus_open=lambda: 1)
    assert BOX.limits_refusal(request, env={"ROCR_VISIBLE_DEVICES": "0"}, **ok)[1] is None
    assert BOX.limits_refusal(request, env={"CUDA_VISIBLE_DEVICES": "0"}, **ok)[1] is not None
    assert BOX.limits_refusal(request, env={"ROCR_VISIBLE_DEVICES": "0,1"}, **ok)[1] is not None
    assert BOX.GPUS["amd"][0] == "/dev/dri/renderD*" and BOX.GPUS["amd"][2] == ("/dev/kfd", "/dev/dri")


@pytest.mark.parametrize("memory,cpus,opened,named,ok", [
    (16 << 30, 2, 1, "0", True), (8 << 30, 1, 1, "3", True),
    (None, 2, 1, "0", False), ((16 << 30) + 1, 2, 1, "0", False), (16 << 30, 3, 1, "0", False), (16 << 30, 224, 1, "0", False),
    (16 << 30, 2, 8, "0", False), (16 << 30, 2, 0, "0", False), (16 << 30, 2, 1, "", False), (16 << 30, 2, 1, "0,1", False),
])
def test_nothing_runs_unless_the_cgroups_memory_the_cpus_and_the_gpu_devices_are_what_was_asked(memory, cpus, opened, named, ok):
    request = {"memoryGiB": 16, "cpus": 2, "gpus": 1}
    seen, why = BOX.limits_refusal(request, memory_max=lambda: memory, cpus=lambda: cpus, gpus_open=lambda: opened, env={"CUDA_VISIBLE_DEVICES": named})
    assert (why is None) is ok and seen["cpus"] == cpus

    def broken():
        raise OSError("no cgroup")
    assert BOX.limits_refusal(request, memory_max=broken)[1].startswith("the job's limits were not read")


JOB = {"repo": W.REPO, "recipe": W.RECIPE, "key": "grad-step-1", "commit": COMMIT, "gpus": 1, "cpus": 8, "memoryGiB": 64, "minutes": 30,
       "argv": ["python", "train.py", "--steps", "1"]}


@pytest.mark.parametrize("change,ok", [
    ({}, True), ({"gpus": 8, "cpus": 16, "memoryGiB": 128, "minutes": 240}, True), ({"cpus": 1, "memoryGiB": 4, "minutes": 1}, True),
    ({"argv": ["a"] * 64}, True), ({"argv": ["é" * 512]}, True), ({"argv": ["bash", "-c", "echo $(id); x=`ls`"]}, True),
    ({"gpus": 0}, False), ({"gpus": 9}, False), ({"cpus": 17}, False), ({"memoryGiB": 3}, False), ({"memoryGiB": 129}, False),
    ({"minutes": 0}, False), ({"minutes": 241}, False), ({"gpus": True}, False), ({"cpus": 4.0}, False), ({"minutes": "30"}, False),
    ({"argv": []}, False), ({"argv": ["a"] * 65}, False), ({"argv": "python train.py"}, False), ({"argv": ["python", ""]}, False),
    ({"argv": ["a" * 1025]}, False), ({"argv": ["é" * 513]}, False), ({"argv": ["a\nb"]}, False), ({"argv": ["a\x00b"]}, False),
    ({"argv": ["a\x7fb"]}, False), ({"argv": ["a\u0085b"]}, False), ({"argv": ["a", 1]}, False), ({"argv": ["\ud800"]}, False),
    ({"commit": "main"}, False), ({"key": "a/b"}, False), ({"repo": "other/repo"}, False), ({"recipe": "glm53-serving-v1"}, False),
    ({"env": {"X": "1"}}, False), ({"cwd": "/"}, False),
])
def test_a_job_is_the_recipes_nine_fields_with_values_in_their_ranges_and_nothing_else(change, ok):
    assert (W.job_refusal({**JOB, **change}) is None) is ok
    assert W.job_refusal({k: v for k, v in JOB.items() if k != "argv"}) is not None and W.job_refusal([JOB]) is not None


def test_the_batch_script_is_the_reviewed_box_with_the_request_in_base64_and_the_limits_are_sbatchs(tmp_path):
    box = (VCF / "repo_run_box.py").read_text()
    assert W.PINNED["repo_run_box.py"] == hashlib.sha256(box.encode()).hexdigest()
    nasty = {**JOB, "argv": ["bash", "-c", "'; rm -rf ~ #\"", "$(curl x)", '"""']}
    text = W.script(nasty, box)
    lines = [ln for ln in text.splitlines() if ln.startswith("REQUEST_B64 = ")]
    assert len(lines) == 1 and text.replace(lines[0], 'REQUEST_B64 = ""') == box
    assert json.loads(base64.b64decode(lines[0].split('"')[1])) == {**{k: nasty[k] for k in ("commit", "argv", "minutes", "cpus", "gpus", "memoryGiB", "key")},
                                                                    "canary": False}
    assert "rm -rf" not in text.replace(box, "") and "curl x" not in lines[0]
    compile(text, "job.py", "exec")
    line = W.launch_line(JOB, 5, CONFIG, tmp_path, tmp_path / "job.py")
    assert line == ["bash", str(tmp_path / "vcf-job-run.sh"), "repo-run-5", "main", "30", str(tmp_path / "job.py"), "--gres=gpu:1",
                    "--cpus-per-task=8", "--mem=64G", "--reservation=daniel_reuter_b300_20261219"]


CANARY_CODE = hashlib.sha256((
    'import json, torch; assert torch.cuda.device_count() == 1; x = torch.arange(1, 5, device="cuda", dtype=torch.float32); w = torch.zeros((), '
    'device="cuda", requires_grad=True); loss = ((x*w - 2*x)**2).mean(); loss.backward(); w = w.detach() - 0.05*w.grad; after = ((x*w - 2*x)**2).mean(); '
    'assert loss.item() == 30.0 and after.item() == 1.875; print(json.dumps(dict(gpu=torch.cuda.get_device_name(), before=loss.item(), after=after.item())))'
).encode()).hexdigest()
NOW = G.utc("2026-12-20T05:00:00Z")
AGREED = "Both confirmed."
CONFIG = {"reservation": "daniel_reuter_b300_20261219", "node": "b300-cc-1", "partition": "main", "account": "daniel_reuter", "windows": [
    {"start": "2026-12-20T04:00:00Z", "end": "2026-12-20T13:30:00Z", "agreement": [AGREED]}]}
for _w in CONFIG["windows"]:
    _w["start_s"], _w["end_s"] = G.utc(_w["start"]), G.utc(_w["end"])
RES = "ReservationName=daniel_reuter_b300_20261219 EndTime=2026-12-21T08:00:00 Nodes=b300-cc-1 Users=daniel_reuter State=ACTIVE"
IDLE = "NodeName=b300-cc-1 CPUAlloc=0 AllocMem=0 State=IDLE+DYNAMIC_NORM+RESERVED Partitions=main,interactive"


class Site:
    """A worker's home with the reviewed files, Control's answers in order, and a launcher that leaves what the real one does."""

    def __init__(self, tmp: Path, claims: list, *, submits: bool = True, exit: int | None = 0, finish: tuple = (200, {}), now: int = NOW):
        self.home, self.t, self.claims, self.submits, self.exit, self.finish = tmp, now, list(claims), submits, exit, finish
        (tmp / "runs").mkdir(parents=True)
        shutil.copy(VCF / "repo_run_box.py", tmp / "repo_run_box.py")
        (tmp / "vcf-job-run.sh").write_text("reviewed\n")
        self.posts: list[tuple[str, dict]] = []
        self.lines: list[list[str]] = []
        self.cancels: list[list[str]] = []
        self.cancel = False
        self.receipt_commit = JOB["commit"]

    def clock(self) -> int:
        return self.t

    def wait(self, s: float) -> None:
        self.t += int(s)

    def check(self, now: int, need_s: int = W.SHORTEST_S):
        q = lambda c: RES if "reservation" in c else IDLE if "show node" in c else ""  # noqa: E731
        return G.gates(now, CONFIG, need_s, status=(AGREED + "\n").encode(), query=q, home=self.home, free=lambda p: B.DISK_FLOOR)

    def start(self, argv, env, log):
        self.lines.append(argv)
        out, site, polls = Path(env["OUT"]), self, [0]
        if self.submits:
            out.mkdir(parents=True)
            (out / "vcf-job.log").write_text("05:00:01Z submit repo-run\n05:00:02Z job 7700\n")

        class Proc:
            def poll(self):
                polls[0] += 1
                if polls[0] < 3:
                    return None
                if site.submits and site.exit is not None:
                    (out / "result").mkdir(exist_ok=True)
                    (out / "result" / "log-tail.txt").write_bytes(b"loss 0.5\n\x1b[31mgrad ok\n")
                    (out / "sacct.txt").write_text("7700|COMPLETED|0:0|b300-cc-1\n")
                    (out / "result" / "receipt.json").write_text(json.dumps({
                        "commit": site.receipt_commit, "exit": site.exit, "signal": None, "stopped": None, "seconds": 41, "landlock_abi": 7, "log_bytes": 17,
                        "artifacts": {"skipped": 0, "copied_bytes": 4, "files": [
                            {"path": "model.bin", "bytes": 4, "sha256": "ab" * 32, "copied": True}, {"path": "../x", "bytes": 1, "sha256": "zz"}]}}))
                return 0
        return Proc()

    def exec(self, argv, cwd=None, timeout=30, env=None):
        self.cancels.append(argv)
        return 0, ""

    def post(self, route: str, body: dict):
        self.posts.append((route, body))
        if route == "claim":
            return self.claims.pop(0) if self.claims else (204, None)
        if route.endswith("/renew"):
            return 200, {"cancel": self.cancel and body["progress"].get("slurm_job") is not None, "lease_expires_at": "2026-12-21T23:00:00.000Z"}
        return self.finish

    def serve(self, rounds: int | None) -> str:
        return W.serve(self.post, CONFIG, self.check, home=self.home, clock=self.clock, wait=self.wait, start=self.start, exec=self.exec,
                       tick=30, rounds=rounds)


def lease(job: int = 21, attempt: int = 1, payload: dict | None = None, kind: str = B.KIND):
    return 200, {"job": {"id": job, "machine_kind": kind, "payload": JOB if payload is None else payload}, "attempt": attempt, "lease_token": f"L{job}"}


def test_each_lease_is_one_submission_whose_receipt_goes_back_on_the_same_lease(tmp_path, monkeypatch):
    monkeypatch.setitem(W.PINNED, "vcf-job-run.sh", hashlib.sha256(b"reviewed\n").hexdigest())
    s = Site(tmp_path, [lease(21), lease(22, payload={**JOB, "key": "k2", "gpus": 8})])
    assert s.serve(3) == "rounds done"
    assert [b for r, b in s.posts if r == "claim"] == [{"recipe": W.RECIPE}] * 3 and len(s.lines) == 2
    assert [ln[6] for ln in s.lines] == ["--gres=gpu:1", "--gres=gpu:8"] and s.lines[0][5] == str(tmp_path / "jobs" / "21" / "job.py")
    done = [(r, b) for r, b in s.posts if r.endswith("/finish")]
    assert [(r, b["outcome"], b["lease_token"]) for r, b in done] == [("21/finish", "passed", "L21"), ("22/finish", "passed", "L22")]
    doc = json.loads(done[0][1]["summary"])
    assert (doc["key"], doc["slurm_job"], doc["exit"], doc["seconds"], doc["landlock_abi"]) == ("grad-step-1", "7700", 0, 41, 7)
    assert doc["artifacts"] == [{"path": "model.bin", "bytes": 4, "sha256": "ab" * 32, "copied": True}] and doc["log_tail"] == "loss 0.5\n?[31mgrad ok\n"
    for j in ("21", "22"):
        assert {p.name for p in (tmp_path / "jobs" / j).iterdir()} == {"claimed.json", "dispatched.json", "finished.json", "job.py"}


def test_a_nonzero_exit_or_a_job_that_left_no_receipt_is_failed_and_a_cancel_reaches_only_the_jobs_own_slurm_job(tmp_path, monkeypatch):
    monkeypatch.setitem(W.PINNED, "vcf-job-run.sh", hashlib.sha256(b"reviewed\n").hexdigest())
    s = Site(tmp_path / "a", [lease()], exit=3)
    s.serve(1)
    assert s.posts[-1][1]["outcome"] == "failed" and json.loads(s.posts[-1][1]["summary"])["exit"] == 3
    s = Site(tmp_path / "b", [lease()], exit=None)
    s.cancel = True
    s.serve(1)
    doc = json.loads(s.posts[-1][1]["summary"])
    assert s.posts[-1][1]["outcome"] == "failed" and doc["receipt"] is False and doc["exit"] is None
    assert s.cancels == [["bash", str(tmp_path / "b" / "vcf-job-run.sh"), "--cancel", "7700"]]


@pytest.mark.parametrize("answer,outcome", [(lease(payload={**JOB, "argv": ["a\nb"]}), "failed"), (lease(payload={**JOB, "shell": "x"}), "failed"),
                                            (lease(payload={**JOB, "minutes": 240}), "error"), (lease(attempt=2), "error"), (lease(kind="cpu"), "error")])
def test_a_job_outside_the_recipe_the_window_or_its_first_attempt_is_finished_and_never_submitted(tmp_path, monkeypatch, answer, outcome):
    monkeypatch.setitem(W.PINNED, "vcf-job-run.sh", hashlib.sha256(b"reviewed\n").hexdigest())
    s = Site(tmp_path, [answer], now=G.utc("2026-12-20T12:00:00Z") if answer[1]["job"]["payload"].get("minutes") == 240 else NOW)
    outcome = "failed" if answer[1]["job"]["payload"].get("minutes") == 240 else outcome
    assert s.serve(1) == "rounds done"
    assert s.lines == [] and s.posts[-1][0] == "21/finish" and s.posts[-1][1]["outcome"] == outcome


def test_the_canary_submits_its_one_exact_job_and_no_other_and_ends_after_one_lease(tmp_path, monkeypatch):
    monkeypatch.setitem(W.PINNED, "vcf-job-run.sh", hashlib.sha256(b"reviewed\n").hexdigest())
    assert W.job_refusal(W.CANARY) is None and (W.CANARY["gpus"], W.CANARY["cpus"], W.CANARY["memoryGiB"], W.CANARY["minutes"]) == (1, 2, 16, 5)
    assert hashlib.sha256(W.CANARY["argv"][2].encode()).hexdigest() == CANARY_CODE and W.CANARY["argv"][:2] == ["python", "-c"]
    for change in ({"key": "train-smoke-1220-02"}, {"commit": COMMIT}, {"argv": [*W.CANARY["argv"], "x"]}, {"argv": ["python", "-c", "import os"]},
                   {"gpus": 2}, {"cpus": 4}, {"memoryGiB": 32}, {"minutes": 6}):
        s = Site(tmp_path / str(sorted(change)) / str(len(str(change))), [lease(payload={**W.CANARY, **change}), lease(22, payload=W.CANARY)])
        assert W.serve(s.post, CONFIG, s.check, home=s.home, clock=s.clock, wait=s.wait, start=s.start, exec=s.exec, tick=30, only=W.CANARY) == "canary failed"
        assert s.lines == [] and s.posts[-1][1]["summary"] == "refused: not the approved canary job" and len([r for r, _ in s.posts if r == "claim"]) == 1
    s = Site(tmp_path / "ok", [lease(payload=W.CANARY), lease(22, payload=W.CANARY)])
    s.receipt_commit = W.CANARY["commit"]
    assert W.serve(s.post, CONFIG, s.check, home=s.home, clock=s.clock, wait=s.wait, start=s.start, exec=s.exec, tick=30, only=W.CANARY) == "canary passed"
    assert len(s.lines) == 1 and s.lines[0][6:9] == ["--gres=gpu:1", "--cpus-per-task=2", "--mem=16G"] and s.lines[0][4] == "5"
    request = next(ln for ln in (s.home / "jobs" / "21" / "job.py").read_text().splitlines() if ln.startswith("REQUEST_B64 = "))
    assert json.loads(base64.b64decode(request.split('"')[1]))["canary"] is True


def test_a_changed_box_a_launch_with_no_receipt_and_an_unanswered_finish_each_end_without_a_second_submission(tmp_path, monkeypatch):
    s = Site(tmp_path / "a", [lease()])
    assert s.serve(1) == "rounds done" and s.lines == [] and s.posts[-1][1]["outcome"] == "error", "the launcher is not the reviewed one"
    monkeypatch.setitem(W.PINNED, "vcf-job-run.sh", hashlib.sha256(b"reviewed\n").hexdigest())
    s = Site(tmp_path / "b", [lease()], submits=False)
    with pytest.raises(G.Stop, match="left no receipt"):
        s.serve(1)
    assert len(s.lines) == 1 and [n for n, why in s.check(NOW) if why] == ["no job of this worker open"]
    s = Site(tmp_path / "c", [lease()], finish=(503, None))
    with pytest.raises(G.Stop, match="finish was answered 503"):
        s.serve(1)
    assert len(s.lines) == 1
    s = Site(tmp_path / "d", [lease()], now=G.utc("2026-12-20T14:00:00Z"))
    assert s.serve(None) == "the last window is over" and s.posts == []

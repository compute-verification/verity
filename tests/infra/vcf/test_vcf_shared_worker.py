"""infra/vcf/vcf_shared_worker.py: which node an unreserved job may take, the recipe's payload, and a lease through
repo_worker against fakes. Nothing is submitted."""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

VCF = Path(__file__).resolve().parents[3] / "infra" / "vcf"
sys.path.insert(0, str(VCF))
spec = importlib.util.spec_from_file_location("vcf_shared_worker", VCF / "vcf_shared_worker.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
R, G, B = S.R, S.G, S.base

NOW = G.utc("2026-12-20T05:30:00Z")
NEED = G.box_s(5)
H100 = ("NodeName=h100-sxm-1 CPUAlloc=0 CPUTot=224 ActiveFeatures=h100,gpu,CN__studio Gres=gpu:H100:8(S:0-1) RealMemory=2059049 AllocMem=0 "
        "State=IDLE+DYNAMIC_NORM Partitions=main,interactive AllocTRES=")
A100 = ("NodeName=a100-1 CPUAlloc=16 CPUTot=256 ActiveFeatures=a100,gpu,CN__studio Gres=gpu:A100:8(S:0-1) RealMemory=2047566 AllocMem=32768 "
        "State=MIXED+DYNAMIC_NORM Partitions=main,interactive AllocTRES=cpu=16,mem=32G,gres/gpu=2")
B300 = "ReservationName=x_b300 StartTime=2026-12-19T08:00:00 EndTime=2026-12-21T08:00:00 Nodes=b300-cc-1 Users=daniel_reuter State=ACTIVE"
RTX = "ReservationName=y_rtx StartTime=2026-12-18T18:30:48 EndTime=2026-12-21T08:00:00 Nodes=rtx-cc-[1-4] Users=a,b State=ACTIVE"


GLM = "7529 RUNNING b300-cc-1 3:10:00"


def query(h100: str = H100, a100: str = A100, res: tuple[str, ...] = (B300, RTX), queue: str = GLM):
    return lambda c: queue if "squeue" in c else "\n".join(res) if "reservation" in c else h100 if "h100-sxm-1" in c else a100


@pytest.mark.parametrize("queue,ok", [
    (GLM, True), ("7529 RUNNING b300-cc-1 1-02:00:00", True), ("7529 RUNNING b300-cc-1 35:00", True),
    ("", False), ("7529 RUNNING b300-cc-1 34:59", False), ("7529 PENDING b300-cc-1 3:10:00", False), ("7529 COMPLETING b300-cc-1 3:10:00", False),
    (GLM + "\n7600 RUNNING h100-sxm-1 4:00", False), (GLM + "\n7600 PENDING (Priority) 5:00", False), ("7600 RUNNING a100-1 3:10:00", False),
    ("7529 RUNNING b300-cc-1 soon", False),
])
def test_a_shared_job_is_submitted_only_under_a_running_b300_job_of_the_account_that_outlasts_its_box(queue, ok):
    assert (S.overlap_refusal(lambda c: queue, NEED, coupled=lambda: True) is None) is ok
    assert S.overlap_refusal(lambda c: queue, NEED, coupled=lambda: False) is None
    assert NEED + S.COVER_S == 35 * 60 and S.seconds("1-02:03:04") == 93784 and S.seconds("5:07") == 307

    def down(c):
        raise OSError("ssh")
    assert S.overlap_refusal(down, NEED, coupled=lambda: True) is not None


def test_the_b300_gate_stands_while_either_staged_b300_worker_reads_the_whole_queue(tmp_path, monkeypatch):
    monkeypatch.undo()
    old, new = tmp_path / "old.py", tmp_path / "new.py"
    old.write_text('queued = query(f"squeue -h -u {c[\'account\']} -o %i")\n')
    new.write_text((VCF / "glm_worker.py").read_text())
    assert S.coupled((old, new)) and S.coupled((new, old)) and not S.coupled((new, new)) and not S.coupled((new, tmp_path / "absent.py"))
    assert S.coupled((tmp_path,)), "a file that can't be read is taken as one that reads the whole queue"
    monkeypatch.setattr(S, "coupled", lambda: False)
    s = Site(tmp_path / "site", [lease(S.PROBE)], q=query(queue=""))
    monkeypatch.setitem(R.PINNED, "vcf-job-run.sh", hashlib.sha256(b"reviewed\n").hexdigest())
    assert s.serve(only=S.PROBE) == "probe passed" and len(s.lines) == 1, "no B300 job is needed once neither reads it"
    assert S.B300_WORKERS == (B.PILOT / "glm-worker" / "glm_worker.py", B.PILOT / "repo-worker" / "glm_worker.py")


def row(text: str) -> dict:
    return B.fields(text)


@pytest.mark.parametrize("change,why", [
    ({}, None),
    ({"State": "MIXED+DYNAMIC_NORM", "AllocTRES": "cpu=100,gres/gpu=7"}, None),
    ({"State": "IDLE+DYNAMIC_NORM+RESERVED"}, "not up and open"), ({"State": "DOWN+DRAIN+DYNAMIC_NORM+NOT_RESPONDING"}, "not up and open"),
    ({"State": "ALLOCATED+DYNAMIC_NORM"}, "not up and open"), ({"Partitions": "amd"}, "not up and open"),
    ({"ActiveFeatures": "h100,gpu,cc"}, "not an ordinary node"), ({"ActiveFeatures": "b300,gpu"}, "not an ordinary node"),
    ({"NodeName": "b300-cc-1"}, "not an ordinary node"),
    ({"AllocTRES": "cpu=16,gres/gpu=8"}, "no free GPU"), ({"CPUAlloc": "223"}, "no free GPU"), ({"AllocMem": "2050000"}, "no free GPU"),
    ({"Gres": "gpu"}, "its free GPUs"),
])
def test_a_node_takes_a_job_only_if_it_is_ordinary_up_unreserved_and_has_the_room(change, why):
    got = S.node_refusal("h100-sxm-1", {**row(H100), **change}, [row(B300), row(RTX)], NOW, NEED, 1, 2, 16)
    assert got is None if why is None else got.startswith(why)


def test_no_node_but_the_two_named_and_none_a_reservation_reaches_before_the_box_ends():
    for node in ("b300-cc-1", "rtx-cc-1", "h100-nvl-vm-1", "mi355-1"):
        assert S.node_refusal(node, {**row(H100), "NodeName": node}, [], NOW, NEED, 1, 2, 16) == "not an ordinary node of this worker's"
    soon = "ReservationName=z StartTime=2026-12-20T05:40:00 EndTime=2026-12-20T09:00:00 Nodes=h100-sxm-1 State=INACTIVE"
    later = soon.replace("05:40:00", "06:00:00")
    assert S.node_refusal("h100-sxm-1", row(H100), [row(soon)], NOW, NEED, 1, 2, 16) == "a reservation on it starts before the job's box ends"
    assert S.node_refusal("h100-sxm-1", row(H100), [row(later)], NOW, NEED, 1, 2, 16) is None
    assert S.pick(query(res=(B300, RTX, soon)), NOW, NEED, 1, 2, 16) == ("a100-1", "")
    assert S.pick(query(), NOW, NEED, 1, 2, 16) == ("h100-sxm-1", "")
    node, why = S.pick(query(res=(soon, soon.replace("h100-sxm-1", "a100-1").replace("=z", "=w"))), NOW, NEED, 1, 2, 16)
    assert node is None and "h100-sxm-1: a reservation" in why and "a100-1: a reservation" in why

    def down(c):
        raise OSError("ssh to the login node failed")
    assert S.pick(down, NOW, NEED)[0] is None


def test_the_probe_is_the_reviewed_canary_under_this_recipe_and_key_and_another_recipes_payload_is_no_job():
    assert S.PROBE == {**R.CANARY, "recipe": "vcf-shared-v1", "key": "train-vcf-shared-02"}
    assert S.as_repo_run(S.PROBE) == {**R.CANARY, "key": "train-vcf-shared-02"} and R.job_refusal(S.as_repo_run(S.PROBE)) is None
    assert R.job_refusal(S.as_repo_run(R.CANARY)) is not None, "a repo-run-v1 payload is not this recipe's"
    assert R.job_refusal(S.as_repo_run({**S.PROBE, "recipe": "glm53-serving-v1"})) is not None and S.as_repo_run("x") == "x"


@pytest.fixture(autouse=True)
def b300_workers_read_the_whole_queue(monkeypatch):
    monkeypatch.setattr(S, "coupled", lambda files=(): True)


class Site:
    def __init__(self, tmp: Path, claims: list, q=None):
        self.home, self.t, self.claims, self.q = tmp, NOW, list(claims), q or query()
        (tmp / "runs").mkdir(parents=True)
        shutil.copy(VCF / "repo_run_box.py", tmp / "repo_run_box.py")
        (tmp / "vcf-job-run.sh").write_text("reviewed\n")
        self.posts: list[tuple[str, dict]] = []
        self.lines: list[list[str]] = []

    def start(self, argv, env, log):
        self.lines.append(argv)
        out, polls = Path(env["OUT"]), [0]
        out.mkdir(parents=True)
        (out / "vcf-job.log").write_text("05:30:02Z job 7800\n")

        class Proc:
            def poll(self):
                polls[0] += 1
                if polls[0] < 2:
                    return None
                (out / "result").mkdir(exist_ok=True)
                (out / "result" / "log-tail.txt").write_bytes(b'{"gpu": "NVIDIA H100", "before": 30.0, "after": 1.875}\n')
                (out / "sacct.txt").write_text("7800|COMPLETED|0:0|h100-sxm-1\n")
                (out / "result" / "receipt.json").write_text(json.dumps({
                    "commit": S.PROBE["commit"], "exit": 0, "signal": None, "stopped": None, "refused": None, "seconds": 20, "landlock_abi": 7,
                    "limits": {"memory_max": 16 << 30, "cpus": 2, "gpus_open": 1, "gpus_named": 1}, "log_bytes": 55, "artifacts": {"files": [], "skipped": 0}}))
                return 0
        return Proc()

    def post(self, route: str, body: dict):
        self.posts.append((route, body))
        if route == "claim":
            return self.claims.pop(0) if self.claims else (204, None)
        if route.endswith("/renew"):
            return 200, {"cancel": False, "lease_expires_at": "2026-12-21T23:00:00.000Z"}
        return 200, {}

    def serve(self, rounds=None, only=None) -> str:
        return S.serve(self.post, self.q, home=self.home, clock=lambda: self.t, wait=lambda s: setattr(self, "t", self.t + int(s)), start=self.start,
                       tick=30, rounds=rounds, only=only, free=lambda p: B.DISK_FLOOR)


def lease(payload: dict, job: int = 31):
    return 200, {"job": {"id": job, "machine_kind": B.KIND, "payload": payload}, "attempt": 1, "lease_token": f"L{job}"}


def test_the_probe_is_submitted_once_unreserved_on_the_picked_node_and_its_limits_and_result_go_back(tmp_path, monkeypatch):
    monkeypatch.setitem(R.PINNED, "vcf-job-run.sh", hashlib.sha256(b"reviewed\n").hexdigest())
    s = Site(tmp_path, [lease(S.PROBE)])
    assert s.serve(only=S.PROBE) == "probe passed"
    assert [b for r, b in s.posts if r == "claim"] == [{"recipe": "vcf-shared-v1"}] and len(s.lines) == 1
    line = s.lines[0]
    assert line[2:5] == ["repo-run-31", "main", "5"] and line[6:] == ["--gres=gpu:1", "--cpus-per-task=2", "--mem=16G", "--nodelist=h100-sxm-1"]
    assert not any("reservation" in a or "b300" in a for a in line)
    request = next(ln for ln in (tmp_path / "jobs" / "31" / "job.py").read_text().splitlines() if ln.startswith("REQUEST_B64 = "))
    assert json.loads(base64.b64decode(request.split('"')[1]))["canary"] is True
    route, body = s.posts[-1]
    doc = json.loads(body["summary"])
    assert route == "31/finish" and body["outcome"] == "passed" and body["lease_token"] == "L31"
    assert (doc["recipe"], doc["key"], doc["node"], doc["slurm_job"], doc["exit"]) == ("vcf-shared-v1", "train-vcf-shared-02", "h100-sxm-1", "7800", 0)
    assert doc["limits"] == {"memory_max": 16 << 30, "cpus": 2, "gpus_open": 1, "gpus_named": 1} and '"after": 1.875' in doc["log_tail"]


@pytest.mark.parametrize("change,ok", [({}, True), ({"cpus": 4, "memoryGiB": 32, "minutes": 30}, True), ({"gpus": 2}, False), ({"cpus": 5}, False),
                                       ({"memoryGiB": 33}, False), ({"minutes": 31}, False)])
def test_a_job_over_one_gpu_four_cpus_32_gib_or_30_minutes_is_finished_and_never_submitted(tmp_path, monkeypatch, change, ok):
    monkeypatch.setitem(R.PINNED, "vcf-job-run.sh", hashlib.sha256(b"reviewed\n").hexdigest())
    s = Site(tmp_path, [lease({**S.PROBE, "key": "k", **change})])
    assert s.serve(rounds=1) == "rounds done" and (len(s.lines) == 1) is ok
    assert s.posts[-1][1]["outcome"] == ("passed" if ok else "failed")


@pytest.mark.parametrize("payload", [R.CANARY, {**S.PROBE, "key": "train-vcf-shared-03"}, {**S.PROBE, "gpus": 2}, {**S.PROBE, "argv": ["python", "-c", "pass"]},
                                     {**S.PROBE, "reservation": "x"}])
def test_the_probe_mode_submits_no_other_job(tmp_path, monkeypatch, payload):
    monkeypatch.setitem(R.PINNED, "vcf-job-run.sh", hashlib.sha256(b"reviewed\n").hexdigest())
    s = Site(tmp_path, [lease(payload)])
    assert s.serve(only=S.PROBE) == "probe failed" and s.lines == [] and s.posts[-1][1]["summary"].startswith("refused: ")


def test_no_claim_while_no_ordinary_node_is_free_and_a_node_lost_after_the_claim_means_no_submission(tmp_path, monkeypatch):
    monkeypatch.setitem(R.PINNED, "vcf-job-run.sh", hashlib.sha256(b"reviewed\n").hexdigest())
    s = Site(tmp_path / "idle", [lease(S.PROBE)], q=query(queue=""))
    assert s.serve(rounds=3) == "rounds done" and s.posts == [] and s.lines == [], "no B300 job is running"
    full = query(h100=H100.replace("AllocTRES=", "AllocTRES=gres/gpu=8"), a100=A100.replace("gres/gpu=2", "gres/gpu=8"))
    s = Site(tmp_path / "a", [lease(S.PROBE)], q=full)
    assert s.serve(rounds=3) == "rounds done" and s.posts == [] and s.lines == []
    calls = [0]

    def flips(c):
        calls[0] += 1
        return (query() if calls[0] <= 4 else full)(c)
    s = Site(tmp_path / "b", [lease(S.PROBE)], q=flips)
    assert s.serve(rounds=1) == "rounds done" and s.lines == [] and s.posts[-1][1]["outcome"] == "error"

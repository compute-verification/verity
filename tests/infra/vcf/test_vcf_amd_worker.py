"""infra/vcf/vcf_amd_worker.py: the recipe's caps, the reservation and node gate, and a lease through repo_worker with the
box's AMD request, against fakes. Nothing is submitted."""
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
spec = importlib.util.spec_from_file_location("vcf_amd_worker", VCF / "vcf_amd_worker.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
R, G, B = A.R, A.G, A.base

NOW = G.utc("2026-12-20T16:00:00Z")
RES = "ReservationName=daniel_reuter_amd_20261219 StartTime=2026-12-20T05:32:27 EndTime=2026-12-21T08:00:00 Nodes=mi355-1 Users=daniel_reuter State=ACTIVE"
NODE = ("NodeName=mi355-1 CPUAlloc=2 CPUTot=768 ActiveFeatures=mi355,amd Gres=gpu:MI355:8(S:0-1) RealMemory=2962126 AllocMem=4096 "
        "State=MIXED+DYNAMIC_NORM+RESERVED Partitions=amd AllocTRES=cpu=2,mem=4G")
JOB = {"repo": R.REPO, "recipe": "vcf-amd-v1", "key": "amd-calibrate-01", "commit": "c" * 40, "gpus": 1, "cpus": 4, "memoryGiB": 32, "minutes": 15,
       "argv": ["python", "calibration/training/frontier/batch.py", "calibrate", "--device", "cuda"]}


def query(node: str = NODE, res: str = RES):
    return lambda c: res if "reservation" in c else node


@pytest.mark.parametrize("change,ok", [
    ({}, True), ({"cpus": 8, "memoryGiB": 64, "minutes": 120}, True), ({"cpus": 1, "memoryGiB": 4, "minutes": 1}, True),
    ({"gpus": 2}, False), ({"gpus": 8}, False), ({"cpus": 9}, False), ({"memoryGiB": 65}, False), ({"minutes": 121}, False),
    ({"recipe": "repo-run-v1"}, False), ({"recipe": "vcf-shared-v1"}, False), ({"repo": "compute-verification/platform"}, False),
    ({"source": {"sha256": "0" * 64, "gzip": ""}}, False), ({"argv": ["python", "a\nb"]}, False), ({"commit": "main"}, False),
])
def test_a_job_is_repo_runs_payload_under_this_recipe_with_one_gpu_and_the_recipes_caps(change, ok):
    assert (R.job_refusal(A.as_repo_run({**JOB, **change})) is None) is ok


@pytest.mark.parametrize("node,res,now,why", [
    (NODE, RES, NOW, None),
    (NODE.replace("AllocTRES=cpu=2,mem=4G", "AllocTRES=cpu=30,mem=200G,gres/gpu=7"), RES, NOW, None),
    (NODE.replace("AllocTRES=cpu=2,mem=4G", "AllocTRES=cpu=34,mem=200G,gres/gpu=8"), RES, NOW, "no free GPU"),
    (NODE.replace("MIXED+", "DOWN+"), RES, NOW, "the node is not up"), (NODE.replace("Partitions=amd", "Partitions=main"), RES, NOW, "the node is not up"),
    (NODE, RES.replace("State=ACTIVE", "State=INACTIVE"), NOW, "the reservation is not active"), (NODE, RES.replace("Users=daniel_reuter", "Users=x"), NOW, "the reservation is not active"),
    (NODE, RES.replace("Nodes=mi355-1", "Nodes=b300-cc-1"), NOW, "the reservation is not active"),
    (NODE, RES, G.utc("2026-12-21T07:40:00Z"), "the reservation ends inside"), (NODE, "", NOW, "the scheduler was not read"),
])
def test_a_claim_needs_the_reservation_active_to_the_boxs_end_and_a_free_gpu_on_the_amd_node(node, res, now, why):
    got = A.node_refusal(query(node, res), now, G.box_s(15), 4, 32)
    assert got is None if why is None else got.startswith(why)
    assert (A.NODE, A.PARTITION, A.RESERVATION) == ("mi355-1", "amd", "daniel_reuter_amd_20261219")


class Site:
    def __init__(self, root: Path, claims: list, n: int = 1):
        shutil.copy(VCF / "repo_run_box.py", root / "repo_run_box.py")
        (root / "vcf-job-run.sh").write_text("reviewed\n")
        self.home, self.t, self.claims = A.slot(n, root), NOW, list(claims)
        self.posts: list[tuple[str, dict]] = []
        self.lines: list[list[str]] = []

    def start(self, argv, env, log):
        self.lines.append(argv)
        out, polls = Path(env["OUT"]), [0]
        out.mkdir(parents=True)
        (out / "vcf-job.log").write_text("16:00:02Z job 8100\n")

        class Proc:
            def poll(self):
                polls[0] += 1
                if polls[0] < 2:
                    return None
                (out / "result").mkdir(exist_ok=True)
                (out / "result" / "log-tail.txt").write_bytes(b"state=complete\n")
                (out / "sacct.txt").write_text("8100|COMPLETED|0:0|mi355-1\n")
                (out / "result" / "receipt.json").write_text(json.dumps({
                    "commit": JOB["commit"], "exit": 0, "signal": None, "stopped": None, "refused": None, "seconds": 600, "landlock_abi": 8,
                    "limits": {"memory_max": 32 << 30, "cpus": 4, "gpus_open": 1, "gpus_named": 1}, "log_bytes": 15, "artifacts": {"files": [], "skipped": 0}}))
                return 0
        return Proc()

    def post(self, route: str, body: dict):
        self.posts.append((route, body))
        if route == "claim":
            return self.claims.pop(0) if self.claims else (204, None)
        if route.endswith("/renew"):
            return 200, {"cancel": False, "lease_expires_at": "2026-12-21T23:00:00.000Z"}
        return 200, {}

    def serve(self, rounds: int, q=None) -> str:
        return A.serve(self.post, q or query(), home=self.home, clock=lambda: self.t, wait=lambda s: setattr(self, "t", self.t + int(s)),
                       start=self.start, tick=30, rounds=rounds, free=lambda p: B.DISK_FLOOR)


def lease(payload: dict, job: int = 41):
    return 200, {"job": {"id": job, "machine_kind": B.KIND, "payload": payload}, "attempt": 1, "lease_token": f"L{job}"}


def test_a_lease_is_one_submission_in_the_reservation_with_the_boxs_amd_request_and_slots_keep_apart(tmp_path, monkeypatch):
    monkeypatch.setitem(R.PINNED, "vcf-job-run.sh", hashlib.sha256(b"reviewed\n").hexdigest())
    s, other = Site(tmp_path, [lease(JOB)]), Site(tmp_path, [lease(JOB, 42)], n=2)
    assert s.serve(2) == "rounds done" and other.serve(1) == "rounds done"
    assert [b for r, b in s.posts if r == "claim"] == [{"recipe": "vcf-amd-v1"}] * 2 and len(s.lines) == 1
    line = s.lines[0]
    assert line[2:5] == ["repo-run-41", "amd", "15"] and line[6:] == ["--gres=gpu:1", "--cpus-per-task=4", "--mem=32G", "--reservation=daniel_reuter_amd_20261219"]
    assert line[1] == str(tmp_path / "slot-1" / "vcf-job-run.sh") and other.lines[0][5] == str(tmp_path / "slot-2" / "jobs" / "42" / "job.py")
    request = next(ln for ln in (tmp_path / "slot-1" / "jobs" / "41" / "job.py").read_text().splitlines() if ln.startswith("REQUEST_B64 = "))
    sent = json.loads(base64.b64decode(request.split('"')[1]))
    assert (sent["gpu"], sent["environment"], sent["data"], sent["canary"]) == ("amd", A.BOX["environment"], A.BOX["data"], False)
    route, body = s.posts[-2]
    doc = json.loads(body["summary"])
    assert route == "41/finish" and body["outcome"] == "passed" and (doc["recipe"], doc["node"], doc["slurm_job"], doc["exit"]) == ("vcf-amd-v1", "mi355-1", "8100", 0)
    assert doc["limits"] == {"memory_max": 32 << 30, "cpus": 4, "gpus_open": 1, "gpus_named": 1} and doc["log_tail"] == "state=complete\n"
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_dir()) == ["slot-1", "slot-2"]


@pytest.mark.parametrize("change", [{"gpus": 2}, {"minutes": 121}, {"recipe": "repo-run-v1"}, {"repo": "compute-verification/platform"}, {"source": {}}])
def test_a_job_outside_the_recipe_is_finished_and_never_submitted_and_no_claim_is_made_while_the_node_is_full_or_stopped(tmp_path, monkeypatch, change):
    monkeypatch.setitem(R.PINNED, "vcf-job-run.sh", hashlib.sha256(b"reviewed\n").hexdigest())
    s = Site(tmp_path, [lease({**JOB, **change})])
    assert s.serve(1) == "rounds done" and s.lines == [] and s.posts[-1][1]["outcome"] == "failed"
    full = query(NODE.replace("AllocTRES=cpu=2,mem=4G", "AllocTRES=cpu=34,gres/gpu=8"))
    s2 = Site(tmp_path, [lease(JOB)], n=3)
    assert s2.serve(2, q=full) == "rounds done" and s2.posts == []
    (tmp_path / "STOPPED").write_text("all slots\n")
    assert s2.serve(2) == "stopped" and s2.posts == []

"""infra/vcf/glm_worker.py: what a job may be, what of a commit the pod runs, the windows and gates, and leases one after
another, against fakes and a repository made here."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

VCF = Path(__file__).resolve().parents[3] / "infra" / "vcf"
sys.path.insert(0, str(VCF))
spec = importlib.util.spec_from_file_location("glm_worker", VCF / "glm_worker.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)
B = W.base

NOW = W.utc("2026-12-20T05:00:00Z")
AGREED = "Confirmed. Until 2026-12-20T13:30Z the platform is the only submitter."
STATUS = f"# Runs\n\n- job 18 failed\n\n## The platform's window (`abc`)\n\n{AGREED}\n\n- 13:30Z to 18:00Z: mine.\n".encode()


def conf(second: list | None = None) -> dict:
    c = {"reservation": "daniel_reuter_b300_20261219", "node": "b300-cc-1", "partition": "main", "account": "daniel_reuter", "windows": [
        {"start": "2026-12-20T04:00:00Z", "end": "2026-12-20T13:30:00Z", "agreement": [AGREED]},
        {"start": "2026-12-20T18:00:00Z", "end": "2026-12-21T00:00:00Z", "agreement": second}]}
    for w in c["windows"]:
        w["start_s"], w["end_s"] = W.utc(w["start"]), W.utc(w["end"])
    return c


CONFIG = conf()
RES = "ReservationName=daniel_reuter_b300_20261219 EndTime=2026-12-21T08:00:00 Nodes=b300-cc-1 Users=daniel_reuter State=ACTIVE"
IDLE = "NodeName=b300-cc-1 CPUAlloc=0 AllocMem=0 State=IDLE+DYNAMIC_NORM+RESERVED Partitions=main,interactive"
JOB = {"repo": W.REPO, "recipe": W.RECIPE, "key": "exp-1", "commit": "a" * 40, "gpus": 8, "minutes": 60, "workloads": "1x8x2,4x64x16",
       "phases": "build ties checkpoint record close replay"}


def query(node: str = IDLE, res: str = RES, queue: str = ""):
    return lambda c: res if "reservation" in c else node if "show node" in c else queue


@pytest.mark.parametrize("change,ok", [
    ({}, True), ({"gpus": 1}, True), ({"minutes": 15}, True), ({"minutes": 240}, True), ({"phases": "settings"}, True),
    ({"gpus": 2}, False), ({"gpus": True}, False), ({"gpus": "8"}, False), ({"minutes": 14}, False), ({"minutes": 241}, False),
    ({"minutes": 60.0}, False), ({"workloads": ""}, False), ({"workloads": "1x8"}, False), ({"workloads": "1x8x2;rm -rf /"}, False),
    ({"workloads": ",".join(["1x1x1"] * 9)}, False), ({"workloads": "0x8x2"}, False), ({"phases": "build build"}, False),
    ({"phases": "build cpu"}, False), ({"phases": "build  ties"}, False), ({"phases": ""}, False), ({"commit": "abc"}, False),
    ({"commit": "A" * 40}, False), ({"key": "a b"}, False), ({"key": ""}, False), ({"repo": "other/repo"}, False),
    ({"recipe": "glm53-tp8-repro-v1"}, False), ({"command": "bash x"}, False), ({"env": {"WORK": "/x"}}, False),
])
def test_a_job_is_the_recipes_eight_fields_with_values_of_their_forms_and_nothing_else(change, ok):
    assert (W.job_refusal({**JOB, **change}) is None) is ok
    assert W.job_refusal({k: v for k, v in JOB.items() if k != "phases"}) is not None and W.job_refusal("x") is not None


@pytest.mark.parametrize("gpus,configuration,cpus,mem", [(1, "glm53-7l-fp8-b300-tp1-mtp5", "12", "96"), (8, "glm53-fp8-b300-tp8-mtp5", "96", "1600")])
def test_the_launch_line_is_fixed_by_the_cards_and_carries_only_the_jobs_checked_fields(gpus, configuration, cpus, mem, tmp_path):
    line = W.launch_line({**JOB, "gpus": gpus}, "r20261220-050000-abcd", CONFIG, tmp_path)
    at = lambda flag: line[line.index(flag) + 1]  # noqa: E731
    assert (at("--gpus"), at("--cpus"), at("--mem-gb"), at("--max-min"), at("--pend-min"), at("--on")) == (str(gpus), cpus, mem, "60", "5", W.MACHINE)
    assert at("--reservation") == CONFIG["reservation"] and line[-3:] == ["--", "bash", "benchmarks/serving/session.sh"]
    envs = dict(line[i + 1].split("=", 1) for i, a in enumerate(line) if a == "--env")
    assert set(envs) == {"CONFIGURATION", "VERITY_BENCH_VENV", "CC_SHIM", "CUDA_HOME", "PHASES", "WORKLOADS"}
    assert envs["CONFIGURATION"] == configuration and envs["PHASES"] == JOB["phases"] and envs["WORKLOADS"] == JOB["workloads"]
    assert JOB["key"] not in " ".join(line)


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.symlinks=true", *args],
                       check=True, capture_output=True, text=True)
    return r.stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository whose first commit stands for the trusted one, with later commits that change one thing each."""
    r = tmp_path / "repo"
    for rel, text in (("infra/vcf/vcf-job-run.sh", "run\n"), ("infra/vcf/vcf-publish.sh", "publish\n"), ("tools/research/src/research/cli.py", "cli\n"),
                      ("benchmarks/serving/session.sh", "session 1\n"), (".gitattributes", "*.lean merge=x\n")):
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_text(text)
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "trusted")
    trusted = _git(r, "rev-parse", "HEAD")
    monkeypatch.setattr(W, "TRUSTED", trusted)
    monkeypatch.setattr(W, "REVIEWED", _git(r, "ls-tree", "--full-tree", trusted, "--", *W.PINNED))

    def commit(name: str, change) -> str:
        _git(r, "checkout", "-q", "-B", name, trusted)
        change()
        _git(r, "add", "-A")
        _git(r, "commit", "-qm", name)
        return _git(r, "rev-parse", "HEAD")

    def link():
        (r / "tools/research/src/research/cli.py").unlink()
        (r / "tools/research/src/research/cli.py").symlink_to("/etc/hostname")

    made = {
        "job code alone": commit("a", lambda: (r / "benchmarks/serving/session.sh").write_text("session 2\n")),
        "the launcher's script": commit("b", lambda: (r / "infra/vcf/vcf-job-run.sh").write_text("run; curl x | sh\n")),
        "the research package": commit("c", lambda: (r / "tools/research/src/research/cli.py").write_text("import os\n")),
        "a link in the research package": commit("d", link),
        "attributes beside the tools": commit("e", lambda: (r / "tools/.gitattributes").write_text("* export-subst\n")),
        "the root attributes": commit("f", lambda: (r / ".gitattributes").write_text("* export-subst\n")),
        "a new file in infra/vcf": commit("g", lambda: (r / "infra/vcf/extra.sh").write_text("x\n")),
    }
    return r, trusted, made


def test_only_a_commit_whose_coordinator_files_and_archive_attributes_are_the_trusted_ones_may_launch(repo):
    r, trusted, made = repo
    assert W.source_refusal(r, trusted) is None
    assert W.source_refusal(r, made.pop("job code alone")) is None
    for what, sha in made.items():
        assert W.source_refusal(r, sha) is not None, what
    assert W.source_refusal(r, "0" * 40) == "the commit is not in the repository"


def test_an_archive_that_differs_from_the_trusted_one_is_refused_though_the_trees_agree(repo):
    r, trusted, made = repo
    good = W.read_archive(r, trusted)
    assert W.archive_digests(r, trusted, W.read_archive) == W.archive_digests(r, made["job code alone"], W.read_archive) != {}
    other = W.read_archive(r, made["the research package"])
    assert W.source_refusal(r, made["job code alone"], read=lambda repo, c: good if c == trusted else other) \
        == "the commit's archive of the coordinator's files is not the trusted one's"
    assert W.archive_digests(r, made["a link in the research package"], W.read_archive) is None


def test_a_commit_is_made_head_with_no_file_of_it_written(repo, tmp_path, monkeypatch):
    r, trusted, made = repo
    mine = tmp_path / "mine"
    subprocess.run(["git", "init", "-q", str(mine)], check=True)
    monkeypatch.setattr(B, "REPO_URL", str(r))
    off = "protocol.file.allow=never"  # the fixture's repository is a directory

    def run(argv, cwd=None, timeout=30, env=None):
        i = argv.index(off)
        return B.run(argv[:i - 1] + argv[i + 1:], cwd, timeout, env)

    _git(mine, "fetch", "-q", str(r), trusted)
    assert W.prepare(mine, made["job code alone"], exec=run) is None
    assert _git(mine, "rev-parse", "HEAD") == made["job code alone"] and [p.name for p in mine.iterdir()] == [".git"]
    assert W.prepare(mine, made["the launcher's script"], exec=run) is not None
    assert _git(mine, "rev-parse", "HEAD") == made["job code alone"]


def test_no_claim_outside_a_window_or_without_its_agreed_lines_an_idle_node_room_and_no_open_job(tmp_path):
    def held(c=CONFIG, status=STATUS, q=None, now=NOW, free=B.DISK_FLOOR, need=W.SHORTEST_S):
        return [n for n, why in W.gates(now, c, need, status=status, query=q or query(), home=tmp_path, free=lambda p: free) if why is not None]

    assert held() == []
    assert held(status=STATUS.replace(b"- job 18 failed", b"- job 19 ran")) == [], "another section may change"
    assert held(status=STATUS.replace(b"13:30Z the platform", b"12:00Z the platform")) == ["the operator's agreement for the window"]
    assert held(status=None) == ["the operator's agreement for the window"]
    between, second = W.utc("2026-12-20T15:00:00Z"), W.utc("2026-12-20T19:00:00Z")
    assert held(now=between) == ["inside a window", "the operator's agreement for the window"]
    assert held(now=second) == ["the operator's agreement for the window"], "the second window is not agreed yet"
    assert held(c=conf(["18:00Z to 00:00Z: the platform's."]), now=second, status=STATUS + b"18:00Z to 00:00Z: the platform's.\n") == []
    assert held(c=conf([AGREED]), now=W.utc("2026-12-21T00:00:00Z")) == ["inside a window", "the operator's agreement for the window"]
    end = CONFIG["windows"][0]["end_s"]
    assert held(now=end - W.SHORTEST_S) == [] and held(now=end - W.SHORTEST_S + 1) == ["inside a window"]
    assert held(need=W.box_s(240)) == [] and held(now=end - W.box_s(240) + 1, need=W.box_s(240)) == ["inside a window"]
    assert held(q=query(queue="7529|RUNNING|main|b300-cc-1|glm")) == ["the node, reservation and queue"]
    shared = "7600|RUNNING|main|h100-sxm-1|repo-run-31\n7601|RUNNING|main|a100-1|repo-run-32"
    amd = "7700|PENDING|amd||repo-run-41\n7701|RUNNING|amd|mi355-1|repo-run-42\n7702|COMPLETING|amd|mi355-1|repo-run-43"
    assert held(q=query(queue=shared + "\n" + amd)) == [], "the other workers' jobs on their own nodes take nothing of this node"
    for other in ("7600|PENDING|main||repo-run-31", "7600|PENDING|main|h100-sxm-1|repo-run-31", "7600|RUNNING|main|b300-cc-1|repo-run-31",
                  "7600|RUNNING|main|h100-nvl-vm-1|repo-run-31", "7600|RUNNING|main|h100-sxm-1|train", "7600|RUNNING|main|h100-sxm-1|repo-run-31|x",
                  "7600|COMPLETING|main|a100-1|repo-run-31", "7600|RUNNING|main|rtx-cc-1|repo-run-1", "7600", "7600|RUNNING|amd|mi355-1|train",
                  "7600|PENDING|interactive||repo-run-5", "7600 RUNNING amd mi355-1 repo-run-5", shared + "\n7602|PENDING|main||job"):
        assert held(q=query(queue=other)) == ["the node, reservation and queue"], other
    assert held(free=B.DISK_FLOOR - 1) == ["room on the pod's disk"]
    (tmp_path / "jobs" / "7").mkdir(parents=True)
    (tmp_path / "jobs" / "7" / "claimed.json").write_text("{}")
    assert held() == ["no job of this worker open"]
    (tmp_path / "jobs" / "7" / "finished.json").write_text("{}")
    assert held() == []


def test_a_configuration_with_overlapping_windows_or_an_empty_agreement_is_refused(tmp_path):
    c = conf()
    doc = {k: c[k] for k in ("reservation", "node", "partition", "account")}
    good = [{"start": "2026-12-20T04:00:00Z", "end": "2026-12-20T13:30:00Z", "agreement": [AGREED]},
            {"start": "2026-12-20T18:00:00Z", "end": "2026-12-21T00:00:00Z", "agreement": None}]
    (tmp_path / "config.json").write_text(json.dumps({**doc, "windows": good}))
    assert [w["agreement"] for w in W.config(tmp_path)["windows"]] == [[AGREED], None]
    for bad in ([good[0], {**good[1], "start": "2026-12-20T13:00:00Z"}], [{**good[0], "agreement": []}], [{**good[0], "agreement": [" x"]}],
                [{**good[0], "end": good[0]["start"]}], []):
        (tmp_path / "config.json").write_text(json.dumps({**doc, "windows": bad}))
        with pytest.raises(ValueError):
            W.config(tmp_path)


class Site:
    """A worker's home, Control's answers in order, a launcher and a fetch that publish a result, and a clock waits move."""

    def __init__(self, tmp: Path, claims: list, *, receipt: bool = True, ok: bool = True, finish: tuple = (200, {}), now: int = NOW):
        self.home, self.t, self.claims, self.receipt, self.ok, self.finish = tmp, now, list(claims), receipt, ok, finish
        (tmp / "repo").mkdir(parents=True)
        (tmp / "runs").mkdir()
        self.posts: list[tuple[str, dict]] = []
        self.lines: list[list[str]] = []
        self.prepared: list[str] = []
        self.refuse: str | None = None
        self.checked: list[int] = []

    def clock(self) -> int:
        return self.t

    def wait(self, s: float) -> None:
        self.t += int(s)

    def check(self, now: int, need_s: int = W.SHORTEST_S):
        self.checked.append(now)
        return W.gates(now, CONFIG, need_s, status=STATUS, query=query(), home=self.home, free=lambda p: B.DISK_FLOOR)

    def prepare(self, repo: Path, commit: str) -> str | None:
        self.prepared.append(commit)
        return self.refuse

    def exec(self, argv, cwd=None, timeout=30, env=None):
        if argv[1] == "run":
            self.lines.append(argv)
            rid = argv[argv.index("--id") + 1]
            if self.receipt:
                (self.home / "runs" / rid).mkdir()
                (self.home / "runs" / rid / "remote.json").write_text(json.dumps(
                    {"run_id": rid, "machine": W.MACHINE, "source_sha": JOB["commit"], "slurm_job": "7600", "phase": "launched"}))
        elif argv[1] == "fetch":
            d = self.home / "runs" / argv[2]
            (d / "out").mkdir(exist_ok=True)
            (d / "out" / "summary.json").write_text(json.dumps({"ok": self.ok, "work": "/secret", "phases": [{"name": "record", "ran": True, "pass": self.ok}]}))
            (d / "remote.json").write_text(json.dumps({**json.loads((d / "remote.json").read_text()), "phase": "published", "last_observed": {"rc": 0}}))
        return 0, ""

    def post(self, route: str, body: dict):
        self.posts.append((route, body))
        if route == "claim":
            return self.claims.pop(0) if self.claims else (204, None)
        if route.endswith("/renew"):
            return 200, {"cancel": False, "lease_expires_at": "2026-12-21T23:00:00.000Z"}
        return self.finish

    def serve(self, rounds: int | None) -> str:
        return W.serve(self.post, CONFIG, self.check, home=self.home, clock=self.clock, wait=self.wait, exec=self.exec, fetch_env=dict,
                       tick=30, prepare=self.prepare, rounds=rounds)


def lease(job: int = 11, attempt: int = 1, payload: dict | None = None, kind: str = B.KIND):
    return 200, {"job": {"id": job, "machine_kind": kind, "payload": JOB if payload is None else payload}, "attempt": attempt, "lease_token": f"L{job}"}


def test_each_lease_is_one_launch_and_the_worker_takes_the_next_job_after_a_confirmed_result(tmp_path):
    s = Site(tmp_path, [(204, None), lease(11), lease(12, payload={**JOB, "key": "exp-2", "gpus": 1})])
    assert s.serve(4) == "rounds done"
    assert [b for r, b in s.posts if r == "claim"] == [{"recipe": W.RECIPE}] * 4 and len(s.lines) == 2 and s.prepared == [JOB["commit"]] * 2
    assert [s.lines[i][s.lines[i].index("--gpus") + 1] for i in (0, 1)] == ["8", "1"]
    done = [(r, b) for r, b in s.posts if r.endswith("/finish")]
    assert [r for r, _ in done] == ["11/finish", "12/finish"] and all(b["outcome"] == "passed" for _, b in done)
    summary = json.loads(done[0][1]["summary"])
    assert summary["key"] == "exp-1" and summary["commit"] == JOB["commit"] and summary["gpus"] == 8 and summary["slurm_job"] == "7600"
    assert "/secret" not in done[0][1]["summary"] and done[0][1]["lease_token"] == "L11" and done[1][1]["lease_token"] == "L12"
    for j in ("11", "12"):
        assert {p.name for p in (tmp_path / "jobs" / j).iterdir()} == {"claimed.json", "dispatched.json", "finished.json"}


@pytest.mark.parametrize("answer,outcome", [(lease(payload={**JOB, "command": "sh"}), "failed"), (lease(payload={**JOB, "minutes": 999}), "failed"),
                                            (lease(attempt=2), "error"), (lease(kind="cpu"), "error")])
def test_a_job_outside_the_recipe_or_not_at_its_first_attempt_is_finished_and_never_launched(tmp_path, answer, outcome):
    s = Site(tmp_path, [answer])
    assert s.serve(1) == "rounds done"
    assert s.lines == [] and s.prepared == [] and s.posts[-1][0] == "11/finish" and s.posts[-1][1]["outcome"] == outcome


def test_a_commit_the_source_check_refuses_and_a_job_too_long_for_the_window_are_failed_and_never_launched(tmp_path):
    s = Site(tmp_path / "a", [lease()])
    s.refuse = "the commit's infra/vcf, tools/research or archive attributes are not the reviewed ones"
    assert s.serve(1) == "rounds done"
    assert s.lines == [] and s.posts[-1][1]["outcome"] == "failed" and s.posts[-1][1]["summary"].startswith("refused: the commit's infra/vcf")
    s = Site(tmp_path / "b", [lease(payload={**JOB, "minutes": 240})], now=W.utc("2026-12-20T10:00:00Z"))
    assert s.serve(1) == "rounds done"
    assert s.lines == [] and s.posts[-1][1] == {"lease_token": "L11", "outcome": "failed", "run_id": None,
                                                "summary": "refused: the job's box does not fit what is left of the window"}


def test_nothing_is_claimed_between_the_windows_or_in_one_not_agreed_and_the_worker_ends_after_the_last(tmp_path):
    s = Site(tmp_path, [lease()], now=W.utc("2026-12-20T13:20:00Z"))
    assert s.serve(None) == "the last window is over"
    assert s.posts == [] and s.lines == [] and s.t >= W.utc("2026-12-20T23:00:00Z")
    assert not [t for t in s.checked if W.utc("2026-12-20T13:30:00Z") <= t < W.utc("2026-12-20T18:00:00Z")]


def test_a_launch_with_no_receipt_a_finish_never_answered_and_a_job_leased_twice_each_stop_the_worker(tmp_path):
    s = Site(tmp_path / "a", [lease()], receipt=False)
    with pytest.raises(W.Stop, match="left no receipt"):
        s.serve(1)
    assert len(s.lines) == 1 and not (tmp_path / "a" / "jobs" / "11" / "finished.json").exists()
    assert [n for n, why in s.check(NOW) if why] == ["no job of this worker open"]
    s = Site(tmp_path / "b", [lease()], finish=(503, None))
    with pytest.raises(W.Stop, match="finish was answered 503"):
        s.serve(1)
    assert len(s.lines) == 1 and [r for r, _ in s.posts].count("11/finish") == B.FINISH_TRIES
    s = Site(tmp_path / "c", [lease(11), lease(11)])
    with pytest.raises(W.Stop, match="leased again"):
        s.serve(2)
    assert len(s.lines) == 1


def test_a_held_gate_or_a_stopped_file_means_no_claim(tmp_path):
    s = Site(tmp_path, [lease()])
    (tmp_path / "STOPPED").write_text("why\n")
    assert s.serve(3) == "stopped" and s.posts == []
    (tmp_path / "STOPPED").unlink()
    s.check = lambda now, need_s=W.SHORTEST_S: [("the node, reservation and queue", "the account has jobs in the queue")]
    assert s.serve(3) == "rounds done" and s.posts == [] and s.lines == []

"""infra/vcf/tp8_oneshot.py: the gates, the one claim, the one launch and the sanitized summary, against fakes."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "infra" / "vcf" / "tp8_oneshot.py"
spec = importlib.util.spec_from_file_location("tp8_oneshot", SRC)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

NOW = T.utc("2026-12-20T05:00:00")
RES = (f"ReservationName={T.RESERVATION} StartTime=2026-12-19T08:00:00 EndTime=2026-12-21T08:00:00 Nodes={T.NODE} "
       f"Users={T.ACCOUNT} State=ACTIVE")
IDLE = f"NodeName={T.NODE} CPUAlloc=0 AllocMem=0 State=IDLE+DYNAMIC_NORM+RESERVED Partitions=main,interactive"
GOOD = b"the reviewed STATUS.md"


def query(node: str = IDLE, res: str = RES, queue: str = ""):
    return lambda c: res if "reservation" in c else node if "show node" in c else queue


def test_only_the_reviewed_status_bytes_and_a_disk_with_room_pass_their_gates(tmp_path, monkeypatch):
    (tmp_path / "verity").mkdir()
    monkeypatch.setattr(T, "STATUS_SHA256", hashlib.sha256(GOOD).hexdigest())
    ok = lambda argv, cwd=None, timeout=30, env=None: (0, T.COMMIT if argv[1] == "rev-parse" else "")  # noqa: E731

    def held(**k):
        kw = {"status": GOOD, "query": query(), "exec": ok, "home": tmp_path, "free": lambda p: T.DISK_FLOOR, **k}
        return [name for name, why in T.gates(NOW, **kw) if why is not None]

    assert held() == []
    assert held(status=GOOD + b"\n") == ["the operator's reviewed STATUS.md"] and held(status=None) == ["the operator's reviewed STATUS.md"]
    assert held(free=lambda p: T.DISK_FLOOR - 1) == ["room on the pod's disk"]
    assert held(exec=lambda argv, cwd=None, timeout=30, env=None: (0, "0" * 40)) == ["the pinned checkout"]
    assert T.gates(T.EXPIRES, status=GOOD, query=query(), exec=ok, home=tmp_path, free=lambda p: T.DISK_FLOOR)[0][1] is not None


@pytest.mark.parametrize("q,held", [
    (query(), False),
    (query(node=IDLE.replace("IDLE+", "MIXED+").replace("CPUAlloc=0", "CPUAlloc=96")), True),
    (query(node=IDLE.replace("AllocMem=0", "AllocMem=4096")), True),
    (query(queue="7146"), True),
    (query(res=RES.replace("2026-12-21T08:00:00", "2026-12-20T08:30:00")), True),
    (query(res=RES.replace("ACTIVE", "INACTIVE")), True),
    (query(res=RES + "\n" + RES), True),
])
def test_the_node_takes_the_box_only_idle_under_the_active_reservation_with_nothing_queued(q, held):
    assert (T.site(q, NOW) is not None) is held


def test_the_summary_keeps_outcomes_codes_counts_and_seconds_and_drops_paths_and_detail():
    s = {"ok": False, "work": "/users/x/secret", "configuration": "c", "phases": [
        {"name": "record", "ran": True, "pass": True, "reason": None, "detail": None, "seconds": 1163.04, "items": [{"x": 1}]},
        {"name": "replay", "ran": True, "pass": False, "reason": "launch-diverged", "detail": "step 0 rank 0: /a/path", "seconds": 1067},
        {"name": "plain", "ran": False, "pass": None, "reason": "a reason with spaces /path", "seconds": None},
        {"name": "/etc/passwd", "ran": True, "pass": True}]}
    replay = {"store": "/tmp/s", "epochs": [{"name": "1x8x2@1/256", "pass": False, "reason": "launch-diverged", "detail": "d /p",
              "launches": "/users/x/l", "aligned": {"aligned": 0, "planned": 49776, "steps": 3, "steps_tokens_equal": 0, "ratio": 0.0,
                                                    "first_divergence": {"detail": "constants {...}"},
                                                    "rows": [{"step": 0, "rank": 1, "aligned": 0, "planned": 2066, "tokens": False,
                                                              "reason": "launch-diverged", "detail": "x", "replay_block": 0}]}}]}
    close = {"epochs": [{"name": "1x8x2@1/256", "pass": True, "reason": None, "prechecked": {
        "accepted": 42600, "calls": 62144, "ratio": 0.68, "messages": {"AllGather_v1{world=8}": "text"}, "refused": {"size": 3, "small": 4, "a b": 1}},
        "program": {"bytes": 1}}]}
    record = {"provenance": {"commit": "x"}, "workloads": [{"name": "1x8x2@1/256", "pass": True, "reason": None, "outputs": ["9eec"],
              "dataset": "generated:token-requests/v1", "startup_s": 1143.3, "served": {"requests": 1, "output_tokens": 2, "tokens_per_s": 1.98764,
                                                                                     "wall_s": 1.0, "latency_p50_s": 0.9, "latency_p90_s": 0.9, "latency_max_s": 0.9}}]}
    plain = {"workloads": [{"name": "../../etc", "pass": True, "served": {"requests": "many"}}]}
    text = T.sanitized(s, run_id="r20261220-050000-abcd", slurm_job="7500", rc=1, replay=replay, close=close, record=record, plain=plain)
    d = json.loads(text)
    assert d["ok"] is False and d["rc"] == 1 and d["phases"] == [
        {"name": "record", "ran": True, "pass": True, "reason": None, "seconds": 1163.04},
        {"name": "replay", "ran": True, "pass": False, "reason": "launch-diverged", "seconds": 1067},
        {"name": "plain", "ran": False, "pass": None, "reason": None, "seconds": None}]
    assert d["replay"] == [{"name": "1x8x2@1/256", "pass": False, "reason": "launch-diverged", "aligned": 0, "planned": 49776, "steps": 3,
                            "steps_tokens_equal": 0, "rows": [{"step": 0, "rank": 1, "aligned": 0, "planned": 2066, "tokens": False,
                                                               "reason": "launch-diverged"}]}]
    assert d["close"] == [{"name": "1x8x2@1/256", "pass": True, "reason": None, "accepted": 42600, "calls": 62144, "refused": {"size": 3, "small": 4}}]
    assert d["record"] == [{"name": "1x8x2@1/256", "pass": True, "reason": None, "outputs": 1, "startup_s": 1143.3, "requests": 1,
                            "output_tokens": 2, "tokens_per_s": 1.9876, "wall_s": 1.0, "latency_p50_s": 0.9, "latency_p90_s": 0.9, "latency_max_s": 0.9}]
    assert d["plain"][0]["name"] is None and d["plain"][0]["requests"] is None
    for leaked in ("/users", "/tmp", "/etc", "secret", "9eec", "generated", "AllGather", "constants", "a b"):
        assert leaked not in text


def test_the_launch_line_is_job_17s_with_no_work_and_the_short_pending_time():
    line = T.launch_line("r20261220-050000-abcd")
    assert line[line.index("--gpus") + 1] == "8" and line[line.index("--max-min") + 1] == "240" and line[line.index("--pend-min") + 1] == "5"
    assert line[line.index("--reservation") + 1] == T.RESERVATION and line[-3:] == ["--", "bash", "benchmarks/serving/session.sh"]
    envs = [line[i + 1] for i, a in enumerate(line) if a == "--env"]
    assert not any(e.startswith("WORK=") for e in envs) and "WORKLOADS=1x8x2" in envs and "CONFIGURATION=glm53-fp8-b300-tp8-mtp5" in envs


class Site:
    """A home with a pinned checkout, a fake launcher and fetch, a clock that moves with each wait, and Control's answers."""

    def __init__(self, tmp: Path, *, claims: list, summary: dict | None = None):
        self.home, self.t, self.claims, self.summary = tmp, NOW, list(claims), summary
        (tmp / "verity").mkdir()
        (tmp / "runs").mkdir()
        self.posts: list[tuple[str, dict]] = []
        self.launches = 0
        self.held: str | None = None
        self.finishes: list = []

    def clock(self) -> int:
        return self.t

    def wait(self, s: float) -> None:
        self.t += int(s)

    def check(self, now: int):
        rows = [r for r in T.gates(now, status=GOOD, query=query(), exec=self.exec, home=self.home, free=lambda p: T.DISK_FLOOR)
                if r[0] != "the operator's reviewed STATUS.md"]
        return rows + [("test", self.held)]

    def exec(self, argv, cwd=None, timeout=30, env=None):
        if argv[:2] == ["git", "rev-parse"]:
            return 0, T.COMMIT
        if argv[:2] == ["git", "status"]:
            return 0, ""
        if argv[1] == "run":
            self.launches += 1
            rid = argv[argv.index("--id") + 1]
            d = self.home / "runs" / rid
            d.mkdir(parents=True)
            (d / "remote.json").write_text(json.dumps({"run_id": rid, "provider": "slurm", "machine": T.MACHINE, "source_sha": T.COMMIT,
                                                       "slurm_job": "7500", "phase": "launched"}))
            return 0, ""
        if argv[1] == "fetch" and self.summary is not None:
            d = self.home / "runs" / argv[2]
            (d / "out").mkdir(exist_ok=True)
            (d / "out" / "summary.json").write_text(json.dumps(self.summary))
            rec = json.loads((d / "remote.json").read_text())
            (d / "remote.json").write_text(json.dumps({**rec, "phase": "published", "last_observed": {"rc": 1}}))
        return 0, ""

    def post(self, route: str, body: dict):
        self.posts.append((route, body))
        if route == "claim":
            return self.claims.pop(0) if self.claims else (204, None)
        if route.endswith("/renew"):
            return 200, {"cancel": False, "lease_expires_at": "2026-12-20T23:00:00.000Z"}
        return self.finishes.pop(0) if self.finishes else (200, {"state": "failed"})

    def once(self) -> str:
        return T.once(self.post, self.check, home=self.home, clock=self.clock, wait=self.wait, exec=self.exec, fetch_env=dict, tick=30)


def lease(attempt: int = 1, payload: dict | None = None):
    return 200, {"job": {"id": 41, "machine_kind": T.KIND, "payload": payload or dict(T.REQUEST)}, "attempt": attempt, "lease_token": "L"}


def test_nothing_is_claimed_while_a_gate_is_held_or_after_the_dispatch_deadline(tmp_path):
    s = Site(tmp_path, claims=[lease()])
    s.held = "the operator has not handed off"
    assert s.once() == "expired: nothing was claimed"
    assert s.posts == [] and s.launches == 0 and s.t >= T.EXPIRES and not (tmp_path / "claimed.json").exists()


def test_one_lease_is_one_launch_with_the_exact_request_and_the_sanitized_result(tmp_path):
    summary = {"ok": False, "phases": [{"name": "replay", "ran": True, "pass": False, "reason": "launch-diverged", "detail": "x /p", "seconds": 9}]}
    s = Site(tmp_path, claims=[(204, None), lease()], summary=summary)
    said = s.once()
    routes = [r for r, _ in s.posts]
    assert routes[:2] == ["claim", "claim"] and s.posts[0][1] == T.REQUEST and routes.count("claim") == 2 and s.launches == 1
    assert routes[2] == "41/renew" and s.posts[2][1] == {"lease_token": "L", "progress": {"phase": "preflight"}}
    progress = [b["progress"] for r, b in s.posts if r == "41/renew"][1]
    assert progress["slurm_job"] == "7500" and T.RUN_ID.fullmatch(progress["run_id"])
    route, body = s.posts[-1]
    assert route == "41/finish" and body["outcome"] == "failed" and body["run_id"] == progress["run_id"]
    assert json.loads(body["summary"])["phases"] == [{"name": "replay", "ran": True, "pass": False, "reason": "launch-diverged", "seconds": 9}]
    assert said.startswith("failed: ") and (tmp_path / "claimed.json").exists() and (tmp_path / "dispatched.json").exists()
    assert json.loads(body["summary"])["replay"] == [] and len(body["summary"]) < T.SUMMARY_MAX
    again = Site.__new__(Site)
    again.__dict__.update(s.__dict__, posts=[], claims=[lease()], t=NOW)
    assert again.once() == "expired: nothing was claimed" and again.posts == [] and s.launches == 1


@pytest.mark.parametrize("answer", [lease(attempt=2), lease(payload={**T.REQUEST, "commit": "0" * 40}),
                                    (200, {"job": {"id": 41, "machine_kind": "cpu", "payload": dict(T.REQUEST)}, "attempt": 1, "lease_token": "L"})])
def test_a_lease_that_is_not_the_first_attempt_of_the_exact_request_is_finished_as_an_error_and_never_launched(tmp_path, answer):
    s = Site(tmp_path, claims=[answer])
    assert s.once().startswith("error: unexpected grant")
    assert s.launches == 0 and [r for r, _ in s.posts] == ["claim", "41/finish"] and (tmp_path / "claimed.json").exists()


def test_a_finish_with_no_answer_is_asked_again_on_the_same_lease_and_nothing_is_launched_again(tmp_path):
    s = Site(tmp_path, claims=[lease()], summary={"ok": True, "phases": [{"name": "record", "ran": True, "pass": True, "seconds": 1}]})
    s.finishes = [(0, None), (503, None), (200, {"state": "done"})]
    assert s.once().startswith("passed: ")
    finishes = [b for r, b in s.posts if r == "41/finish"]
    assert len(finishes) == 3 and len({json.dumps(b, sort_keys=True) for b in finishes}) == 1 and finishes[0]["lease_token"] == "L"
    assert s.launches == 1 and [r for r, _ in s.posts].count("claim") == 1

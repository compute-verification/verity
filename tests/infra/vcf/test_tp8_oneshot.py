"""infra/vcf/tp8_oneshot.py: the gates, the one claim, the one launch and the sanitized summary, against fakes."""
from __future__ import annotations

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
GOOD = f"- I write it here: {T.FINISHED}.\n- {T.HANDOFF}\n"


def query(node: str = IDLE, res: str = RES, queue: str = ""):
    return lambda c: res if "reservation" in c else node if "show node" in c else queue


@pytest.mark.parametrize("text,held", [
    (GOOD, False),
    (f"- {T.HANDOFF}\n", True),
    (f"- {T.FINISHED}.\n- {T.HANDOFF.replace('tp8-repro-01', 'tp1-platform-pilot-01')}\n", True),
    (f"- {T.FINISHED}.\n- No {T.HANDOFF} yet.\n", True),
    (f"- {T.FINISHED}.\n- Handoff: {T.REQUEST['key']} has the node to 13:30Z.\n", True),
])
def test_the_operators_status_releases_the_node_only_with_the_finished_line_and_this_keys_handoff(text, held):
    assert (T.handed_off(text) is not None) is held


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


def test_the_summary_keeps_outcomes_codes_and_seconds_and_drops_paths_and_detail():
    s = {"ok": False, "work": "/users/x/secret", "configuration": "c", "phases": [
        {"name": "record", "ran": True, "pass": True, "reason": None, "detail": None, "seconds": 1163.04, "items": [{"x": 1}]},
        {"name": "replay", "ran": True, "pass": False, "reason": "launch-diverged", "detail": "step 0 rank 0: /a/path", "seconds": 1067},
        {"name": "plain", "ran": False, "pass": None, "reason": "a reason with spaces /path", "seconds": None},
        {"name": "/etc/passwd", "ran": True, "pass": True}]}
    d = json.loads(T.sanitized(s, run_id="r20261220-050000-abcd", slurm_job="7500", rc=1))
    assert d == {"key": T.REQUEST["key"], "commit": T.COMMIT, "run_id": "r20261220-050000-abcd", "slurm_job": "7500", "rc": 1, "ok": False,
                 "phases": [{"name": "record", "ran": True, "pass": True, "reason": None, "seconds": 1163.0},
                            {"name": "replay", "ran": True, "pass": False, "reason": "launch-diverged", "seconds": 1067},
                            {"name": "plain", "ran": False, "pass": None, "reason": None, "seconds": None}]}
    assert "/" not in T.sanitized(s, run_id="r", slurm_job="1", rc=None).replace(T.REQUEST["key"], "")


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

    def clock(self) -> int:
        return self.t

    def wait(self, s: float) -> None:
        self.t += int(s)

    def check(self, now: int):
        rows = T.gates(now, status=GOOD, query=query(), exec=self.exec, home=self.home)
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
        return 200, {"state": "failed"}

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
    again = Site.__new__(Site)
    again.__dict__.update(s.__dict__, posts=[], claims=[lease()], t=NOW)
    assert again.once() == "expired: nothing was claimed" and again.posts == [] and s.launches == 1


@pytest.mark.parametrize("answer", [lease(attempt=2), lease(payload={**T.REQUEST, "commit": "0" * 40}),
                                    (200, {"job": {"id": 41, "machine_kind": "cpu", "payload": dict(T.REQUEST)}, "attempt": 1, "lease_token": "L"})])
def test_a_lease_that_is_not_the_first_attempt_of_the_exact_request_is_finished_as_an_error_and_never_launched(tmp_path, answer):
    s = Site(tmp_path, claims=[answer])
    assert s.once().startswith("error: unexpected grant")
    assert s.launches == 0 and [r for r, _ in s.posts] == ["claim", "41/finish"] and (tmp_path / "claimed.json").exists()

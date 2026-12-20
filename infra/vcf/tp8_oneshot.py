#!/usr/bin/env python3
"""tp8_oneshot.py probe|auth|gates|line|arm: on the control pod, one eight-card GLM-5.3 run on VCF's B300 node for the staging
Control's one approved request, at most once, and its result returned through that job's lease.

    probe   read the probe ref; where it is at COMMIT, write probe-ack.json. It submits nothing and claims nothing.
    auth    one claim whose body is malformed, which can lease nothing: 400 says the machine's token is admitted, 401 that
            it is not.
    gates   print each gate as it reads now. It claims nothing and launches nothing.
    line    the launch line with --max-min 241, which the launcher refuses by name before anything is sent.
    arm     refused unless ENABLED holds this file's sha256. Until EXPIRES: once every gate holds, claim REQUEST; on the
            one lease, renew, launch, renew while fetching, and finish with the sanitized summary. Then it exits.

A claim is made only while every gate holds: the operator's STATUS.md is byte for byte the reviewed one (STATUS_SHA256: its
queue through job 18 finished, the window and no earlier attempt for the key), no marker of an earlier attempt, the pinned
checkout, room on the pod's disk, and the node idle under the reservation with nothing of the account queued and the run's
whole box inside the held window. The first lease writes the marker, so nothing is claimed or
launched twice; a run it launched is the only job it ever cancels, and only on Control's word. The machine's token is read
into memory and sent as a header; nothing prints it. Stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

ORIGIN = "https://platform-control-git-research-staging-compute-6da2eae4.vercel.app"
COMMIT = "b2192ad2b295715344efb9395f5b3a5dfc8af5ac"
REQUEST = {"repo": "compute-verification/verity", "recipe": "glm53-tp8-repro-v1", "key": "glm53-tp8-repro-01", "commit": COMMIT}
KIND = "approved-batch"
REPO_URL = "https://github.com/compute-verification/verity"
RAW_URL = "https://raw.githubusercontent.com/compute-verification/verity"
PROBE_REF = "refs/heads/platform/glm53-tp8-probe-01"
STATUS_REF = "refs/heads/cursor/ideal-runs"
#: the operator's STATUS.md as reviewed: any other bytes at its branch's head hold the claim
STATUS_SHA256 = "80bf758d2dc165a743a8028e5629211872c23c64ab2f88c69178a210aa116911"
DISK_FLOOR = 20 << 30


def utc(text: str) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=UTC).timestamp())


EXPIRES = utc("2026-12-20T08:30:00")          # no claim at or after this
HELD_UNTIL = utc("2026-12-20T13:30:00")       # the operator keeps its jobs off the node until this
PEND_MIN, MAX_MIN, COLLECT_MIN = 5, 240, 30
FINISH_TRIES = 20
BOX_S = (PEND_MIN + MAX_MIN) * 60
NODE, ACCOUNT, RESERVATION, MACHINE = "b300-cc-1", "daniel_reuter", "daniel_reuter_b300_20261219", "vcf-b300-cc-1"
PILOT = Path("/data/platform-pilot-01")
HOME = PILOT / "tp8"
SOURCE, RUNS, TOKEN = HOME / "verity", HOME / "runs", PILOT / "worker.token"
RESEARCH = PILOT / "bin" / "research-local"
STORE_ENV = Path("/root/.config/verity/r2.env")
PLACEMENT = "/users/daniel_reuter/verity-b300"
ENV = (("CONFIGURATION", "glm53-fp8-b300-tp8-mtp5"), ("VERITY_BENCH_VENV", f"{PLACEMENT}/venv312"),
       ("CC_SHIM", f"{PLACEMENT}/gcc13/shim"), ("CUDA_HOME", f"{PLACEMENT}/cuda-12.9"),
       ("PHASES", "build ties checkpoint record close replay plain figures"), ("WORKLOADS", "1x8x2"),
       ("TIMEOUTS", "checkpoint=50,record=45,close=30,replay=70,plain=35"))
PHASES = ("cpu", "build", "ties", "checkpoint", "plain", "settings", "record", "close", "replay", "figures")
CODE = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
RUN_ID = re.compile(r"r\d{8}-\d{6}-[0-9a-f]{4}")
SLURM = ("ssh", "-n", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none", "-o", "ForwardAgent=no",
         "-o", "ClearAllForwardings=yes", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=yes",
         "-o", "UserKnownHostsFile=/data/state/vcf-studio-known-hosts", "-o", "GlobalKnownHostsFile=/dev/null",
         "-i", "/data/state/secrets/vcf-b300-login", f"{ACCOUNT}@login.verifiable.studio")


def launch_line(run_id: str, max_min: int = MAX_MIN) -> list[str]:
    """Job 17's launch with this run's id: eight cards, no WORK, so the session stages its checkpoint itself."""
    line = [str(RESEARCH), "run", "--id", run_id, "--runs-dir", str(RUNS), "--on", MACHINE, "--project", "verity", "--source", ".",
            "--cwd", "source", "--reservation", RESERVATION, "--gpus", "8", "--cpus", "96", "--mem-gb", "1600",
            "--max-min", str(max_min), "--pend-min", str(PEND_MIN)]
    for name, value in ENV:
        line += ["--env", f"{name}={value}"]
    return [*line, "--", "bash", "benchmarks/serving/session.sh"]


def run(argv: list[str], cwd: Path | None = None, timeout: float = 30, env: dict[str, str] | None = None) -> tuple[int, str]:
    """``argv``'s exit status and stdout; its stderr is dropped, and no stdin reaches it."""
    try:
        r = subprocess.run(argv, cwd=cwd, timeout=timeout, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, text=True)
    except (OSError, subprocess.TimeoutExpired):
        return 255, ""
    return r.returncode, r.stdout.strip()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a: Any, **k: Any) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def http(url: str, body: dict | None = None, token: str | None = None) -> tuple[int, Any]:
    """POST ``body`` as JSON (GET without one), certificates verified and no redirect followed: the status and the JSON answer,
    None where there is none. Status 0: no answer."""
    headers = {"content-type": "application/json"} if body is not None else {}
    if token:
        headers["authorization"] = "Bearer " + token
    if not url.startswith("https://"):
        return 0, None
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers=headers,  # noqa: S310
                                 method="GET" if body is None else "POST")
    try:
        with _OPENER.open(req, timeout=15) as res:
            status, raw = res.status, res.read(1 << 20)
    except urllib.error.HTTPError as e:
        status, raw = e.code, b""
    except (OSError, ValueError):
        return 0, None
    try:
        return status, json.loads(raw) if raw else None
    except ValueError:
        return status, raw.decode(errors="replace")


def ref(name: str, exec: Callable = run) -> str | None:
    """The commit ``name`` points at on GitHub, None where there is no such ref or no answer."""
    rc, out = exec(["git", "ls-remote", REPO_URL, name], timeout=20)
    m = re.fullmatch(r"([0-9a-f]{40})\t" + re.escape(name), out)
    return m.group(1) if rc == 0 and m else None


def fields(line: str) -> dict[str, str]:
    """One `scontrol -o` record as a mapping; ValueError where it is not exactly one record or names a key twice."""
    if not line or "\n" in line:
        raise ValueError("expected one Slurm record")
    pairs = [s.split("=", 1) for s in line.split() if "=" in s]
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError("ambiguous Slurm record")
    return dict(pairs)


def site(query: Callable[[str], str], now: int) -> str | None:
    """Why the node can't take the run's whole box now, None where it can: read from the scheduler, never from the job."""
    try:
        r = fields(query(f"TZ=UTC scontrol -o show reservation {RESERVATION}"))
        n = fields(query(f"scontrol -o show node {NODE}"))
        queued = query(f"squeue -h -u {ACCOUNT} -o %i")
    except (ValueError, OSError) as e:
        return f"the scheduler was not read ({e})"
    if (r.get("ReservationName") != RESERVATION or r.get("State") != "ACTIVE" or r.get("Nodes") != NODE
            or ACCOUNT not in r.get("Users", "").split(",")):
        return "the reservation is not active on the node for the account"
    try:
        closes = utc(r["EndTime"])
    except (KeyError, ValueError):
        return "the reservation's end was not read"
    if closes - now < BOX_S + 15 * 60:
        return "the reservation ends inside the run's box"
    state = n.get("State", "").split("+")
    if (n.get("NodeName") != NODE or "main" not in n.get("Partitions", "").split(",") or state[0] != "IDLE"
            or not set(state[1:]) <= {"RESERVED", "DYNAMIC_NORM"} or n.get("CPUAlloc") != "0" or n.get("AllocMem") != "0"):
        return f"the node is not idle ({n.get('State')})"
    if queued != "":
        return "the account has jobs in the queue"
    return None


def gates(now: int, *, status: bytes | None, query: Callable[[str], str], exec: Callable = run, home: Path = HOME,
          free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free) -> list[tuple[str, str | None]]:
    """Each gate with why it does not hold, None where it does."""
    out: list[tuple[str, str | None]] = []
    out.append(("before the dispatch deadline", None if now < EXPIRES else "dispatch expired at 2026-12-20T08:30Z"))
    out.append(("inside the held window", None if now + BOX_S <= HELD_UNTIL else "the run's box passes 2026-12-20T13:30Z"))
    earlier = [p.name for p in (home / "claimed.json", home / "dispatched.json") if p.exists()]
    earlier += [p.name for p in (home / "runs").iterdir()] if (home / "runs").is_dir() else []
    out.append(("no earlier attempt", f"found {', '.join(earlier)}" if earlier else None))
    rc, head = exec(["git", "rev-parse", "--verify", "HEAD^{commit}"], cwd=home / "verity", timeout=10)
    rc2, dirty = exec(["git", "status", "--porcelain"], cwd=home / "verity", timeout=30)
    out.append(("the pinned checkout", None if rc == 0 and head == COMMIT and rc2 == 0 and dirty == ""
                else "the checkout is not clean at the pinned commit"))
    out.append(("the operator's reviewed STATUS.md", "STATUS.md was not read" if status is None else None
                if hashlib.sha256(status).hexdigest() == STATUS_SHA256 else "STATUS.md is not the reviewed one"))
    out.append(("room on the pod's disk", None if free(home) >= DISK_FLOOR else "under 20 GiB free for the run's records"))
    out.append(("the node, reservation and queue", site(query, now)))
    return out


WORKLOAD = re.compile(r"\d{1,6}x\d{1,6}x\d{1,6}(?:@\d{1,6}/\d{1,6})?")
SUMMARY_MAX = 48_000


def _num(x: Any) -> int | float | None:
    return round(x, 4) if isinstance(x, float) else x if isinstance(x, int) and not isinstance(x, bool) else None


def _code(x: Any) -> str | None:
    return x if isinstance(x, str) and CODE.fullmatch(x) else None


def _name(x: Any) -> str | None:
    return x if isinstance(x, str) and WORKLOAD.fullmatch(x) else None


def _flag(x: Any) -> bool | None:
    return x if isinstance(x, bool) else None


def _rows(doc: Any, key: str) -> list[dict]:
    rows = doc.get(key) if isinstance(doc, dict) else None
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def _served(w: dict) -> dict:
    served = w.get("served") if isinstance(w.get("served"), dict) else {}
    outputs = w.get("outputs")
    return {"name": _name(w.get("name")), "pass": _flag(w.get("pass")), "reason": _code(w.get("reason")),
            "outputs": len(outputs) if isinstance(outputs, list) else None, "startup_s": _num(w.get("startup_s")),
            **{k: _num(served.get(k)) for k in ("requests", "output_tokens", "tokens_per_s", "wall_s", "latency_p50_s",
                                                "latency_p90_s", "latency_max_s")}}


def sanitized(summary: Any, *, run_id: str, slurm_job: str, rc: Any, replay: Any = None, close: Any = None, record: Any = None,
              plain: Any = None) -> str:
    """The run's results as a JSON string of allowlisted fields alone: outcomes, codes, counts and seconds. No path, log,
    detail, dataset, prompt or output is copied, and a name goes through only in a workload's or a code's form."""
    phases = [{"name": r["name"], "ran": r.get("ran") is True, "pass": _flag(r.get("pass")), "reason": _code(r.get("reason")),
               "seconds": _num(r.get("seconds"))} for r in _rows(summary, "phases") if r.get("name") in PHASES]
    doc: dict[str, Any] = {"key": REQUEST["key"], "commit": COMMIT, "run_id": run_id, "slurm_job": slurm_job, "rc": _num(rc),
                           "ok": _flag(summary.get("ok")) if isinstance(summary, dict) else None, "phases": phases}
    epochs = []
    for e in _rows(replay, "epochs"):
        a = e.get("aligned") if isinstance(e.get("aligned"), dict) else {}
        epochs.append({"name": _name(e.get("name")), "pass": _flag(e.get("pass")), "reason": _code(e.get("reason")),
                       **{k: _num(a.get(k)) for k in ("aligned", "planned", "steps", "steps_tokens_equal")},
                       "rows": [{"step": _num(r.get("step")), "rank": _num(r.get("rank")), "aligned": _num(r.get("aligned")),
                                 "planned": _num(r.get("planned")), "tokens": _flag(r.get("tokens")), "reason": _code(r.get("reason"))}
                                for r in _rows(a, "rows")[:512]]})
    doc["replay"] = epochs
    doc["close"] = [{"name": _name(e.get("name")), "pass": _flag(e.get("pass")), "reason": _code(e.get("reason")),
                     "accepted": _num((e.get("prechecked") or {}).get("accepted")) if isinstance(e.get("prechecked"), dict) else None,
                     "calls": _num((e.get("prechecked") or {}).get("calls")) if isinstance(e.get("prechecked"), dict) else None,
                     "refused": {k: _num(v) for k, v in ((e.get("prechecked") or {}).get("refused") or {}).items()
                                 if isinstance(k, str) and CODE.fullmatch(k)} if isinstance(e.get("prechecked"), dict) else None}
                    for e in _rows(close, "epochs")]
    doc["record"] = [_served(w) for w in _rows(record, "workloads")]
    doc["plain"] = [_served(w) for w in _rows(plain, "workloads")]
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    if len(text) > SUMMARY_MAX:
        for e in doc["replay"]:
            e["rows"] = None
        text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return text


def store_env() -> dict[str, str]:
    """The environment a fetch reads the store with: this process's, plus r2.env's names, which no line here prints."""
    env = dict(os.environ)
    for ln in STORE_ENV.read_text().splitlines():
        m = re.fullmatch(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)", ln)
        if m:
            env[m.group(1)] = m.group(2).strip().strip("'\"")
    env["RESEARCH_WRITE_THROUGH"] = "0"
    return env


def note(home: Path, **event: Any) -> None:
    """One line of the one-shot's own record, and of its output: states, ids and times, never a token."""
    line = json.dumps({"at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), **event}, sort_keys=True)
    print(line, flush=True)
    with (home / "status.jsonl").open("a") as f:
        f.write(line + "\n")


def mark(path: Path, doc: dict) -> None:
    """``doc`` at ``path``, which must not exist, on disk before this returns."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, json.dumps(doc, sort_keys=True).encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    d = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(d)
    finally:
        os.close(d)


def once(post: Callable[[str, dict], tuple[int, Any]], check: Callable[[int], list[tuple[str, str | None]]], *,
         home: Path = HOME, clock: Callable[[], int] = lambda: int(time.time()), wait: Callable[[float], None] = time.sleep,
         exec: Callable = run, fetch_env: Callable[[], dict[str, str]] = store_env, tick: float = 30) -> str:
    """Poll the gates; on the first pass where all hold, claim REQUEST, and on the one lease run the job to its finish."""
    while True:
        now = clock()
        if now >= EXPIRES:
            return "expired: nothing was claimed"
        held = [f"{name}: {why}" for name, why in check(now) if why is not None]
        if not held:
            status, c = post("claim", dict(REQUEST))
            if status == 200 and isinstance(c, dict):
                break
            note(home, state="unclaimed", claim_status=status)
        else:
            note(home, state="waiting", gates=held)
        wait(tick)
    job, lease = c.get("job") or {}, c.get("lease_token")
    mark(home / "claimed.json", {"job": job.get("id"), "attempt": c.get("attempt"), "key": REQUEST["key"], "at": now})
    run_id: str | None = None

    def send(step: str, body: dict) -> tuple[int, Any]:
        return post(f"{job.get('id')}/{step}", {"lease_token": lease, **body})

    def finish(outcome: str, summary: str) -> str:
        """Finish on this lease; an answer that is none, or a server's fault, is asked again on the same lease. Nothing is
        claimed or launched again whatever it answers."""
        for _ in range(FINISH_TRIES):
            status, _answer = send("finish", {"outcome": outcome, "summary": summary, "run_id": run_id})
            if status not in (0, 429) and status < 500:
                break
            wait(tick)
        note(home, state="finished", outcome=outcome, finish_status=status, run_id=run_id)
        return f"{outcome}: {summary}"

    def renew(progress: dict) -> bool | None:
        """Whether Control asks for a cancel; None where the lease was not confirmed for six more minutes."""
        status, r = send("renew", {"progress": progress})
        try:
            good = status == 200 and isinstance(r["cancel"], bool) and utc(r["lease_expires_at"].rstrip("Z").split(".")[0]) > clock() + 360
        except (KeyError, TypeError, ValueError, AttributeError):
            good = False
        return r["cancel"] if good else None

    if not isinstance(job.get("id"), int) or not isinstance(lease, str) or not lease:
        return "stopped: the claim's answer names no job or lease"
    if job.get("machine_kind") != KIND or c.get("attempt") != 1 or job.get("payload") != REQUEST:
        return finish("error", "unexpected grant, attempt or payload")
    if renew({"phase": "preflight"}) is not False:
        return finish("error", "lease not confirmed, or cancelled, before dispatch")
    if [why for name, why in check(clock()) if why is not None and name != "no earlier attempt"]:
        return finish("error", "preflight refused after the claim")
    run_id = "r" + datetime.fromtimestamp(clock(), UTC).strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    run_dir = home / "runs" / run_id
    try:
        mark(home / "dispatched.json", {"job": job["id"], "key": REQUEST["key"], "run_id": run_id, "commit": COMMIT})
    except OSError:
        return finish("error", "dispatch blocked by an earlier marker")
    end = clock() + BOX_S + COLLECT_MIN * 60
    result = ("error", "unconfirmed dispatch or completion: reconcile with Slurm")
    exec(launch_line(run_id), cwd=home / "verity", timeout=300)
    try:
        rec = json.loads((run_dir / "remote.json").read_text())
        slurm_job = str(rec["slurm_job"])
        if rec.get("run_id") != run_id or rec.get("machine") != MACHINE or rec.get("source_sha") != COMMIT or not slurm_job.isdigit():
            raise ValueError
    except (OSError, ValueError, KeyError):
        return finish(*result)
    note(home, state="submitted", run_id=run_id, slurm_job=slurm_job)
    asked = False
    while clock() < end:
        cancel = renew({"phase": "submitted", "run_id": run_id, "slurm_job": slurm_job})
        if cancel and not asked:
            asked = True
            exec([str(RESEARCH), "cancel", run_id, "--runs-dir", str(home / "runs"), "--reason", "platform cancellation"],
                 cwd=home / "verity", timeout=60)
        rc, _ = exec([str(RESEARCH), "fetch", run_id, "--runs-dir", str(home / "runs")], cwd=home / "verity", timeout=120, env=fetch_env())
        try:
            rec = json.loads((run_dir / "remote.json").read_text())
        except (OSError, ValueError):
            rec = {}
        if rc != 0 or rec.get("phase") != "published" or str(rec.get("slurm_job")) != slurm_job:
            wait(tick)
            continue
        def read(*rel: str) -> Any:
            for r in rel:
                try:
                    return json.loads((run_dir / "out" / r).read_text())
                except (OSError, ValueError):
                    continue
            return None

        summary = read("summary.json")
        if summary is None:
            result = ("error", "published without a readable summary")
            break
        text = sanitized(summary, run_id=run_id, slurm_job=slurm_job, rc=(rec.get("last_observed") or {}).get("rc"),
                         replay=read("replay/replay.json"), close=read("close/close.json"), record=read("record/record.json"),
                         plain=read("plain.json", "plain/plain.json"))
        ok = json.loads(text)["ok"]
        result = ("passed", text) if ok is True else ("failed", text) if ok is False else ("error", text)
        break
    return finish(*result)


def slurm(command: str) -> str:
    rc, out = run([*SLURM, command], timeout=12)
    if rc != 0:
        raise OSError("ssh to the login node failed")
    return out


def operator_status() -> bytes | None:
    """The operator's STATUS.md at its branch's head as it is there now, None where either was not read."""
    head = ref(STATUS_REF)
    if head is None:
        return None
    try:
        with _OPENER.open(urllib.request.Request(f"{RAW_URL}/{head}/STATUS.md"), timeout=15) as res:  # noqa: S310
            return res.read(1 << 20) if res.status == 200 else None
    except (OSError, ValueError):
        return None


def main(argv: list[str]) -> int:
    mode = argv[0] if len(argv) == 1 else ""
    if mode == "probe":
        at = ref(PROBE_REF)
        if at == COMMIT:
            (HOME / "probe-ack.json").write_text(json.dumps({"ref": PROBE_REF, "commit": at, "at": int(time.time()), "submitted": False}))
        print(f"probe: {PROBE_REF} is {'at the pinned commit: acknowledged, nothing submitted' if at == COMMIT else 'absent' if at is None else 'at another commit: ignored'}")
        return 0 if at == COMMIT else 1
    if mode == "auth":
        status, _ = http(f"{ORIGIN}/api/jobs/claim", {"probe": True}, TOKEN.read_text().strip())
        print(f"auth: HTTP {status} ({'admitted' if status == 400 else 'refused' if status == 401 else 'unexpected'})")
        return 0 if status == 400 else 1
    if mode == "gates":
        rows = gates(int(time.time()), status=operator_status(), query=slurm)
        for name, why in rows:
            print(f"{'holds ' if why is None else 'HELD  '} {name}{'' if why is None else ': ' + why}")
        return 0 if all(why is None for _, why in rows) else 1
    if mode == "line":
        rc, _ = run(launch_line("r20261220-000000-abcd", max_min=241), cwd=SOURCE, timeout=120)
        print(f"line: the launcher's exit {rc} (2 is its refusal by name); run dirs made: {len(list(RUNS.iterdir()))}")
        return 0 if rc == 2 and not list(RUNS.iterdir()) else 1
    if mode == "arm":
        enabled = HOME / "ENABLED"
        if not enabled.is_file() or enabled.read_text().strip() != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
            print("arm: disabled: ENABLED does not hold this file's sha256", file=sys.stderr)
            return 3
        if any(p.stat().st_mode & 0o077 for p in (TOKEN, HOME)):
            print("arm: the token file or the directory is open to others", file=sys.stderr)
            return 3
        token = TOKEN.read_text().strip()
        said = once(lambda route, body: http(f"{ORIGIN}/api/jobs/{route}", body, token),
                    lambda now: gates(now, status=operator_status(), query=slurm))
        print(said)
        return 0 if said.startswith(("passed", "failed")) else 1
    print(__doc__.split("\n\n")[1], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""The control pod's standing worker for repo-run-v1 jobs of the staging Control: a public commit's argv on VCF's B300 node,
inside repo_run_box.py's Landlock domain, one job at a time, each launched once.

  repo_worker.py readiness   every gate and pinned file with why it does not hold; nothing is claimed or submitted
  repo_worker.py serve       claim, launch, follow and finish, job after job; refused unless ENABLED holds this file's sha256

Nothing of a job's commit is fetched, read or run on the pod, and nothing of it runs on the node outside the box: the
batch script is repo_run_box.py with the request written into it as base64, submitted by the reviewed vcf-job-run.sh with no
payload, so no evidence-store key meets the job's files. The job's numbers become sbatch's limits; its argv is never a
shell's. Windows, the operator's agreement and the node's gates are glm_worker's, read from this worker's own config.json.
"""
from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import glm_worker as G
import tp8_oneshot as base

RECIPE = "repo-run-v1"
REPO = "compute-verification/verity"
FIELDS = {"repo", "recipe", "key", "commit", "gpus", "cpus", "memoryGiB", "minutes", "argv"}
RANGES = {"gpus": (1, 8), "cpus": (1, 16), "memoryGiB": (4, 128), "minutes": (1, 240)}
HOME = base.PILOT / "repo-worker"
PINNED = {"vcf-job-run.sh": "359931850daac49e9861e6860246cfea5b25c1b94ec26d618dc052b6a737f61b", "repo_run_box.py": "246e561795ff67b83eb6e442b42027674e5516b7e66ab7e9feb9da0807429d44"}
SHORTEST_S = G.box_s(1)
SUMMARY_TAIL, SUMMARY_FILES = 3000, 40


def job_refusal(p: Any) -> str | None:
    """Why ``p`` is no repo-run-v1 job, None where it is one."""
    if not isinstance(p, dict) or set(p) != FIELDS:
        return "the payload's fields are not the recipe's"
    if p["repo"] != REPO or p["recipe"] != RECIPE:
        return "the repository or the recipe is another's"
    if not isinstance(p["key"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", p["key"]):
        return "the key is not a plain name"
    if not isinstance(p["commit"], str) or not re.fullmatch(r"[0-9a-f]{40}", p["commit"]):
        return "the commit is not a full id"
    for k, (lo, hi) in RANGES.items():
        if type(p[k]) is not int or not lo <= p[k] <= hi:
            return f"{k} is not a whole number from {lo} to {hi}"
    a = p["argv"]
    if not isinstance(a, list) or not 1 <= len(a) <= 64:
        return "argv is not a list of 1 to 64 strings"
    for s in a:
        try:
            ok = isinstance(s, str) and 1 <= len(s.encode()) <= 1024 and not any(ord(ch) < 32 or 127 <= ord(ch) < 160 for ch in s)
        except UnicodeError:
            ok = False
        if not ok:
            return "an argv string is empty, over 1024 bytes, or holds a control character"
    return None


def script(p: dict, box: str) -> str:
    """The batch script: the box with the request in it as base64, so no byte of the job's meets a shell or a parser."""
    line = 'REQUEST_B64 = ""\n'
    if box.count(line) != 1:
        raise ValueError("the box has no one place for the request")
    request = {k: p[k] for k in ("commit", "argv", "minutes", "cpus", "key")}
    return box.replace(line, f'REQUEST_B64 = "{base64.b64encode(json.dumps(request).encode()).decode()}"\n')


def launch_line(p: dict, job: int, c: dict, home: Path, jobscript: Path) -> list[str]:
    return ["bash", str(home / "vcf-job-run.sh"), f"repo-run-{job}", c["partition"], str(p["minutes"]), str(jobscript),
            f"--gres=gpu:{p['gpus']}", f"--cpus-per-task={p['cpus']}", f"--mem={p['memoryGiB']}G", f"--reservation={c['reservation']}"]


def pins(home: Path) -> str | None:
    for name, want in PINNED.items():
        try:
            if hashlib.sha256((home / name).read_bytes()).hexdigest() != want:
                return f"{name} is not the reviewed file"
        except OSError:
            return f"{name} was not read"
    return None


def _text(raw: bytes, cap: int) -> str:
    return "".join(ch if ch == "\n" or 32 <= ord(ch) < 127 else "?" for ch in raw.decode(errors="replace"))[-cap:]


def summary(p: dict, out: Path, slurm_job: str) -> tuple[str, bool]:
    """What the caller gets: the job's exit, its log's end and its artifacts' receipt, each field of its own form; and
    whether the argv exited 0."""
    r = G.read_json(out / "result" / "receipt.json") or {}
    num = lambda v: v if type(v) is int else None  # noqa: E731
    a = r.get("artifacts") if isinstance(r.get("artifacts"), dict) else {}
    files = [{"path": f["path"], "bytes": f["bytes"], "sha256": f["sha256"], "copied": f.get("copied") is True}
             for f in a.get("files", []) if isinstance(f, dict) and isinstance(f.get("path"), str)
             and re.fullmatch(r"[A-Za-z0-9._/-]{1,512}", f["path"]) and type(f.get("bytes")) is int
             and isinstance(f.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", f["sha256"])]
    try:
        tail = _text((out / "result" / "log-tail.txt").read_bytes()[-4 * SUMMARY_TAIL:], SUMMARY_TAIL)
        sacct = _text((out / "sacct.txt").read_bytes()[:400], 300).strip()
    except OSError:
        tail, sacct = "", ""
    ran = r.get("commit") == p["commit"]
    doc = {"recipe": RECIPE, "key": p["key"], "commit": p["commit"], "gpus": p["gpus"], "cpus": p["cpus"], "memoryGiB": p["memoryGiB"],
           "minutes": p["minutes"], "slurm_job": slurm_job, "receipt": ran, "exit": num(r.get("exit")), "signal": num(r.get("signal")),
           "stopped": r.get("stopped") if r.get("stopped") in ("over its minutes", "over the disk cap") else None,
           "seconds": num(r.get("seconds")), "landlock_abi": num(r.get("landlock_abi")), "log_bytes": num(r.get("log_bytes")),
           "log_tail": tail, "artifacts": files[:SUMMARY_FILES], "artifacts_listed": len(files), "artifacts_skipped": num(a.get("skipped")),
           "artifacts_copied_bytes": num(a.get("copied_bytes")), "scheduler": sacct}
    return json.dumps(doc, sort_keys=True, separators=(",", ":")), ran and r.get("exit") == 0


def start(argv: list[str], env: dict[str, str], log: Path) -> subprocess.Popen:
    with log.open("wb") as f:
        return subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def one(post: Callable[[str, dict], tuple[int, Any]], c: dict, answer: dict, *, home: Path, clock: Callable[[], int],
        wait: Callable[[float], None], start: Callable = start, exec: Callable = base.run, tick: float,
        check: Callable[..., list[tuple[str, str | None]]]) -> str:
    """One lease to its finish. Raises Stop where the lease, the launch or the finish can't be accounted for."""
    job, lease = answer.get("job") or {}, answer.get("lease_token")
    if type(job.get("id")) is not int or job["id"] < 1 or not isinstance(lease, str) or not lease:
        raise G.Stop("a claim answered 200 with no job id or lease")
    d = home / "jobs" / str(job["id"])
    if d.exists():
        raise G.Stop(f"job {job['id']} was leased again though its markers exist")
    d.mkdir(parents=True)
    base.mark(d / "claimed.json", {"job": job["id"], "attempt": answer.get("attempt"), "at": clock()})

    def send(step: str, body: dict) -> tuple[int, Any]:
        return post(f"{job['id']}/{step}", {"lease_token": lease, **body})

    def finish(outcome: str, text: str) -> str:
        for _ in range(base.FINISH_TRIES):
            status, _answer = send("finish", {"outcome": outcome, "summary": text, "run_id": None})
            if status not in (0, 429) and status < 500:
                break
            wait(tick)
        base.note(home, state="finished", job=job["id"], outcome=outcome, finish_status=status)
        if status != 200:
            raise G.Stop(f"job {job['id']}'s finish was answered {status}")
        base.mark(d / "finished.json", {"job": job["id"], "outcome": outcome, "at": clock()})
        return outcome

    def renew(progress: dict) -> bool | None:
        status, r = send("renew", {"progress": progress})
        try:
            good = status == 200 and isinstance(r["cancel"], bool) and G.utc(r["lease_expires_at"].split(".")[0]) > clock() + 360
        except (KeyError, TypeError, ValueError, AttributeError):
            good = False
        return r["cancel"] if good else None

    p = job.get("payload")
    if job.get("machine_kind") != base.KIND or answer.get("attempt") != 1:
        return finish("error", "unexpected machine kind or attempt")
    if why := job_refusal(p):
        return finish("failed", "refused: " + why)
    if renew({"phase": "preflight", "key": p["key"]}) is not False:
        return finish("error", "lease not confirmed, or cancelled, before dispatch")
    held = [name for name, why in check(clock(), G.box_s(p["minutes"])) if why is not None and name != "no job of this worker open"]
    if held == ["inside a window"]:
        return finish("failed", "refused: the job's box does not fit what is left of the window")
    if held or pins(home):
        return finish("error", "preflight refused after the claim")
    out = home / "runs" / f"job-{job['id']}"
    jobscript = d / "job.py"
    jobscript.write_text(script(p, (home / "repo_run_box.py").read_text()))
    base.mark(d / "dispatched.json", {"job": job["id"], "key": p["key"], "commit": p["commit"], "out": str(out)})
    end = clock() + (G.PEND_MIN + p["minutes"] + G.COLLECT_MIN) * 60
    proc = start(launch_line(p, job["id"], c, home, jobscript),
                 {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": os.environ.get("HOME", "/root"), "OUT": str(out), "PEND_MIN": str(G.PEND_MIN)},
                 d / "launcher.log")
    slurm_job, asked = None, False
    while proc.poll() is None and clock() < end:
        if slurm_job is None:
            try:
                m = re.search(r"^\S+ job (\d+)$", (out / "vcf-job.log").read_text(), re.M)
            except OSError:
                m = None
            if m:
                slurm_job = m.group(1)
                base.note(home, state="submitted", job=job["id"], slurm_job=slurm_job)
        cancel = renew({"phase": "submitted" if slurm_job else "submitting", "slurm_job": slurm_job})
        if cancel and slurm_job and not asked:
            asked = True
            exec(["bash", str(home / "vcf-job-run.sh"), "--cancel", slurm_job], timeout=60)
        wait(tick)
    if proc.poll() is None:
        raise G.Stop(f"job {job['id']}'s launcher is still running past its box: reconcile Slurm job {slurm_job} before anything else")
    if slurm_job is None:
        try:
            m = re.search(r"^\S+ job (\d+)$", (out / "vcf-job.log").read_text(), re.M)
        except OSError:
            m = None
        if not m:
            raise G.Stop(f"job {job['id']}'s launch left no receipt: reconcile with Slurm before anything else")
        slurm_job = m.group(1)
        base.note(home, state="submitted", job=job["id"], slurm_job=slurm_job)
    text, ok = summary(p, out, slurm_job)
    return finish("passed" if ok else "failed", text)


def serve(post: Callable[[str, dict], tuple[int, Any]], c: dict, check: Callable[..., list[tuple[str, str | None]]], *,
          home: Path = HOME, clock: Callable[[], int] = lambda: int(time.time()), wait: Callable[[float], None] = time.sleep,
          start: Callable = start, exec: Callable = base.run, tick: float = 30, rounds: int | None = None) -> str:
    """Jobs one after another, inside the windows alone, until the last window is over, a STOPPED file stands, or ``rounds``
    passes are done."""
    said = None
    n = 0
    while rounds is None or n < rounds:
        n += 1
        now = clock()
        if (home / "STOPPED").exists():
            return "stopped"
        if all(now + SHORTEST_S > w["end_s"] for w in c["windows"]):
            return "the last window is over"
        held = ["between windows"] if G.window(c, now) is None else [f"{name}: {why}" for name, why in check(now) if why is not None]
        if held:
            if held != said:
                base.note(home, state="waiting", gates=held)
            said = held
            wait(tick)
            continue
        said = None
        status, answer = post("claim", {"recipe": RECIPE})
        if status == 204:
            wait(tick)
            continue
        if status != 200 or not isinstance(answer, dict):
            raise G.Stop(f"a claim was answered {status}")
        base.note(home, state="leased", job=(answer.get("job") or {}).get("id"))
        one(post, c, answer, home=home, clock=clock, wait=wait, start=start, exec=exec, tick=tick, check=check)
    return "rounds done"


def enabled(home: Path) -> bool:
    f = home / "ENABLED"
    return f.is_file() and f.read_text().strip() == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def main(argv: list[str]) -> int:
    mode = argv[0] if len(argv) == 1 else ""
    if mode not in ("readiness", "serve"):
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    try:
        c = G.config(HOME)
    except (OSError, ValueError) as e:
        print(f"config.json: {e}", file=sys.stderr)
        return 3

    def check(now: int, need_s: int = SHORTEST_S) -> list[tuple[str, str | None]]:
        return G.gates(now, c, need_s, status=base.operator_status(), query=G.slurm, home=HOME)

    if mode == "readiness":
        rows = check(int(time.time()))
        rows.append(("the reviewed launcher and box", pins(HOME)))
        status, _ = base.http(f"{base.ORIGIN}/api/jobs/claim", {"probe": True}, base.TOKEN.read_text().strip())
        rows.append(("the machine's token (a malformed claim, which leases nothing)", None if status == 400 else f"answered {status}, not 400"))
        rows.append(("enabled", None if enabled(HOME) else "ENABLED does not hold this file's sha256"))
        rows.append(("not stopped", "STOPPED stands: " + (HOME / "STOPPED").read_text()[:200] if (HOME / "STOPPED").exists() else None))
        for name, why in rows:
            print(f"{'holds ' if why is None else 'HELD  '} {name}{'' if why is None else ': ' + why}")
        return 0 if all(why is None for _, why in rows) else 1
    if not enabled(HOME) or (HOME / "STOPPED").exists() or pins(HOME):
        print("serve: disabled: ENABLED does not hold this file's sha256, STOPPED stands, or a pinned file differs", file=sys.stderr)
        return 3
    if any(path.stat().st_mode & 0o077 for path in (base.TOKEN, HOME)):
        print("serve: the token file or the directory is open to others", file=sys.stderr)
        return 3
    lock = os.open(HOME / "worker.lock", os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("serve: another worker holds the lock", file=sys.stderr)
        return 4
    token = base.TOKEN.read_text().strip()
    try:
        print(serve(lambda route, body: base.http(f"{base.ORIGIN}/api/jobs/{route}", body, token), c, check))
        return 0
    except G.Stop as e:
        (HOME / "STOPPED").write_text(f"{datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')} {e}\n")
        base.note(HOME, state="stopped", why=str(e))
        return 5


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

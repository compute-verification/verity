#!/usr/bin/env python3
"""glm_worker.py readiness|line|serve: on the control pod, the standing worker for the staging Control's `glm53-serving-v1`
jobs on VCF's B300 node: one job at a time, each launched once, its result returned through its lease.

    readiness   what a launch needs, read now: the configuration, the trusted source, the machine's token (one malformed
                claim, which leases nothing), the gates. It claims nothing and launches nothing.
    line        a job's launch line with a time over the machine's cap, which the launcher refuses before anything is sent.
    serve       refused unless ENABLED holds this file's sha256 and no STOPPED file stands. It holds the one lock, and while
                every gate holds it claims `{"recipe": RECIPE}`; on a lease it checks the job, fetches its commit, launches
                it once, renews while it fetches the result, and finishes. Then it takes the next.

A job names a public commit, the cards (1: the seven-layer GLM-5.3 on one card; 8: the full model on eight), the minutes,
the workloads and the phases, and nothing else: no command, path or variable is the client's. Of a job's commit only git
objects reach the pod, fetched by git and never checked out. The launcher archives the commit, and what of the archive runs
on the pod (`infra/vcf`, `tools/research`, under the root `.gitattributes`) must be the trees of TRUSTED, byte for byte in the
archive too; the rest of the commit runs on the node alone.

No claim is made outside config.json's windows. Inside one, the operator's STATUS.md at its branch's head must still hold
every line the window's agreement names, whole; the reservation must be active, the node idle with nothing of the account (but the shared worker's running jobs on its own nodes)
queued, and the disk must have room. A leased job whose own box does not fit what is left of the window is refused. Each job has its own markers, so none is launched twice. Anything the worker can't account
for writes STOPPED with why and ends it: a person removes the file. Stdlib only, with tp8_oneshot.py beside it.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import tp8_oneshot as base

RECIPE = "glm53-serving-v1"
REPO = "compute-verification/verity"
TRUSTED = "b2192ad2b295715344efb9395f5b3a5dfc8af5ac"
#: what of a commit's archive the pod runs, as `git ls-tree --full-tree` gives it for PINNED at TRUSTED: a commit whose
#: answer differs (another tree, or a .gitattributes in `infra/` or `tools/`) is refused
PINNED = (".gitattributes", "infra/.gitattributes", "infra/vcf", "tools/.gitattributes", "tools/research")
REVIEWED = ("100644 blob c9380068448ebf179ac1c317350d046dc3e3fc01\t.gitattributes\n"
            "040000 tree d15efaaca608e9890d79d9cfc1496719ac9ba082\tinfra/vcf\n"
            "040000 tree 66d087ea225be395169db69e369d5d89cac4bcd3\ttools/research")
ARCHIVED = ("infra/vcf", "tools/research")
FIELDS = frozenset({"repo", "recipe", "key", "commit", "gpus", "minutes", "workloads", "phases"})
KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
SHA = re.compile(r"[0-9a-f]{40}")
WORKLOAD = re.compile(r"[1-9]\d{0,5}x[1-9]\d{0,5}x[1-9]\d{0,5}")
PHASES = ("build", "ties", "checkpoint", "plain", "record", "close", "replay", "figures", "settings")
SHAPES = {1: ("glm53-7l-fp8-b300-tp1-mtp5", 12, 96), 8: ("glm53-fp8-b300-tp8-mtp5", 96, 1600)}
PEND_MIN, MINUTES_MIN, MINUTES_MAX, COLLECT_MIN, MARGIN_MIN = 5, 15, 240, 30, 15
SHORTEST_S = (PEND_MIN + MINUTES_MIN + MARGIN_MIN) * 60


def box_s(minutes: int) -> int:
    """What a job of ``minutes`` holds the node for at most: its pending time, its minutes and a margin."""
    return (PEND_MIN + minutes + MARGIN_MIN) * 60
HOME = base.PILOT / "glm-worker"
MACHINE = base.MACHINE


class Stop(Exception):
    """The worker can't account for what it sees: it writes STOPPED and ends."""


def utc(text: str) -> int:
    return int(datetime.fromisoformat(text.removesuffix("Z")).replace(tzinfo=UTC).timestamp())


def config(home: Path) -> dict:
    """config.json: the reservation, its node and account, and the windows, each with its start, its end and the lines of the
    operator's STATUS.md that agree it (None: not agreed yet, so nothing is claimed in it)."""
    c = json.loads((home / "config.json").read_text())
    for k in ("reservation", "node", "partition", "account"):
        if not isinstance(c.get(k), str) or not c[k]:
            raise ValueError(f"{k} is missing")
    if not re.fullmatch(r"[a-z0-9_]{1,64}", c["reservation"]) or not re.fullmatch(r"[a-z0-9-]{1,32}", c["node"]):
        raise ValueError("the reservation or the node is not a plain name")
    if not isinstance(c.get("windows"), list) or not c["windows"]:
        raise ValueError("windows is missing")
    for w in c["windows"]:
        w["start_s"], w["end_s"] = utc(w["start"]), utc(w["end"])
        a = w.get("agreement")
        if w["start_s"] >= w["end_s"] or not (a is None or (isinstance(a, list) and a and all(isinstance(x, str) and x.strip() == x and x for x in a))):
            raise ValueError("a window's times or agreement are not of their forms")
    if any(a["start_s"] < b["end_s"] and b["start_s"] < a["end_s"] for i, a in enumerate(c["windows"]) for b in c["windows"][i + 1:]):
        raise ValueError("two windows overlap")
    return c


def window(c: dict, now: int) -> dict | None:
    """The window ``now`` is in, None between windows and after the last."""
    return next((w for w in c["windows"] if w["start_s"] <= now < w["end_s"]), None)


def job_refusal(p: Any) -> str | None:
    """Why ``p`` is not a job this worker runs, None where it is."""
    if not isinstance(p, dict) or set(p) != FIELDS:
        return "the payload's fields are not exactly the recipe's"
    if p["repo"] != REPO or p["recipe"] != RECIPE:
        return "another repository or recipe"
    if not isinstance(p["key"], str) or not KEY.fullmatch(p["key"]):
        return "the key is not a plain name"
    if not isinstance(p["commit"], str) or not SHA.fullmatch(p["commit"]):
        return "the commit is not a full sha"
    if type(p["gpus"]) is not int or p["gpus"] not in SHAPES:
        return "gpus is not 1 or 8"
    if type(p["minutes"]) is not int or not 15 <= p["minutes"] <= MINUTES_MAX:
        return "minutes is not a whole number from 15 to 240"
    w = p["workloads"].split(",") if isinstance(p["workloads"], str) else []
    if not 1 <= len(w) <= 8 or not all(WORKLOAD.fullmatch(x) for x in w):
        return "workloads is not one to eight RxPxO entries"
    ph = p["phases"].split(" ") if isinstance(p["phases"], str) else []
    if not ph or len(set(ph)) != len(ph) or not set(ph) <= set(PHASES):
        return "phases is not a set of the session's phases"
    return None


def launch_line(p: dict, run_id: str, c: dict, runs: Path, minutes: int | None = None) -> list[str]:
    """The one launch a valid job has: every value is the recipe's or one of the job's checked fields."""
    configuration, cpus, mem_gb = SHAPES[p["gpus"]]
    line = [str(base.RESEARCH), "run", "--id", run_id, "--runs-dir", str(runs), "--on", MACHINE, "--project", "verity",
            "--source", ".", "--cwd", "source", "--reservation", c["reservation"], "--gpus", str(p["gpus"]), "--cpus", str(cpus),
            "--mem-gb", str(mem_gb), "--max-min", str(p["minutes"] if minutes is None else minutes), "--pend-min", str(PEND_MIN)]
    env = (("CONFIGURATION", configuration), ("VERITY_BENCH_VENV", f"{base.PLACEMENT}/venv312"),
           ("CC_SHIM", f"{base.PLACEMENT}/gcc13/shim"), ("CUDA_HOME", f"{base.PLACEMENT}/cuda-12.9"),
           ("PHASES", p["phases"]), ("WORKLOADS", p["workloads"]))
    for name, value in env:
        line += ["--env", f"{name}={value}"]
    return [*line, "--", "bash", "benchmarks/serving/session.sh"]


def git(repo: Path, *args: str, exec: Callable = base.run, timeout: float = 120) -> tuple[int, str]:
    """git in the worker's own repository, which has no work tree: no hook, filter or config of a fetched commit runs."""
    return exec(["git", "--no-replace-objects", "-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=never",
                 "-c", "fetch.fsckObjects=true", "-C", str(repo), *args], timeout=timeout)


def archive_digests(repo: Path, commit: str, read: Callable[[Path, str], bytes]) -> dict[str, str] | None:
    """Each regular file of ARCHIVED in ``commit``'s archive, by its path -> sha256; None where the archive holds anything there
    that is no regular file or directory (a link), or was not read."""
    try:
        data = read(repo, commit)
        out: dict[str, str] = {}
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            for m in tf:
                if m.name == "pax_global_header" or m.isdir():
                    continue
                if not m.isreg():
                    return None
                out[m.name] = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
        return out
    except (OSError, tarfile.TarError, ValueError):
        return None


def read_archive(repo: Path, commit: str) -> bytes:
    r = subprocess.run(["git", "--no-replace-objects", "-C", str(repo), "archive", "--format=tar", commit, "--", *ARCHIVED],
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=300)
    if r.returncode != 0:
        raise OSError("git archive failed")
    return r.stdout


def source_refusal(repo: Path, commit: str, *, exec: Callable = base.run, read: Callable[[Path, str], bytes] = read_archive) -> str | None:
    """Why ``commit``, already fetched, may not be launched from ``repo``; None where what the pod runs of it is TRUSTED's."""
    rc, kind = git(repo, "cat-file", "-t", commit, exec=exec)
    if rc != 0 or kind != "commit":
        return "the commit is not in the repository"
    rc, tree = git(repo, "ls-tree", "--full-tree", commit, "--", *PINNED, exec=exec)
    if rc != 0 or tree != REVIEWED:
        return "the commit's infra/vcf, tools/research or archive attributes are not the reviewed ones"
    rc, trusted = git(repo, "ls-tree", "--full-tree", TRUSTED, "--", *PINNED, exec=exec)
    if rc != 0 or trusted != REVIEWED:
        return "the trusted commit is not in the repository as reviewed"
    mine, theirs = archive_digests(repo, commit, read), archive_digests(repo, TRUSTED, read)
    if mine is None or theirs is None or not theirs or mine != theirs:
        return "the commit's archive of the coordinator's files is not the trusted one's"
    return None


def prepare(repo: Path, commit: str, *, exec: Callable = base.run) -> str | None:
    """Fetch ``commit``'s objects and point HEAD at it, with no file of it written; why not, or None."""
    rc, _ = git(repo, "fetch", "--quiet", "--no-tags", "--no-recurse-submodules", "--depth", "1", base.REPO_URL, commit, exec=exec,
                timeout=600)
    if rc != 0:
        return "the commit was not fetched from the public repository"
    if why := source_refusal(repo, commit, exec=exec):
        return why
    for args in (("update-ref", "--no-deref", "HEAD", commit), ("read-tree", commit)):
        if git(repo, *args, exec=exec)[0] != 0:
            return "HEAD was not set to the commit"
    rc, head = git(repo, "rev-parse", "--verify", "HEAD^{commit}", exec=exec)
    return None if rc == 0 and head == commit else "HEAD is not the commit"


def site(query: Callable[[str], str], now: int, c: dict, need_s: int) -> str | None:
    """Why the node can't take a box of ``need_s`` now, None where it can."""
    try:
        r = base.fields(query(f"TZ=UTC scontrol -o show reservation {c['reservation']}"))
        n = base.fields(query(f"scontrol -o show node {c['node']}"))
        queued = [ln.split("|") for ln in query(f"squeue -h -u {c['account']} -o '%i|%T|%P|%N|%j'").splitlines() if ln.strip()]
    except (ValueError, OSError) as e:
        return f"the scheduler was not read ({e})"
    if (r.get("ReservationName") != c["reservation"] or r.get("State") != "ACTIVE" or r.get("Nodes") != c["node"]
            or c["account"] not in r.get("Users", "").split(",")):
        return "the reservation is not active on the node for the account"
    try:
        closes = base.utc(r["EndTime"])
    except (KeyError, ValueError):
        return "the reservation's end was not read"
    if closes - now < need_s:
        return "the reservation ends inside the box"
    state = n.get("State", "").split("+")
    if (n.get("NodeName") != c["node"] or c["partition"] not in n.get("Partitions", "").split(",") or state[0] != "IDLE"
            or not set(state[1:]) <= {"RESERVED", "DYNAMIC_NORM"} or n.get("CPUAlloc") != "0" or n.get("AllocMem") != "0"):
        return f"the node is not idle ({n.get('State')})"
    return None if all(shared_placement(row) for row in queued) else "the account has jobs in the queue"


SHARED_NODES = ("h100-sxm-1", "a100-1")
OTHER_PARTITIONS = ("amd",)


def shared_placement(row: list[str]) -> bool:
    """Whether a row of the account's queue (id, state, partition, node, name) is a job of the team's other workers that
    can take nothing of this worker's node: one in a partition this node is not in, in any state, or one running on an
    ordinary node of the shared worker. Any other row, a pending job of this node's partition among them, holds the gate."""
    if len(row) != 5 or not row[0].isdigit() or re.fullmatch(r"repo-run-[0-9]{1,9}", row[4]) is None:
        return False
    return row[2] in OTHER_PARTITIONS or (row[1] == "RUNNING" and row[3] in SHARED_NODES)


def gates(now: int, c: dict, need_s: int = SHORTEST_S, *, status: bytes | None, query: Callable[[str], str], home: Path = HOME,
          free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free) -> list[tuple[str, str | None]]:
    """Each gate with why it does not hold for a box of ``need_s``, None where it does."""
    w = window(c, now)
    lines = None if status is None else {ln.strip() for ln in status.decode(errors="replace").splitlines()}
    agreed = ("no window" if w is None else "config.json holds no agreement for this window" if w["agreement"] is None
              else "STATUS.md was not read" if lines is None else None if all(a in lines for a in w["agreement"])
              else "STATUS.md no longer holds the agreed lines")
    return [
        ("inside a window", "between windows, or after the last" if w is None else None if now + need_s <= w["end_s"]
         else f"the box passes the window's end, {w['end']}"),
        ("the operator's agreement for the window", agreed),
        ("no job of this worker open", "a job's markers show it unfinished" if any(
            (d / "claimed.json").exists() and not (d / "finished.json").exists() for d in (home / "jobs").glob("*")) else None),
        ("room on the pod's disk", None if free(home) >= base.DISK_FLOOR else "under 20 GiB free for a run's records"),
        ("the node, reservation and queue", site(query, now, c, need_s)),
    ]


def read_json(path: Path, cap: int = 64 << 20) -> Any:
    """``path``'s JSON where it is a regular file, not a link, of at most ``cap`` bytes; else None."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    try:
        with os.fdopen(fd, "rb") as f:
            if not os.path.isfile(path) or os.fstat(f.fileno()).st_size > cap:
                return None
            return json.loads(f.read())
    except (OSError, ValueError):
        return None


def sanitized(p: dict, out: Path, *, run_id: str, slurm_job: str, rc: Any) -> tuple[str, bool | None]:
    """The run's results as a JSON string of allowlisted fields alone (tp8_oneshot's rules), and the session's `ok`."""
    summary = read_json(out / "summary.json")
    plain = read_json(out / "plain.json")
    text = base.sanitized(summary, run_id=run_id, slurm_job=slurm_job, rc=rc, replay=read_json(out / "replay" / "replay.json"),
                          close=read_json(out / "close" / "close.json"), record=read_json(out / "record" / "record.json"),
                          plain=plain if plain is not None else read_json(out / "plain" / "plain.json"))
    doc = json.loads(text)
    doc.update(key=p["key"], commit=p["commit"], recipe=RECIPE, gpus=p["gpus"], minutes=p["minutes"], workloads=p["workloads"],
               phases_asked=p["phases"], summary_read=summary is not None)
    return json.dumps(doc, sort_keys=True, separators=(",", ":")), doc["ok"] if summary is not None else None


def one(post: Callable[[str, dict], tuple[int, Any]], c: dict, answer: dict, *, home: Path, clock: Callable[[], int],
        wait: Callable[[float], None], exec: Callable, fetch_env: Callable[[], dict[str, str]], tick: float,
        check: Callable[..., list[tuple[str, str | None]]], prepare: Callable[[Path, str], str | None]) -> str:
    """One lease to its finish. Raises Stop where the lease, the launch or the finish can't be accounted for."""
    job, lease = answer.get("job") or {}, answer.get("lease_token")
    if type(job.get("id")) is not int or job["id"] < 1 or not isinstance(lease, str) or not lease:
        raise Stop("a claim answered 200 with no job id or lease")
    d = home / "jobs" / str(job["id"])
    if d.exists():
        raise Stop(f"job {job['id']} was leased again though its markers exist")
    d.mkdir(parents=True)
    base.mark(d / "claimed.json", {"job": job["id"], "attempt": answer.get("attempt"), "at": clock()})
    run_id: str | None = None

    def send(step: str, body: dict) -> tuple[int, Any]:
        return post(f"{job['id']}/{step}", {"lease_token": lease, **body})

    def finish(outcome: str, summary: str) -> str:
        for _ in range(base.FINISH_TRIES):
            status, _answer = send("finish", {"outcome": outcome, "summary": summary, "run_id": run_id})
            if status not in (0, 429) and status < 500:
                break
            wait(tick)
        base.note(home, state="finished", job=job["id"], outcome=outcome, finish_status=status, run_id=run_id)
        if status != 200:
            raise Stop(f"job {job['id']}'s finish was answered {status}")
        base.mark(d / "finished.json", {"job": job["id"], "outcome": outcome, "run_id": run_id, "at": clock()})
        return outcome

    def renew(progress: dict) -> bool | None:
        status, r = send("renew", {"progress": progress})
        try:
            good = status == 200 and isinstance(r["cancel"], bool) and utc(r["lease_expires_at"].split(".")[0]) > clock() + 360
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
    if why := prepare(home / "repo", p["commit"]):
        return finish("failed", "refused: " + why)
    held = [name for name, why in check(clock(), box_s(p["minutes"])) if why is not None and name != "no job of this worker open"]
    if held == ["inside a window"]:
        return finish("failed", "refused: the job's box does not fit what is left of the window")
    if held:
        return finish("error", "preflight refused after the claim")
    run_id = "r" + datetime.fromtimestamp(clock(), UTC).strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    run_dir = home / "runs" / run_id
    base.mark(d / "dispatched.json", {"job": job["id"], "key": p["key"], "commit": p["commit"], "run_id": run_id})
    end = clock() + (PEND_MIN + p["minutes"] + COLLECT_MIN) * 60
    exec(launch_line(p, run_id, c, home / "runs"), cwd=home / "repo", timeout=300)
    rec = read_json(run_dir / "remote.json") or {}
    slurm_job = str(rec.get("slurm_job"))
    if rec.get("run_id") != run_id or rec.get("machine") != MACHINE or rec.get("source_sha") != p["commit"] or not slurm_job.isdigit():
        raise Stop(f"job {job['id']}'s launch left no receipt: reconcile run {run_id} with Slurm before anything else")
    base.note(home, state="submitted", job=job["id"], run_id=run_id, slurm_job=slurm_job)
    asked, result = False, None
    while clock() < end:
        cancel = renew({"phase": "submitted", "run_id": run_id, "slurm_job": slurm_job})
        if cancel and not asked:
            asked = True
            exec([str(base.RESEARCH), "cancel", run_id, "--runs-dir", str(home / "runs"), "--reason", "platform cancellation"],
                 cwd=home / "repo", timeout=60)
        rc, _ = exec([str(base.RESEARCH), "fetch", run_id, "--runs-dir", str(home / "runs")], cwd=home / "repo", timeout=180, env=fetch_env())
        rec = read_json(run_dir / "remote.json") or {}
        if rc == 0 and rec.get("phase") == "published" and str(rec.get("slurm_job")) == slurm_job:
            text, ok = sanitized(p, run_dir / "out", run_id=run_id, slurm_job=slurm_job, rc=(rec.get("last_observed") or {}).get("rc"))
            result = ("passed" if ok is True else "failed", text)
            break
        wait(tick)
    if result is None:
        finish("error", json.dumps({"key": p["key"], "run_id": run_id, "slurm_job": slurm_job, "state": "not published in its box"}))
        raise Stop(f"job {job['id']}'s run {run_id} was not published in its box: reconcile with Slurm and the store")
    return finish(*result)


def serve(post: Callable[[str, dict], tuple[int, Any]], c: dict, check: Callable[..., list[tuple[str, str | None]]], *,
          home: Path = HOME, clock: Callable[[], int] = lambda: int(time.time()), wait: Callable[[float], None] = time.sleep,
          exec: Callable = base.run, fetch_env: Callable[[], dict[str, str]] = base.store_env, tick: float = 30,
          prepare: Callable[[Path, str], str | None] = prepare, rounds: int | None = None) -> str:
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
        # Between windows nothing is read, of the operator, the scheduler or Control.
        held = ["between windows"] if window(c, now) is None else [f"{name}: {why}" for name, why in check(now) if why is not None]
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
            raise Stop(f"a claim was answered {status}")
        base.note(home, state="leased", job=(answer.get("job") or {}).get("id"))
        one(post, c, answer, home=home, clock=clock, wait=wait, exec=exec, fetch_env=fetch_env, tick=tick, check=check, prepare=prepare)
    return "rounds done"


def slurm(command: str) -> str:
    rc, out = base.run([*base.SLURM, command], timeout=12)
    if rc != 0:
        raise OSError("ssh to the login node failed")
    return out


def main(argv: list[str]) -> int:
    mode = argv[0] if len(argv) == 1 else ""
    if mode not in ("readiness", "line", "serve"):
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    try:
        c = config(HOME)
    except (OSError, ValueError) as e:
        print(f"config.json: {e}", file=sys.stderr)
        return 3

    def check(now: int, need_s: int = SHORTEST_S) -> list[tuple[str, str | None]]:
        return gates(now, c, need_s, status=base.operator_status(), query=slurm)

    if mode == "readiness":
        rows = check(int(time.time()))
        rows.append(("the trusted source in the worker's repository", source_refusal(HOME / "repo", TRUSTED)))
        status, _ = base.http(f"{base.ORIGIN}/api/jobs/claim", {"probe": True}, base.TOKEN.read_text().strip())
        rows.append(("the machine's token (a malformed claim, which leases nothing)", None if status == 400 else f"answered {status}, not 400"))
        rows.append(("enabled", None if enabled(HOME) else "ENABLED does not hold this file's sha256"))
        rows.append(("not stopped", "STOPPED stands: " + (HOME / "STOPPED").read_text()[:200] if (HOME / "STOPPED").exists() else None))
        for name, why in rows:
            print(f"{'holds ' if why is None else 'HELD  '} {name}{'' if why is None else ': ' + why}")
        return 0 if all(why is None for _, why in rows) else 1
    if mode == "line":
        p = {"repo": REPO, "recipe": RECIPE, "key": "line-test", "commit": TRUSTED, "gpus": 8, "minutes": 240, "workloads": "1x8x2",
             "phases": "build ties checkpoint record close replay plain figures"}
        if why := prepare(HOME / "repo", TRUSTED):
            print(f"line: {why}")
            return 1
        rc, _ = base.run(launch_line(p, "r20261220-000000-abcd", c, HOME / "runs", minutes=241), cwd=HOME / "repo", timeout=120)
        made = len(list((HOME / "runs").iterdir()))
        print(f"line: the launcher's exit {rc} (2 is its refusal by name); run dirs made: {made}")
        return 0 if rc == 2 and made == 0 else 1
    if not enabled(HOME) or (HOME / "STOPPED").exists():
        print("serve: disabled: ENABLED does not hold this file's sha256, or STOPPED stands", file=sys.stderr)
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
    except Stop as e:
        (HOME / "STOPPED").write_text(f"{datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')} {e}\n")
        base.note(HOME, state="stopped", why=str(e))
        return 5


def enabled(home: Path) -> bool:
    f = home / "ENABLED"
    return f.is_file() and f.read_text().strip() == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

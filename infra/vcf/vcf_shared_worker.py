#!/usr/bin/env python3
"""The control pod's worker for vcf-shared-v1 jobs of the staging Control: repo_worker's job (a public commit's argv inside
repo_run_box.py) as one unreserved job on a free GPU of an ordinary VCF node, never the confidential node or a reservation.

  vcf_shared_worker.py readiness   every gate and pinned file with why it does not hold; nothing is claimed or submitted
  vcf_shared_worker.py probe       one lease: PROBE's job alone is submitted, any other is finished failed; then the worker
                                   ends. Refused unless ENABLED-PROBE holds this file's sha256
  vcf_shared_worker.py serve       job after job; refused unless ENABLED holds this file's sha256

A job's payload is repo-run-v1's with this recipe's name. repo_worker runs the lease (its job table, batch script, markers,
renewals, summary and finish); this file names the recipe, caps the job at LIMITS, picks the node and gates the claim: a
node of NODES, with no `cc` feature, in `main`, up, with a free GPU, the job's CPUs and memory, and no reservation on it
before the job's box ends.

A B300 worker whose glm_worker.py has no `shared_placement` claims only while the account has no job in the queue, on any
node, and checks again after its claim. While either staged B300 worker is such a file, this worker submits only while a
job of the account is running on the B300 node with more of its time limit left than this job's whole box, and nothing
else of the account is queued: those workers are then inside a lease or held by the busy node, and this job is gone
before they next look. Once both pass over this worker's running jobs, that gate is not applied.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import glm_worker as G
import repo_worker as R
import tp8_oneshot as base

RECIPE = "vcf-shared-v1"
NODES = ("h100-sxm-1", "a100-1")
PARTITION = "main"
HOME = base.PILOT / "vcf-shared-worker"
PROBE = {**R.CANARY, "recipe": RECIPE, "key": "train-vcf-shared-01"}
SHORTEST_S = G.box_s(1)
UNRESERVED = "--reservation=none"
LIMITS = {"gpus": 1, "cpus": 4, "memoryGiB": 32, "minutes": 30}
B300, COVER_S = "b300-cc-1", 600
B300_WORKERS = (base.PILOT / "glm-worker" / "glm_worker.py", base.PILOT / "repo-worker" / "glm_worker.py")


def coupled(files: tuple[Path, ...] = B300_WORKERS) -> bool:
    """Whether a staged B300 worker still reads this worker's running jobs as the account's queue (or was not read)."""
    try:
        return any("def shared_placement(" not in f.read_text() for f in files if f.exists())
    except OSError:
        return True


def seconds(left: str) -> int:
    """squeue's %L ([days-]hours:minutes:seconds, or minutes:seconds) in seconds."""
    days, _, rest = left.rpartition("-")
    parts = [int(x) for x in rest.split(":")]
    if not 2 <= len(parts) <= 3 or any(x < 0 for x in parts):
        raise ValueError("not a time")
    return (int(days) if days else 0) * 86400 + sum(x * 60 ** i for i, x in enumerate(reversed(parts)))


def overlap_refusal(query: Callable[[str], str], need_s: int, coupled: Callable[[], bool] | None = None) -> str | None:
    """Why a job of ``need_s`` could meet a claim of the B300 workers, None where a running B300 job of the account covers it
    or no staged B300 worker reads this worker's jobs."""
    if not (coupled or globals()["coupled"])():
        return None
    try:
        rows = [ln.split() for ln in query(f"squeue -h -u {base.ACCOUNT} -o '%i %T %N %L'").splitlines() if ln.strip()]
        covered = [r for r in rows if len(r) == 4 and r[1] == "RUNNING" and r[2] == B300 and seconds(r[3]) >= need_s + COVER_S]
    except (ValueError, OSError) as e:
        return f"the account's queue was not read ({e})"
    if len(rows) != len(covered):
        return "the account has a job that is not a running B300 job with time to cover this one"
    return None if covered else "no B300 job of the account is running to cover this one"


def as_repo_run(p: Any) -> Any:
    """The payload as repo_worker reads one: this recipe's name becomes its own, and any other name becomes none."""
    if not isinstance(p, dict) or "recipe" not in p:
        return p
    return {**p, "recipe": R.RECIPE if p["recipe"] == RECIPE else ""}


def node_refusal(node: str, row: dict[str, str], reservations: list[dict[str, str]], now: int, need_s: int, gpus: int, cpus: int,
                 mem_gib: int) -> str | None:
    """Why ``node`` can't start a job of this size now and keep it to the end of its box, None where it can."""
    state = row.get("State", "").split("+")
    features = row.get("ActiveFeatures", "").split(",")
    if node not in NODES or row.get("NodeName") != node or "cc" in features or "b300" in features or "-cc-" in node:
        return "not an ordinary node of this worker's"
    if PARTITION not in row.get("Partitions", "").split(",") or state[0] not in ("IDLE", "MIXED") or not set(state[1:]) <= {"DYNAMIC_NORM"}:
        return f"not up and open ({row.get('State')})"
    try:
        total = int(row["Gres"].split("(")[0].split(":")[-1])
        used = {k: v for k, v in (x.split("=", 1) for x in row.get("AllocTRES", "").split(",") if "=" in x)}
        free_gpus = total - int(used.get("gres/gpu", "0"))
        free_cpus = int(row["CPUTot"]) - int(row["CPUAlloc"])
        free_mem = (int(row["RealMemory"]) - int(row["AllocMem"])) >> 10
    except (KeyError, ValueError):
        return "its free GPUs, CPUs or memory were not read"
    if free_gpus < gpus or free_cpus < cpus or free_mem < mem_gib:
        return "no free GPU, CPUs or memory for the job"
    for r in reservations:
        try:
            # A name a range holds (rtx-cc-[1-4]) is none of NODES', which the scheduler lists whole.
            if node in r.get("Nodes", "").split(",") and G.utc(r["StartTime"]) < now + need_s and G.utc(r["EndTime"]) > now:
                return "a reservation on it starts before the job's box ends"
        except (KeyError, ValueError):
            return "a reservation's times were not read"
    return None


def pick(query: Callable[[str], str], now: int, need_s: int, gpus: int = 1, cpus: int = 1, mem_gib: int = 4) -> tuple[str | None, str]:
    """The first of NODES that can take the job, and why none can."""
    try:
        listed = query("TZ=UTC scontrol -o show reservation")
        reservations = [base.fields(ln) for ln in listed.splitlines() if ln.startswith("ReservationName=")]
        rows = {n: base.fields(query(f"scontrol -o show node {n}")) for n in NODES}
    except (ValueError, OSError) as e:
        return None, f"the scheduler was not read ({e})"
    whys = []
    for n in NODES:
        why = node_refusal(n, rows[n], reservations, now, need_s, gpus, cpus, mem_gib)
        if why is None:
            return n, ""
        whys.append(f"{n}: {why}")
    return None, "; ".join(whys)


def gates(now: int, need_s: int = SHORTEST_S, *, query: Callable[[str], str], home: Path = HOME, size: tuple[int, int, int] = (1, 1, 4),
          free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free) -> list[tuple[str, str | None]]:
    node, why = pick(query, now, need_s, *size)
    return [
        ("a running B300 job of the account covers the job's box", overlap_refusal(query, need_s)),
        ("no job of this worker open", "a job's markers show it unfinished" if any(
            (d / "claimed.json").exists() and not (d / "finished.json").exists() for d in (home / "jobs").glob("*")) else None),
        ("room on the pod's disk", None if free(home) >= base.DISK_FLOOR else "under 20 GiB free for a run's records"),
        ("an ordinary node free for the job", None if node else why),
    ]


def one(post: Callable[[str, dict], tuple[int, Any]], answer: dict, *, query: Callable[[str], str], home: Path, clock: Callable[[], int],
        wait: Callable[[float], None], start: Callable = R.start, exec: Callable = base.run, tick: float, only: dict | None = None,
        free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free) -> str:
    """One lease, run by repo_worker.one with this recipe's name, this worker's gates and the node they pick."""
    answer = copy.deepcopy(answer)
    if isinstance(answer.get("job"), dict):
        answer["job"]["payload"] = as_repo_run(answer["job"].get("payload"))
    p = (answer.get("job") or {}).get("payload")
    size = (p["gpus"], p["cpus"], p["memoryGiB"]) if R.job_refusal(p) is None else (1, 1, 4)
    if R.job_refusal(p) is None and any(p[k] > cap for k, cap in LIMITS.items()):
        answer["job"]["payload"] = {**p, "recipe": ""}  # over this worker's caps: repo_worker finishes it as no job of its recipe
    chosen: list[str] = []

    def check(now: int, need_s: int = SHORTEST_S) -> list[tuple[str, str | None]]:
        node, why = pick(query, now, need_s, *size)
        chosen[:] = [node] if node else []
        return [("a running B300 job of the account covers the job's box", overlap_refusal(query, need_s)),
                ("room on the pod's disk", None if free(home) >= base.DISK_FLOOR else "under 20 GiB free"),
                ("an ordinary node free for the job", None if node else why)]

    def on_node(argv: list[str], env: dict[str, str], log: Path):
        if argv[-1] != UNRESERVED or len(chosen) != 1 or chosen[0] not in NODES or any(a.startswith(("--reservation", "--nodelist", "-w")) for a in argv[:-1]):
            raise G.Stop("the launch line is not the one this worker makes: nothing was submitted")
        return start([*argv[:-1], f"--nodelist={chosen[0]}"], env, log)

    def named(route: str, body: dict) -> tuple[int, Any]:
        if route.endswith("/finish") and isinstance(body.get("summary"), str) and body["summary"].startswith("{"):
            doc = json.loads(body["summary"])
            doc.update(recipe=RECIPE, node=chosen[0] if chosen else None)
            body = {**body, "summary": json.dumps(doc, sort_keys=True, separators=(",", ":"))}
        return post(route, body)

    return R.one(named, {"partition": PARTITION, "reservation": "none"}, answer, home=home, clock=clock, wait=wait, start=on_node, exec=exec,
                 tick=tick, check=check, only=None if only is None else as_repo_run(only))


def serve(post: Callable[[str, dict], tuple[int, Any]], query: Callable[[str], str], *, home: Path = HOME,
          clock: Callable[[], int] = lambda: int(time.time()), wait: Callable[[float], None] = time.sleep, start: Callable = R.start,
          exec: Callable = base.run, tick: float = 30, rounds: int | None = None, only: dict | None = None,
          free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free) -> str:
    """Jobs one after another until a STOPPED file stands or ``rounds`` passes are done; with ``only``, until one lease is finished."""
    said = None
    n = 0
    while rounds is None or n < rounds:
        n += 1
        if (home / "STOPPED").exists():
            return "stopped"
        held = [f"{name}: {why}" for name, why in gates(clock(), query=query, home=home, free=free) if why is not None]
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
        outcome = one(post, answer, query=query, home=home, clock=clock, wait=wait, start=start, exec=exec, tick=tick, only=only, free=free)
        if only is not None:
            return f"probe {outcome}"
    return "rounds done"


def enabled(home: Path, name: str) -> bool:
    f = home / name
    return f.is_file() and f.read_text().strip() == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def main(argv: list[str]) -> int:
    mode = argv[0] if len(argv) == 1 else ""
    if mode not in ("readiness", "probe", "serve"):
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    if mode == "readiness":
        rows = gates(int(time.time()), G.box_s(PROBE["minutes"]), query=G.slurm, size=(PROBE["gpus"], PROBE["cpus"], PROBE["memoryGiB"]))
        rows.append(("the reviewed launcher and box", R.pins(HOME)))
        status, _ = base.http(f"{base.ORIGIN}/api/jobs/claim", {"probe": True}, base.TOKEN.read_text().strip())
        rows.append(("the machine's token (a malformed claim, which leases nothing)", None if status == 400 else f"answered {status}, not 400"))
        rows.append(("the probe enabled", None if enabled(HOME, "ENABLED-PROBE") else "ENABLED-PROBE does not hold this file's sha256"))
        rows.append(("serve enabled", None if enabled(HOME, "ENABLED") else "ENABLED does not hold this file's sha256"))
        rows.append(("not stopped", "STOPPED stands: " + (HOME / "STOPPED").read_text()[:200] if (HOME / "STOPPED").exists() else None))
        for name, why in rows:
            print(f"{'holds ' if why is None else 'HELD  '} {name}{'' if why is None else ': ' + why}")
        return 0 if all(why is None for _, why in rows) else 1
    if not enabled(HOME, "ENABLED-PROBE" if mode == "probe" else "ENABLED") or (HOME / "STOPPED").exists() or R.pins(HOME):
        print(f"{mode}: disabled: its enabling file does not hold this file's sha256, STOPPED stands, or a pinned file differs", file=sys.stderr)
        return 3
    if any(path.stat().st_mode & 0o077 for path in (base.TOKEN, HOME)):
        print(f"{mode}: the token file or the directory is open to others", file=sys.stderr)
        return 3
    lock = os.open(HOME / "worker.lock", os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"{mode}: another worker holds the lock", file=sys.stderr)
        return 4
    token = base.TOKEN.read_text().strip()
    try:
        print(serve(lambda route, body: base.http(f"{base.ORIGIN}/api/jobs/{route}", body, token), G.slurm,
                    only=PROBE if mode == "probe" else None))
        return 0
    except G.Stop as e:
        (HOME / "STOPPED").write_text(f"{datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')} {e}\n")
        base.note(HOME, state="stopped", why=str(e))
        return 5


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

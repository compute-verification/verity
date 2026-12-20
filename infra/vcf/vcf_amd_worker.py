#!/usr/bin/env python3
"""The control pod's worker for vcf-amd-v1 jobs of the staging Control: repo_worker's job (a public commit's argv inside
repo_run_box.py) on one MI355X of VCF's AMD node, under the account's reservation there.

  vcf_amd_worker.py readiness [SLOT]   every gate and pinned file with why it does not hold; nothing is claimed or submitted
  vcf_amd_worker.py serve SLOT         job after job in slot SLOT (1 to 8); refused unless ENABLED holds this file's sha256

A job's payload is repo-run-v1's with this recipe's name, one GPU, at most 8 CPUs, 64 GiB and 120 minutes. repo_worker runs
the lease; this file names the recipe, caps the job, gates the claim on the reservation and the node's free GPU, and fixes
what the box's request says of the node: AMD devices, the provisioned ROCm Python, and the read-only data. Each slot is a
process with a directory of its own under the worker's, so up to eight leases run side by side, none reading another's.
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

RECIPE = "vcf-amd-v1"
NODE, PARTITION, RESERVATION = "mi355-1", "amd", "daniel_reuter_amd_20261219"
HOME = base.PILOT / "amd-worker"
SLOTS = range(1, 9)
LIMITS = {"gpus": 1, "cpus": 8, "memoryGiB": 64, "minutes": 120}
SHORTEST_S = G.box_s(1)
SHARED = ("repo_run_box.py", "vcf-job-run.sh")
BOX = {"gpu": "amd", "environment": ["/groups/daniel_reuter/amd/venv-rocm", "/users/daniel_reuter/verity-b300/python"],
       "data": ["/groups/daniel_reuter/amd/data/enwik8"]}


def as_repo_run(p: Any) -> Any:
    """The payload as repo_worker reads one: this recipe's name becomes its own, and any other name, or a job over LIMITS,
    becomes none."""
    if not isinstance(p, dict) or "recipe" not in p:
        return p
    q = {**p, "recipe": R.RECIPE if p["recipe"] == RECIPE else ""}
    if R.job_refusal(q) is None and any(q[k] > cap for k, cap in LIMITS.items()):
        q["recipe"] = ""
    return q


def node_refusal(query: Callable[[str], str], now: int, need_s: int, cpus: int = 1, mem_gib: int = 4) -> str | None:
    """Why the AMD node can't start a one-GPU job of this size in the reservation now and keep it to the end of its box."""
    try:
        r = base.fields(query(f"TZ=UTC scontrol -o show reservation {RESERVATION}"))
        row = base.fields(query(f"scontrol -o show node {NODE}"))
    except (ValueError, OSError) as e:
        return f"the scheduler was not read ({e})"
    if r.get("ReservationName") != RESERVATION or r.get("State") != "ACTIVE" or r.get("Nodes") != NODE or base.ACCOUNT not in r.get("Users", "").split(","):
        return "the reservation is not active on the node for the account"
    try:
        if G.utc(r["EndTime"]) - now < need_s:
            return "the reservation ends inside the job's box"
        state = row.get("State", "").split("+")
        total = int(row["Gres"].split("(")[0].split(":")[-1])
        used = {k: v for k, v in (x.split("=", 1) for x in row.get("AllocTRES", "").split(",") if "=" in x)}
        free = (total - int(used.get("gres/gpu", "0")), int(row["CPUTot"]) - int(row["CPUAlloc"]), (int(row["RealMemory"]) - int(row["AllocMem"])) >> 10)
    except (KeyError, ValueError):
        return "the reservation's end or the node's free GPUs, CPUs or memory were not read"
    if row.get("NodeName") != NODE or PARTITION not in row.get("Partitions", "").split(",") or state[0] not in ("IDLE", "MIXED") \
            or not set(state[1:]) <= {"DYNAMIC_NORM", "RESERVED"}:
        return f"the node is not up and open ({row.get('State')})"
    return None if free[0] >= 1 and free[1] >= cpus and free[2] >= mem_gib else "no free GPU, CPUs or memory for the job"


def gates(now: int, need_s: int = SHORTEST_S, *, query: Callable[[str], str], home: Path, size: tuple[int, int] = (1, 4),
          free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free) -> list[tuple[str, str | None]]:
    return [
        ("no job of this slot open", "a job's markers show it unfinished" if any(
            (d / "claimed.json").exists() and not (d / "finished.json").exists() for d in (home / "jobs").glob("*")) else None),
        ("room on the pod's disk", None if free(home) >= base.DISK_FLOOR else "under 20 GiB free for a run's records"),
        ("the reservation and a free GPU on the AMD node", node_refusal(query, now, need_s, *size)),
    ]


def one(post: Callable[[str, dict], tuple[int, Any]], answer: dict, *, query: Callable[[str], str], home: Path, clock: Callable[[], int],
        wait: Callable[[float], None], start: Callable = R.start, exec: Callable = base.run, tick: float,
        free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free) -> str:
    """One lease, run by repo_worker.one with this recipe's name, this worker's gates and the box's AMD request."""
    answer = copy.deepcopy(answer)
    if isinstance(answer.get("job"), dict):
        answer["job"]["payload"] = as_repo_run(answer["job"].get("payload"))
    p = (answer.get("job") or {}).get("payload")
    size = (p["cpus"], p["memoryGiB"]) if R.job_refusal(p) is None else (1, 4)

    def check(now: int, need_s: int = SHORTEST_S) -> list[tuple[str, str | None]]:
        return [row for row in gates(now, need_s, query=query, home=home, size=size, free=free) if row[0] != "no job of this slot open"]

    def named(route: str, body: dict) -> tuple[int, Any]:
        if route.endswith("/finish") and isinstance(body.get("summary"), str) and body["summary"].startswith("{"):
            doc = json.loads(body["summary"])
            doc.update(recipe=RECIPE, node=NODE)
            body = {**body, "summary": json.dumps(doc, sort_keys=True, separators=(",", ":"))}
        return post(route, body)

    return R.one(named, {"partition": PARTITION, "reservation": RESERVATION}, answer, home=home, clock=clock, wait=wait, start=start, exec=exec,
                 tick=tick, check=check, extra=BOX)


def serve(post: Callable[[str, dict], tuple[int, Any]], query: Callable[[str], str], *, home: Path,
          clock: Callable[[], int] = lambda: int(time.time()), wait: Callable[[float], None] = time.sleep, start: Callable = R.start,
          exec: Callable = base.run, tick: float = 30, rounds: int | None = None,
          free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free) -> str:
    """Jobs one after another in this slot until a STOPPED file stands here or in the worker's directory, or ``rounds``
    passes are done."""
    said = None
    n = 0
    while rounds is None or n < rounds:
        n += 1
        if (home / "STOPPED").exists() or (home.parent / "STOPPED").exists():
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
        one(post, answer, query=query, home=home, clock=clock, wait=wait, start=start, exec=exec, tick=tick, free=free)
    return "rounds done"


def slot(n: int, root: Path = HOME) -> Path:
    """Slot ``n``'s directory, made with links to the worker's reviewed launcher and box."""
    home = root / f"slot-{n}"
    for d in ("jobs", "runs"):
        (home / d).mkdir(parents=True, exist_ok=True)
    for name in SHARED:
        if not (home / name).exists():
            (home / name).symlink_to(root / name)
    return home


def enabled(root: Path = HOME) -> bool:
    f = root / "ENABLED"
    return f.is_file() and f.read_text().strip() == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def main(argv: list[str]) -> int:
    mode = argv[0] if argv else ""
    n = int(argv[1]) if len(argv) == 2 and argv[1].isdigit() else 1 if mode == "readiness" and len(argv) == 1 else 0
    if mode not in ("readiness", "serve") or n not in SLOTS:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    home = slot(n)
    if mode == "readiness":
        rows = gates(int(time.time()), G.box_s(LIMITS["minutes"]), query=G.slurm, home=home)
        rows.append(("the reviewed launcher and box", R.pins(home)))
        status, _ = base.http(f"{base.ORIGIN}/api/jobs/claim", {"probe": True}, base.TOKEN.read_text().strip())
        rows.append(("the machine's token (a malformed claim, which leases nothing)", None if status == 400 else f"answered {status}, not 400"))
        rows.append(("enabled", None if enabled() else "ENABLED does not hold this file's sha256"))
        stops = [f for f in (home / "STOPPED", HOME / "STOPPED") if f.exists()]
        rows.append(("not stopped", "STOPPED stands: " + stops[0].read_text()[:200] if stops else None))
        for name, why in rows:
            print(f"{'holds ' if why is None else 'HELD  '} {name}{'' if why is None else ': ' + why}")
        return 0 if all(why is None for _, why in rows) else 1
    if not enabled() or (home / "STOPPED").exists() or (HOME / "STOPPED").exists() or R.pins(home):
        print("serve: disabled: ENABLED does not hold this file's sha256, STOPPED stands, or a pinned file differs", file=sys.stderr)
        return 3
    if any(path.stat().st_mode & 0o077 for path in (base.TOKEN, HOME)):
        print("serve: the token file or the directory is open to others", file=sys.stderr)
        return 3
    lock = os.open(home / "worker.lock", os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("serve: another worker holds the slot's lock", file=sys.stderr)
        return 4
    token = base.TOKEN.read_text().strip()
    try:
        print(serve(lambda route, body: base.http(f"{base.ORIGIN}/api/jobs/{route}", body, token), G.slurm, home=home))
        return 0
    except G.Stop as e:
        (home / "STOPPED").write_text(f"{datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')} {e}\n")
        base.note(home, state="stopped", why=str(e))
        return 5


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

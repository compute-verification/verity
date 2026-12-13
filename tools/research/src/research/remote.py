"""`research run --on <machine>`: the same harness and the same record, on an existing authorized machine.

    machines file   ~/.research/machines.toml ($RESEARCH_MACHINES) binds a name to a provider pod and a project:
                        [machines.vy-control]
                        provider = "runpod"
                        pod_id   = "abc123"
                        project  = "verity"            # or projects = ["verity", "other"]
                        root     = "/workspace/research"
                        python   = "python3"
                    or to a host reached over plain ssh (a cloud VM with a static address; nothing is looked up, nothing provisioned):
                        provider = "ssh"
                        host     = "203.0.113.7"       # port = 22, user = "root" by default
                        user     = "research"
                        rate_usd_per_hour = 14.40      # the attempt's cost rate (a runpod pod reports its own)
                    A machine not in the file, or bound to another project, is refused before anything is touched.
    tool snapshot   the research package source is shipped to <root>/tool/<content-sha>/ and run via PYTHONPATH; the run records
                    which snapshot ran.  No pip, no editable install, no credentials on the machine.  The workload's PATH starts
                    with <root>/cache/bin/<content-sha>/, whose `research` runs that snapshot, and ends with ~/.elan/bin.
    version check   PYTHONPATH does not guarantee which `research` answers (a wrapper python, a `research/` earlier on sys.path, an
                    altered snapshot).  The launcher sends tool_identity() of the package it shipped: `launch-request --expect-tool ID`
                    refuses before the claim, and the runner again before the workload, with ResearchVersionMismatch naming the
                    running package's path and identity; a package that predates the flag fails closed on argparse and the
                    launcher names it the same way.  A --source tree whose own package predates the check runs unverified, and
                    the launcher says so (remote.json tool_checked=false).  job.json run.remote.tool_running = what ran.
    source          --source <git dir> ships `git archive HEAD` of a CLEAN checkout to <root>/src/<identity>/ (the run's cwd, tree_sha);
                    the identity is the commit sha.  A dirty tree is refused rather than mislabeled.  Untracked inputs go with --send.
                    Shipped as git objects (`ship_source`), the tree is a checkout: a clone of <root>/git/verity.git sharing its objects,
                    detached at the commit, so what asks git there gets a checkout's answers.  The archive stream ships no .git;
                    every launch that finds such a tree (its own fallback, an earlier launch's, another launcher's that won the race)
                    gives it .git in place once the commit can be pushed to the machine.  Where it can't, a command that needs git
                    (NEEDS_GIT: suites.py, check.py, lean_changed.py) is refused at launch, before it waits for any slot.
                    The ship is VERIFIED before it may execute (r20 incident: a stalled transfer left a half-tree that later runs used):
                    the archive lands in <root>/src/<identity>.partial-<nonce>/, is sha256'd on the machine and compared with the
                    launcher's, its extracted file set is compared with the archive's manifest, and only then is the directory
                    atomically renamed into place carrying READY.json (identity, archive sha256, file count, shipped_at, launcher).
                    A failed or truncated ship removes its partial directory and refuses the run (SourceNotReady); the machine side
                    (`launch-request`) refuses to execute from any source directory without a READY.json naming the requested identity.
                    The archive is STREAMED, never held in the launcher's memory (a laptop's memory guardian kills a launcher of
                    half a GB or more): one `git archive` pass computes the digest and manifest, a second is piped through ssh
                    (compressed) in 1 MiB chunks and hashed again as it goes.  A launcher killed mid-ship leaves a short stream: the machine
                    finds the digest wrong, extracts nothing and removes the partial directory itself; partial directories untouched for
                    30 min are removed by the next ship.  The timeout grows with the archive (64 KiB/s floor, >= 600 s).
                    Legacy trees (the old `.complete` marker, no READY.json) are verified once per file against the archive; a tree that
                    matches is adopted (READY.json written), one that does not is moved to <root>/src/.quarantine/ and re-shipped.
    request         <root>/requests/<run-id>/request.json carries the workload argv as a JSON list, its env, cwd, and harness flags.
                    Nothing is rebuilt through a shell string.
    cwd             the request's `cwd` is the RUNNER's: the shipped tree (the store reads the closure and tool declarations there).  The
                    WORKLOAD runs in its run dir <root>/runs/<run-id>/ (WORKLOAD_CWD_DEFAULT): every run of one commit shares
                    <root>/src/<sha>/, so a relative `result.json` written there raced between concurrent runs.  `--cwd source` (or
                    `source/SUB`, or a relative SUB) runs it inside the tree instead, an explicit opt-in; `--cwd clone` (or `clone/SUB`)
                    in the run's own `git clone --shared` of the tree at <root>/scratch/<run-id>/tree, checked to be the shipped commit
                    and removed when the workload exits (research/clone.py), so nothing one run does there reaches another's; its
                    PYTHONPATH entries under the tree, and the tree's shim, move into the clone too (cli._clone_imports); job.json
                    records run.cwd and run.cwd_basis (and run.cwd_clone).  The launcher refuses `--cwd clone` for a tree git can't
                    reach or a package that predates it.  Python bytecode goes to <root>/cache/pycache (PYTHONPYCACHEPREFIX), not
                    into the tree; a clone's goes beside the clone.  A tree whose own research package predates this runs its workloads
                    in the tree; the launcher says so (remote.json workload_cwd).
    claim           The launcher stages its request with mkdir(<root>/requests/<run-id>), so a request dir another launch staged is
                    never overwritten (RunIdTaken).  `research launch-request` on the machine does mkdir(<root>/runs/<run-id>) as the
                    claim, marks the request it claimed from (.claimed), then starts the detached runner.  Re-delivering the same request
                    finds the directory and reports its state; it never starts a second workload.  A run dir that request did not claim
                    is another launch's: the launcher refuses it (RunIdTaken), removes what it staged, and never says launched.
                    Each delivery holds flock(<root>/requests/<run-id>/.launch.lock) until it has answered, so a re-delivery (an ssh drop,
                    or the launcher's deadline, mid-wait) reports the first one's settled answer, never a run still starting.
    first record    launch-request answers only once the runner has parsed its arguments and written job.json: the runner says so on
                    the FIFO <root>/requests/<run-id>/.launch-ack (`ack_launch`), found from the request path its --remote-json carries,
                    so no wrapper has to pass an fd or the environment through.  A runner (or a wrapper ahead of it) that exits first is
                    refused (RunnerFailed, refused.json with its rc and launcher.log's tail), so `research run --on` exits 3, never
                    `launched`.  A runner whose process the machine could not start at all is refused as CannotStart: the machine's
                    fault, whatever the job, which `research run --on auto` answers by placing the job on another machine.
                    `disk-hold` or `cpu-hold` ahead of the runner acknowledges when it starts holding: the launch stays detached.  When
                    launch-request can't tell (job.json is there without an ack, the wrapper exited but its process group lives on, or the
                    wait itself failed), it answers started with `unconfirmed` and releases nothing: a live run is never called refused.
    exclusive       --exclusive takes <root>/runs/.exclusive.lock (O_EXCL) naming the run; a live holder refuses the launch with the reason.
                    A dead holder (terminal status or vanished pid) is reclaimed.  The runner releases its own lock at exit.
    memory          --mem-gb N: the machine side admits the run only if its memory cgroup's limit - in use - live reservations
                    (the fleet's /workspace/ramlock/*.json, machines.toml `ramlock`) >= N and no older --mem-wait run is waiting in
                    line, and writes the run's reservation there; else MemoryNotAvailable (refused.json).  --mem-wait S waits in line
                    up to S seconds instead, first come first served.  The runner removes the reservation at exit; job.json
                    run.remote.mem records the reading it was admitted on (research.mem).
    GPUs            on a machine whose GPUs gpu-lease hands out (GPU_LEASE_HOST_FILE), a run sees no GPU (CUDA_VISIBLE_DEVICES='')
                    unless it declares `--gpus N`: its workload then runs under `gpu-lease N --wait`, which queues it first come first
                    served for N of them (the wait counts against --timeout) and names them in CUDA_VISIBLE_DEVICES.  A workload that
                    calls gpu-lease itself gets the GPUs it leases either way.  On a machine whose GPUs are Kueue's (DIRECT_GPUS_FILE
                    `none`) a direct run sees none, and `--gpus` without --queue is refused, as on a machine without gpu-lease.
                    job.json run.remote.gpus and the launch's answer (`gpus`) say which.
    preflight       a `--tool` whose declaration in the shipped tree names a preflight (`Tool.preflight`: a Python script there and its
                    args) has it run by launch-request, in the tree, before anything else is admitted: exit 0 admits the run, anything
                    else refuses it (PreflightFailed, refused.json; nothing started, no attempt, so never a verdict), with the script's
                    stderr as the reason.  It gets the runner's environment plus RESEARCH_PREFLIGHT_INPUTS (the run's --send files) and,
                    with custody, RESEARCH_PREFLIGHT_CUSTODY (the staged key's dir).  A declaration that cannot be read refuses the run.
                    `--preflight TOOL` runs TOOL's preflight before a run of anything else (a Lean record regeneration on a check
                    pod), and refuses when the tree declares none.  job.json run.remote.preflight and the launch's answer carry its report.
    auditor         a machine with /etc/vy/auditor (deploy.toml installs it on an auditor device, vy-challenger-1) runs only the commands
                    that file lists, one a line, exactly: launch-request refuses any other before anything starts, and the host's
                    vy-auditor-only.timer (slot_only.py --auditor) stops one launched from a tree that predates the refusal.
    tool rules      a shipped research package without a fix the machine requires (pods/nebius/tool_rules.py: one that predates #7656
                    prints each process's command line in its stall dumps) is refused before anything starts: by launch-request, the
                    machine's deployed tool_rules.py judging the package that answers, and by the launcher before it ships a --source
                    tree's package.  A package that predates the consult and comes from a launcher that does too is not caught.
    pool line       a command that names a pool and then the shipped tree's slot.py (`research run --pool`: slot_only.in_pool) is
                    sent with the machine's own slot.py in the tree's place (slot_only.NODE_SLOT: `main`'s, as `research deploy
                    install` placed it) where one test over ssh finds a copy there that takes the run (`node_slot_test`) and
                    whatever reads a run's command there knows the copy (`node_slot_unruled`), so the waiters of a pool's line
                    are held to one copy's rules whatever tree each ships.  Else the command stays and the launch says so in a
                    line.  remote.json's `command` is the one sent and its `slot_copy` says which (machine, tree); the run's
                    slot.json names the copy that ran, with its commit.
    observe/fetch   `research fetch <id>` copies the small records (or --all files) into the local run dir over one ssh+tar, extracted
                    member by member off the pipe (a big run is never in the launcher's memory); remote.json keeps observed_utc.
                    --all copies no private file (store.private, judged on the machine by PRIVATE_PROGRAM): remote.json and
                    preserved.json list each as `refused`, and its only copy stays on the machine.
                    Unreachable means "last observed at T; current status unknown", never "failed".
    adopt           a run another VM launched has no local dir: `research inspect|fetch|status RUN` (a full run id) finds
                    <root>/runs/<id> on `--on NAME`, else on each ssh machine but the auditor devices (`restricted`; a pod belongs to
                    the VM that made it), writes the remote.json launch would have and fetches it as above (`adopt`).
    preservation    --all verifies every file's sha256 against the machine and writes preserved.json LAST.  Until then the only copy
                    is on the machine; this is stated, not hidden.  Then it writes <run>/.fetched ON THE MACHINE (research/fetched/v0.1:
                    verified_from = the machine's clock before hashing, file count, bytes, manifest sha256), which the guard requires.
    guard           machines.toml `guard = N` (idle minutes; `true` = 90) opts a pod in; a machine without it (a control pod, a live
                    verifier) never gets one.  launch-request then makes sure ONE guard daemon runs on the pod (ensure_guard ->
                    pods/sh/pod_guard.sh `daemon`, flock/pidfile <root>/guard/guard.pid): no live runner, no work process, no live verifier,
                    no GPU use (research.pods.workproc, the watcher's definition) for N minutes -> the pod terminates itself, except while
                    any <root>/runs/* lacks a valid .fetched or a valid .custody (refused, run ids logged, re-checked every minute).
    custody         --custody-r2: the launcher mints a delete-free R2 key (store.custody.mint_for_machine) and stages it with a secret-free
                    store.toml in <root>/requests/<run-id>/custody/ (mode 600, never in request.json or the workload's environment);
                    launch-request passes --custody-dir to the runner, which after the workload publishes the attempt with every run file
                    (outputs.run_record) but a sent credential, deleted first (store.custody.CREDENTIALS), verifies it on the remote,
                    deletes the key and writes <run>/.custody (store.custody).  A refused launch deletes the key and those credentials from
                    the request dir.  It terminates with the pod's OWN key (RUNPOD_API_KEY in /proc/1/environ); without one it is not
                    installed and the launch says so.  The account key is never sent.  <root>/guard/state.json: verdict, last activity,
                    idle minutes, refusal reasons.
    lease           a pod `research pods create` made carries a lease (research.pods.lease, pods/sh/lease.sh): it ends itself at the
                    lease's expiry.  The request's `lease_extend_s` (the run's --timeout + lease.RUN_MARGIN_S) makes launch-request
                    push the expiry to at least now + that, so the lease cannot end the run; the answer's `lease` says what it did.
"""
from __future__ import annotations

import concurrent.futures
import errno
import fcntl
import hashlib
import io
import ipaddress
import json
import os
import re
import secrets
import select
import shlex
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
from pathlib import Path, PurePosixPath
from typing import IO, Any, Callable

from . import clone
from .store.private import REFUSED_FILE
from .telemetry.events import utc_now_ms
from .telemetry.job import ADDRESS_MIN, REDACTED, address_names, hide_addresses, write_json_atomic

REQUEST_SCHEMA = "research/request/v0.1"
#: the request's {address: machine name} for the registered addresses it holds, which the machine's records name instead
HIDDEN_ADDRESSES = "hidden_addresses"
#: the launch's environment variables whose values launch.json keeps beside every name, so a run can be repeated from its record;
#: any other name is kept with no value, since a value may be a secret or an address
ENV_VALUES_KEPT = frozenset({"CONFIGURATION", "WINDOW_CLASS", "TOOLKIT", "PY", "VENV", "D", "PRED", "SERVE_ROOT", "HF_HOME", "CUDA_HOME",
                             "ONEDNN_MAX_CPU_ISA", "MKL_ENABLE_INSTRUCTIONS", "MNBT", "DRY"})


def env_record(env: dict[str, Any]) -> dict[str, str | None]:
    """The launch's environment as launch.json keeps it: each name, its value only where `ENV_VALUES_KEPT` names it."""
    return {k: str(v) if k in ENV_VALUES_KEPT else None for k, v in sorted(env.items())}
PRESERVED_SCHEMA = "research/preserved/v0.1"
READY_SCHEMA = "research/source-ready/v0.1"
READY_FILE = "READY.json"                     # the only marker that makes <root>/src/<identity>/ executable
_DIRT_MARK = "RESEARCH-TRACKED-DIRT"              # _probe_source: what follows it is the HEAD and `git status` of a READY checkout
LEGACY_COMPLETE = ".complete"                 # the pre-verification marker: never sufficient on its own
SHIP_SOURCE_TIMEOUT_S = 600                   # the floor; a big archive gets size / SHIP_MIN_BYTES_PER_S
SHIP_MIN_BYTES_PER_S = 64 * 1024              # the slowest link a ship is allowed to be (a laptop -> pod link can run at 130-220 KB/s)
SHIP_CHUNK = 1 << 20                          # the launcher never holds more of the archive than this
STALE_PARTIAL_MIN = 30                        # a <root>/src/*.partial-* directory with nothing written for this long belongs to a dead ship
_RC_DIGEST = 75                               # the ship script's exit when the received archive is not the launcher's (nothing extracted)
WORKLOAD_CWD_DEFAULT = "run_dir"              # the machine-side runner's default workload cwd; a shipped package without this line predates it
SMALL_FILES = ("job.json", "status.json", "failure.json", "result.json", "launch.json", "refused.json", "events.jsonl", "slot.json",
               REFUSED_FILE)
TERMINAL = ("done", "failed", "cancelled")
FETCHED_FILE = ".fetched"                     # <run>/.fetched on the machine: written by `fetch --all` once every file verified
FETCHED_SCHEMA = "research/fetched/v0.1"
#: appended to a fetch's `tar -c`: GNU tar's exit 1 is "file changed as we read it" (a sampler still appending resources.jsonl at a
#: run's end), whose archive is whole; 2 and up stay a failed fetch
TAR_CHANGED_OK = '; rc=$?; [ "$rc" -eq 1 ] && rc=0; exit "$rc"'
CUSTODY_DIR = "custody"                       # <root>/requests/<run-id>/custody/: --custody-r2's minted key + store.toml (store.custody)
STORE_READ_DIR = "store-read"                 # --store-read's read-only key, put in the workload's environment (store.custody.READ_DIR_NAME)
LAUNCH_ACK = ".launch-ack"                    # <root>/requests/<run-id>/.launch-ack: the FIFO the runner names its first record on
LAUNCH_LOCK = ".launch.lock"                  # <root>/requests/<run-id>/.launch.lock: held by a delivery of the request until it answers
CLAIM_MARK = ".claimed"                       # <root>/requests/<run-id>/.claimed: the run dir was claimed from this request
STAGE_TAKEN_RC = 17                           # `stage_request`'s exit when the request dir is there already
FIRST_RECORD = "job.json"
RUNNER_FAILED_LINES = 5                       # launcher.log lines in a RunnerFailed reason (refused.json keeps PREFLIGHT_TAIL)
CANCEL_GRACE_S = 20                           # research cancel: SIGTERM, then the runner SIGKILLs what of the run is left this long after
GUARD_IDLE_MIN_DEFAULT = 90
GUARD_ENVIRON = "/proc/1/environ"             # RunPod injects RUNPOD_POD_ID and the pod-scoped RUNPOD_API_KEY into the container's first process
DIRECT_GPUS_FILE = "/etc/vy/direct-gpus"      # the node's split (`cluster policy apply`): `none` once the queue owns every GPU
GPU_LEASE_HOST_FILE = "/etc/vy/gpu-lease-host"  # present: gpu-lease hands out every GPU here (vm_setup.sh writes it on a GPU VM)
DIRECT_CPUS_FILE = "/etc/vy/direct-cpus"      # the CPUs a direct run starts on (a cpu list, e.g. 0-95): the rest are pinned benchmarks'.
                                              # A command may still pin itself elsewhere (taskset -c 128-159 ...); absent: no default
RUNS_VIA_SLOT_FILE = "/etc/vy/runs-via-slot"  # present: a run starts only through a check slot (pods/nebius/slot_only.py); cpu-1's
#: the machine's own slot_only.py (deploy.toml installs it beside the marker, and vy-slot-only.timer runs it): when present it, not
#: the shipped tree's package, says which commands pass, so a lane's branch older than a rule change is judged by the deployed rule
NODE_SLOT_ONLY_FILE = "/usr/local/lib/vy-monitoring/slot_only.py"
#: the machine's own tool_rules.py (deploy.toml): what a shipped research package must do before it runs here, judged as above
NODE_TOOL_RULES_FILE = "/usr/local/lib/vy-monitoring/tool_rules.py"
AUDITOR_FILE = "/etc/vy/auditor"              # present: an auditor device, which runs only the commands it lists (slot_only.auditor_allows)
GUARD_SCRIPT = Path(__file__).resolve().parent / "pods" / "sh" / "pod_guard.sh"
POD_TARGET_RETRIES = 6           # extra GET /pods/{id} reads when a RUNNING pod answers without an ssh mapping
POD_TARGET_RETRY_S = 2.0
_TOLD_KEPT: set[str] = set()     # the pods this process has said it reaches at a kept address because RunPod can't be asked
PREFLIGHT_TIMEOUT_S = 180
PREFLIGHT_TAIL = 40              # lines of the preflight's stdout and stderr kept in its report
LAUNCH_DELIVERIES = 3            # how many times `launch` delivers one staged request before it gives up


def launch_deadline(mem_wait_s: float | None) -> float:
    """How long `launch` waits for one delivery of a staged request to answer: the claim and the runner's first record, behind
    the preflight and the wait for memory the request allows."""
    return 120 + PREFLIGHT_TIMEOUT_S + (mem_wait_s or 0)


def launch_pause(attempt: int) -> float:
    """The pause after delivery `attempt` (from 0) fails, before the next."""
    return 3 * (attempt + 1)


def launch_limit(mem_wait_s: float | None) -> float:
    """How long after staging a request `launch` may still deliver it: every delivery's deadline and the pause after it.  A
    staged request older than this with no run dir is one no launch is still bringing (`store.leftovers.evict_requests`)."""
    return sum(launch_deadline(mem_wait_s) + launch_pause(k) for k in range(LAUNCH_DELIVERIES))


class Refused(Exception):
    """A launch or control action that must not proceed.  The message is the reason."""


class SourceNotReady(Refused):
    """A shipped source tree that is not verified READY (truncated transfer, digest mismatch, missing or foreign READY.json).
    Nothing executes from it."""


class ResearchVersionMismatch(Refused):
    """The research package answering on the machine is not the one the launcher shipped (its content identity differs, or it
    predates the check).  Nothing started."""


class MemoryNotAvailable(Refused):
    """`--mem-gb N` did not fit: limit - in use - live reservations < N on the machine (research.mem).  Nothing started."""


class PreflightFailed(Refused):
    """The tool's preflight (`Tool.preflight`) found the machine unprepared for the run, or could not run.  Nothing started."""

    def __init__(self, reason: str, report: dict[str, Any] | None = None):
        super().__init__(reason)
        self.report = report


class RunnerFailed(Refused):
    """The machine-side runner, or a wrapper ahead of it, exited before writing the run's first record (job.json): an argv it
    rejected, a store preparation that failed, a CPU scope that would not start.  No workload ran."""


class RunIdTaken(Refused):
    """The run id names another launch's request or run dir on the machine.  Nothing of this launch started, and what it staged
    there is removed; a launch that picked its id itself picks another (cli._run_placed)."""


class CannotStart(Refused):
    """The machine could start no run, whatever the job: it could not start the runner's process (NOT_STARTED) or make the
    launch's log and FIFO, or it has no git (NO_GIT) for a run that needs a checkout.  Nothing started, so `research run --on
    auto` places the job again without the machine.  A refusal that reads the job (its command, its source, its flags, its
    keys) or the machine's rules and admission (a slot-only or auditor device, memory, an exclusive run, a preflight) is never
    this one: the same job is refused wherever it goes, or the machine does start runs."""


#: `_launch_request`'s words for a runner whose process could not be started
NOT_STARTED = "the runner could not be started"
#: in them, an argument list the kernel won't take: the job's own, on any machine
ARGS_TOO_LONG = f"[Errno {errno.E2BIG}] "


def cannot_start(answer: dict[str, Any]) -> str | None:
    """The reason of a machine's answer to a launch (`_launch_request`'s) when it refused as one that can start no run
    (CannotStart), None for any other answer.  A shipped research package that predates CannotStart answers RunnerFailed
    for a runner whose process could not be started, in NOT_STARTED's words, which it says of nothing else: all of those
    but ARGS_TOO_LONG are read as the machine's too."""
    reason, fault = str(answer.get("refused") or ""), answer.get("fault")
    older = fault == RunnerFailed.__name__ and reason.startswith(NOT_STARTED) and ARGS_TOO_LONG not in reason
    return reason if reason and (fault == CannotStart.__name__ or older) else None


# ---- machines ---------------------------------------------------------------------------------------------------------------------------

def machines_path() -> Path:
    return Path(os.environ.get("RESEARCH_MACHINES", Path.home() / ".research" / "machines.toml")).expanduser()


def load_machines(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """machines.toml's `[machines.*]`; without an explicit `path`, merged with the pod registry (research.pods.registry)."""
    p = path or machines_path()
    ms = tomllib.loads(p.read_text()).get("machines", {}) if p.exists() else {}
    if path is None:
        from .pods import registry

        ms = registry.merged(ms, p)
    return ms


#: a machine's runs root when its entry names none (a pod `research pods register` wrote without --root)
DEFAULT_ROOT = "/workspace/research"
#: infra's manifest of the Nebius nodes, beside this package wherever it is installed: its `admin = true` nodes are the auditor devices
DEPLOY_MANIFEST = Path(__file__).resolve().parent / "pods" / "nebius" / "deploy.toml"


def restricted(machines: dict[str, dict[str, Any]]) -> set[str]:
    """The auditor devices among `machines`: an entry that names its gate (`auditor`), or a node DEPLOY_MANIFEST marks `admin = true`
    (reached only by an admin login, which is why `research deploy drift` reads one only when --on names it). They refuse lanes'
    keys by design, so a search over every machine (`adopt`, `research doctor`) leaves them out before any ssh rather than leave a
    refused login in their auth logs; `--on NAME` still asks one, for whoever holds its key. Without the manifest the entries'
    `auditor` alone tells."""
    nodes = tomllib.loads(DEPLOY_MANIFEST.read_text()).get("nodes", {}) if DEPLOY_MANIFEST.is_file() else {}
    admin = {n for n, c in nodes.items() if isinstance(c, dict) and c.get("admin") is True}
    return {n for n, m in machines.items() if isinstance(m, dict) and (m.get("auditor") or n in admin)}


def resolve_machine(name: str, project: str | None, machines: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    ms = load_machines() if machines is None else machines
    m = ms.get(name)
    if m is None:
        from .pods import registry

        if why := registry.problems.get(name):
            raise Refused(f"machine {name!r} refused: {why}")
        d = registry.registry_dir(machines_path())
        where = f"{machines_path()}" + (f" or {d}" if d else "")
        raise Refused(f"machine {name!r} is not in {where}; only listed machines may be used (research pods register)")
    if not project:
        raise Refused("--project is required for a remote run (the machine is bound to a project)")
    allowed = m.get("projects") or ([m["project"]] if m.get("project") else [])
    if project not in allowed:
        raise Refused(f"machine {name!r} belongs to project(s) {allowed}, not {project!r}; refusing to touch it")
    out = dict(m)
    out.setdefault("root", DEFAULT_ROOT)
    out.setdefault("python", "python3")
    out["name"] = name
    return out


def guard_idle_min(machine: dict[str, Any]) -> float | None:
    """machines.toml `guard = true` (GUARD_IDLE_MIN_DEFAULT minutes) or `guard = N` minutes; absent or false -> no guard."""
    g = machine.get("guard")
    if g is None or g is False:
        return None
    if g is True:
        return float(GUARD_IDLE_MIN_DEFAULT)
    if isinstance(g, (int, float)) and g > 0:
        return float(g)
    raise Refused(f"machine {machine.get('name')!r}: guard = {g!r} is neither true/false nor a positive number of idle minutes")


# ---- transport --------------------------------------------------------------------------------------------------------------------------

def ssh_host_target(machine: dict[str, Any]) -> dict[str, Any]:
    """host/port/user/rate for a `provider = "ssh"` machine, as its entry lists them."""
    who = f"machine {machine.get('name') or '?'}"
    host, port, user = machine.get("host"), machine.get("port", 22), machine.get("user", "root")
    if not isinstance(host, str) or not host:
        raise Refused(f"{who}: provider ssh needs host = \"...\"")
    if not isinstance(port, int) or not 0 < port < 65536:
        raise Refused(f"{who}: port {port!r} is not a TCP port")
    if not isinstance(user, str) or not user:
        raise Refused(f"{who}: user {user!r} is not a user name")
    return {"host": host, "port": port, "user": user, "pod_name": machine.get("name"), "cost_per_hr": machine.get("rate_usd_per_hour"),
            "rate_observed_utc": utc_now_ms(), "gpu": machine.get("gpu")}


def registered_addresses(machines: dict[str, dict[str, Any]]) -> dict[str, str]:
    """{name: address} of each machine whose entry gives its address (an ssh machine's `host`)."""
    return {n: m["host"] for n, m in machines.items() if isinstance(m, dict) and isinstance(m.get("host"), str) and m["host"]}


def pod_target(machine: dict[str, Any]) -> dict[str, Any]:
    """host/port/user/rate for a runpod machine or an ssh one (`ssh_host_target`).  A runpod machine's is the one last read from
    RunPod (`runpod.kept_address`, with the rate and the time it was read, marked `kept`) while that read is under
    `runpod.ADDRESS_TTL_S` old and the host there proves the host key recorded for the address (`runpod.kept_stands`: ssh to it is
    then strict about that key); else RunPod is asked (read-only; not RUNNING -> refused) and its answer returned unmarked, to be
    dialled as RunPod's word always was, and kept if the host there proves a key (`runpod.keep_address`).  When RunPod can't be
    asked, the kept address stands on the same proof, said in one line, and without it the machine is refused."""
    if machine.get("provider") == "ssh":
        return ssh_host_target(machine)
    if machine.get("provider") != "runpod":
        raise Refused(f"provider {machine.get('provider')!r} not supported (runpod or ssh)")
    from .pods import runpod

    pod_id = machine["pod_id"]
    who = f"pod {pod_id} (machine {machine.get('name') or '?'})"
    kept, age_s = runpod.kept_address(pod_id) or (None, 0.0)
    asked = kept is not None and age_s < runpod.ADDRESS_TTL_S           # whether the host at the kept address was asked for its key
    if asked and runpod.kept_stands(pod_id, kept):
        return kept
    try:
        pod = runpod.get(pod_id)
    except runpod.PodError as e:                # a dead / terminated pod, no API config, no network: a refusal with the pod's name, not a SystemExit
        if e.code == 404:
            runpod.forget_address(pod_id)
            raise Refused(f"{who} no longer exists on runpod (HTTP 404: terminated?); no implicit provisioning") from None
        if kept and not asked and runpod.kept_stands(pod_id, kept):
            if pod_id not in _TOLD_KEPT:
                _TOLD_KEPT.add(pod_id)
                print(f"research: {who}: runpod API unavailable ({str(e)[:200]}); using its address as read "
                      f"{kept.get('rate_observed_utc') or '?'}, where the host holds the key recorded for it", file=sys.stderr)
            return kept
        raise Refused(f"{who}: runpod API unavailable: {e}") from None
    if not pod or (pod.get("desiredStatus") or "").upper() != "RUNNING":
        runpod.forget_address(pod_id)
        raise Refused(f"{who} is {pod.get('desiredStatus') if pod else 'not found'}; no implicit provisioning")
    tgt = runpod.ssh_target(pod)
    # The REST API intermittently answers a RUNNING pod's GET with publicIp="" / portMappings=None (alternating answers within
    # seconds while ssh works throughout).  Re-read a few times before refusing;
    # a mapping that never appears is still refused, by the same name.
    for _ in range(POD_TARGET_RETRIES):
        if tgt is not None:
            break
        time.sleep(POD_TARGET_RETRY_S)
        pod = runpod.get(machine["pod_id"]) or pod
        tgt = runpod.ssh_target(pod)
    if tgt is None:
        raise Refused(f"{who} has no ssh port mapped yet")
    target = {"host": tgt[0], "port": tgt[1], "user": "root", "pod_name": pod.get("name"), "cost_per_hr": pod.get("costPerHr"),
              "rate_observed_utc": utc_now_ms(), "gpu": (pod.get("machine") or {}).get("gpuTypeId")}
    runpod.keep_address(pod_id, target)
    return target


def ssh_argv(host: str, port: int, *, user: str = "root", connect_timeout: int = 15) -> list[str]:
    from .pods import runpod

    base = runpod.ssh_command(host, port, user=user)
    return [*base[:-1], "-o", "BatchMode=yes", "-o", f"ConnectTimeout={connect_timeout}", base[-1]]


def sender(environ: dict[str, str] | None = None) -> str | None:
    """Who sends a run, recorded in its request (`submitted_by`), where the node's alerts read it: the sending agent's own
    Cursor conversation (`CURSOR_CONVERSATION_ID`, which every agent's shell carries, a worker its own rather than its
    coordinator's), else $RESEARCH_AGENT_URL."""
    env = os.environ if environ is None else environ
    if cid := env.get("CURSOR_CONVERSATION_ID", "").strip():
        return f"https://cursor.com/agents/{cid}"
    return env.get("RESEARCH_AGENT_URL") or None


WAKE_WAIT_S, WAKE_POLL_S = 900.0, 15.0
NEBIUS_KEY_ENV = ("NEBIUS_SA_ID", "NEBIUS_SA_PUBLIC_KEY_ID", "NEBIUS_SA_PRIVATE_KEY_B64")
# A VM stopped since before USN-8944-1 boots trusting the roots that cross-signed the compromised eMudhra intermediates, and its
# image's apt timers are off, so a wake upgrades ca-certificates before the run; a patched VM skips it at once.
TRUST_UPGRADE = ("ls /etc/ssl/certs | grep -q -E 'emSign_ECC_Root_CA_-_G3|Comodo_AAA_Services_root' || exit 0; "
                 "sudo -n apt-get -o DPkg::Lock::Timeout=120 update -qq && sudo -n env DEBIAN_FRONTEND=noninteractive "
                 "NEEDRESTART_MODE=l apt-get -o DPkg::Lock::Timeout=120 install -y -qq --only-upgrade ca-certificates 'libnss3*'")
#: what a control pod with no door yet is sent for a wake (pods/nebius/wake.py); its gate takes `wake INSTANCE` (pods/door.py)
CONTROL_WAKE = "PYTHONPATH=/data/infra/store-index-src/src python3.12 -m research.pods.nebius.wake start"


def wake_on_control(iid: str, *, run=None) -> str | None:
    """Ask the control pod to start instance `iid` (pods/nebius/wake.py there, which starts only an instance the registry names,
    before its deadline, under a live budget line) through the pod's door, as `pods create` reads the budgets guard; -> the state
    it was in. Refused with the pod's reason."""
    from .pods import budgets, door

    host = budgets.guard_host()
    try:
        r = door.ask(["wake", iid], f"{CONTROL_WAKE} {shlex.quote(iid)}", host=host, timeout=180, run=run)
    except Exception as e:  # noqa: BLE001  (no RunPod key or API, a timeout: the pod can't be asked)
        raise Refused(f"the control pod {host} can't be reached ({type(e).__name__}: {str(e)[:200]})") from None
    if r.returncode != 0:
        why = name_addresses(r.stderr or r.stdout).strip().splitlines()
        raise Refused(f"the control pod {host} refused: {why[-1][:400] if why else f'rc {r.returncode}'}{door.hint(host, r.stderr)}")
    return json.loads(r.stdout.strip().splitlines()[-1]).get("was")


def wake(machine: dict[str, Any], ssh: list[str], *, nebius=None, control=None, sleep=time.sleep, clock=time.monotonic) -> str | None:
    """Start a stopped Nebius VM before a run and wait for its ssh (the H200s stop after 2 h idle, disks kept): a machine
    whose registry entry names its `nebius_instance_id` and whose ssh doesn't answer is started through the Nebius API, then waited
    for up to WAKE_WAIT_S. With no Nebius key here (a lane's VM), the control pod starts it (`wake_on_control`, or `control`).
    Returns what it did, None when the machine answered at once or names no instance."""
    iid = machine.get("nebius_instance_id")
    if not iid or ssh_run(ssh, ["true"], timeout=30).returncode == 0:
        return None
    if nebius is None and control is None and not all(os.environ.get(k) for k in NEBIUS_KEY_ENV):
        control = wake_on_control
    if control is not None:
        try:
            state = control(iid)
        except Refused as e:
            raise Refused(f"{machine['name']} doesn't answer on ssh, and with no Nebius key here it was to be started by the control "
                          f"pod: {e}") from None
        how = "the control pod started it"
    else:
        if nebius is None:
            from .pods.nebius.fleet import nb as nebius
        try:
            state = (nebius("compute", "instance", "get", "--id", iid).get("status") or {}).get("state")
            if state in ("STOPPED", "STOPPING"):
                try:
                    nebius("compute", "instance", "start", "--id", iid, "--async")
                except ValueError:   # `--async` prints the operation's id, not JSON: the CLI exited 0, so the start was accepted
                    pass
        except (RuntimeError, OSError, ValueError) as e:
            raise Refused(f"{machine['name']} doesn't answer on ssh and couldn't be started through the Nebius API ({e}); with no "
                          f"Nebius credentials here, ask @infra to start {iid}") from None
        how = "started it through the Nebius API"
    print(f"research: {machine['name']} was {state}; {how}, waiting up to {WAKE_WAIT_S / 60:g} min for its ssh (disks kept)",
          file=sys.stderr)
    end = clock() + WAKE_WAIT_S
    while clock() < end:
        sleep(WAKE_POLL_S)
        if ssh_run(ssh, ["true"], timeout=30).returncode == 0:
            r = ssh_run(ssh, ["sh", "-c", TRUST_UPGRADE], timeout=600)
            if r.returncode != 0:
                print(f"research: {machine['name']}: its ca-certificates upgrade failed (exit {r.returncode}); "
                      f"`research deploy drift --on {machine['name']}` lists a distrusted root it still trusts", file=sys.stderr)
            return f"started from {state}"
    raise Refused(f"{machine['name']} ({iid}) was started from {state} but its ssh didn't answer in {WAKE_WAIT_S / 60:g} min")


#: a whole run of the characters an IPv4 or IPv6 address is written in, `user@` before it, which `name_addresses` checks
_IP_WORD = re.compile(r"(?:[A-Za-z0-9._-]+@)?(?<![0-9A-Fa-f.:\[\]])(?P<run>[0-9A-Fa-f.:\[\]]*[.:][0-9A-Fa-f.:\[\]]*)(?![0-9A-Fa-f.:\[\]])")
#: an address inside a run that isn't one whole: `ADDRESS:PORT`, `[ADDRESS]:PORT`
_IP_INNER = re.compile(r"(?<![0-9.])(?P<a>\d{1,3}(?:\.\d{1,3}){3})(?![0-9]|\.[0-9])|(?<=\[)(?P<a6>[0-9A-Fa-f:.]+)(?=\])")
#: where ssh's own messages put a host by name (`user@HOST:`, `connect to host`, `resolve hostname`, `Connection closed by`)
_HOST_HINT = re.compile(r"@|\bhost|Connection (?:closed by|to)", re.I)


def _registered_names() -> dict[str, str]:
    """{address: name} of the register, read only when an error's text may hold an address."""
    try:
        return {a: n for n, a in registered_addresses(load_machines()).items()}
    except Exception as e:  # noqa: BLE001  (no register here: every address is then unregistered)
        print(f"research: the machine register is unread ({type(e).__name__}), so an address in ssh's error is given as "
              f"{REDACTED}", file=sys.stderr)
        return {}


def _is_ip(text: str) -> bool:
    try:
        ipaddress.ip_address(text)
    except ValueError:
        return False
    return True


def name_addresses(text: str, names: dict[str, str] | None = None, *, machine: str | None = None) -> str:
    """`text` (what ssh or a remote command wrote on stderr) with each machine address in it, `user@` included, given as the
    machine's registered name: an IPv4 or IPv6 address, or a registered host (`names`, address -> name; default the
    register's); an address no machine registers is given as `machine` (the one ssh was asked to reach), else `<redacted>`.
    Every message or record that carries ssh's stderr off this machine (a refusal, request.json, job.json, a placement
    record, the stranded report, a Slack post) takes it from here."""
    if not text:
        return text
    given = names

    def register() -> dict[str, str]:
        nonlocal given
        if given is None:
            given = _registered_names()
        return given

    def name(addr: str) -> str | None:
        return register().get(addr) or machine or REDACTED if _is_ip(addr) else None

    def ip(m: re.Match) -> str:
        run = m.group("run")
        core = next((c for c in (run.strip("[]"), run.strip("[]").rstrip(".:"), run.strip(".:[]")) if name(c) is not None), "")
        if core and (n := name(core)) is not None:
            start = run.index(core)
            return run[:start].lstrip("[") + n + run[start + len(core):].lstrip("]")
        inner = _IP_INNER.sub(lambda i: name(i.group("a") or i.group("a6")) or i.group(), run)
        return m.group() if inner == run else inner

    text = _IP_WORD.sub(ip, text)
    if given is None and not _HOST_HINT.search(text):
        return text
    names = register()
    if hosts := sorted((a for a in names if len(a) >= ADDRESS_MIN), key=len, reverse=True):
        alt = "|".join(re.escape(h) for h in hosts)
        text = re.sub(rf"(?<![A-Za-z0-9_.-])(?:[A-Za-z0-9._-]+@)?({alt})(?![A-Za-z0-9_-]|\.[A-Za-z0-9])",
                      lambda m: names[m.group(1)], text)
    return text


def _named(r: subprocess.CompletedProcess) -> subprocess.CompletedProcess:
    if r.stderr:
        r.stderr = name_addresses(r.stderr.decode(errors="replace")).encode()
    return r


def ssh_run(ssh: list[str], remote_argv: list[str], *, stdin: bytes | None = None, timeout: float = 120) -> subprocess.CompletedProcess:
    """Run one remote argv (quoted per-arg with shlex; no eval on the far side). Its stderr names machines, never their
    addresses (`name_addresses`)."""
    cmd = [*ssh, " ".join(shlex.quote(a) for a in remote_argv)]
    return _named(subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout))


def ssh_stream(ssh: list[str], remote_argv: list[str], feed: Callable[[IO[bytes]], None], *, timeout: float) -> subprocess.CompletedProcess:
    """`ssh_run` whose stdin is written by `feed(pipe)` while the remote side reads it, so no payload is held in memory.  A feed cut
    short (the remote exited, or the timeout killed ssh) just closes stdin: the remote side sees a short stream and must say so.
    TimeoutExpired after killing ssh; an exception of the feed's own (not a closed pipe) is raised once ssh has exited."""
    cmd = [*ssh, " ".join(shlex.quote(a) for a in remote_argv)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out: list[bytes] = []
    err: list[bytes] = []
    failed: list[BaseException] = []

    def pump() -> None:
        try:
            feed(proc.stdin)
        except (BrokenPipeError, ConnectionResetError, ValueError):     # the far side is gone (ValueError: stdin closed under us)
            pass
        except BaseException as e:  # noqa: BLE001
            failed.append(e)
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    threads = [threading.Thread(target=pump, daemon=True),
               threading.Thread(target=lambda: out.append(proc.stdout.read()), daemon=True),
               threading.Thread(target=lambda: err.append(proc.stderr.read()), daemon=True)]
    for t in threads:
        t.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        for t in threads:
            t.join(10)
        raise
    for t in threads:
        t.join()
    if failed:
        raise failed[0]
    return _named(subprocess.CompletedProcess(cmd, proc.returncode, b"".join(out), b"".join(err)))


def ssh_read(ssh: list[str], remote_argv: list[str], consume: Callable[[IO[bytes]], None], *, timeout: float) -> subprocess.CompletedProcess:
    """`ssh_run` whose stdout goes to `consume(pipe)` as it arrives (never held whole).  The timeout kills ssh, which ends the stream;
    whatever `consume` raises is re-raised after ssh exited.  The CompletedProcess carries stderr only."""
    cmd = [*ssh, " ".join(shlex.quote(a) for a in remote_argv)]
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
        timer = threading.Timer(timeout, proc.kill)
        timer.start()
        try:
            consume(proc.stdout)
            while proc.stdout.read(SHIP_CHUNK):       # the tar record padding after the end-of-archive blocks
                pass
        except BaseException:
            proc.kill()
            raise
        finally:
            timer.cancel()
            proc.stdout.close()
            rc = proc.wait()
            err.seek(0)
            stderr = err.read()[-8000:]
    return _named(subprocess.CompletedProcess(cmd, rc, b"", stderr))


# ---- snapshots --------------------------------------------------------------------------------------------------------------------------

def _node_module(var: str, default: str, name: str) -> Any | None:
    """The machine's deployed copy of a rule (stdlib, one file) at $VAR, else `default`; None when it has none."""
    p = Path(os.environ.get(var) or default)
    if p.is_file():
        import importlib.util

        spec = importlib.util.spec_from_file_location(name, p)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


def node_slot_only() -> Any:
    """The check-slot rule this machine enforces: its deployed NODE_SLOT_ONLY_FILE (stdlib, one file) when it has one, else this
    package's `pods.nebius.slot_only`."""
    if (mod := _node_module("NODE_SLOT_ONLY_FILE", NODE_SLOT_ONLY_FILE, "vy_node_slot_only")) is not None:
        return mod
    from .pods.nebius import slot_only

    return slot_only


def node_tool_rules() -> Any:
    """What this machine requires of a shipped research package: its deployed NODE_TOOL_RULES_FILE when it has one, else this
    package's `pods.nebius.tool_rules`."""
    if (mod := _node_module("NODE_TOOL_RULES_FILE", NODE_TOOL_RULES_FILE, "vy_node_tool_rules")) is not None:
        return mod
    from .pods.nebius import tool_rules

    return tool_rules


def node_slot_test(command: list[str]) -> str:
    """What the launch asks a machine about its own slot.py (slot_only.NODE_SLOT) before it names it in ``command``, a run that
    names a pool (`slot_only.node_copy`), as one shell test. It exits 1 unless the copy is there and names every option the
    command gives slot.py, since a copy installed before an option was added exits with its usage. Else it exits 0 and says
    in two words who reads a run's command there (`node_slot_unruled`): `marked` where the machine starts a run only through
    a check slot (RUNS_VIA_SLOT_FILE), else `open`; and of its own rule (NODE_SLOT_ONLY_FILE) `names` where it knows the
    copy, `lacks` where it predates it, `none` where the machine has no rule. Any other exit is the ssh's own."""
    from .pods.nebius import slot_only

    q, copy = shlex.quote, slot_only.NODE_SLOT
    opts = dict.fromkeys(a for a in command[4:command.index("--", 4)] if a.startswith("--"))
    knows = "".join(f" && grep -qsF -e {q(o)} {q(copy)}" for o in opts)
    return (f"{{ test -f {q(copy)}{knows}; }} || exit 1; m=open; test -e {q(RUNS_VIA_SLOT_FILE)} && m=marked; r=none; "
            f"test -e {q(NODE_SLOT_ONLY_FILE)} && {{ grep -qsF -e {q(copy)} {q(NODE_SLOT_ONLY_FILE)} && r=names || r=lacks; }}; "
            f"echo $m $r")


def node_slot_unruled(answer: str, tool_pkg: Path | None) -> str | None:
    """Why a machine that answered `node_slot_test` with ``answer`` would not let a run wait by its own slot.py, as words that
    follow the machine's name; None where it would. Whatever reads a run's command there must know the copy, or it takes the
    run for one outside a check slot. The machine's own rule, which its timer stops or renices such a run by, must not
    predate the copy. And where the machine starts a run only through a check slot, the research package that runs there
    (``tool_pkg``, the one the run ships, else this one) refuses what its rule doesn't know: its rule is the machine's own
    where the machine has one and the package asks it (`node_slot_only`), else the package's."""
    from .pods.nebius import slot_only

    def names(file: str, word: str) -> bool:
        if tool_pkg is None:
            return True
        try:
            return word in (tool_pkg / file).read_text()
        except (OSError, UnicodeDecodeError):
            return False

    marked, _, rule = answer.strip().partition(" ")
    if marked not in ("marked", "open") or rule not in ("names", "lacks", "none"):
        return f"answered {answer.strip()[:80]!r} when asked whether its own slot.py takes this run"
    if rule == "lacks":
        return "has a slot_only.py that predates its own slot.py, and would take this run for one outside a check slot"
    if marked == "marked" and not (rule == "names" and names("remote.py", "def node_slot_only")) \
            and not names("pods/nebius/slot_only.py", slot_only.NODE_SLOT):
        return ("starts a run only through a check slot, and the research package this run ships predates the machine's own "
                "slot.py: it would refuse this run")
    return None


def source_tool_package(source: Path | None) -> Path | None:
    """The `research` package a shipped source tree carries (tools/research/src/research), or None.  When present it is the tool the
    machine runs: the launcher's own install may be older (a venv elsewhere) and know neither the tree's tools nor its CLI verbs."""
    if source is None:
        return None
    cand = Path(source).expanduser() / "tools" / "research" / "src" / "research"
    return cand if (cand / "__init__.py").is_file() else None


def tool_tarball(src: Path | None = None) -> tuple[bytes, str]:
    """Deterministic tar of the research package source (no tests, no caches), with the snapshot's floor beside it at store.private's
    TREE_NAMES: the list of the repository the package sits in, else (a tree that predates it) this launcher's own floor; sha256 of
    the tar is the tool identity.  Refused when neither is there: custody on the machine could judge nothing."""
    from .store import private

    src = Path(src).resolve() if src is not None else Path(__file__).resolve().parent
    floor = next((src.parents[i] / private.TREE_NAMES for i in (3, 0)
                  if i < len(src.parents) and (src.parents[i] / private.TREE_NAMES).is_file()), None)
    try:
        floor_bytes = floor.read_bytes() if floor is not None else private.floor_text().encode()
    except (OSError, private.PathsUnread) as e:
        raise Refused(f"the research package {src} ships no private names ({e}), so its snapshot's custody could judge no file") from None
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for p in sorted(src.rglob("*")):
            if p.is_dir() or "__pycache__" in p.parts or p.suffix in (".pyc",):
                continue
            ti = tf.gettarinfo(str(p), arcname=str(Path("research") / p.relative_to(src)))
            ti.mtime = 0
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            with open(p, "rb") as f:
                tf.addfile(ti, f)
        ti = tarfile.TarInfo(private.TREE_NAMES)
        ti.size, ti.mode = len(floor_bytes), 0o644
        tf.addfile(ti, io.BytesIO(floor_bytes))
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()[:16]


def tool_identity(pkg: Path | str | None = None) -> str:
    """Content identity of a research package: sha256 over (relative path, sha256 of bytes) of every file tool_tarball ships.  File
    modes and mtimes do not enter (an extracted snapshot keeps its bytes, not necessarily its modes)."""
    src = Path(pkg).resolve() if pkg is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(src.rglob("*")):
        if p.is_dir() or "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        h.update(f"{p.relative_to(src).as_posix()}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()[:16]


def knows_version_check(pkg: Path | None) -> bool:
    """Whether a shipped research package (a --source tree's) verifies `launch-request --expect-tool`; the launcher's own always does."""
    if pkg is None:
        return True
    try:
        return "def tool_identity" in (Path(pkg) / "remote.py").read_text()
    except OSError:
        return False


def knows_custody(pkg: Path | None) -> bool:
    """Whether the research package that will run on the machine (a --source tree's, else this launcher's) publishes --custody-r2."""
    if pkg is None:
        return True
    return (Path(pkg) / "store" / "custody.py").is_file() and "CUSTODY_DIR" in (Path(pkg) / "remote.py").read_text()


def knows_queue(pkg: Path | None) -> bool:
    """Whether the research package that will run on the machine runs its runner under a queue's wrapper (`--queue`)."""
    if pkg is None:
        return True
    try:
        return "QUEUE_WORKLOAD_WRAP" in (Path(pkg) / "remote.py").read_text() and (Path(pkg) / "disk.py").is_file()
    except OSError:
        return False


QUEUE_WRAP = "wrap"                       # the runner's, custody included: the job's CPU allocation
QUEUE_WORKLOAD_WRAP = "workload_wrap"     # the workload's alone: a GPU phase's lease


NODE_DEADLINE = "/etc/research/deadline"


def live_stop(machine: str, project: str) -> tuple[int | None, str]:
    """A node's stop as the node itself has it: the epoch in its NODE_DEADLINE (`EPOCH ISO BY`, which infra rewrites on each
    renewal), read over ssh, and 0 when the file doesn't parse (as the VM's own deadline check reads it). (None, why) when it
    can't be read, so the description's stops_at stands."""
    try:
        m = resolve_machine(machine, project)
        tgt = pod_target(m)
        r = ssh_run(ssh_argv(tgt["host"], tgt["port"], user=tgt.get("user", "root"), connect_timeout=10), ["cat", NODE_DEADLINE],
                    timeout=30)
    except (Refused, OSError, subprocess.TimeoutExpired) as e:
        return None, f"{type(e).__name__}: {e}"
    if r.returncode:
        return None, f"`cat {NODE_DEADLINE}` exited {r.returncode}: {r.stderr.decode(errors='replace').strip()[-200:]}"
    words = r.stdout.decode(errors="replace").split()
    return (int(words[0]) if words and words[0].isdigit() else 0), NODE_DEADLINE


def queue_placement(source: Path | None, run_id: str, spec: dict[str, Any], *, now: float | None = None) -> dict[str, Any]:
    """`research run --queue`: the queue's placement for this job, `{node, machine, why, job, wrap}`, from `cluster submit` and the
    description in the --source tree (infra/cluster), with each candidate node's stop as the node reports it (`live_stop`, passed
    as `--stop`), so a renewal places without a new description. Refused when the queue refuses the job. Under a trusted
    launcher tree (research.launcher) both are that tree's, run from its own directory, and the --source tree isn't read."""
    from . import launcher
    from .store import tools_registry

    tree = launcher.code(source)
    src = (Path(tree) / (tools_registry.resolve("infra/cluster", lambda p: (Path(tree) / p).is_dir()) or "infra/cluster")
           if tree is not None else None)
    if src is None or not (src / "src" / "cluster" / "submit.py").is_file():
        which = f"the trusted tree ${launcher.ENV}" if launcher.tree() else "the --source tree"
        raise Refused(f"--queue: {which} has no infra/cluster with `cluster submit` (the queue's description and client)")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    description = src / "descriptions" / "nebius.toml"
    argv = [sys.executable, "-m", "cluster", "submit", str(description), "--run-id", run_id,
            "--now", str(int(time.time() if now is None else now))]
    model = src / "src" / "cluster" / "model.py"
    if model.is_file() and "def with_stop" in model.read_text():
        nodes = [spec["node"]] if spec.get("node") else sorted(tomllib.loads(description.read_text()).get("nodes", {}))
        for name in nodes:
            stop, why = live_stop(name, spec.get("project") or "")
            if stop is None:
                print(f"research run --queue: {name}'s live deadline is unread ({why}): placing there with the description's "
                      f"stops_at", file=sys.stderr)
            else:
                argv += ["--stop", f"{name}={stop}"]
    for k, v in spec.items():
        if v is True:
            argv.append(f"--{k}")
        elif v not in (None, False):
            argv += [f"--{k}", str(v)]
    # `-m` puts its working directory first on sys.path: under a trusted tree, never the --source tree it was launched from
    r = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=60, cwd=src / "src" if launcher.tree() else None)
    try:
        out = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        raise Refused(f"--queue: `cluster submit` failed (exit {r.returncode}): {r.stderr.strip()[-400:]}") from None
    if "refused" in out:
        raise Refused(f"the queue refuses the job: {out['refused']}")
    return out


def knows_job_user(pkg: Path | None, namespaces: bool = False) -> bool:
    """Whether the research package that will run on the machine runs the workload as `--job-user` (one that predates it would
    run it as the machine's own user) and, with `namespaces`, allows its unit the run's `--job-namespaces` (one that predates
    them would allow it none)."""
    if pkg is None:
        return True
    try:
        text = (Path(pkg) / "remote.py").read_text()
        return (Path(pkg) / "jobuser.py").is_file() and '"job_user"' in text and (not namespaces or '"job_namespaces"' in text)
    except OSError:
        return False


def knows_gpus(pkg: Path | None, word: str = "def gpu_lease_wrap") -> bool:
    """Whether the research package that will run on the machine takes a direct run's `--gpus N` through gpu-lease (one that
    predates it would run the workload with every GPU visible and no lease), and with ``word`` in its remote.py, the request
    field (`--card`'s, `--timed`'s) its lease reads."""
    if pkg is None:
        return True
    try:
        return word in (Path(pkg) / "remote.py").read_text()
    except OSError:
        return False


def knows_clone(pkg: Path | None) -> bool:
    """Whether the research package that will run on the machine gives `--cwd clone` a clone (one that predates it would look for a
    directory named `clone` in the shared tree)."""
    return pkg is None or (Path(pkg) / "clone.py").is_file()


def knows_preflight(pkg: Path | None) -> bool:
    """Whether the research package that will run on the machine runs `--preflight TOOL` (one that predates it would ignore it)."""
    if pkg is None:
        return True
    try:
        return "preflight_tool" in (Path(pkg) / "remote.py").read_text()
    except OSError:
        return False


def knows_pss_bound(pkg: Path | None) -> bool:
    """Whether the research package that will run on the machine knows `--pss-every 0` (PSS off) and `--pss-max-rss-gb`."""
    if pkg is None:
        return True
    try:
        return "pss_max_rss_gb" in (Path(pkg) / "telemetry" / "sample.py").read_text()
    except OSError:
        return False


def pss_bound_problem(harness_args: list[str], source: Path | None) -> str | None:
    """Why the machine must not get these sampler flags, or None: `--pss-every` <= 0 or `--pss-max-rss-gb` for a --source tree whose
    research package predates them. On that package `--pss-every 0` reads every process's smaps_rollup every round, and an unknown
    `--pss-max-rss-gb` fails the run on the machine."""
    asked = []
    every = flag_value(harness_args, "--pss-every")
    try:
        if every is not None and float(every) <= 0:
            asked.append(f"--pss-every {every}")
    except ValueError:
        pass                                    # the harness's own parser rejects it by name
    if (bound := flag_value(harness_args, "--pss-max-rss-gb")) is not None:
        asked.append(f"--pss-max-rss-gb {bound}")
    if not asked or knows_pss_bound(pkg := source_tool_package(source)):
        return None
    return (f"{' and '.join(asked)}: the research package in {source} predates them ({pkg}/telemetry/sample.py has no "
            f"--pss-max-rss-gb), and it is what the machine runs: there --pss-every 0 means a PSS round (smaps_rollup of every process, "
            f"under its mmap lock) every round, about once a second, and --pss-max-rss-gb fails the run.  Rebase the --source tree onto "
            f"main, or drop the flag")


def check_tool(expected: str | None) -> dict[str, str]:
    """The running package's identity and path; ResearchVersionMismatch when `expected` is given and differs."""
    here = str(Path(__file__).resolve().parent)
    got = tool_identity(here)
    if expected and got != expected:
        raise ResearchVersionMismatch(f"the research package running on this machine ({here}, identity {got}) is not the one the launcher "
                                      f"shipped (identity {expected}): another `research` shadows the snapshot on sys.path, or the snapshot "
                                      f"was altered; nothing started")
    return {"identity": got, "path": here}


def launch_request_failure(rc: int, stdout: bytes, stderr: bytes) -> Refused:
    """The named fault for a failed `research launch-request` (a refusal JSON on stdout, or an argparse error from an old package)."""
    err = stderr.decode(errors="replace")
    for line in reversed(stdout.decode(errors="replace").strip().splitlines()):
        try:
            doc = json.loads(line)
        except ValueError:
            continue
        if isinstance(doc, dict) and doc.get("refused"):
            cls = {"ResearchVersionMismatch": ResearchVersionMismatch, "PreflightFailed": PreflightFailed,
                   "RunnerFailed": RunnerFailed}.get(str(doc.get("fault")), Refused)
            return cls(str(doc["refused"]))
    if rc == 2 and "--expect-tool" in err:
        return ResearchVersionMismatch("the research package that answered `launch-request` on the machine predates the version check, so it "
                                       f"is not the snapshot the launcher shipped (another `research` shadows it on sys.path?): {err.strip()[-300:]}")
    return Refused(f"launch-request failed on the machine: {err[-400:]}")


def ship_tool(ssh: list[str], root: str, src: Path | None = None) -> str:
    data, sha = tool_tarball(src)
    dest = f"{root}/tool/{sha}"
    probe = ssh_run(ssh, ["test", "-f", f"{dest}/.complete"])
    if probe.returncode == 0:
        return dest
    r = ssh_run(ssh, ["sh", "-c", f"mkdir -p {shlex.quote(dest)} && tar -xf - -C {shlex.quote(dest)} && touch {shlex.quote(dest)}/.complete"], stdin=data)
    if r.returncode != 0:
        raise Refused(f"shipping the tool snapshot failed: {r.stderr.decode(errors='replace')[-400:]}")
    return dest


class _Hashing:
    """A read-only stream that sha256es and counts everything read through it."""

    def __init__(self, raw: IO[bytes]):
        self.raw, self.h, self.n = raw, hashlib.sha256(), 0

    def read(self, size: int = -1) -> bytes:
        b = self.raw.read(size)
        self.h.update(b)
        self.n += len(b)
        return b


def _manifest_of(stream: IO[bytes]) -> dict[str, Any]:
    """archive_manifest over a tar read sequentially from `stream` (at most SHIP_CHUNK of it in memory at a time)."""
    src = _Hashing(stream)
    files: dict[str, str] = {}
    total = 0
    with tarfile.open(fileobj=src, mode="r|") as tf:
        for m in tf:
            if not m.isreg():
                continue
            h = hashlib.sha256()
            f = tf.extractfile(m)
            while f is not None and (chunk := f.read(SHIP_CHUNK)):
                h.update(chunk)
                total += len(chunk)
            files[m.name.removeprefix("./")] = h.hexdigest()
    while src.read(SHIP_CHUNK):                    # the end-of-archive blocks tarfile stops short of are part of the digest
        pass
    return {"archive_sha256": src.h.hexdigest(), "files": files, "bytes": total, "size": src.n}


def archive_manifest(tar_bytes: bytes) -> dict[str, Any]:
    """What a `git archive` tar promises: its sha256 and, per regular file, the path and content sha256 (`size` = archive bytes)."""
    return _manifest_of(io.BytesIO(tar_bytes))


# git's default delta-base cache (96 MiB) and unbounded pack windows put `git archive` itself at ~140 MiB on the laptop; these limits give
# the same bytes at the same speed in ~70 MiB (what remains is about the largest blob, which git holds whole)
GIT_ARCHIVE_LIMITS = ("-c", "core.deltaBaseCacheLimit=8m", "-c", "core.packedGitWindowSize=4m", "-c", "core.packedGitLimit=16m")


def _git_archive(git_dir: Path) -> subprocess.Popen:
    from . import launcher

    err = tempfile.TemporaryFile()
    proc = subprocess.Popen(launcher.git(*GIT_ARCHIVE_LIMITS, "archive", "--format=tar", "HEAD"), cwd=git_dir, stdout=subprocess.PIPE,
                            stderr=err, env=launcher.git_env())
    proc.archive_stderr = err          # Popen.stderr is None when stderr is a file, so the file is kept here
    return proc


def _git_archive_done(proc: subprocess.Popen) -> str | None:
    """None when `git archive` exited 0, else its stderr tail."""
    proc.stdout.close()
    if proc.wait() == 0:
        return None
    proc.archive_stderr.seek(0)
    return f"rc {proc.returncode}: {proc.archive_stderr.read().decode(errors='replace')[-300:].strip()}"


def archive_manifest_git(git_dir: Path) -> dict[str, Any]:
    """archive_manifest of `git archive HEAD`, streamed from git (the archive is never in memory)."""
    proc = _git_archive(git_dir)
    try:
        man = _manifest_of(proc.stdout)
    finally:
        err = _git_archive_done(proc)
    if err:
        raise Refused(f"git archive HEAD failed in {git_dir}: {err}")
    return man


def _archive_feed(git_dir: Path, sent: dict[str, Any]) -> Callable[[IO[bytes]], None]:
    """A `ssh_stream` feed: a fresh `git archive HEAD` copied to the pipe in SHIP_CHUNK pieces; `sent` gets what was written
    (sha256, bytes) and git's fault if it had one."""
    def feed(pipe: IO[bytes]) -> None:
        proc = _git_archive(git_dir)
        h, n = hashlib.sha256(), 0
        try:
            while chunk := proc.stdout.read(SHIP_CHUNK):
                pipe.write(chunk)
                h.update(chunk)
                n += len(chunk)
            pipe.flush()
        except (BrokenPipeError, ConnectionResetError):
            sent["cut"] = True                     # the far side went away first; git's SIGPIPE below is not git's fault
            raise
        finally:
            sent.update(sha256=h.hexdigest(), bytes=n, git_error=_git_archive_done(proc))
    return feed


def ship_timeout(archive_bytes: int) -> float:
    return max(float(SHIP_SOURCE_TIMEOUT_S), archive_bytes / SHIP_MIN_BYTES_PER_S)


def _compressed(ssh: list[str]) -> list[str]:
    """The same ssh with transport compression (a source archive halves; the laptop's uplink is the bottleneck)."""
    return [ssh[0], "-C", *ssh[1:]] if Path(ssh[0]).name == "ssh" else ssh


def _sha_lines(text: str) -> dict[str, str]:
    """`sha256sum` output -> {path: sha} with any leading `./` stripped."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        h, _, name = line.partition("  ")
        if h and name:
            out[name.removeprefix("./")] = h.strip()
    return out


def _rm_rf(ssh: list[str], path: str) -> None:
    """Best effort: a partial directory is never executable by name, so failing to remove it is cosmetic."""
    try:
        ssh_run(ssh, ["rm", "-rf", path], timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        pass


def read_ready(path: Path) -> dict[str, Any]:
    """The READY.json of a source directory, or SourceNotReady naming what is wrong with it."""
    p = Path(path) / READY_FILE
    try:
        doc = json.loads(p.read_text())
    except FileNotFoundError:
        legacy = (Path(path) / LEGACY_COMPLETE).exists()
        raise SourceNotReady(f"{path} has no {READY_FILE}" + (f" (only the legacy {LEGACY_COMPLETE} marker; ship it again to verify it)" if legacy
                                                              else " (never verified: a truncated or interrupted ship); ship it again")) from None
    except (OSError, ValueError) as e:
        raise SourceNotReady(f"{p} is unreadable: {e}") from None
    if not isinstance(doc, dict) or doc.get("schema") != READY_SCHEMA or not doc.get("identity"):
        raise SourceNotReady(f"{p} is not a {READY_SCHEMA} document")
    return doc


def require_ready_source(path: Path | str, identity: str) -> dict[str, Any]:
    """The gate on the machine: a source directory may execute only with a READY.json whose identity is the one requested."""
    doc = read_ready(Path(path))
    if doc["identity"] != identity:
        raise SourceNotReady(f"{path}/{READY_FILE} names identity {doc['identity']}, the run asked for {identity}; refusing to execute")
    if dirt := tracked_dirt(Path(path), identity):
        raise SourceNotReady(f"{path} is shared by every run of {identity}, and an earlier run edited its tracked files ({', '.join(dirt[:3])}); "
                             f"refusing to execute from it: relaunch (the launcher sets it aside and ships the commit afresh), or use --cwd clone")
    return doc


def _head_dirt(head: str, identity: str) -> list[str]:
    """The dirt of a shipped checkout whose HEAD (`git rev-parse --verify -q HEAD`, empty when it names no commit) is not the commit
    the tree is named for: `git status` compares the files with whatever HEAD names, so a run's `git checkout OTHER` there leaves it
    silent over OTHER's files.  A detached HEAD or a branch at `identity` is the commit."""
    return [] if head == identity else [f"HEAD is at {head or 'no commit'}, not at {identity}"]


def tracked_dirt(path: Path, identity: str) -> list[str]:
    """What makes a shipped checkout no longer `identity`'s (one run's change to the shared per-commit tree would otherwise reach
    every later run of that commit): a HEAD that is not `identity` (`_head_dirt`), then the tracked paths that differ from HEAD.
    Untracked and ignored build output is not dirt; a tree shipped as an archive, with no .git, has nothing to compare and gives none."""
    if not (Path(path) / ".git").exists():
        return []
    head = subprocess.run(["git", "rev-parse", "--verify", "-q", "HEAD"], cwd=path, capture_output=True, text=True).stdout.strip()
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=path, capture_output=True, text=True)
    return _head_dirt(head, identity) + ([line[3:] for line in r.stdout.splitlines() if line.strip()] if r.returncode == 0 else [])


def _ready_doc(identity: str, tree: str | None, man: dict[str, Any], verified: str) -> dict[str, Any]:
    return {"schema": READY_SCHEMA, "identity": identity, "commit": identity, "tree": tree, "archive_sha256": man["archive_sha256"],
            "files": len(man["files"]), "bytes": man["bytes"], "shipped_at_utc": utc_now_ms(), "launcher": os.uname().nodename, "verified": verified}


def _probe_source(ssh: list[str], dest: str) -> tuple[str, dict[str, Any] | None]:
    """(`ready` | `dirty` | `legacy` | `absent`, READY.json doc when ready or dirty).  `dirty`: READY, but a checkout that is no longer
    its commit's: its HEAD is not the identity READY.json names, or its tracked files don't match HEAD; the doc then carries what
    was found, as `tracked_dirt` lists it (HEAD, then the first such paths), under `dirt`."""
    q = shlex.quote(dest)
    r = ssh_run(ssh, ["sh", "-c", f"if [ -f {q}/{READY_FILE} ]; then cat {q}/{READY_FILE}; echo; echo {_DIRT_MARK}; "
                                  f"if [ -e {q}/.git ]; then echo \"HEAD $(git -C {q} rev-parse --verify -q HEAD 2>/dev/null)\"; "
                                  f"git -C {q} status --porcelain --untracked-files=no 2>/dev/null | head -5; fi; "
                                  f"elif [ -e {q} ]; then echo LEGACY; else echo ABSENT; fi"])
    out, _, dirt = r.stdout.decode(errors="replace").partition(_DIRT_MARK)
    out = out.strip()
    if r.returncode != 0:
        raise Refused(f"probing {dest} failed: {r.stderr.decode(errors='replace')[-400:]}")
    if out == "ABSENT":
        return "absent", None
    if out == "LEGACY":
        return "legacy", None
    try:
        doc = json.loads(out)
    except ValueError:
        raise SourceNotReady(f"{dest}/{READY_FILE} is not JSON; inspect the machine") from None
    lines = [line for line in dirt.splitlines() if line.strip()]          # of a checkout: `HEAD <commit>`, then `git status`
    if lines and (found := _head_dirt(lines[0][5:], doc.get("identity")) + [line[3:] for line in lines[1:]]):
        return "dirty", {**doc, "dirt": found}
    return "ready", doc


def _verify_legacy(ssh: list[str], dest: str, man: dict[str, Any]) -> list[str]:
    """Per-file sha256 of an existing (pre-READY) tree against the archive manifest.  Returns the mismatches (empty = identical)."""
    r = ssh_run(ssh, ["sh", "-c", f"cd {shlex.quote(dest)} && find . -type f ! -name {LEGACY_COMPLETE} -print0 | xargs -0 sha256sum"], timeout=SHIP_SOURCE_TIMEOUT_S)
    if r.returncode != 0:
        return [f"could not hash the existing tree: {r.stderr.decode(errors='replace')[-300:]}"]
    have = _sha_lines(r.stdout.decode(errors="replace"))
    want = man["files"]
    bad = [f"missing {p}" for p in sorted(set(want) - set(have))] + [f"extra {p}" for p in sorted(set(have) - set(want))]
    bad += [f"differs {p}" for p in sorted(set(want) & set(have)) if want[p] != have[p]]
    return bad


def _write_ready(ssh: list[str], dest: str, doc: dict[str, Any]) -> None:
    r = ssh_run(ssh, ["sh", "-c", f"cat > {shlex.quote(dest)}/{READY_FILE}"], stdin=(json.dumps(doc, indent=1, sort_keys=True) + "\n").encode())
    if r.returncode != 0:
        raise SourceNotReady(f"could not write {dest}/{READY_FILE}: {r.stderr.decode(errors='replace')[-300:]}")


SHIP_ENV = "RESEARCH_SHIP"                     # `stream` forces the archive stream (the pre-git transport)
POD_GIT_REPO = "git/verity.git"                # <root>/git/verity.git: the machine's bare repository, fed by `git push`
_RC_NO_GIT = 69                                # the machine has no git: the archive stream ships instead
NO_GIT = "the machine has no git"              # `_push_commit`'s reason then: the machine's own answer, whatever the commit
NO_CHECKOUT = "no_checkout"                    # in the READY doc `ship_source` returns, never the machine's: why git made the tree no checkout
_RC_TREE = 76                                  # the pushed commit's tree on the machine is not the launcher's


def _stream_forced() -> bool:
    """Whether SHIP_ENV asks for the archive stream alone: no git ship, and no .git added to a tree."""
    return os.environ.get(SHIP_ENV, "").strip().lower() == "stream"

#: the programs of a shipped tree that refuse a tree without .git (suites are keyed from git's view of the tree, check runs them,
#: lean_changed.py reads its commits): a command naming one is refused at launch from a tree git can't reach (`needs_git`), not
#: after it has waited for a slot.  A list of the known ones, not a test of what a command does
NEEDS_GIT = ("tools/check/suites.py", "tools/check/check.py", "tools/verity/lean/lean_changed.py", "verity check")


def needs_git(command: list[str]) -> str | None:
    """The NEEDS_GIT program `command` names (inside a `bash -c` string or a slot.py wrapper too), or None."""
    words = " ".join(command)
    return next((p for p in NEEDS_GIT if p in words), None)


def _ext_escape(arg: str) -> str:
    return arg.replace("%", "%%").replace(" ", "% ")


def git_push_url(ssh: list[str], repo: str) -> str:
    """A git `ext::` URL that runs `git receive-pack <repo>` through the very ssh argv the launcher already uses (its key, port,
    known_hosts, timeouts): no credential, no second connection setup to maintain.  Needs `-c protocol.ext.allow=always`."""
    return "ext::" + " ".join(_ext_escape(a) for a in ssh) + " " + _ext_escape(f"git receive-pack {shlex.quote(repo)}")


def _stale_partials_sweep(root: str) -> str:
    return (f"for d in {shlex.quote(root)}/src/*.partial-*; do [ -d \"$d\" ] && [ -z \"$(find \"$d\" -mmin -{STALE_PARTIAL_MIN} -print 2>/dev/null "
            f"| head -1)\" ] && rm -rf \"$d\"; done; ")


def _git_ship_script(root: str, repo: str, partial: str, sha: str) -> str:
    """The machine side of a git ship: the pushed commit's tree must be the launcher's ($1), then the partial directory becomes a
    checkout of it, a clone of the bare repository that borrows its objects (`clone --shared`: nothing is copied, and a clone,
    unlike a worktree, survives the rename into place), detached at the commit, with READY.json excluded from git's view.  Files
    get checkout-time mtimes, not the commit time.  Listed back: the sha256 of the machine's `git archive` of the commit, then
    every checked-out file's sha256, `.git` left out.  The partial removes itself on any exit until the listing starts."""
    q, g = shlex.quote(partial), shlex.quote(repo)
    return (_stale_partials_sweep(root) +
            f"trap 'rm -rf {q}' EXIT; trap 'exit 1' HUP INT TERM PIPE; set -e; "
            f"t=$(git --git-dir={g} rev-parse --verify -q {sha}^{{tree}}) || exit {_RC_TREE}; [ \"$t\" = \"$1\" ] || exit {_RC_TREE}; "
            f"git clone -q --shared --no-checkout {g} {q}; git -C {q} -c advice.detachedHead=false checkout -q --detach {sha}; "
            f"mkdir -p {q}/.git/info; echo /{READY_FILE} >> {q}/.git/info/exclude; "
            f"git --git-dir={g} archive --format=tar {sha} > {q}/.git/ship.tar; sha256sum {q}/.git/ship.tar | cut -d' ' -f1; "
            f"rm -f {q}/.git/ship.tar; trap - EXIT HUP INT TERM PIPE; "
            f"cd {q} && find . -path ./.git -prune -o -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum")


def _push_main(ssh: list[str], repo: str, git_dir: Path, size: int) -> None:
    """The launcher's `origin/main` onto the bare repository's `main`, fast-forward only and best effort, so a shipped checkout's
    `origin/main` (its clone's view of that `main`) is no older than its newest launcher's, and `suites.py --changed origin/main` in a
    run diffs against a current `main`, not the one the repository was created with.  A launcher whose `origin/main` is older is
    refused by git and changes nothing; no failure here stops the ship."""
    from . import launcher

    main = subprocess.run(launcher.git("rev-parse", "--verify", "-q", "refs/remotes/origin/main^{commit}"), cwd=git_dir,
                          capture_output=True, text=True, env=launcher.git_env()).stdout.strip()
    if not main:
        return
    try:
        subprocess.run(launcher.git("-c", "protocol.ext.allow=always", "push", "-q", git_push_url(ssh, repo), f"{main}:refs/heads/main"),
                       cwd=git_dir, capture_output=True, text=True, timeout=ship_timeout(size), env=launcher.git_env())
    except subprocess.TimeoutExpired as e:
        print(f"research: the push of origin/main to the machine timed out after {e.timeout:.0f} s, so its main may be older", file=sys.stderr, flush=True)


def _push_commit(ssh: list[str], repo: str, git_dir: Path, sha: str, size: int) -> str | None:
    """`git push` of commit `sha` (and the launcher's `origin/main`, `_push_main`) into the machine's bare repository `repo`, created
    if absent.  None once pushed, else why not."""
    r = ssh_run(ssh, ["sh", "-c", f"command -v git >/dev/null 2>&1 || exit {_RC_NO_GIT}; mkdir -p {shlex.quote(str(Path(repo).parent))} && "
                                  f"{{ [ -d {shlex.quote(repo)} ] || git init -q --bare {shlex.quote(repo)}; }}"], timeout=120)
    if r.returncode == _RC_NO_GIT:
        return NO_GIT
    if r.returncode != 0:
        return f"could not create {repo}: {r.stderr.decode(errors='replace')[-200:].strip()}"
    from . import launcher

    try:
        push = subprocess.run(launcher.git("-c", "protocol.ext.allow=always", "push", "-q", git_push_url(ssh, repo),
                                           f"{sha}:refs/research/src/{sha}"),
                              cwd=git_dir, capture_output=True, text=True, timeout=ship_timeout(2 * size), env=launcher.git_env())
    except subprocess.TimeoutExpired:
        return "git push timed out"
    if push.returncode != 0:
        return f"git push failed: {push.stderr.strip()[-200:]}"
    _push_main(ssh, repo, git_dir, size)
    return None


def _ship_git(ssh: list[str], root: str, git_dir: Path, sha: str, tree: str | None, man: dict[str, Any],
              dest: str) -> tuple[str | None, str | None, bool]:
    """Ship commit `sha` as git objects: `git push` into <root>/git/verity.git over `ssh` (only the objects the machine lacks travel),
    then check it out and verify it on the machine (tree hash, per-file sha256 against the launcher's archive manifest).  Returns
    (partial dir ready to be marked, None, True) or (None, why the archive stream must ship instead, whether the commit reached the
    machine's bare repository).  Never raises for the transport: every failure falls back, and nothing is marked READY by a failed
    git ship."""
    repo = f"{root}/{POD_GIT_REPO}"
    if not tree:
        return None, "no tree hash for HEAD", False
    if why := _push_commit(ssh, repo, git_dir, sha, man["size"]):
        return None, why, False
    partial = f"{dest}.partial-{secrets.token_hex(4)}"
    try:
        r = ssh_run(ssh, ["sh", "-c", _git_ship_script(root, repo, partial, sha), "sh", tree], timeout=ship_timeout(man["size"]))
    except subprocess.TimeoutExpired:
        _rm_rf(ssh, partial)
        return None, "extraction on the machine timed out", True
    if r.returncode != 0:
        _rm_rf(ssh, partial)
        why = "the pushed commit's tree is not the launcher's" if r.returncode == _RC_TREE else r.stderr.decode(errors="replace")[-200:].strip()
        return None, f"extraction failed (rc {r.returncode}): {why}", True
    lines = r.stdout.decode(errors="replace").splitlines()
    have = _sha_lines("\n".join(lines[1:]))
    want = man["files"]
    if have != want:
        _rm_rf(ssh, partial)
        bad = [f"missing {p}" for p in sorted(set(want) - set(have))] + [f"extra {p}" for p in sorted(set(have) - set(want))]
        bad += [f"differs {p}" for p in sorted(set(want) & set(have)) if want[p] != have[p]]
        return None, f"extracted tree does not match the archive manifest ({len(bad)}: {'; '.join(bad[:3])})", True
    man["pod_archive_sha256"] = lines[0].strip() if lines else None
    return partial, None, True


_RC_DIRT = 77                                  # _add_git: the tree's HEAD or tracked files are not the commit's (its .git stays, so the probe sees dirt)


def _add_git(ssh: list[str], root: str, git_dir: Path, sha: str, tree: str | None, dest: str, doc: dict[str, Any]) -> str | None:
    """Make the READY tree `dest`, shipped by the archive stream, a checkout of `sha` in place, so every later run of the commit finds
    one (a `--cwd clone` run clones it; `suites.py` keys from git's view of it): the commit is pushed as `_ship_git` pushes it, and a
    `--no-checkout` shared clone's .git, detached at `sha` with its index, is renamed into the tree whole, so runs of the commit
    sharing it are never moved and no file of theirs is written.  Its HEAD and its tracked files must then be the commit's
    (`git status`), and READY.json is replaced, renamed into place, with `checkout: true` and `transport: stream+git`.  A tree where
    either differs keeps the .git, so `_probe_source` reads it as dirty and `ship_source` ships the commit afresh.  None once done,
    else why not."""
    repo = f"{root}/{POD_GIT_REPO}"
    if not tree:
        return "no tree hash for HEAD"
    if why := _push_commit(ssh, repo, git_dir, sha, int(doc.get("bytes") or 0)):
        return why
    nonce = secrets.token_hex(4)
    g, d, p = shlex.quote(repo), shlex.quote(dest), shlex.quote(f"{dest}.git-{nonce}")
    new = shlex.quote(f"{dest}/.git/{READY_FILE}.{nonce}")
    script = (f"trap 'rm -rf {p}' EXIT; set -e; "
              f"t=$(git --git-dir={g} rev-parse --verify -q {sha}^{{tree}}) || exit {_RC_TREE}; [ \"$t\" = \"$1\" ] || exit {_RC_TREE}; "
              f"if [ ! -e {d}/.git ]; then git clone -q --shared --no-checkout {g} {p}; git -C {p} update-ref --no-deref HEAD {sha}; "
              f"git -C {p} read-tree {sha}; mkdir -p {p}/.git/info; echo /{READY_FILE} >> {p}/.git/info/exclude; "
              f"mv -T {p}/.git {d}/.git || [ -d {d}/.git ]; fi; "
              f"[ \"$(git -C {d} rev-parse HEAD)\" = {sha} ] || exit {_RC_DIRT}; "
              f"[ -z \"$(git -C {d} status --porcelain --untracked-files=no)\" ] || exit {_RC_DIRT}; "
              f"cat > {new}; mv {new} {d}/{READY_FILE}")
    ready = {**doc, "checkout": True, "transport": f"{doc.get('transport') or 'unrecorded'}+git", "git_added_utc": utc_now_ms()}
    try:
        r = ssh_run(ssh, ["sh", "-c", script, "sh", tree], stdin=(json.dumps(ready, indent=1, sort_keys=True) + "\n").encode(),
                    timeout=ship_timeout(int(doc.get("bytes") or 0)))
    except subprocess.TimeoutExpired:
        return "adding git on the machine timed out"
    if r.returncode == _RC_DIRT:
        return None
    if r.returncode != 0:
        why = "the pushed commit's tree is not the launcher's" if r.returncode == _RC_TREE else r.stderr.decode(errors="replace")[-200:].strip()
        return f"adding git failed (rc {r.returncode}): {why}"
    return None


def _give_git(ssh: list[str], root: str, git_dir: Path, sha: str, tree: str | None, dest: str, doc: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """`_add_git` on the READY tree `dest` whose READY.json is `doc`, then (state, doc) as `_probe_source` reads it; when git can't
    be added, one line saying why and ("ready", `doc` with the reason under NO_CHECKOUT)."""
    if why := _add_git(ssh, root, git_dir, sha, tree, dest, doc):
        print(f"research: could not make {dest} a checkout ({why})", file=sys.stderr)
        return "ready", {**doc, NO_CHECKOUT: why}
    return _probe_source(ssh, dest)


def _mark_ready(ssh: list[str], partial: str, dest: str, sha: str, doc: dict[str, Any]) -> dict[str, Any]:
    """READY.json into the verified partial, one rename into place, the marker read back (step 3 of `ship_source`)."""
    q = shlex.quote(partial)
    _write_ready(ssh, partial, doc)
    r = ssh_run(ssh, ["sh", "-c", f"if [ -e {shlex.quote(dest)} ]; then echo EXISTS; else mv {q} {shlex.quote(dest)} && echo MOVED; fi"])
    outcome = r.stdout.decode(errors="replace").strip()
    if r.returncode != 0 or outcome not in ("MOVED", "EXISTS"):
        _rm_rf(ssh, partial)
        raise SourceNotReady(f"could not move {partial} into place: {r.stderr.decode(errors='replace')[-300:]}")
    if outcome == "EXISTS":                       # another launcher won the race: theirs stands if it is READY for this identity, ours goes
        _rm_rf(ssh, partial)
    state, have = _probe_source(ssh, dest)
    if state != "ready" or have.get("identity") != sha:
        raise SourceNotReady(f"{dest} appeared without a READY.json for {sha} (another writer?); refusing to execute from it")
    return have


def _quarantine(ssh: list[str], root: str, dest: str, sha: str, why: str) -> None:
    """Move a tree that is not the commit to <root>/src/.quarantine/ (kept for inspection, never executable by name), so it is shipped afresh."""
    quarantine = f"{root}/src/.quarantine/{sha}-{secrets.token_hex(4)}"
    r = ssh_run(ssh, ["sh", "-c", f"mkdir -p {shlex.quote(root)}/src/.quarantine && mv {shlex.quote(dest)} {shlex.quote(quarantine)}"])
    if r.returncode != 0:
        raise SourceNotReady(f"{dest} is {why} and could not be moved aside: {r.stderr.decode(errors='replace')[-300:]}")
    print(f"research: {dest} is {why}; moved to {quarantine}, shipping afresh", file=sys.stderr)


def ship_source(ssh: list[str], root: str, git_dir: Path) -> tuple[str, str, dict[str, Any]]:
    """`git archive HEAD` of a clean checkout -> a VERIFIED <root>/src/<identity>/.  Returns (identity, remote dir, READY.json doc).

    Identity: the commit sha (a dirty tree is refused; there is no patch digest to name).  Protocol:
      1. probe <root>/src/<identity>/: READY.json naming this identity -> done, unless it is a checkout an earlier run left at another
         commit (its HEAD is not the identity) or whose tracked files it edited, which is moved to <root>/src/.quarantine/ and shipped
         afresh; a foreign READY.json -> SourceNotReady (never touched);
         a directory without READY.json (legacy `.complete`, or an interrupted ship) -> per-file sha256 against the archive: identical
         -> adopted (READY.json written, `verified: legacy-sha256-per-file`); otherwise moved to <root>/src/.quarantine/<identity>-<nonce>/
         (kept for inspection, never executable by name) and shipped afresh;
      2. git first (`_ship_git`): `git push` of the commit into the machine's bare repo <root>/git/verity.git over the same ssh
         (only the objects it lacks travel; no credential anywhere), then on the machine the commit's tree hash must be HEAD's, the
         tree becomes a checkout of it (`_git_ship_script`: a shared clone of the bare repo, detached, READY.json excluded), so code
         there asks git what it asks in the launcher's checkout, and every file's sha256 must equal the launcher's archive manifest
         (`verified: git-push+tree+file-sha256`, `transport: git`, `checkout: true`).  A machine without git, or any failure of that
         path, prints one line and falls through to the archive stream below; `RESEARCH_SHIP=stream` goes straight there;
      2'. the archive stream into <root>/src/<identity>.partial-<nonce>/: the tar is staged as a file, sha256'd on the machine, extracted, and the
         extracted regular-file set listed back; the machine's archive sha256 must equal the launcher's and the file set must equal the
         archive's manifest.  The launcher streams it (`archive_manifest_git`, then `_archive_feed` through `ssh_stream`): its memory
         does not grow with the tree.  A short stream (a launcher killed mid-ship) makes the machine remove the partial itself;
      3. READY.json is written INTO the partial directory and the directory renamed into place (one rename, so a reader sees either
         nothing or a complete tree with its marker); the marker is read back and its identity checked;
      4. every READY tree that isn't a checkout (one the archive stream shipped, now or before, a legacy tree just adopted, or another
         launcher's stream ship that won the rename into place) is made one in place (`_add_git`) whenever the commit can reach the
         machine's bare repo, so later runs of the commit never find the shared tree without .git: a run already in it keeps every
         file where it was and gains .git whole by one rename.  Where git can't reach the machine (no git there, a push that failed,
         which this launch doesn't try again, `RESEARCH_SHIP=stream`) the tree stays without .git, after one line saying why, and
         `launch` refuses a command that needs git (`needs_git`).
    Any failure (transport rc != 0, the launcher's timeout, digest or manifest mismatch) removes the partial directory and raises
    SourceNotReady; `<identity>/` is never created by a failed ship.  The machine side (`launch_request`) enforces `require_ready_source`."""
    from . import launcher

    launcher.tree(git_dir)                   # refuses a trusted tree that is the shipped one, inside it or around it
    env = launcher.git_env()
    st = subprocess.run(launcher.git("status", "--porcelain", "--untracked-files=all"), cwd=git_dir, capture_output=True, text=True, env=env)
    if st.returncode != 0:
        raise Refused(f"{git_dir} is not a git checkout")
    if st.stdout.strip():
        raise Refused(f"{git_dir} has uncommitted changes; commit them (an unpushed commit is fine) or the snapshot would be mislabeled as HEAD")
    sha = subprocess.run(launcher.git("rev-parse", "HEAD"), cwd=git_dir, capture_output=True, text=True, check=True, env=env).stdout.strip()
    tree = subprocess.run(launcher.git("rev-parse", "HEAD^{tree}"), cwd=git_dir, capture_output=True, text=True, env=env).stdout.strip() or None
    dest = f"{root}/src/{sha}"
    state, doc = _probe_source(ssh, dest)
    push = not _stream_forced()
    if state == "ready" and not doc.get("checkout") and doc.get("identity") == sha and push:
        state, doc = _give_git(ssh, root, git_dir, sha, tree, dest, doc)
    if state == "ready":
        if doc.get("identity") != sha or doc.get("schema") != READY_SCHEMA:
            raise SourceNotReady(f"{dest}/{READY_FILE} names identity {doc.get('identity')!r}, not {sha}; inspect the machine before shipping over it")
        return sha, dest, doc

    def checked_out(have: dict[str, Any], push: bool, unpushed: str | None = None) -> tuple[str, str, dict[str, Any]]:
        """The tree just marked READY (ours, or another launcher's that won the rename into place), made a checkout when `push`;
        one left without .git because the commit never reached the machine says why (`unpushed`) under NO_CHECKOUT."""
        if have.get("checkout") or not push:
            return sha, dest, {**have, NO_CHECKOUT: unpushed} if unpushed and not have.get("checkout") else have
        state, have = _give_git(ssh, root, git_dir, sha, tree, dest, have)
        if state != "ready":
            raise SourceNotReady(f"{dest}'s tracked files are not {sha}'s ({', '.join(have.get('dirt', [])[:3])}): a run edited the "
                                 f"shared tree; relaunch, and the ship sets it aside and ships the commit afresh")
        return sha, dest, have

    man = archive_manifest_git(git_dir)
    if state == "dirty":
        if doc.get("identity") != sha or doc.get("schema") != READY_SCHEMA:
            raise SourceNotReady(f"{dest}/{READY_FILE} names identity {doc.get('identity')!r}, not {sha}; inspect the machine before shipping over it")
        _quarantine(ssh, root, dest, sha, f"a READY checkout whose tracked files an earlier run edited ({', '.join(doc['dirt'][:3])})")
    if state == "legacy":
        bad = _verify_legacy(ssh, dest, man)
        if not bad:
            doc = _ready_doc(sha, tree, man, "legacy-sha256-per-file")
            _write_ready(ssh, dest, doc)
            return checked_out(doc, push)
        _quarantine(ssh, root, dest, sha, f"an unverified tree that did not match the archive ({len(bad)} file(s): {'; '.join(bad[:3])})")
    unpushed = None
    if push:
        gpartial, why, push = _ship_git(ssh, root, git_dir, sha, tree, man, dest)
        if gpartial is not None:
            doc = {**_ready_doc(sha, tree, man, "git-push+tree+file-sha256"), "transport": "git", "checkout": True,
                   "pod_archive_sha256": man.get("pod_archive_sha256")}
            return checked_out(_mark_ready(ssh, gpartial, dest, sha, doc), push)
        print(f"research: git ship to {dest} not used ({why}); shipping the archive stream", file=sys.stderr)
        unpushed = why
    partial = f"{dest}.partial-{secrets.token_hex(4)}"
    q = shlex.quote(partial)
    # the archive is staged as a file and hashed AS RECEIVED; a digest that is not the launcher's exits 75 before anything is extracted
    # (GNU tar unpacks a truncated stream with a warning and rc 0 -- that is how the r20 half-tree came to be).  Until the file list is
    # printed the machine removes its own partial on any exit (a launcher killed mid-ship cannot); dead ships' partials go first.
    # `tar -m`: files get the extraction time, not the commit time `git archive` stamps.  Builds that share a target dir across
    # commits (Cargo's `/workspace/sp1-target`) judge freshness by mtime; with commit times an older commit shipped after a newer
    # build looks built, and runs the newer commit's binary.
    script = (_stale_partials_sweep(root) +
              f"trap 'rm -rf {q}' EXIT; trap 'exit 1' HUP INT TERM PIPE; set -e; mkdir -p {q}; cat > {q}/.archive.tar; "
              f"got=$({{ sha256sum {q}/.archive.tar 2>/dev/null || shasum -a 256 {q}/.archive.tar; }} | cut -d' ' -f1); echo \"$got\"; "
              f"[ \"$got\" = \"$1\" ] || exit {_RC_DIGEST}; "
              f"tar -xmf {q}/.archive.tar -C {q}; rm -f {q}/.archive.tar; trap - EXIT HUP INT TERM PIPE; cd {q} && find . -type f | LC_ALL=C sort")
    sent: dict[str, Any] = {}
    timeout = ship_timeout(man["size"])
    try:
        r = ssh_stream(_compressed(ssh), ["sh", "-c", script, "sh", man["archive_sha256"]], _archive_feed(git_dir, sent), timeout=timeout)
    except subprocess.TimeoutExpired:
        _rm_rf(ssh, partial)
        raise SourceNotReady(f"shipping the source snapshot to {dest} exceeded {timeout:.0f}s ({man['size']} bytes at >= {SHIP_MIN_BYTES_PER_S // 1024} KiB/s); "
                             f"the partial directory was removed, nothing is READY") from None
    lines = r.stdout.decode(errors="replace").splitlines()
    got_sha = lines[0].strip() if lines else ""
    if r.returncode == _RC_DIGEST or (r.returncode == 0 and got_sha != man["archive_sha256"]):
        _rm_rf(ssh, partial)
        why = "truncated transfer?"
        if sent.get("git_error") and not sent.get("cut"):
            why = f"git archive failed while shipping ({sent['git_error']})"
        elif sent.get("sha256") and sent["sha256"] != man["archive_sha256"] and sent.get("bytes") == man["size"]:
            why = f"git archive HEAD is not reproducible here (the second pass hashed {sent['sha256']})"
        raise SourceNotReady(f"source archive sha256 mismatch: the machine received {got_sha or '<nothing>'}, the launcher sent {man['archive_sha256']} "
                             f"({sent.get('bytes', 0)} of {man['size']} bytes written); {why} nothing was extracted, nothing is READY")
    if r.returncode != 0:
        _rm_rf(ssh, partial)
        raise SourceNotReady(f"shipping the source snapshot failed (rc {r.returncode}): {r.stderr.decode(errors='replace')[-400:]}; nothing is READY")
    got_files = {ln.strip().removeprefix("./") for ln in lines[1:] if ln.strip()}
    want_files = set(man["files"])
    if got_files != want_files:
        _rm_rf(ssh, partial)
        missing, extra = sorted(want_files - got_files), sorted(got_files - want_files)
        raise SourceNotReady(f"source tree manifest mismatch after extraction: {len(missing)} missing, {len(extra)} extra "
                             f"(e.g. {(missing or extra)[:3]}); nothing is READY")
    doc = {**_ready_doc(sha, tree, man, "archive-sha256+file-manifest"), "transport": "stream"}
    return checked_out(_mark_ready(ssh, partial, dest, sha, doc), push, unpushed)


def stage_request(ssh: list[str], root: str, run_id: str, request: dict[str, Any], sends: list[Path],
                  private: list[tuple[str, bytes]] | None = None) -> str:
    """Write request.json and any --send files under <root>/requests/<run-id>/, made here by one mkdir: RunIdTaken when it is there
    already, another launch's, whose request and keys stay as they are.  `private` files (the --custody-r2 key) are extracted under
    umask 077 and chmod 600: readable by the machine's user only."""
    stage_dir = f"{root}/requests/{run_id}"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        ti = tarfile.TarInfo("request.json")
        body = (json.dumps(request, indent=1) + "\n").encode()
        ti.size = len(body)
        tf.addfile(ti, io.BytesIO(body))
        for p in sends:
            if not p.is_file():
                raise Refused(f"--send {p}: not a file")
            tf.add(str(p), arcname=f"inputs/{p.name}")
        for name, data in private or []:
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode = len(data), 0o600
            tf.addfile(ti, io.BytesIO(data))
    q = shlex.quote(stage_dir)
    cmd = (f"mkdir -p {shlex.quote(f'{root}/requests')} && {{ mkdir {q} || {{ test -e {q} && exit {STAGE_TAKEN_RC}; exit 1; }}; }} && "
           f"tar -xf - -C {q}")
    if private:
        cmd = f"umask 077 && {cmd} && chmod 600 " + " ".join(shlex.quote(f"{stage_dir}/{n}") for n, _ in private)
    r = ssh_run(ssh, ["sh", "-c", cmd], stdin=buf.getvalue(), timeout=600)
    if r.returncode == STAGE_TAKEN_RC:
        raise RunIdTaken(f"run id {run_id} is another launch's on the machine ({stage_dir} is staged already), so nothing was staged "
                         "or started; launch again: a launch without --id picks a new id")
    if r.returncode != 0:
        raise Refused(f"staging the request failed: {r.stderr.decode(errors='replace')[-400:]}")
    return f"{stage_dir}/request.json"


# ---- the machine side: claim + detached start (runs under the shipped tool) -----------------------------------------------------------

def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _read_json(p: Path) -> dict[str, Any] | None:
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text())
        return d if isinstance(d, dict) else None
    except (OSError, ValueError) as e:
        print(f"research: {p} unread, read as none ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
        return None


def _json_line(line: str) -> dict[str, Any]:
    try:
        d = json.loads(line)
    except ValueError:
        return {}
    return d if isinstance(d, dict) else {}


def _holder_live(runs_root: Path, holder: str) -> bool:
    d = runs_root / holder
    st = _read_json(d / "status.json")
    if st and st.get("state") in TERMINAL:
        return False
    launch = _read_json(d / "launch.json") or {}
    if st is None and not _pid_alive(launch.get("runner_pid")):
        return False
    if st and st.get("state") not in TERMINAL and not _pid_alive(st.get("pid")) and not _pid_alive(launch.get("runner_pid")):
        return False
    return True


def take_exclusive(runs_root: Path, run_id: str) -> None:
    lock = runs_root / ".exclusive.lock"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            holder = lock.read_text().strip() if lock.exists() else ""
            if holder and holder != run_id and _holder_live(runs_root, holder):
                raise Refused(f"machine is exclusively held by run {holder} (still live); not starting {run_id}")
            try:
                lock.unlink()          # stale: terminal or vanished holder
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w") as f:
            f.write(run_id + "\n")
        return
    raise Refused("could not take the exclusive lock (contended twice)")


def exclusive_holder(runs_root: Path) -> str | None:
    """The run named in a LIVE exclusive lock, else None (a stale lock is removed)."""
    lock = runs_root / ".exclusive.lock"
    try:
        holder = lock.read_text().strip()
    except FileNotFoundError:
        return None
    if holder and _holder_live(runs_root, holder):
        return holder
    try:
        lock.unlink()
    except FileNotFoundError:
        pass
    return None


def release_exclusive(runs_root: Path, run_id: str) -> None:
    lock = runs_root / ".exclusive.lock"
    try:
        if lock.read_text().strip() == run_id:
            lock.unlink()
    except FileNotFoundError:
        pass


def active_runs(runs_root: Path, exclude: str | None = None) -> list[str]:
    out = []
    if not runs_root.is_dir():
        return out
    for d in runs_root.iterdir():
        if not d.is_dir() or d.name.startswith(".") or d.name == exclude:
            continue
        st = _read_json(d / "status.json")
        launch = _read_json(d / "launch.json") or {}
        if st is None:
            if launch.get("runner_pid") and _pid_alive(launch["runner_pid"]) and not (d / "refused.json").exists():
                out.append(d.name)
        elif st.get("state") not in TERMINAL:
            out.append(d.name)
    return out


def _environ_of(path: str) -> dict[str, str]:
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return {}
    out = {}
    for item in raw.split(b"\0"):
        k, sep, v = item.partition(b"=")
        if sep:
            out[k.decode(errors="replace")] = v.decode(errors="replace")
    return out


def _guard_pid(gdir: Path) -> int | None:
    """The pid in <root>/guard/guard.pid when it is a live guard daemon (not a recycled pid), else None."""
    if not (gdir / "guard.pid").exists():
        return None
    try:
        pid = int((gdir / "guard.pid").read_text().strip())
    except (OSError, ValueError) as e:
        print(f"research: {gdir / 'guard.pid'} unread, so no guard daemon is known ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
        return None
    if not _pid_alive(pid):
        return None
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        cmd = subprocess.run(["ps", "-o", "args=", "-p", str(pid)], capture_output=True, text=True).stdout
    return pid if "pod_guard.sh daemon" in cmd else None


def ensure_guard(root: Path, idle_min: float, *, pod_id: str | None = None, environ: str | None = None) -> dict[str, Any]:
    """One guard daemon per pod (pods/sh/pod_guard.sh `daemon`: terminates the pod after idle_min idle minutes once every run dir is
    fetched).  Installed only with a pod-scoped key, RunPod's RUNPOD_API_KEY in the container's first process; nothing is copied to the
    pod for it.  Without that key, or when this machine is not the pod the launcher resolved, nothing is started and `reason` says why."""
    environ = environ or GUARD_ENVIRON
    penv = _environ_of(environ)
    me = penv.get("RUNPOD_POD_ID")
    if not me:
        return {"installed": False, "reason": f"not a RunPod pod (no RUNPOD_POD_ID in {environ}): no guard"}
    if pod_id and me != pod_id:
        return {"installed": False, "reason": f"this machine is pod {me}, the request names pod {pod_id}: no guard"}
    if not penv.get("RUNPOD_API_KEY"):
        return {"installed": False, "reason": f"pod {me} has no pod-scoped RUNPOD_API_KEY in {environ}: guard NOT installed, the pod will "
                                              "not terminate itself (the account key is never copied to a pod)"}
    gdir = root / "guard"
    gdir.mkdir(parents=True, exist_ok=True)
    base = {"pod_id": me, "idle_min": idle_min, "state": str(gdir / "state.json"), "log": str(gdir / "guard.log")}
    pid = _guard_pid(gdir)
    if pid:
        return {"installed": True, "started": False, "pid": pid, **base}
    from .pods import workproc

    env = {k: v for k, v in os.environ.items() if k != "RUNPOD_API_KEY"}     # the daemon reads the key from `environ` when it terminates
    env.update(workproc.guard_env(), GUARD_TERMINAL=" ".join(TERMINAL), GUARD_ENVIRON=environ)
    with open(gdir / "daemon.log", "ab") as log:
        proc = subprocess.Popen(["bash", str(GUARD_SCRIPT), "daemon", str(root), f"{idle_min:g}"], cwd=str(gdir), env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(100):                       # the daemon claims the pidfile within a moment, or exits because another guard holds it
        pid = _guard_pid(gdir)
        if pid or proc.poll() is not None:
            break
        time.sleep(0.05)
    pid = pid or _guard_pid(gdir)
    if not pid:
        return {"installed": False, "reason": f"the guard daemon did not start (exit {proc.poll()}; see {gdir / 'daemon.log'})", **base}
    return {"installed": True, "started": pid == proc.pid, "pid": pid, **base}


def tool_preflight(harness_args: list[str], tree: Path | str | None, asked: str | None = None) -> list[str] | None:
    """The preflight to run on `tree` before the run: the one `--preflight TOOL` (`asked`) names, else the one the run's `--tool`
    declares (`Tool.preflight`), else None (no --tool, no tree, or a --tool the tree does not declare or that names none).
    PreflightFailed when a declaration is there but cannot be read (it may name a preflight), or when `asked` has none to run."""
    spec = asked or flag_value(harness_args, "--tool")
    flag = "--preflight" if asked else "--tool"
    if not spec or tree is None:
        if asked:
            raise PreflightFailed(f"--preflight {asked}: the run ships no tree to run it from; nothing started")
        return None
    from .store import tools_registry

    if tools_registry.locate(spec, Path(tree)) is None:
        if asked:
            raise PreflightFailed(f"--preflight {asked}: {tree} does not declare that tool; nothing started")
        return None
    try:
        decl = tools_registry.from_tree(spec, Path(tree))
    except Exception as e:  # noqa: BLE001
        raise PreflightFailed(f"{flag} {spec}: its declaration in {tree} cannot be read ({type(e).__name__}: {e}), so its preflight is "
                              f"unknown; nothing started") from None
    argv = list(getattr(decl, "preflight", None) or [])
    if not argv and asked:
        raise PreflightFailed(f"--preflight {asked}: its declaration in {tree} names no preflight; nothing started")
    return argv or None


def _tail(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip()][-PREFLIGHT_TAIL:]


def run_preflight(argv: list[str], tree: Path | str, env: dict[str, str]) -> dict[str, Any]:
    """Run a `Tool.preflight` (a Python script in `tree`, and its args) by this interpreter, in `tree`; its report when it exits 0,
    else PreflightFailed naming its stderr (its stdout when stderr is empty)."""
    cmd = [sys.executable, *argv]
    t0 = time.monotonic()
    try:
        r = subprocess.run(cmd, cwd=str(tree), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=PREFLIGHT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise PreflightFailed(f"preflight {shlex.join(argv)} did not finish in {PREFLIGHT_TIMEOUT_S} s; nothing started",
                              {"argv": argv, "rc": None, "seconds": PREFLIGHT_TIMEOUT_S}) from None
    rep = {"argv": argv, "rc": r.returncode, "seconds": round(time.monotonic() - t0, 1), "stdout": _tail(r.stdout), "stderr": _tail(r.stderr)}
    if r.returncode:
        why = "; ".join(rep["stderr"] or rep["stdout"][-5:]) or "no output"
        raise PreflightFailed(f"the machine failed the preflight {shlex.join(argv)} (exit {r.returncode}): {why}", rep)
    return rep


def launch_request(request_path: Path) -> dict[str, Any]:
    """Claim the run directory and start the detached runner (idempotent per run id); with the request's `guard`, make sure the pod's
    guard daemon runs (ensure_guard; its answer is the result's `guard`, and a guard that cannot start never fails the launch)."""
    request_path = Path(request_path).resolve()        # the runner finds the ack FIFO from this path, whatever its cwd
    with open(request_path.parent / LAUNCH_LOCK, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        out = _launch_request(request_path)
    try:
        req = json.loads(request_path.read_text())
        g = req.get("guard")
    except (OSError, ValueError):
        req, g = {}, None
    if req.get("lease_extend_s") and out.get("started"):
        from .pods import lease

        try:
            out["lease"] = lease.machine_extend(float(req["lease_extend_s"]), f"run-{req.get('run_id')}")
        except Exception as e:  # noqa: BLE001  (the run is started; the answer says the lease could not be touched)
            out["lease"] = {"leased": None, "error": f"{type(e).__name__}: {e}"}
    if g:
        try:
            out["guard"] = ensure_guard(Path(req["runs_root"]).parent, float(g.get("idle_min") or GUARD_IDLE_MIN_DEFAULT),
                                        pod_id=(req.get("remote") or {}).get("pod_id"))
        except Exception as e:  # noqa: BLE001
            out["guard"] = {"installed": False, "reason": f"guard failed to start: {type(e).__name__}: {e}"}
    return out


def _launch_request(request_path: Path) -> dict[str, Any]:
    req = json.loads(request_path.read_text())
    if req.get("schema") != REQUEST_SCHEMA:
        raise Refused(f"unknown request schema {req.get('schema')!r}")
    run_id = req["run_id"]
    runs_root = Path(req["runs_root"])
    runs_root.mkdir(parents=True, exist_ok=True)
    run_dir = runs_root / run_id
    try:
        run_dir.mkdir(exist_ok=False)              # the claim
    except FileExistsError:
        launch = _read_json(run_dir / "launch.json") or {}
        st = _read_json(run_dir / "status.json") or {}
        refused = _read_json(run_dir / "refused.json")
        return {"claimed": False, "run_id": run_id, "run_dir": str(run_dir), "existing": True, "state": st.get("state"),
                "runner_pid": launch.get("runner_pid"), "refused": (refused or {}).get("reason"), "fault": (refused or {}).get("fault"),
                "this_request": (request_path.parent / CLAIM_MARK).is_file()}
    (request_path.parent / CLAIM_MARK).write_text(f"{run_id}\n")
    concurrent = active_runs(runs_root, exclude=run_id)
    src_dir = None
    mem_rec: dict[str, Any] | None = None
    preflight: dict[str, Any] | None = None
    remote = dict(req.get("remote") or {})
    remote["request"] = str(request_path)
    try:
        if (marker := Path(os.environ.get("RUNS_VIA_SLOT_FILE") or RUNS_VIA_SLOT_FILE)).exists():
            slot_only = node_slot_only()
            if not slot_only.through_slot(req["command"]):
                raise Refused(slot_only.refusal(marker))
        if (marker := Path(os.environ.get("AUDITOR_FILE") or AUDITOR_FILE)).exists():
            rule = node_slot_only()
            if not hasattr(rule, "auditor_allows"):
                from .pods.nebius import slot_only as rule
            if not rule.auditor_allows(req["command"], marker):
                raise Refused(rule.auditor_refusal(marker))
        if why := node_tool_rules().refusal(Path(__file__).resolve().parent):
            raise Refused(why)
        if remote.get("source_sha"):              # a shipped tree executes only from a directory verified READY for the requested identity
            src_dir = remote.get("source_dir") or str(runs_root.parent / "src" / str(remote["source_sha"]))
            require_ready_source(src_dir, str(remote["source_sha"]))
        env = _runner_env(req, runs_root, src_dir, remote)
        if req.get("custody") and not (request_path.parent / CUSTODY_DIR / "cred.json").is_file():
            raise Refused(f"--custody-r2: no staged key under {request_path.parent / CUSTODY_DIR}; the run could not publish its custody")
        if req.get("store_read"):
            from .store import custody as CU

            try:
                env.update(CU.reader_env(request_path.parent / STORE_READ_DIR))
            except (OSError, ValueError, KeyError):
                raise Refused(f"--store-read: no staged key under {request_path.parent / STORE_READ_DIR}") from None
        if req.get("job_user"):
            from . import jobuser

            try:
                jobuser.check_user(req["job_user"])
                jobuser.check_run_dir(run_dir, run_id)
                if req.get("job_namespaces"):
                    remote["job_namespaces"] = list(jobuser.check_namespaces(req["job_namespaces"]))
            except jobuser.Refused as e:
                raise Refused(str(e)) from None
            remote["job_user"] = req["job_user"]
        holder = exclusive_holder(runs_root)
        if holder and holder != run_id:
            raise Refused(f"machine is exclusively held by run {holder} (still live); not starting {run_id}")
        if pf_argv := tool_preflight(req.get("harness_args") or [], src_dir, req.get("preflight_tool")):
            pf_env = {**env, "RESEARCH_PREFLIGHT_INPUTS": str(request_path.parent / "inputs")}
            if req.get("custody"):
                pf_env["RESEARCH_PREFLIGHT_CUSTODY"] = str(request_path.parent / CUSTODY_DIR)
            remote["preflight"] = preflight = run_preflight(pf_argv, src_dir, pf_env)
        if req.get("mem_gb"):
            from . import mem as M

            mem_rec = M.admit(float(req["mem_gb"]), ramlock_dir=Path(req.get("ramlock_dir") or M.RAMLOCK_DIR), run_id=run_id, run_dir=run_dir,
                              wait_s=float(req.get("mem_wait_s") or 0), note=f"research run {run_id}: {shlex.join(req['command'])}")
        if req.get("exclusive"):
            take_exclusive(runs_root, run_id)
            if concurrent:
                release_exclusive(runs_root, run_id)
                raise Refused(f"--exclusive: other run(s) are live on this machine: {', '.join(concurrent)}; not starting {run_id}")
        ack = request_path.parent / LAUNCH_ACK
        try:
            log = open(run_dir / "launcher.log", "ab")
            ack.unlink(missing_ok=True)
            os.mkfifo(ack, 0o600)
            ack_fd = os.open(ack, os.O_RDONLY | os.O_NONBLOCK)      # before the runner starts, so its non-blocking open finds a reader
        except OSError as e:
            raise CannotStart(f"could not prepare the launch ({type(e).__name__}: {e}); not starting {run_id}") from None
    except Refused as e:
        _release_launch(req, request_path, mem_rec)
        pf = {"preflight": e.report} if isinstance(e, PreflightFailed) and e.report else {}
        write_json_atomic(run_dir / "refused.json", {"run_id": run_id, "reason": str(e), "fault": type(e).__name__, "at_utc": utc_now_ms(), **pf})
        return {"claimed": True, "run_id": run_id, "run_dir": str(run_dir), "started": False, "refused": str(e), "fault": type(e).__name__, **pf}
    staged_inputs = request_path.parent / "inputs"
    if staged_inputs.is_dir():
        os.replace(staged_inputs, run_dir / "inputs")
    cost = dict(req.get("cost") or {})
    cost["shared"] = bool(concurrent)
    cost["concurrent_runs_at_launch"] = concurrent
    if mem_rec:
        remote["mem"] = mem_rec
        env["RESEARCH_MEM_RESERVATION"] = mem_rec["reservation"]      # the runner removes it at exit and does not pass it on
        env["RESEARCH_RUN_MEM_GB"] = f"{float(req['mem_gb']):g}"       # the workload's: a reservation is no cgroup limit
    cpus = direct_cpus()
    if cpus:
        remote["cpus"] = f"{format_cpus(cpus)}: {os.environ.get('DIRECT_CPUS_FILE') or DIRECT_CPUS_FILE} (a command may pin itself elsewhere)"
    argv = [req.get("python") or sys.executable, "-m", "research", "run", "--runs-dir", str(runs_root), "--id", run_id, "--claimed",
            "--cost-json", json.dumps(cost), "--remote-json", json.dumps(remote)]
    if req.get("exclusive"):
        argv += ["--exclusive-lock", str(runs_root / ".exclusive.lock")]
    if req.get("custody"):
        argv += ["--custody-dir", str(request_path.parent / CUSTODY_DIR)]
    if req.get("store_read"):
        argv += ["--store-read-dir", str(request_path.parent / STORE_READ_DIR)]
    if req.get("job_user"):
        argv += ["--job-user", req["job_user"]]
        if remote.get("job_namespaces"):
            argv += ["--job-namespaces", ",".join(remote["job_namespaces"])]
    argv += [*(req.get("harness_args") or []), "--", *(req.get(QUEUE_WORKLOAD_WRAP) or []), *gpu_lease_wrap(req), *req["command"]]
    if req.get(QUEUE_WRAP):                        # --queue: the runner, custody included, runs inside the job's CPU allocation
        argv = [*req[QUEUE_WRAP], *argv]
        if cores := (req.get("queue") or {}).get("cores"):   # held here until whole cores of the share are its own (research.cores)
            argv = [req.get("python") or sys.executable, "-m", "research", "cpu-hold", "--cpus", str(cores["n"]), "--from",
                    cores["cpus"], "--wrap", str(len(req[QUEUE_WRAP])), "--who", run_id,
                    *(["--rank", str(cores["rank"])] if cores.get("rank") else []), "--ack",
                    str(request_path.parent / LAUNCH_ACK), "--", *argv]
    if (req.get("queue") or {}).get("disk_gb"):    # held here, ahead of the allocation, while the disk would pass 80% (research.disk)
        argv = [req.get("python") or sys.executable, "-m", "research", "disk-hold", "--gb", str(req["queue"]["disk_gb"]),
                "--path", str(runs_root), "--ack", str(request_path.parent / LAUNCH_ACK), "--", *argv]
    started = {"claimed": True, "run_id": run_id, "run_dir": str(run_dir), "started": True, **({"preflight": preflight} if preflight else {}),
               **({"gpus": remote["gpus"]} if remote.get("gpus") else {})}
    try:
        try:
            proc = subprocess.Popen(argv, cwd=req.get("cwd") or None, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True, preexec_fn=(lambda: os.sched_setaffinity(0, cpus)) if cpus else None)
        except OSError as e:
            _release_launch(req, request_path, mem_rec)
            reason = f"{NOT_STARTED}: {type(e).__name__}: {e}"
            fault = (RunnerFailed if e.errno == errno.E2BIG else CannotStart).__name__      # every other failure to start is the machine's
            write_json_atomic(run_dir / "refused.json", {"run_id": run_id, "reason": reason, "fault": fault, "at_utc": utc_now_ms()})
            return {"claimed": True, "run_id": run_id, "run_dir": str(run_dir), "started": False, "refused": reason, "fault": fault}
        started["runner_pid"] = proc.pid
        try:
            if mem_rec:
                M.set_pid(mem_rec["reservation"], proc.pid)
            hidden = {**address_names(req.get("env") or {}, None, req["command"]), **(req.get(HIDDEN_ADDRESSES) or {})}
            write_json_atomic(run_dir / "launch.json", hide_addresses({"run_id": run_id, "claimed_utc": utc_now_ms(), "runner_pid": proc.pid,
                                                                       "argv": argv, "cwd": req.get("cwd"), "request": str(request_path),
                                                                       "env": env_record(req.get("env") or {}),
                                                                       "hostname": os.uname().nodename}, hidden))
            first = await_first_record(proc, ack_fd)
        except Exception as e:  # noqa: BLE001  (the runner is started: an error here leaves its launch unconfirmed, never refused)
            return {**started, "first_record": None, "unconfirmed": f"{type(e).__name__}: {e}"}
    finally:
        log.close()
        os.close(ack_fd)
        ack.unlink(missing_ok=True)
    if first is None:
        return _runner_failed(req, request_path, run_dir, proc, mem_rec, started)
    return {**started, "first_record": first}


def ack_launch(path: Path | str, what: str) -> None:
    """Tell the launch-request waiting on the FIFO `path` that `what` (the run's first record, `disk-hold` or `cpu-hold`) is in place.  Never
    blocks: no FIFO there, or nobody reading it any more (ENXIO), means nobody waits on this launch."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
    except OSError as e:
        if e.errno not in (errno.ENOENT, errno.ENXIO):
            print(f"research: could not acknowledge the launch on {path}: {type(e).__name__}: {e}", file=sys.stderr)
        return
    try:
        if stat.S_ISFIFO(os.fstat(fd).st_mode):
            os.write(fd, what.encode() + b"\n")
    except OSError:
        pass
    finally:
        os.close(fd)


def await_first_record(proc: subprocess.Popen, ack_fd: int) -> str | None:
    """What the runner named on the ack FIFO (`ack_launch`), or None once `proc` (the runner, or the wrapper it runs under) exited
    without a word.  Waits on those two events (the FIFO and a pidfd of `proc`), never on a clock: a run that is up acknowledges
    in the time its runner takes to parse its arguments and write job.json, then detaches."""
    try:
        pid_fd = os.pidfd_open(proc.pid)
    except OSError:                        # no pidfd (kernel < 5.3, or a seccomp profile without it): a pipe closed at the exit
        pid_fd, w = os.pipe()
        threading.Thread(target=lambda: (proc.wait(), os.close(w)), daemon=True, name=f"exit-{proc.pid}").start()
    watch = [ack_fd, pid_fd]
    try:
        while True:
            ready, _, _ = select.select(watch, [], [])
            try:
                got = os.read(ack_fd, 256)
            except BlockingIOError:
                got = None
            if got:
                return got.decode(errors="replace").split()[0]
            if pid_fd in ready:
                proc.wait()
                return None
            if got == b"":                 # a writer opened and closed it without a word: only the exit is left to wait on
                watch = [pid_fd]
    finally:
        os.close(pid_fd)


def _release_launch(req: dict[str, Any], request_path: Path, mem_rec: dict[str, Any] | None) -> None:
    """What a launch took and a runner would release at its exit: the memory reservation, the exclusive lock, the custody key (nothing
    will publish: the key goes now, not at its expiry), and the sent URLs no run will take out of the staged inputs/.  Each release is
    idempotent and touches only this run's."""
    if mem_rec:
        from .mem import release

        release(mem_rec["reservation"], req["run_id"])
    if req.get("exclusive"):
        release_exclusive(Path(req["runs_root"]), req["run_id"])
    if req.get("custody"):
        (request_path.parent / CUSTODY_DIR / "cred.json").unlink(missing_ok=True)
    from .store.custody import drop_credentials

    drop_credentials(request_path.parent)


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _runner_failed(req: dict[str, Any], request_path: Path, run_dir: Path, proc: subprocess.Popen, mem_rec: dict[str, Any] | None,
                   started: dict[str, Any]) -> dict[str, Any]:
    """The answer for a runner that exited before its first record: its own refusal when it wrote one (ResearchVersionMismatch), else
    RunnerFailed with its exit code and launcher.log's tail, recorded in refused.json, and what the launch took goes now.  Unless the
    run may be live: job.json is there (its ack went astray) or the process went but its session's group lives on (a wrap that forked
    the runner off), which answers started and `unconfirmed` and releases nothing."""
    run_id = req["run_id"]
    if (run_dir / FIRST_RECORD).exists():
        return {**started, "first_record": None, "rc": proc.returncode,
                "unconfirmed": f"no ack arrived, but the runner wrote {FIRST_RECORD} (exit {proc.returncode})"}
    if _group_alive(proc.pid):                  # start_new_session: the session's process group is the runner's pid
        return {**started, "first_record": None, "rc": proc.returncode,
                "unconfirmed": f"pid {proc.pid} exited {proc.returncode} before {FIRST_RECORD}, but its process group lives on"}
    if own := _read_json(run_dir / "refused.json"):
        reason, fault = str(own.get("reason")), str(own.get("fault") or "Refused")
    else:
        try:
            tail = _tail((run_dir / "launcher.log").read_text(errors="replace")) if (run_dir / "launcher.log").exists() else []
        except OSError as e:
            print(f"research: {run_dir / 'launcher.log'} unread ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
            tail = []
        reason = (f"the runner exited {proc.returncode} before writing {FIRST_RECORD}: "
                  + ("; ".join(tail[-RUNNER_FAILED_LINES:]) or "nothing in launcher.log"))
        fault = RunnerFailed.__name__
        write_json_atomic(run_dir / "refused.json", {"run_id": run_id, "reason": reason, "fault": fault, "rc": proc.returncode,
                                                     "log_tail": tail, "at_utc": utc_now_ms()})
    _release_launch(req, request_path, mem_rec)
    return {"claimed": True, "run_id": run_id, "run_dir": str(run_dir), "started": False, "refused": reason, "fault": fault,
            "runner_pid": proc.pid, "rc": proc.returncode}


def _research_bin(tool: str, runs_root: Path) -> Path:
    """<root>/cache/bin/<snapshot>/, holding a `research` that runs the run's shipped tool (`python -m research` with it on
    PYTHONPATH), so a workload's `research data put` is the launcher's research and not whatever the machine's PATH has."""
    d = runs_root.parent / "cache" / "bin" / Path(tool).name
    text = f'#!/bin/sh\nPYTHONPATH={shlex.quote(tool)}${{PYTHONPATH:+:$PYTHONPATH}} exec {shlex.quote(sys.executable)} -m research "$@"\n'
    shim = d / "research"
    try:
        if shim.read_text() == text:
            return d
    except OSError:
        pass
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".research.{os.getpid()}"
    tmp.write_text(text)
    tmp.chmod(0o755)
    os.replace(tmp, shim)
    return d


def _runner_env(req: dict[str, Any], runs_root: Path, src_dir: str | None, remote: dict[str, Any]) -> dict[str, str]:
    """The runner's environment, which a preflight also runs in: the workload's --env, and with a shipped tree its PYTHONPATH behind
    the tool snapshot (recorded in `remote`)."""
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (req.get("env") or {}).items()})
    if remote.get("source_sha"):
        # a tree the archive stream shipped has no .git: the workload's source-identity precheck reads the tree's sha from
        # here (research.result.ENV_SOURCE_SHA) when neither --sha nor EXPORT.json names it
        env["RESEARCH_SOURCE_SHA"] = str(remote["source_sha"])
        env.setdefault("PYTHONPYCACHEPREFIX", str(runs_root.parent / "cache" / "pycache"))   # imports from the shared tree do not write into it
        from .pythonpath import import_roots_dir, pythonpath

        derived = import_roots_dir(src_dir)                 # the tree's own workspace declaration, not a hand list (pythonpath.py)
        env["PYTHONPATH"] = pythonpath(src_dir, derived, extra=env.get("PYTHONPATH"), shim_base=runs_root.parent / "cache" / "pyshim")
        remote["pythonpath"] = [p for p in env["PYTHONPATH"].split(":") if p]
        remote["pythonpath_derived"] = {"roots": derived["roots"], "missing": derived["missing"], "source": derived["source"],
                                        **({"shim": derived["shim"]} if derived["shim"] else {})}
    path = [p for p in (env.get("PATH") or os.defpath).split(os.pathsep) if p]
    if req.get("tool"):
        env["PYTHONPATH"] = req["tool"] + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["RESEARCH_TOOL_SNAPSHOT"] = Path(req["tool"]).name
        path.insert(0, str(_research_bin(req["tool"], runs_root)))
    if (elan := Path.home() / ".elan" / "bin").is_dir() and str(elan) not in path:
        path.append(str(elan))                    # `lake` for a Lean job: vy-nebius-2 has it only there (rc 127, r20261019-072345-9757)
    env["PATH"] = os.pathsep.join(path)
    gpus = req.get("gpus")
    if _kueue_owns_every_gpu():
        # a direct run must not open CUDA beside the queue's pods, whatever its --env says: GPU work goes through Kueue
        if gpus and not req.get(QUEUE_WRAP):
            raise Refused(f"--gpus {gpus}: every GPU here is Kueue's ({DIRECT_GPUS_FILE}); GPU work goes through `research run --queue --gpus N`")
        env["CUDA_VISIBLE_DEVICES"] = ""
        remote["gpus"] = f"none: {DIRECT_GPUS_FILE} says every GPU is Kueue's (CUDA_VISIBLE_DEVICES='')"
    elif _lease_owns_every_gpu() and not req.get(QUEUE_WRAP):
        # whatever its --env says: a job that opened CUDA outside the lease takes GPUs the lease then hands to others
        env["CUDA_VISIBLE_DEVICES"] = ""
        lease = " ".join(gpu_lease_wrap(req)[:-3])
        remote["gpus"] = (f"{gpus} through `{lease}` (CUDA_VISIBLE_DEVICES names them)" if gpus else
                          f"none: gpu-lease hands out every GPU here ({GPU_LEASE_HOST_FILE}), so CUDA_VISIBLE_DEVICES=''; declare "
                          f"--gpus N to wait for N of them, or call gpu-lease in the workload")
    elif gpus and not req.get(QUEUE_WRAP):
        raise Refused(f"--gpus {gpus}: this machine's GPUs aren't handed out by gpu-lease (no {GPU_LEASE_HOST_FILE}); drop --gpus")
    return env


def gpu_lease_wrap(req: dict[str, Any]) -> list[str]:
    """The workload's prefix for a direct run's `--gpus N` on a gpu-lease machine (`_runner_env` refused it anywhere else): it waits
    first come first served for N GPUs, capped at the run's --mem-gb (uncapped without one, as a run is without --gpus), of
    exactly the cards `--card` names (gpu-lease's --on) and timed under `--timed`."""
    gpus = req.get("gpus")
    if not gpus or req.get(QUEUE_WRAP):
        return []
    on = ["--on", ",".join(map(str, req["cards"]))] if req.get("cards") else []
    return ["gpu-lease", str(int(gpus)), "--wait", *on, *(["--timed"] if req.get("timed") else []), "--mem-gb",
            str(int(req.get("mem_gb") or 0)), "--"]


def direct_cpus() -> set[int]:
    """The CPUs a direct run starts on, from DIRECT_CPUS_FILE (tests: $DIRECT_CPUS_FILE), intersected with this process's own; empty
    when the file is absent or names none of them."""
    path = Path(os.environ.get("DIRECT_CPUS_FILE") or DIRECT_CPUS_FILE)
    if not path.exists():
        return set()
    try:
        text = path.read_text()
    except OSError as e:
        print(f"research: {path} unread, so a direct run names no CPUs ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
        return set()
    want: set[int] = set()
    for part in text.replace("\n", ",").split(","):
        lo, _, hi = part.strip().partition("-")
        if lo.isdigit() and (not hi or hi.isdigit()):
            want |= set(range(int(lo), int(hi or lo) + 1))
    return want & os.sched_getaffinity(0)


def format_cpus(cpus: set[int]) -> str:
    """`0-31,64-95` for a CPU set."""
    out, run = [], []
    for c in sorted(cpus):
        if run and c != run[-1] + 1:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
            run = []
        run.append(c)
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(out)


def _kueue_owns_every_gpu() -> bool:
    try:   # GPU_LEASE_ALLOWED_FILE: the same override gpu-lease reads (tests point it away from the host's file)
        return Path(os.environ.get("GPU_LEASE_ALLOWED_FILE") or DIRECT_GPUS_FILE).read_text().strip() == "none"
    except OSError:
        return False


def _lease_owns_every_gpu() -> bool:
    return Path(os.environ.get("GPU_LEASE_HOST_FILE") or GPU_LEASE_HOST_FILE).exists()


# ---- the control side --------------------------------------------------------------------------------------------------------------------

def flag_value(args: list[str], flag: str) -> str | None:
    """The value of `flag X` / `flag=X` in an argv list (last one wins), else None."""
    val = None
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            val = args[i + 1]
        elif a.startswith(flag + "="):
            val = a.split("=", 1)[1]
    return val


def set_flag(args: list[str], flag: str, value: str) -> list[str]:
    """`args` with every `flag X` / `flag=X` replaced by one `flag value` at the end (the keeper refuses a SET_ONCE flag given twice)."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a == flag:
            skip = True
        elif not a.startswith(flag + "="):
            out.append(a)
    return [*out, flag, value]


def shipped_identity(sha: str, ready: dict[str, Any]) -> dict[str, Any]:
    """The source identity of a shipped tree: `ship_source` ships `git archive` of a clean commit, so it is that commit, clean, whatever
    the checkout it came from held before or since (a read of the checkout before shipping can name a parent a commit then replaced)."""
    return {"commit": sha, "tree": ready.get("tree"), "dirty": False, "dirty_digest": None}


def lease_extend_s(harness_args: list[str]) -> float | None:
    """How far the machine's lease must reach for this run: its --timeout plus the runner's publish and custody push
    (research.pods.lease.RUN_MARGIN_S); None without a --timeout."""
    from .pods.lease import RUN_MARGIN_S

    t = timeout_seconds(flag_value(harness_args, "--timeout"))
    return t + RUN_MARGIN_S if t and t > 0 else None


def timeout_seconds(text: str | None) -> float | None:
    """A --timeout (`1.5`, `900`, `40m`, `6h`, `7d`: seconds or credentials.parse_ttl's grammar) in seconds; None when absent.
    ValueError when malformed."""
    from .store.credentials import parse_ttl

    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return float(parse_ttl(text))


def lease_line(lz: dict[str, Any] | None, asked: float | None, machine: str) -> str:
    """The launcher's one line on the machine's lease after a launch."""
    if asked is None:
        return (f"{machine}'s lease was not extended: the run has no --timeout, so a pod lease (if any) may end it; "
                f"`research pods extend {machine} --hours H` extends it by hand")
    if lz is None:
        return f"{machine} answered without a lease report (its research package predates leases): the lease, if any, was not extended"
    if lz.get("leased") is False:
        return f"{machine} has no lease ({lz.get('reason')}): nothing ends it but its guards"
    if lz.get("extended"):
        return f"{machine}'s lease now ends no sooner than {lz.get('expires_utc')} (the run's --timeout plus its publish margin)"
    return f"{machine}'s lease could NOT be extended ({lz.get('error')}): it may end the run; `research pods extend {machine} --hours H`"


def workload_cwd(harness_args: list[str], tool_pkg: Path | None) -> str:
    """What the machine will use as the workload's cwd, for remote.json: the `--cwd` asked for, else the run dir -- unless the package
    that runs on the machine (the shipped tree's, `tool_pkg`) predates WORKLOAD_CWD_DEFAULT and so still runs in the shared tree."""
    asked = flag_value(harness_args, "--cwd")
    if asked is not None and clone.sub(asked) is not None:
        return f"--cwd {asked} (the run's own clone of the shipped tree, <root>/scratch/<run-id>/tree, removed when the workload exits)"
    if asked is not None:
        return f"--cwd {asked}"
    if tool_pkg is not None:
        try:
            knows = "WORKLOAD_CWD_DEFAULT" in (Path(tool_pkg) / "remote.py").read_text()
        except OSError as e:
            print(f"research: the tool's remote.py unread, so it counts as not knowing --cwd ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
            knows = False
        if not knows:
            return "source (the shipped tree's research package predates the per-run workload cwd: it runs in <root>/src/<sha>/)"
    return WORKLOAD_CWD_DEFAULT

def launch(*, run_id: str, local_dir: Path, machine_name: str, project: str, command: list[str], harness_args: list[str],
           source: Path | None, sends: list[Path], cwd: str | None, env: dict[str, str], exclusive: bool,
           mem_gb: float | None = None, mem_wait_s: float = 0.0, custody_ttl: str | None = None,
           preflight_tool: str | None = None, queue: dict[str, Any] | None = None, job_user: str | None = None,
           gpus: int | None = None, cards: list[int] | None = None, timed: bool = False, store_read: bool = False,
           job_namespaces: tuple[str, ...] = (),
           auto: dict[str, Any] | None = None, mem_limit: dict[str, Any] | None = None, taken: bool = False) -> dict[str, Any]:
    """`taken`: `local_dir` is this run's, made empty for it (runs.take_run_dir); otherwise it must not exist yet.
    `custody_ttl` (--custody-r2): mint a delete-free key for that long and stage it for the machine's runner (store.custody).
    `mem_limit` (--mem-limit-gb): the memory limit the launch states, `{"gb", "by"}`, which the runner's memory mark is made
    against (research.memmark); it limits nothing.
    `gpus` (--gpus without --queue): the machine runs the workload under `gpu-lease N --wait` (module doc, GPUs); `cards`
    (--card) makes it a lease of exactly those cards, and `timed` (--timed) a timed one.
    `preflight_tool` (--preflight): run that tool's declared preflight on the machine before this run, whatever the run's --tool.
    `queue` (--queue): the queue's placement (queue_placement); the machine runs the runner under its `wrap`, so the allocation
    is held until the runner, custody included, exits.  `job_user` (--job-user): the machine runs the workload as that user
    (research.jobuser), and refuses the run when it can't; `job_namespaces` (--job-namespaces): the namespace types its unit
    may make.  `auto` (--on auto): where the launcher's placement sent the run and why, in the words it printed (the
    machine, the pool or none for the queue, and `said`); kept in the launch record here and in the machine's request.json,
    so the reason outlasts the launcher's terminal, and read by nothing that runs the job."""
    local_dir.mkdir(parents=True, exist_ok=taken)
    rec: dict[str, Any] = {"schema": "research/remote/v0.1", "run_id": run_id, "machine": machine_name, "project": project, "phase": "resolving",
                           "created_utc": utc_now_ms(), "observed_utc": None, "last_observed": None, "command": command, "launch_args": harness_args,
                           **({"queue": queue} if queue else {}), **({"auto": auto} if auto else {})}
    write_json_atomic(local_dir / "remote.json", rec)
    try:
        m = resolve_machine(machine_name, project)
        if m.get("auditor"):
            raise Refused(f"machine {machine_name!r} is an auditor device: it takes no research run, from anyone. Its service is "
                          f"reached only through its gate: {m['auditor']}")
        guard_min = guard_idle_min(m)
        custody_pub: dict[str, Any] | None = None
        custody_files: list[tuple[str, bytes]] = []
        if custody_ttl:
            if not knows_custody(source_tool_package(source)):
                raise Refused(f"--custody-r2: the research package in {source} predates run custody (no research/store/custody.py); "
                              f"the machine would not publish it.  Commit a tree that has it, or pass --no-custody-r2")
            from .store import credentials as C
            from .store import custody as CU

            try:
                custody_pub, custody_files = CU.mint_for_machine(custody_ttl)
            except C.MintError as e:
                raise Refused(f"--custody-r2: cannot mint the machine's key here: {e} (the parent key: the Cursor secrets, or source "
                              f"~/.config/verity/r2.env; --no-custody-r2 launches without run custody)") from None
            rec["custody"] = custody_pub
        if store_read:
            from .store import credentials as C
            from .store import custody as CU

            if not custody_ttl:
                raise Refused("--store-read needs run custody (the default with --on): without it the runner's own publish would try "
                              "the workload's read-only key")
            if not hasattr(CU, "mint_reader") or "store_read" not in (Path(source_tool_package(source)) / "remote.py").read_text():
                raise Refused(f"--store-read: the research package in {source} predates it; the machine would not pass the key on")
            try:
                read_pub, read_files = CU.mint_reader(custody_ttl or CU.DEFAULT_TTL)
            except C.MintError as e:
                raise Refused(f"--store-read: cannot mint a read-only key here: {e} (the parent key: the Cursor secrets, or source "
                              f"~/.config/verity/r2.env)") from None
            custody_files = [*custody_files, *read_files]
            rec["store_read"] = read_pub
        tgt = pod_target(m)
        user = tgt.get("user", "root")
        ssh = ssh_argv(tgt["host"], tgt["port"], user=user)
        rec.update(pod_id=m.get("pod_id"), host=tgt["host"], port=tgt["port"], user=user, root=m["root"], phase="shipping")
        if woke := wake(m, ssh):
            rec["woke"] = woke
        write_json_atomic(local_dir / "remote.json", rec)
        tool_pkg = source_tool_package(source)      # --source <tree> with tools/research: the tree's own package runs the run
        if mem_gb and tool_pkg is not None and not (tool_pkg / "mem.py").exists():
            raise Refused(f"--mem-gb: the research package in {source} predates memory admission (no research/mem.py); the machine would "
                          f"ignore the reservation.  Commit a tree that has it, or drop --mem-gb")
        if mem_limit and tool_pkg is not None and not (tool_pkg / "memmark.py").exists():
            raise Refused(f"--mem-limit-gb: the research package in {source} predates the memory mark (no research/memmark.py); the "
                          f"run's record would not say what was stated.  Commit a tree that has it, or drop --mem-limit-gb")
        if preflight_tool and not knows_preflight(tool_pkg):
            raise Refused(f"--preflight: the research package in {source} predates it, so the machine would not run the preflight.  Commit "
                          f"a tree that has it, or drop --preflight")
        if queue and not knows_queue(tool_pkg):
            raise Refused(f"--queue: the research package in {source} predates it, so the machine would run the job outside its "
                          f"allocation.  Commit a tree that has it")
        if job_user and not knows_job_user(tool_pkg):
            raise Refused(f"--job-user: the research package in {source} predates it, so the machine would run the workload as its "
                          f"own user.  Commit a tree that has it")
        if job_namespaces and not knows_job_user(tool_pkg, namespaces=True):
            raise Refused(f"--job-namespaces: the research package in {source} predates it, so the machine's unit would allow the "
                          f"workload no namespace.  Commit a tree that has it")
        if gpus and not knows_gpus(tool_pkg):
            raise Refused(f"--gpus: the research package in {source} predates it, so the machine would run the workload outside the "
                          f"GPU lease.  Rebase onto a main that has it, or wrap the command in `gpu-lease {gpus} --wait --`")
        for flag, given, word in (("--card", cards, 'req.get("cards")'), ("--timed", timed and gpus, 'req.get("timed")')):
            if given and not knows_gpus(tool_pkg, word):
                raise Refused(f"{flag}: the research package in {source} predates it, so the machine's gpu-lease would not "
                              f"be told.  Merge a tree that has it")
        cwd_clone = clone.sub(flag_value(harness_args, "--cwd")) is not None
        if cwd_clone and not knows_clone(tool_pkg):
            raise Refused(f"--cwd clone: the research package in {source} predates it (no research/clone.py), so the machine would look "
                          f"for a directory named clone in the shared tree.  Commit a tree that has it, or pass --cwd source")
        from .pods.nebius import slot_only, tool_rules

        if tool_pkg is not None and (why := tool_rules.refusal(tool_pkg)):
            raise Refused(why)
        if (named := slot_only.named_slot(command)) is not None:
            listed = ssh_run(ssh, ["cat", named[0]])
            if listed.returncode not in (0, 1):
                raise Refused(f"--slot {named[1]}: {machine_name}'s {named[0]} could not be read to find the slot (exit "
                              f"{listed.returncode}); launch again")
            if why := slot_only.slot_refusal(command, listed.stdout.decode(errors="replace") if listed.returncode == 0 else None):
                raise Refused(why)
        tool_dir = ship_tool(ssh, m["root"], tool_pkg)
        if (own := slot_only.node_copy(command)) is not None:
            # a run in a pool's line: by the machine's own slot.py where it has one, so the line's waiters share one copy's rules
            asked = ssh_run(ssh, ["sh", "-c", node_slot_test(command)])
            why = (node_slot_unruled(asked.stdout.decode(errors="replace"), tool_pkg) if asked.returncode == 0 else
                   "has no slot.py of its own that takes this run" if asked.returncode == 1 else
                   f"didn't say whether its own slot.py takes this run (exit {asked.returncode})")
            if why is None:
                command = own
            else:
                print(f"research: {machine_name} {why} ({slot_only.NODE_SLOT}): the run waits in its pool's line by its tree's "
                      f"{slot_only.SLOT_PATHS[0]} (`research deploy drift --on {machine_name}` lists what the machine has)",
                      file=sys.stderr)
            rec.update(command=command, slot_copy="machine" if command is own else "tree")
        rec["tool_from"] = str(tool_pkg) if tool_pkg else "launcher"
        rec["tool_identity"] = tool_identity(tool_pkg)
        rec["tool_checked"] = knows_version_check(tool_pkg)
        if not rec["tool_checked"]:
            print(f"research: the machine runs {tool_pkg}'s research package (identity {rec['tool_identity']}; this launcher's is "
                  f"{tool_identity()}), which predates the version check: it is not verified on the machine", file=sys.stderr)
        rec["workload_cwd"] = workload_cwd(harness_args, tool_pkg)
        if rec["workload_cwd"].startswith("source (") and source is not None:
            print(f"research: {rec['workload_cwd']}; concurrent runs of this commit share it", file=sys.stderr)
        tree_sha = None
        src_dir = None
        ready: dict[str, Any] = {}
        remote_cwd = cwd
        if source is not None:
            tree_sha, src_dir, ready = ship_source(ssh, m["root"], source)
            # a tree without .git is the machine's doing where its own shell found no git; a push that failed, or the launcher's
            # choice of the stream, may be anyone's
            no_git = CannotStart if ready.get(NO_CHECKOUT) == NO_GIT else Refused
            if not ready.get("checkout") and (prog := needs_git(command)):
                why = f"{SHIP_ENV}=stream" if _stream_forced() else "the line above says why"
                raise no_git(f"{src_dir} has no .git, as git couldn't reach {machine_name} ({why}), and {prog} needs a git checkout: "
                             f"the run would wait for its slot, then fail.  Relaunch once a git push reaches {machine_name} ({SHIP_ENV} "
                             f"unset, git installed there): the launch then makes the shared tree a checkout in place, which --cwd "
                             f"clone needs too")
            if cwd_clone and not ready.get("checkout"):
                raise no_git(f"--cwd clone: {src_dir} was shipped without git (transport {ready.get('transport') or 'unrecorded'}), so it "
                             f"has no .git to clone.  Pass --cwd source to run in it as it is, shared with other runs of the commit")
            remote_cwd = src_dir if cwd is None else str(Path(src_dir) / cwd)
            if "--tree-sha" not in harness_args:
                harness_args = [*harness_args, "--tree-sha", tree_sha]
            harness_args = set_flag(harness_args, "--source-identity", json.dumps(shipped_identity(tree_sha, ready), sort_keys=True))
        from .pods import registry
        from .result import ENV_MACHINE

        env = {**env, ENV_MACHINE: machine_name}
        props = registry.properties_copy(machine_name, m)
        props_name = f"{machine_name}.toml"
        if props is not None and any(p.name == props_name for p in sends):
            raise Refused(f"--send {props_name}: the launch puts {machine_name}'s [properties] in the run's inputs/ under that name "
                          f"itself (${ENV_MACHINE} names it); drop the --send")
        request = {"schema": REQUEST_SCHEMA, "run_id": run_id, "runs_root": f"{m['root']}/runs", "tool": tool_dir, "python": m["python"],
                   "cwd": remote_cwd, "env": env, "harness_args": harness_args, "command": command, "exclusive": exclusive,
                   "mem_gb": mem_gb, "mem_wait_s": mem_wait_s, "ramlock_dir": m.get("ramlock"),
                   **({"mem_limit": mem_limit} if mem_limit else {}),
                   "guard": {"idle_min": guard_min} if guard_min else None,
                   "lease_extend_s": lease_extend_s(harness_args),
                   **({"custody": custody_pub} if custody_pub else {}),
                   **({"store_read": rec["store_read"]} if rec.get("store_read") else {}),
                   **({"submitted_by": by} if (by := sender()) else {}),
                   **({"preflight_tool": preflight_tool} if preflight_tool else {}),
                   **({"job_user": job_user} if job_user else {}),
                   **({"job_namespaces": list(job_namespaces)} if job_user and job_namespaces else {}),
                   **({"gpus": gpus} if gpus else {}),
                   **({"cards": list(cards)} if cards else {}),
                   **({"timed": True} if timed else {}),
                   **({QUEUE_WRAP: queue["wrap"], QUEUE_WORKLOAD_WRAP: queue.get("workload_wrap") or [], "queue": queue} if queue else {}),
                   **({"auto": auto} if auto else {}),
                   "cost": {"provider": m.get("provider", "runpod"), "pod_id": m.get("pod_id"), "machine": machine_name, "currency": "USD",
                            "rate_usd_per_hour": tgt["cost_per_hr"], "rate_observed_utc": tgt["rate_observed_utc"], "reason": None},
                   "remote": {"machine": machine_name, "pod_id": m.get("pod_id"), "pod_name": tgt["pod_name"], "host": tgt["host"], "port": tgt["port"],
                              "root": m["root"], "tool": tool_dir, "tool_identity": rec["tool_identity"] if rec["tool_checked"] else None,
                              "source_sha": tree_sha, "source_dir": src_dir,
                              "source_archive_sha256": ready.get("archive_sha256"), "source_files": ready.get("files"),
                              "source_verified": ready.get("verified"), "source_transport": ready.get("transport"),
                              "launched_from": os.uname().nodename}}
        held = json.dumps(request)
        names = address_names(env, {**registered_addresses(load_machines()), machine_name: tgt["host"]}, command)
        request[HIDDEN_ADDRESSES] = {a: n for a, n in names.items() if a in held}
        with tempfile.TemporaryDirectory(prefix="research-props-") as props_dir:
            if props is not None:
                (Path(props_dir) / props_name).write_text(props)
                sends = [*sends, Path(props_dir) / props_name]
            req_path = stage_request(ssh, m["root"], run_id, request, sends, private=custody_files or None)
        rec.update(phase="launching", request=req_path, remote_run_dir=f"{m['root']}/runs/{run_id}", tool=tool_dir, source_sha=tree_sha,
                   source_archive_sha256=ready.get("archive_sha256"), rate_usd_per_hour=tgt["cost_per_hr"])
        write_json_atomic(local_dir / "remote.json", rec)
        last_err = None
        expect = ["--expect-tool", rec["tool_identity"]] if rec["tool_checked"] else []
        deadline = launch_deadline(mem_wait_s)
        for attempt in range(LAUNCH_DELIVERIES):
            try:
                r = ssh_run(ssh, ["env", f"PYTHONPATH={tool_dir}", m["python"], "-m", "research", "launch-request", *expect, req_path],
                            timeout=deadline)
            except subprocess.TimeoutExpired:  # the request goes on on the machine: a re-delivery waits on its lock for the answer
                last_err = f"no answer from launch-request in {deadline:g} s"
                time.sleep(launch_pause(attempt))
                continue
            if r.returncode == 0:
                out = json.loads(r.stdout.decode().strip().splitlines()[-1])
                # a package that predates the mark: only a delivery after one that may have reached the machine can be this one's
                if out.get("existing") and not out.get("this_request", attempt > 0):
                    _rm_rf(ssh, str(Path(req_path).parent))
                    raise RunIdTaken(f"run id {run_id} is another launch's on {machine_name} (its run dir {rec['remote_run_dir']} was "
                                     f"not claimed from this launch's request), so nothing of this launch started and what it staged "
                                     f"is removed; launch again: a launch without --id picks a new id")
                break
            last_err = r.stderr.decode(errors="replace")[-400:]
            if r.returncode != 255:            # 255 = ssh transport failure: re-deliver the SAME request (idempotent claim)
                raise launch_request_failure(r.returncode, r.stdout, r.stderr)
            time.sleep(launch_pause(attempt))
        else:
            rec.update(phase="unknown", note=f"{LAUNCH_DELIVERIES} deliveries of the staged request failed; it may or may not have started: "
                                             f"{last_err}")
            write_json_atomic(local_dir / "remote.json", rec)
            raise Refused(rec["note"])
        rec.update(phase="refused" if out.get("refused") else "launched", launch=out, observed_utc=utc_now_ms())
        if pf := out.get("preflight"):
            rec["preflight"] = pf
            print(f"research: preflight {shlex.join(pf['argv'])} on {machine_name}: {'FAILED' if out.get('refused') else 'passed'} "
                  f"in {pf.get('seconds')} s", file=sys.stderr)
            for line in pf.get("stdout") or []:
                print(f"research: preflight: {line}", file=sys.stderr)
        if guard_min:
            g = out.get("guard") or {"installed": False, "reason": "the machine's research package predates the guard (no `guard` in its answer)"}
            rec["guard"] = g
            if g.get("installed"):
                print(f"research: guard on pod {g.get('pod_id')}: pid {g.get('pid')} ({'started' if g.get('started') else 'already running'}), "
                      f"terminates the pod after {g.get('idle_min'):g} idle min once every run is fetched (`research fetch --all`); "
                      f"state {g.get('state')}", file=sys.stderr)
            else:
                print(f"research: NO guard on {machine_name}: {g.get('reason')}", file=sys.stderr)
        if out.get("gpus"):
            print(f"research: GPUs on {machine_name}: {out['gpus']}", file=sys.stderr)
        if not out.get("refused"):
            rec["lease"] = lz = out.get("lease")
            print(f"research: {lease_line(lz, request['lease_extend_s'], machine_name)}", file=sys.stderr)
        write_json_atomic(local_dir / "remote.json", rec)
        return rec
    except Refused as e:
        rec.update(phase=rec["phase"] if rec.get("phase") in ("unknown",) else "refused", error=str(e))
        write_json_atomic(local_dir / "remote.json", rec)
        raise


#: `adopt` asks the ssh machines at once, ADOPT_JOBS at a time, each with this connect timeout and this bound: one at a time with
#: 15 s and 60 s, `research status` on a run another VM launched sat silent 80 to 90 s behind 28 machines, stopped ones among them
ADOPT_CONNECT_S, ADOPT_PROBE_S, ADOPT_JOBS = 5, 20, 16


def adopt(runs_root: Path, run_id: str, *, on: str | None = None, machines: dict[str, dict[str, Any]] | None = None,
          unique: bool = False) -> Path:
    """The local run dir of a run another VM launched: find <root>/runs/<run_id> on machine `on`, else on each ssh machine but the
    auditor devices (`restricted`: never asked unless `on` names one), write the remote.json `launch` would have (phase `adopted`), and
    fetch its records.  Refused when the id is not a full run id, when no machine holds it (each machine's answer in the reason), or
    when the local dir already exists; with `unique` (a cancel), every machine is asked and an id more than one holds is refused
    rather than taken from the first."""
    from .store import ids

    if not ids.is_run_id(run_id):
        raise Refused(f"{run_id!r} is not a full run id (rYYYYMMDD-HHMMSS-xxxx), so it is not looked up on the machines")
    local = runs_root / run_id
    if local.exists():
        raise Refused(f"{local} exists already")
    ms = load_machines() if machines is None else machines
    ssh = {n: m for n, m in ms.items() if isinstance(m, dict) and m.get("provider") == "ssh"}
    skipped = [] if on else sorted(restricted(ssh))
    names = [on] if on else sorted(n for n in ssh if n not in skipped)
    not_asked = (f"; not asked: the auditor devices {', '.join(skipped)}, which refuse lanes' keys (--on NAME asks one)"
                 if skipped else "")
    answers: dict[str, str] = {}
    targets = []
    for name in names:
        m = ms.get(name)
        if m is None:
            raise Refused(f"machine {name!r} is not registered")
        try:
            tgt = pod_target(m)
        except Refused as e:
            answers[name] = f"{name}: {e}"
            continue
        m = {**m, "root": m.get("root") or DEFAULT_ROOT}
        targets.append((name, m, tgt, f"{m['root']}/runs/{run_id}"))
    if len(targets) > 1 or skipped:
        print(f"research: looking for {run_id} on {len(targets)} machine{'s' if len(targets) != 1 else ''} (--on NAME skips this)"
              f"{not_asked}", file=sys.stderr, flush=True)

    def probe(t: tuple) -> str | None:
        name, _, tgt, rd = t
        ssh = ssh_argv(tgt["host"], tgt["port"], user=tgt.get("user", "root"), connect_timeout=ADOPT_CONNECT_S)
        try:
            r = ssh_run(ssh, ["test", "-d", rd], timeout=ADOPT_PROBE_S)
        except subprocess.TimeoutExpired:
            return f"{name}: no answer in {ADOPT_PROBE_S} s"
        if r.returncode != 0:
            return f"{name}: " + (f"no {rd}" if r.returncode == 1 else f"ssh rc {r.returncode}: {r.stderr.decode(errors='replace').strip()[-160:]}")
        return None

    held = []
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(ADOPT_JOBS, len(targets))))
    try:
        futures = {ex.submit(probe, t): t for t in targets}
        for f in concurrent.futures.as_completed(futures):
            t = futures[f]
            if (why := f.result()) is not None:
                answers[t[0]] = why
                continue
            held.append(t)
            if not unique:
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    held.sort(key=lambda h: h[0])
    if len(held) > 1:
        raise Refused(f"{' and '.join(h[0] for h in held)} each hold a run {run_id}: name one with --on")
    if held:
        name, m, tgt, rd = held[0]
        local.mkdir(parents=True, exist_ok=False)
        write_json_atomic(local / "remote.json", {
            "schema": "research/remote/v0.1", "run_id": run_id, "machine": name, "project": m.get("project"), "phase": "adopted",
            "created_utc": utc_now_ms(), "observed_utc": None, "last_observed": None, "command": None, "launch_args": [],
            "pod_id": m.get("pod_id"), "host": tgt["host"], "port": tgt["port"], "user": tgt.get("user", "root"), "root": m["root"],
            "remote_run_dir": rd})
        fetch(local)
        return local
    why = "; ".join(answers[n] for n in sorted(answers)) or ("" if skipped else "no ssh machine is registered")
    raise Refused(f"no machine holds run {run_id}" + (f" ({why})" if why else "") + not_asked)


def _runner_gone(ssh: list[str], local_dir: Path, pid: int, *, timeout: float = 120) -> str | None:
    """Why a run whose status isn't terminal has no runner on its machine, or None while it may have one: the machine rebooted
    since the runner started (job.json's boot id), or the pid is gone where the runner ran in the machine's own pid namespace
    (job.json's hostname is the machine's; a Kubernetes pod's runner isn't visible from the host). Unreadable is None."""
    env = (_read_json(local_dir / "job.json") or {}).get("environment") or {}
    if not env.get("boot_id"):
        return None
    try:
        probe = ssh_run(ssh, ["sh", "-c", f"cat /proc/sys/kernel/random/boot_id; hostname; kill -0 {pid} 2>/dev/null && echo alive "
                                          "|| echo gone"], timeout=timeout)
    except subprocess.TimeoutExpired as e:
        print(f"research: the machine's liveness probe timed out after {e.timeout:.0f} s, so it is not known", file=sys.stderr, flush=True)
        return None
    lines = probe.stdout.decode(errors="replace").split() if probe.returncode == 0 else []
    if len(lines) != 3:
        return None
    boot, host, alive = lines
    if boot != env["boot_id"]:
        return f"the machine rebooted since its runner started (boot {env['boot_id']}, now {boot})"
    if host == env.get("hostname") and alive == "gone":
        return f"its runner (pid {pid}) is gone without recording an end"
    return None


def _remote_status(ssh: list[str], rd: str, *, timeout: float = 120) -> dict[str, Any]:
    """The run's status.json as it is on the machine now; {} when it isn't there, and {"unreadable": why} when it can't be
    read."""
    try:
        probe = ssh_run(ssh, ["sh", "-c", f"cat {shlex.quote(rd)}/status.json"], timeout=timeout)
        doc = json.loads(probe.stdout.decode(errors="replace")) if probe.returncode == 0 else {}
    except (subprocess.TimeoutExpired, ValueError) as e:
        return {"unreadable": f"{type(e).__name__}: {e}"}
    return doc if isinstance(doc, dict) else {}


#: what `fetch --all` runs on the machine as `python3 -c PROGRAM MODE .` in the run dir, after `SRC = ...` (store/private.py) and
#: `NAMES = ...` (its floor's private names, `floor_text`): `list`
#: prints {"refused": [...]} (or {"unread": why}, exit 3); `keep` prints, NUL-separated, every file and symlink tar may copy
PRIVATE_PROGRAM = '''
import json, os, sys, types
P = types.ModuleType("research_private")
P.__file__ = "research/store/private.py"
P.NAMES_TEXT = NAMES
sys.modules[P.__name__] = P
exec(compile(SRC, P.__file__, "exec"), P.__dict__)
mode, root = sys.argv[1], sys.argv[2]
try:
    refused = P.scan(root)
except P.PathsUnread as e:
    print(json.dumps({"unread": str(e)}))
    sys.exit(3)
if mode == "list":
    print(json.dumps({"refused": refused}))
    sys.exit(0)
bad = {r["path"] for r in refused}
out = sys.stdout.buffer
for base, dirs, files in os.walk(root):
    for n in [*files, *(d for d in dirs if os.path.islink(os.path.join(base, d)))]:
        rel = os.path.relpath(os.path.join(base, n), root)
        if rel not in bad:
            out.write(b"./" + os.fsencode(rel) + b"\\0")
'''


def private_program() -> str:
    """PRIVATE_PROGRAM with this package's store/private.py and its floor's private names; PathsUnread when the floor can't be read."""
    from .store import private

    return f"SRC = {Path(private.__file__).read_text()!r}\nNAMES = {private.floor_text()!r}\n" + PRIVATE_PROGRAM


def _refused_on_machine(ssh: list[str], rd: str, timeout: float) -> list[dict[str, Any]]:
    """The private files of the run dir on the machine (store.private, with the run's own PATHS_FILE), judged there; Refused when they
    can't be told, so `fetch --all` copies nothing it hasn't judged."""
    from .store.private import PathsUnread

    try:
        program = private_program()
    except PathsUnread as e:
        raise Refused(f"the run's private files can't be judged, so nothing was copied: {e}") from None
    r = ssh_run(ssh, ["sh", "-c", f"cd {shlex.quote(rd)} || exit 2; exec python3 -c {shlex.quote(program)} list ."], timeout=timeout)
    out = _json_line((r.stdout.decode(errors="replace").strip().splitlines() or [""])[-1])
    if r.returncode != 0 or not isinstance(out.get("refused"), list):
        why = out.get("unread") or r.stderr.decode(errors="replace").strip()[-300:] or f"rc {r.returncode}"
        raise Refused(f"the machine could not list the run's private files, so nothing was copied: {why}")
    return out["refused"]


def fetch(local_dir: Path, *, everything: bool = False, also: tuple[str, ...] = (), timeout: float | None = None) -> dict[str, Any]:
    """Copy records (or everything) from the machine into the local run dir, with the run dir's files ``also`` names beside the
    records (paths under the run dir: the workload's own small progress files and logs).  Unreachable -> observed_utc
    unchanged, reason recorded.  ``timeout`` lowers each ssh call's own (900 s for the records, 120 s for a probe): a waiter's
    time left under its limit (research.waitcap)."""

    def within(s: float) -> float:
        return s if timeout is None else max(1.0, min(s, timeout))

    if bad := [n for n in also if not n or n.startswith("/") or any(p in ("", "..") or p.startswith(".") for p in n.split("/"))]:
        raise Refused(f"--also takes paths of files under the run dir, not {', '.join(map(repr, bad))}")
    rec = _read_json(local_dir / "remote.json")
    if rec and rec.get("provider") == "slurm":
        from .pods import slurm

        return slurm.fetch(local_dir, rec)
    if not rec or not rec.get("remote_run_dir"):
        raise Refused(f"{local_dir} is not a launched remote run")
    ssh = ssh_argv(rec["host"], rec["port"], user=rec.get("user") or "root")
    rd = rec["remote_run_dir"]
    if everything:
        rec["refused"] = _refused_on_machine(ssh, rd, within(900))
        # the files tar packs are judged again as it packs them: a private file written since the listing is still left behind
        remote_cmd = ["sh", "-c", f"cd {shlex.quote(rd)} || exit 2; python3 -c {shlex.quote(private_program())} keep . | "
                                  f"tar --null --no-recursion -cf - -T -{TAR_CHANGED_OK}"]
    else:
        # each name once: tar stores a second copy of a name as a hard link, which `extract` can't read off a stream, and the
        # files after it never arrive
        names = " ".join(shlex.quote(n) for n in dict.fromkeys((*SMALL_FILES, *also)))
        remote_cmd = ["sh", "-c", f"cd {shlex.quote(rd)} || exit 2; ls {names} 2>/dev/null | tar -cf - -T -{TAR_CHANGED_OK}"]

    private = {r.get("path") for r in rec.get("refused") or []} if everything else set()

    def extract(stream: IO[bytes]) -> None:           # member by member off the ssh pipe: a big run is never in the launcher's memory
        with tarfile.open(fileobj=stream, mode="r|") as tf:
            for m in tf:
                name = m.name.removeprefix("./")
                if (m.name.startswith("/") or ".." in Path(m.name).parts or name in private
                        or name in ("", ".", "remote.json", FETCHED_FILE, FETCHED_FILE + ".tmp")):
                    continue
                tf.extract(m, local_dir, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))

    try:
        r = ssh_read(ssh, remote_cmd, extract, timeout=within(900))
    except (tarfile.TarError, OSError) as e:
        r = subprocess.CompletedProcess(remote_cmd, -1, b"", f"reading the run's tar stream: {type(e).__name__}: {e}".encode())
    if r.returncode != 0:
        rec["last_fetch_error"] = {"at_utc": utc_now_ms(), "rc": r.returncode, "stderr": r.stderr.decode(errors="replace")[-300:]}
        write_json_atomic(local_dir / "remote.json", rec)
        return rec
    rec["observed_utc"] = utc_now_ms()
    st = _read_json(local_dir / "status.json") or {}
    waits = st.get("state") == "running" and (_read_json(local_dir / "slot.json") or {}).get("state") == "waiting"
    rec["last_observed"] = {"state": "waiting" if waits else st.get("state"), "rc": st.get("rc"), "at_utc": rec["observed_utc"]}
    rec.pop("last_fetch_error", None)
    rec.pop("launcher_exited", None)
    rec.pop("runner_gone", None)
    if st.get("state") not in TERMINAL and isinstance(st.get("pid"), int):
        if why := _runner_gone(ssh, local_dir, st["pid"], timeout=within(120)):
            # the run may have ended between the copy above and the probe: its runner exits after writing a terminal status
            again = _remote_status(ssh, rd, timeout=within(120))
            if again.get("state") in TERMINAL:
                write_json_atomic(local_dir / "status.json", again)
                rec["last_observed"] = {"state": again["state"], "rc": again.get("rc"), "at_utc": rec["observed_utc"]}
            else:
                rec["runner_gone"] = {"at_utc": rec["observed_utc"], "runner_pid": st["pid"], "why": why,
                                      **({"recheck": again["unreadable"]} if "unreadable" in again else {})}
    pid = (_read_json(local_dir / "launch.json") or {}).get("runner_pid")
    if not st and isinstance(pid, int):
        # launched, no status.json: the runner either has not written it yet or exited before it could (an argv it rejected)
        try:
            probe = ssh_run(ssh, ["sh", "-c", f"cd {shlex.quote(rd)} && if kill -0 {pid} 2>/dev/null; then echo alive; "
                                              f"else echo exited; tail -n 1 launcher.log 2>/dev/null; fi"], timeout=within(120))
        except subprocess.TimeoutExpired as e:
            print(f"research: the runner's probe timed out after {e.timeout:.0f} s, so its state is not known", file=sys.stderr, flush=True)
            probe = None
        lines = probe.stdout.decode(errors="replace").splitlines() if probe and probe.returncode == 0 else []
        if lines and lines[0] == "exited":
            rec["launcher_exited"] = {"at_utc": rec["observed_utc"], "runner_pid": pid, "last_line": (lines[1] if len(lines) > 1 else "")[-300:]}
    if everything:
        manifest = _verify_and_manifest(ssh, rd, local_dir, rec)
        rec["preserved"] = manifest is not None
        if manifest is not None:
            rec["fetched_marker"] = _mark_fetched(ssh, rd, local_dir, manifest)
    write_json_atomic(local_dir / "remote.json", rec)
    return rec


#: the head of a run's stderr.log that `slot_lines` reads: slot.py and lean_slot.py write there before the job's own output
SLOT_HEAD = 1 << 18


def slot_lines(local_dir: Path, *, timeout: float = 30) -> list[str]:
    """What slot.py (`slot:`) and lean_slot.py (`lean-slot:`) have said in the head of the run's stderr.log on its machine, in
    order; none for a run not launched on one or a machine that doesn't answer."""
    rec = _read_json(local_dir / "remote.json") or {}
    if not rec.get("remote_run_dir"):
        return []
    log = shlex.quote(f"{rec['remote_run_dir']}/stderr.log")
    try:
        ssh = ssh_argv(rec["host"], rec["port"], user=rec.get("user") or "root")
        r = ssh_run(ssh, ["sh", "-c", f"head -c {SLOT_HEAD} {log} 2>/dev/null | grep -E '^(lean-)?slot:'"], timeout=timeout)
    except (subprocess.TimeoutExpired, OSError, KeyError) as e:
        why = f"in {e.timeout:.0f} s" if isinstance(e, subprocess.TimeoutExpired) else f"({e})"
        print(f"research: its stderr.log was not read {why}, so what its slot says is not known", file=sys.stderr)
        return []
    return r.stdout.decode(errors="replace").splitlines() if r.returncode == 0 else []


#: slot.py and lean_slot.py, beside this package in the caller's checkout, which NODE_PROGRAM loads on the machine (as `check.py
#: --slots` does) for the check and Lean slots a run holds or waits on; without them the reading has no slots
CHECK_DIR = Path(__file__).resolve().parents[3] / "check"
#: what `node_readings` runs on a machine as `python3 - RUN_DIR...`, after `SRC = {...}`: research.scopemem's `node`
NODE_PROGRAM = '''
import json, sys, types


def load(name, src, file):
    m = types.ModuleType(name)
    m.__file__ = file
    sys.modules[name] = m
    exec(compile(src, file, "exec"), m.__dict__)
    return m


mem = load("research_scopemem", SRC["scopemem"], "research/scopemem.py")
mods = (load("check_slot_for_lean_slot", SRC["slot"], "tools/check/slot.py"),
        load("check_lean_slot", SRC["lean"], "tools/check/lean_slot.py")) if SRC.get("slot") and SRC.get("lean") else None
print(json.dumps(mem.node(sys.argv[1:], slot_mods=mods)))
'''


def node_payload(check_dir: Path = CHECK_DIR) -> bytes:
    from . import scopemem

    def src(p: Path) -> str | None:
        if not p.exists():
            return None
        try:
            return p.read_text()
        except OSError as e:
            print(f"research: {p} unread, so the node reading goes without it ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
            return None

    srcs = {"scopemem": Path(scopemem.__file__).read_text(), "slot": src(check_dir / "slot.py"), "lean": src(check_dir / "lean_slot.py")}
    return (f"SRC = {srcs!r}\n" + NODE_PROGRAM).encode()


def node_readings(local_dirs: list[Path]) -> dict[str, dict[str, Any]]:
    """Each launched remote run's reading where it executes (research.scopemem's `node`: its memory and CPUs, and its machine's
    GPU leases and check and Lean slots), by local run dir: `{"run", "node", "machine"}`, or `{"error"}` when it can't be read.
    One ssh per machine, whatever the number of its runs."""
    by: dict[tuple, list[tuple[Path, dict[str, Any]]]] = {}
    out: dict[str, dict[str, Any]] = {}
    for d in local_dirs:
        rec = _read_json(d / "remote.json")
        if not rec or not rec.get("remote_run_dir"):
            out[str(d)] = {"error": f"{d} is not a launched remote run"}
            continue
        by.setdefault((rec["host"], rec["port"], rec.get("user") or "root"), []).append((d, rec))
    payload = node_payload() if by else b""

    def one(target: tuple, runs: list[tuple[Path, dict[str, Any]]]) -> None:
        machine = runs[0][1].get("machine")
        try:
            r = ssh_run(ssh_argv(target[0], target[1], user=target[2]), ["python3", "-", *(rec["remote_run_dir"] for _, rec in runs)],
                        stdin=payload, timeout=60)
            doc = json.loads(r.stdout) if r.returncode == 0 else None
            why = None if isinstance(doc, dict) else f"rc {r.returncode} {r.stderr.decode(errors='replace').strip()[-200:]}"
        except subprocess.TimeoutExpired:
            doc, why = None, "took over 60 s"
        except ValueError:
            doc, why = None, f"its answer is not JSON: {r.stdout[:120]!r}"
        except Exception as e:  # noqa: BLE001  (no ssh key here, ...): that machine's runs unread, the rest still shown
            doc, why = None, f"{type(e).__name__}: {e}"
        for d, rec in runs:
            run = (doc or {}).get("runs", {}).get(rec["remote_run_dir"])
            out[str(d)] = ({"run": run, "node": {k: v for k, v in doc.items() if k != "runs"}, "machine": machine} if run is not None
                           else {"error": f"reading {machine}: {why or 'no reading of this run'}"})

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, len(by))) as ex:
        list(ex.map(lambda kv: one(*kv), by.items()))
    return out


def py_spy(local_dir: Path) -> str:
    """`research inspect --py-spy`: a py-spy dump of the live workload's Python processes on its machine (research.telemetry.pyspy,
    sent as `python3 -` over fetch's ssh, which reads the machine's status.json)."""
    from .telemetry import pyspy

    rec = _read_json(local_dir / "remote.json")
    if not rec or not rec.get("remote_run_dir"):
        raise Refused(f"{local_dir} is not a launched remote run")
    limit = pyspy.MAX_PROCS * pyspy.DUMP_TIMEOUT_S + 60
    try:
        r = ssh_run(ssh_argv(rec["host"], rec["port"], user=rec.get("user") or "root"), ["python3", "-", rec["remote_run_dir"]],
                    stdin=Path(pyspy.__file__).read_bytes(), timeout=limit)
    except subprocess.TimeoutExpired:
        raise Refused(f"the dump on {rec.get('machine')} took over {limit:g} s") from None
    if r.returncode:
        raise Refused(f"no dump on {rec.get('machine')}: rc {r.returncode} {r.stderr.decode(errors='replace').strip()[-300:]}")
    return r.stdout.decode(errors="replace")


def cancel(local_dir: Path, *, reason: str, by: str) -> dict[str, Any]:
    """`research cancel`: SIGTERM to the workload's process group on the machine (status.json `pgid`), its intent recorded first in the
    run's events.jsonl (`tele cancel-intent --actor manual`), so the run classifies CANCELLED_MANUAL.  The SIGTERM reaches every process
    of the run's own cgroup scopes and the run's processes outside its group too, and CANCEL_GRACE_S later the runner SIGKILLs what is
    left of them, confirms they are gone and records it (status.json `scope_end`; telemetry.scope); when the runner had
    recorded the workload's exit already or is gone, the cancel on the machine does, and this call waits the grace.  Never the runner: it
    records the workload's exit and then publishes custody, and one killed in its upload leaves the run without custody.  A run whose
    shipped tool predates the scope end gets the SIGTERM to its group and run-dir processes alone, and the result says so (`scope`).
    A run another VM launched (`adopt`) has no shipped tool in its remote.json; the machine's job.json names it (`run.remote.tool`), and
    it must be a snapshot under the machine's <root>/tool/.  The group is signalled only if one of its members is this run's workload
    (`--expect-run-dir`: RESEARCH_RUN_DIR in its environment), since a runner that died leaves status.json `running` and pids wrap; a
    run whose shipped tool predates that check is refused, not signalled unchecked.
    A run with no status.json yet is withdrawn instead (`withdraw`): its machine's hold ends and refused.json records it Withdrawn,
    with the same manual-cancel record; one that its hold released as the cancel reached it is cancelled as a running run.
    A slurm run is its provider's (`pods.slurm.cancel`: scancel of its job)."""
    rec = fetch(local_dir)
    if err := rec.get("last_fetch_error"):
        raise Refused(f"the machine is unreachable ({err['stderr'].strip() or 'rc ' + str(err['rc'])}); nothing was signalled")
    if rec.get("provider") == "slurm":
        from .pods import slurm

        return slurm.cancel(local_dir, rec, reason=reason, by=by)
    st = _read_json(local_dir / "status.json") or {}
    if not st:
        if refused := _read_json(local_dir / "refused.json"):
            raise Refused(f"{local_dir.name} was refused on its machine ({refused.get('fault') or 'Refused'}: {refused.get('reason')}), "
                          f"so there is nothing to cancel")
        if (w := withdraw(local_dir, rec, reason=reason, by=by)) is not None:
            return w
        rec = fetch(local_dir)
        st = _read_json(local_dir / "status.json") or {}
        if not st:
            raise Refused(f"{local_dir.name} left its hold as the cancel reached it and its runner hasn't written status.json yet; "
                          f"nothing was signalled: run `research cancel` again")
    if st.get("state") != "running":
        raise Refused(f"{local_dir.name} is {st.get('state')}, so there is nothing to cancel")
    pgid = st.get("pgid")
    if not isinstance(pgid, int) or pgid <= 1:
        raise Refused(f"{local_dir.name}'s status.json names no workload process group (pgid {pgid!r})")
    tool = _shipped_tool(local_dir, rec)
    rd = rec["remote_run_dir"]
    tele = ["env", f"PYTHONPATH={tool}", "python3", "-m", "research.telemetry", "cancel-intent", "--actor", "manual",
            "--reason", f"{reason} (research cancel by {by})", "--target-pgid", str(pgid), "--expect-run-dir", rd, "--attempt-dir", rd,
            "--deliver"]

    def deliver(argv: list[str]) -> subprocess.CompletedProcess:
        # every line appended since the cancel began: the runner records the workload's exit there as soon as the signal lands
        script = (f"f={shlex.quote(rd)}/events.jsonl; n=$(wc -l < \"$f\" 2>/dev/null || echo 0); {shlex.join(argv)}; rc=$?; "
                  f"tail -n +$((n + 1)) \"$f\"; exit $rc")
        return ssh_run(ssh_argv(rec["host"], rec["port"], user=rec.get("user") or "root"), ["sh", "-c", script], timeout=120)

    r, old_tool = deliver([*tele, "--grace-s", f"{CANCEL_GRACE_S:g}"]), False
    stderr = r.stderr.decode(errors="replace").strip()
    if r.returncode == 2 and "--grace-s" in stderr:
        r, old_tool = deliver(tele), True
        stderr = r.stderr.decode(errors="replace").strip()
    if r.returncode == 2 and "--expect-run-dir" in stderr:
        raise Refused(f"{local_dir.name}'s research package ({tool}) predates the workload check, so nothing was signalled; on the machine, "
                      f"`kill -TERM -{pgid}` once /proc/<pid>/environ of a group member names RESEARCH_RUN_DIR={rd}")
    res = next((x for x in map(_json_line, r.stdout.decode(errors="replace").splitlines())
                if x.get("kind") == "cancel_result" and (x.get("target") or {}).get("pgid") == pgid), None)
    if res is None:
        raise Refused(f"the cancel recorded no result on the machine (rc {r.returncode}): {stderr[-300:]}")
    tgt = res.get("target") or {}
    scope = res.get("scope")
    if old_tool:
        scope = {"fallback": f"the run's research package ({tool}) predates the scope end: SIGTERM to its group and to the processes "
                             f"naming its run dir only, and nothing SIGKILLs what ignores it", "runner_kills_after_s": None}
    return {"pgid": pgid, "processes": tgt.get("members_total", len(tgt.get("members") or [])), "delivered": bool(res.get("delivered")),
            "why": res.get("reason"), "scope": scope}


def _shipped_tool(local_dir: Path, rec: dict[str, Any]) -> str:
    """The run's shipped tool, a snapshot under the machine's <root>/tool/ (it becomes PYTHONPATH there)."""
    tool = rec.get("tool") or ((((_read_json(local_dir / "job.json") or {}).get("run") or {}).get("remote") or {}).get("tool"))
    if not tool:
        raise Refused(f"neither {local_dir.name}'s remote.json nor its job.json names a shipped tool to record the cancel with")
    snap, root = PurePosixPath(tool), rec.get("root")
    if not root or snap.parent != PurePosixPath(root) / "tool" or ":" in tool or snap.name in ("", ".", ".."):
        raise Refused(f"{local_dir.name}'s tool {tool!r} is not a snapshot under {root}/tool/; nothing was signalled")
    return tool


def withdraw(local_dir: Path, rec: dict[str, Any], *, reason: str, by: str) -> dict[str, Any] | None:
    """`research cancel` of a run that hasn't started: research.withdraw, sent to its machine as `python3 - ARGS` over fetch's ssh,
    ends the hold the run waits in and records it Withdrawn.  The cancel's answer `{"withdrawn": True, "holds", "refused",
    "released"}`, after a fetch of the records it wrote; None when the run left its hold first (the caller cancels it running);
    Refused when there is nothing to withdraw."""
    from . import withdraw as W
    from .store import custody as CU

    args = {"run_dir": rec["remote_run_dir"], "reason": reason, "by": by, "cred_file": CU.CRED_FILE,
            "cred_dirs": [CUSTODY_DIR, STORE_READ_DIR], "credentials": list(CU.CREDENTIALS)}
    try:
        r = ssh_run(ssh_argv(rec["host"], rec["port"], user=rec.get("user") or "root"), ["python3", "-", json.dumps(args)],
                    stdin=Path(W.__file__).read_bytes(), timeout=W.EXIT_WAIT_S + 90)
    except subprocess.TimeoutExpired:
        raise Refused(f"the withdrawal on {rec.get('machine')} gave no answer in {W.EXIT_WAIT_S + 90:g} s; `research fetch "
                      f"{local_dir.name}` says what it did") from None
    out = _json_line((r.stdout.decode(errors="replace").strip().splitlines() or [""])[-1]) if r.returncode == 0 else {}
    name, what = local_dir.name, out.get("outcome")
    if what == "withdrawn":
        fetch(local_dir)
        return {"withdrawn": True, "delivered": True, "holds": out.get("holds") or [], "refused": out.get("refused"),
                "released": out.get("released") or []}
    if what == "started":
        return None
    why = {"refused": f"was refused on its machine ({out.get('fault')}: {out.get('reason')}), so there is nothing to cancel",
           "busy": f"is still being launched ({out.get('why')}); nothing was signalled: run `research cancel` again",
           "absent": f"is not on its machine ({out.get('why')}); nothing was signalled",
           "unstoppable": f"is held, but {out.get('why')}",
           "survived": f"is held, and its hold process(es) {out.get('pids')} outlived SIGTERM for {W.EXIT_WAIT_S:g} s; no refused.json "
                       f"was written",
           "no-hold": f"has no status.json and no hold process names its request, so nothing was signalled; its runner (pid "
                      f"{out.get('runner_pid')}) is " + ("alive and starting: run `research cancel` again" if out.get("runner_alive")
                                                         else "gone (`research fetch` and its launcher.log say why)")}.get(what)
    if why is None:
        raise Refused(f"the withdrawal of {name} failed on {rec.get('machine')} (rc {r.returncode}): "
                      f"{r.stderr.decode(errors='replace').strip()[-300:]}")
    raise Refused(f"{name} {why}")


def _file_sha256(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _verify_and_manifest(ssh: list[str], remote_dir: str, local_dir: Path, rec: dict[str, Any]) -> dict[str, Any] | None:
    # T0 = the machine's clock before hashing: a file changed after it is newer than the verification, which the guard reads as unfetched
    r = ssh_run(ssh, ["sh", "-c", f"cd {shlex.quote(remote_dir)} && t=$(date +%s.%N 2>/dev/null); case $t in *N*|'') "
                                  f"t=$(python3 -c 'import time; print(time.time())' 2>/dev/null || date +%s);; esac; "
                                  f"echo \"T0 $t\" && find . -type f ! -name preserved.json ! -name {FETCHED_FILE} ! -name {FETCHED_FILE}.tmp "
                                  f"-print0 | xargs -0 sha256sum"], timeout=900)
    if r.returncode != 0:
        return None
    remote_sums, t0 = {}, None
    for line in r.stdout.decode().splitlines():
        if line.startswith("T0 "):
            t0 = float(line[3:])
            continue
        h, _, name = line.partition("  ")
        remote_sums[name.removeprefix("./")] = h
    refused = rec.get("refused") or []
    for r in refused:                                 # left on the machine, never copied: its copy there is the only one
        remote_sums.pop(r.get("path"), None)
    files, mismatched = [], []
    for name, h in sorted(remote_sums.items()):
        p = local_dir / name
        if not p.is_file():
            mismatched.append(name)
            continue
        lh = _file_sha256(p)
        (files if lh == h else mismatched).append({"path": name, "bytes": p.stat().st_size, "sha256": lh} if lh == h else name)
    if mismatched:
        rec["preserve_error"] = {"at_utc": utc_now_ms(), "mismatched_or_missing": mismatched}
        return None
    manifest = {"schema": PRESERVED_SCHEMA, "run_id": rec["run_id"], "source": f"{rec['host']}:{remote_dir}", "destination": str(local_dir),
                "files": files, **({"refused": refused} if refused else {}), "completed_utc": utc_now_ms(), "verified_from_machine_epoch": t0,
                "note": "copy on the control machine; the machine's copy is the other one"}
    write_json_atomic(local_dir / "preserved.json", manifest)   # written last
    return manifest


def _mark_fetched(ssh: list[str], remote_dir: str, local_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """<run>/.fetched on the machine (atomic): this run dir, as of `verified_from` on the machine's clock, has a verified copy here.
    The pod's guard refuses to terminate while any run dir lacks one or has a file newer than `verified_from`."""
    files = manifest["files"]
    doc = {"schema": FETCHED_SCHEMA, "run_id": manifest["run_id"], "verified_from": manifest["verified_from_machine_epoch"],
           "files": len(files), "bytes": sum(f["bytes"] for f in files),
           "manifest_sha256": hashlib.sha256("".join(f"{f['sha256']}  {f['path']}\n" for f in files).encode()).hexdigest(),
           "fetched_utc": utc_now_ms(), "destination": f"{os.uname().nodename}:{local_dir}"}
    if doc["verified_from"] is None:
        return {"written": False, "reason": "the machine did not report its clock before hashing (no T0)"}
    q = shlex.quote(remote_dir)
    r = ssh_run(ssh, ["sh", "-c", f"cd {q} && cat > {FETCHED_FILE}.tmp && mv -f {FETCHED_FILE}.tmp {FETCHED_FILE}"],
                stdin=json.dumps(doc).encode(), timeout=120)
    if r.returncode != 0:
        return {"written": False, "reason": f"rc {r.returncode}: {r.stderr.decode(errors='replace')[-200:]}"}
    return {"written": True, "verified_from": doc["verified_from"], "files": doc["files"], "bytes": doc["bytes"]}

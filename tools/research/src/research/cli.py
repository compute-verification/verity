"""`research` command line.

  research run [--project P] [--stage S] [--timeout T] [--expect K=V ...] [--require-result] [--run-record] [--runs-dir D] [harness flags] -- CMD...
  research run [--tool NAME|module:NAME] [--scratch NAME ...] [--campaign C] [...] -- CMD...   # evidence store: derivation before, attempt after
  research run --local-only REASON [...] -- CMD...   # where the store has no usable remote a local run refuses (exit 3): REASON says
                                                 # what preserves its records instead (default $RESEARCH_LOCAL_ONLY; job.json records it)
  research run --queue --source GITDIR --project P [--kind K] [--question Q] [--mem-gb G] [--disk-gb N] [--max-min M | --timeout T] [--gpus N] [--cpus N] [--class P] [--phase cpu|gpu] [--gpu-host] [--preemptible] [--timed] [--card N,...] [--on NODE] -- CMD...
                                                 # the one queue (infra/cluster) places the job and runs it under its node's executor
  research run --on auto [--cpus N] [--mem-gb G] [--max-min M | --timeout T] [--wait] -- CMD...   # an agent's suite or build: queued
                                                 # onto vy-nebius-2 from this checkout (kind agent-test: 4 CPUs, 16 GB, 60 min unless given;
                                                 # a suites.py run of named suites: their [tool.verity.tests] worker_gb and timeout_s),
                                                 # on whole cores of its own, waiting on the node while none are free; or, when it starts
                                                 # sooner there, a slot of a CPU node's research pool (research/auto.py's `spill`: every CPU node);
                                                 # a machine that can start no run is passed over, and the launch says which and why;
                                                 # a --cpus N it places takes a slot of at least N cores, and one above every slot auto
                                                 # reads and node 2's share is refused (auto.too_big);
                                                 # where it went and why is kept with the run: `inspect` prints it on the VM that launched
                                                 # it, and the machine's request.json holds it (`auto`); a Lean records run below its
                                                 # package's floor is refused at launch with the run to launch instead (auto.below_floor)
  research run --on MACHINE|auto|--queue [--cold-lean-build REASON] [...] -- CMD...   # a raw `lake build` of an analysis package
                                                 # (security/) is refused at launch, naming the Lean tools that restore it from a kept
                                                 # tree; REASON builds it cold on purpose, recorded in job.json (treelock.analysis_build)
  research run --on MACHINE ...   # a machine the register marks stopped (`research pods stopped MACHINE`, `stopped_since`) is refused
                                                 # at launch: a run sent at it by name would start it (--on auto passes over it; `--back` first)
  research run --on MACHINE --project P [--source GITDIR] [--send FILE ...] [--env K=V ...] [--env-host MACHINE ...] [--exclusive] [--mem-gb N [--mem-wait S]]
               [--gpus N | --card N,...] [--timed] [--pool NAME [--slot NAME] [--pool-wait S]] [--end UTC]
               [--custody-ttl 6h | --no-custody-r2] [--preflight TOOL] [...] -- CMD...   # run custody on the store's remote is the default
                                                 # where gpu-lease hands out the GPUs, only --gpus N (a FCFS wait for N) or --card (those
                                                 # cards) shows the run any; --end bounds a booked period's run, --slot takes its slot
                                                 # with --on; a --tool's declared preflight (or --preflight TOOL's) runs on the machine first
                                                 # it returns once the machine starts the run; --wait blocks until it ends and exits with its rc,
                                                 # for at most 20 min (--wait-max S lowers it): then exit 79, the run going on (research/waitcap.py)
  research run --job-user USER [--job-namespaces LIST] [...] -- CMD...   # the workload as USER in a sandboxed system unit; records stay
                                                 # the runner's. LIST (of user, mnt, net): the namespace types the unit may make, where
                                                 # the workload then holds capabilities; none otherwise (research/jobuser.py)
  research run-preserve PATH [--kind K] [--meta JSON] [--timeout S]   # in a workload `run --on` started: its runner puts the file
                                                 # PATH of $OUT (at most 1 MiB, 64 requests a run) in the store now, with the run's
                                                 # custody key, which stays the runner's; prints the art id once the remote is
                                                 # checked to hold it, else says why and exits 1 (research/store/run_preserve.py)
  research fetch <run-id> [--all] [--on NAME]    # copy the machine's records (or every file, verified) into the local run dir
  research cancel <run-id> --reason TEXT [--by WHO] [--on NAME]   # SIGTERM to the run's workload process group and its whole cgroup
                                                 # scope, recorded as a manual cancel; 20 s later the runner SIGKILLs what is left (never
                                                 # itself), records the exit and publishes custody.  From any VM: as `inspect` finds runs
  research status [RUN] [--on NAME] [--runs-dir D] [--refresh] [--balance] [--all] [--json]
                                                 # RUN, once it has ended: a `mem` line with the most it held (page cache left
                                                 # out), what it asked and its memory limit, and when it would have been stopped
                                                 # there; the figure to size --mem-gb from (research/memmark.py). `run
                                                 # --mem-limit-gb N --as WHO` states that limit; nothing is limited by it
  research inspect <run-id|prefix|path> [--on NAME] [--runs-dir D] [--json | --py-spy]
                                                 # a full run id another VM launched (no local dir): found on --on NAME, else on
                                                 # each ssh machine but the auditor devices, and its records fetched here (remote.adopt)
  research keeper set NAME --on NODE --project P --n N --until UTC [--gpus G] [--max-min M] [--source GITDIR] [...] -- CMD... {seed}
  research keeper stop NAME --on NODE [--cancel] | status [NAME] --on NODE [--json]
                                                 # a standing campaign target: the node keeps N chunks leased, a fresh seed each,
                                                 # until UTC (<= 48 h), preemptible; no VM stays awake (`ops keeper`, verity_ops/keeper.py)
  research compare <original>... <replay> [--expect E] [--json]
                                                 # the replay's verdict from the store (same | within-band | differs | expected-change);
                                                 # --dirs: two run dirs' differences and ratios, which the workload contract judges
  research tele <telemetry subcommand...>        # the full harness surface (init, event, sample, cancel-intent, classify, ...)
  research data <store subcommand...>            # the evidence store: put show where fetch verify select snapshot labels label reindex sql
  research keep PATH --owner @LANE --expires DATE|never --priority low|normal|high|keep [--regenerate CMD] [--art ART | --preserve] [--why T]
  research keep show PATH                        # a node path's retention record (research/retention/v0, a sidecar), explicit or implicit
  research retention report [--root R] [--depth N] [--json]   # every recorded path and every unowned area, unowned and expired first
  research retention gc [--root R] [--force] [--high-pct 80] [--low-pct 75] [--jobs-dir D]... [--unpreserved-runs] [--json] [--apply]
                                                 # policy default: delete only what a record allows; a dry run unless --apply (research/retention.py)
  research retention rm PATH... --approved-by @OWNER --ref REF [--apply]   # delete chosen paths with the owner's yes, which every record
                                                 # covering them must name; never a `keep`; each --apply decision goes to the deletion log
  research queue status|ready|judge|review|eject|vqueue|... [--shadow]  # the verified queue: candidates of ready PRs merged on `main`,
                                                 # `main` fast-forwarded only to one with no new failure, or under --gate verdict to
                                                 # a plain one on its land verdicts and the quick tier (research/queue.py, vqueue.py)
  research goals show|set|confirm|done|remove|replace|priority|audit ...   # the Goals page, written with this agent's Cursor identity
                                                 # (research/goals.py)
  research velocity [--since TIME] [--until TIME] [--line|--json] ...    # the velocity score, read from records: goals moved,
                                                 # landing, agents, machines, asks; never a gate (research/velocity.py)
  research metrics show [ID ...] [--owner HANDLE] [--json]   # the console's Metrics tab: each declared metric's latest value
                                                 # (each benchmark's metrics.toml; research/metrics.py)
  research jobs add|list|show|cancel|events ...  # the Job queue: batch work on pods, on the control app (research/jobs/cli.py)
  research worker --dispatch --pods A,B [--name rc]   # step 1's dispatcher: claims jobs, runs each with `run --on` on a free pod
  research git old2new|remap|check|build ...     # after a history rewrite: an old commit's image, a clone's local work moved onto the
                                                 # rewritten history, the old-history guard, the commit-map/v1 payload (research/commitmap.py)
  research pods check-part <machine|pod-id>      # reference-part gate: name, VRAM vs [families.<fam>] vram_mb, host CPU, load, verdict (exit 3 = variant)
  research pods create <runpod flags> --max-hours H [--first-idle-min 20] [--require-reference-part] [--register --project P] [--allow-duplicate]
                                                 # only under a budget line the guard has read (exit 6); at most one live pod per --name (exit 4
                                                 # exists, 5 no stock, 2 failed); the lease armed at boot and over ssh (pods/lease.py)
  research pods extend TARGET --hours H | lease TARGET   # push the pod's lease to at least now + H / show it
  research pods register NAME --pod-id ID --project P | unregister NAME | registry [import]   # the pod registry: one file per machine (pods/registry.py)
  research pods unpreserved <machine|pod-id> [--older-min N]   # Attempts recorded on that machine that are NOT `preserved` (same predicate as `data preserved`); exit 1 if any
  research pods drain <machine|pod-id> [--force --reason TEXT]      # the report, then terminate ONLY when nothing is unpreserved (override logged)
  research pods guard [--budgets NOTES|FILE] [--dry-run] [--detach]   # the one budgets guard: every line of budgets.toml, re-read each poll
  research pods guard status|stop                # its state file / SIGTERM to exactly its recorded pid
  research env --source TREE [--rev REV] [--json]  # `export PYTHONPATH=...` from TREE's [tool.uv.workspace] members (research.pythonpath)
  research doctor [--role lane|coordinator|infra] [--json]   # can this VM do its job: secrets by name, tokens by status-only probes,
                                                 # ssh, the venv against uv.lock, notes pushes, disk, clock; exit 1 on a finding (research/doctor.py)
  research deploy drift [--on N ...] [--json] | install NODE --by WHO [--ref REF] [PATH ...] [--apply]   # what runs on the Nebius
                                                 # nodes (pods/nebius/deploy.toml) against main; installs from a pushed commit, restarting its units (`ops deploy`, verity_ops/deploy.py)
  research deploy roll PATH --by WHO [--on N ...] [--keys-only] [--apply]   # a file made from the register of machines
                                                 # (/etc/vy/peers), put on every node that lists it: each node takes the list's key first, then each file, one node at a time
  research monitors list|check|run|relay ...     # invariants with an owner, a threshold and an action: node 2's service writes each
                                                 # incident once and its clear once; the relay posts them (research/monitors.py)
  research lean-times [--hours 24] [--until T] [--over 15] [--json]   # each Lean task's wall time, from the store's attempts: records
                                                 # runs and checks' Lean steps, p50/p95/max per kind and package (research/lean_times.py)
  research run-times [--hours 12] [--until T] [--over 10] [--on MACHINE,...] [--json]   # each run's wait to start, setup and run
                                                 # time from its records on the machines, p50/p90/p95 by kind, machine and pool, and
                                                 # each run that waited over 10 min with what it waited behind (research/run_times.py)
  research pods ssh TARGET [--print] [-- CMD...]  # TARGET = machines.toml name | pod id | pod name; the port is looked up, never hard-coded
  research pods sync TARGET [SRC] [--dest DIR]    # rsync the worktree's git-visible files (default /workspace/src), prune what it shipped before
  research pods procs TARGET --comm NAME|--pid N ... [--json]   # whose a process on a machine is: each one's run, what names
                                                 # it (cgroup, runner, session scope), the run's state and who sent it (research/scopemem.py)
  research notes checkpoint LANE STATE TEXT...   # CHECKPOINT <sha> (<HH:MM>Z) [open|blocked|final|superseded] line atop the report
  research notes bind LANE --branch B --worktree DIR --pod NAME   # where the lane works (successors naming a predecessor's)
  research notes status [--pods] [--stale-min 30] [--json]  # per lane: freshest of report/checkpoint/commit/uncommitted edit/pod; STALE (exit 1)
  research notes watch [--every 10] [--pods]     # a line each time a lane goes STALE or comes back
  research agents quiet [--hours 2] [--repo DIR] [--branch NAME ...] [--json]   # a coordinator's workers: each worktree (or branch)
                                                 # with no commit, change or live process for --hours is QUIET (exit 1)
  research launch-request <request.json>         # machine side: claim the run dir, start the detached runner (idempotent per id)
  research mem [--ramlock DIR] [--json]           # machine side: cgroup limit, in use, live reservations, available (research.mem)
  research msg send|close|read|names|traffic|ask-daniel|... [--dry-run]
                                                 # messages between agents, on Slack (research/slack.py; skill using-slack)
  research digest --as LANE [--roster FILE] [--watch N TODO | --unwatch N | --thread NAME TS [--channel KEY] | --show]
                                                 # a coordinator's sync on one screen: doorbells, watched threads, landings, the
                                                 # lane's queue changes, its notes with their results so far, TRIGGERs for watched
                                                 # PRs, and Health: the VM, /workspace, the roster's workers and inboxes, PRs off the
                                                 # queue, finished worktrees' .lake, live runs (research/digest.py)

`run` allocates a run id, writes the v0.2 job record, gives the workload RESEARCH_RUN_ID / RESEARCH_RUN_DIR, and hands execution
to the telemetry harness (timeout, sampler, cancel evidence, classifier, tee'd logs).  The workload's cwd is its run dir, locally and
with --on; `--cwd source` (or `source/SUB`, a relative SUB) runs it in the source root (the invoking directory; with --on, the shipped
tree other runs of the commit share), `--cwd clone` (or `clone/SUB`) in a private `git clone --shared` of the source root at its HEAD,
outside the run dir and removed when the workload exits (research/clone.py), an absolute --cwd as given; job.json run.cwd /
run.cwd_basis record it.  A `--cwd source` workload that builds Lean waits for the tree's lock (research/treelock.py, job.json
run.lean_tree_lock), so two Lean builds never share a `.lake` at once; it takes the lock once it holds its check slot and GPU
lease, never while it waits for either.  It exits with the workload's status; with
--require-result, a zero exit and a missing or invalid result.json exits 65 instead.  So a workload shell script that pipes
without `pipefail`, which exits with the pipe's last command's status, is refused (exit 2) unless --allow-pipe (research/pipefail.py).
Harness flags pass through unchanged
(--tree-sha, --workload-digest, --input name=path, --declared-output, --policy, --no-sampler, ...).  `run` and `fetch --all` refuse
(exit 3) while the runs root's filesystem has less than $RESEARCH_DISK_FLOOR_GB free (default 1.5; 0 turns it off), and name the
eviction that frees it (runs.disk_floor_refusal).
`--on <machine>` ships the tool (and, with --source, a clean git HEAD), stages the request, and has the machine claim the run id
and start the same runner detached; see remote.py.  A machine must be listed in ~/.research/machines.toml for the project.
`--tool` loads a store Tool declaration (research/store/tools_registry.py or dotted.module:NAME): before launch the runner records
conditions, the closure manifest, content-resolved key params, the derivation id and reuse_key into job.json (`store` section);
after the workload exits (any status) it publishes the attempt to the local store (research/store/README.md §4, §10).  `--scratch NAME`
gives the workload a cache dir keyed by reuse_key.  `research data ...` is the store's own surface (research.store.cli / cli_prov).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime, timezone
from pathlib import Path

from . import clone
from . import compare as C
from . import pipefail, record, remote, result, treelock
from . import runs as R
from . import waitcap
from .timefmt import both

EX_DATAERR = 65


def _harness_parser(prog: str) -> argparse.ArgumentParser:
    from .telemetry.run import add_args

    ap = argparse.ArgumentParser(prog=prog, add_help=False, allow_abbrev=False)
    add_args(ap)
    return ap


def _unknown_harness_opts(harness_opts: list[str]) -> list[str]:
    """What `research run` passes on to its runner that the runner's parser doesn't take. A run sent to a machine is parsed
    there, after its tree is shipped, so the launch names these before it ships anything."""
    known = _harness_parser("research run")._option_string_actions
    unknown, i = [], 0
    while i < len(harness_opts):
        o = harness_opts[i]
        act = known.get(o.split("=", 1)[0]) if o.startswith("-") else None
        if act is None:
            unknown.append(o)
        i += 1 if act is None or act.nargs == 0 or "=" in o else 2
    return unknown


def build_job_from(a: argparse.Namespace, command: list[str]) -> dict:
    """Mirror of the job the harness would build for this namespace (telemetry.run.run), so that pre-writing job.json changes
    nothing the harness records.  Kept in one place; if the harness's call changes upstream, change this."""
    from .telemetry.job import build_job, input_ref, sampler_instruments, sha256_file

    policy_sha = sha256_file(a.policy)[0] if a.policy and Path(a.policy).exists() else None
    policy_version = a.policy_version
    if a.policy and Path(a.policy).exists() and not policy_version:
        try:
            import tomllib

            policy_version = tomllib.loads(Path(a.policy).read_text()).get("policy", {}).get("version")
        except Exception:  # noqa: BLE001
            policy_version = None
    return build_job(project=a.project, task=a.task, job=a.job, attempt=a.attempt, lane=a.lane, generation=a.generation, tree_sha=a.tree_sha,
                     release_tag=a.release_tag, workload_digest=a.workload_digest, stage=a.stage, inputs=[input_ref(x) for x in a.input],
                     profile={k: os.environ.get(k) for k in a.profile_key if k in os.environ}, command=command, declared_outputs=a.declared_output,
                     timeout_s=a.timeout, reservation={"gpu": a.reservation_gpu, "host_memory_bytes": a.reservation_host_memory_bytes},
                     policy_version=policy_version, policy_sha256=policy_sha,
                     instruments=sampler_instruments(a.pss_every) if not a.no_sampler else [], cadence_s=a.cadence, pss_every_s=a.pss_every)


def _parse_expect(items: list[str]) -> dict | None:
    if not items:
        return None
    out = {}
    for it in items:
        k, sep, v = it.partition("=")
        if not sep or not k:
            raise SystemExit(f"research run: --expect wants KEY=VALUE, got {it!r}")
        out[k] = v
    return out


def cmd_run(argv: list[str]) -> int:
    clones: list[Path] = []          # the run's `--cwd clone` home once made; removed however `_cmd_run` ends
    try:
        return _cmd_run(argv, clones)
    finally:
        _drop_clone(clones)


def _cmd_run(argv: list[str], clones: list[Path]) -> int:
    started = time.monotonic()                   # --wait's limit counts the launch too: it bounds the whole tool call
    asks_help = "--" not in argv and not {"-h", "--help"}.isdisjoint(argv)
    if "--" not in argv and not asks_help:
        print("research run: the workload command goes after `--`", file=sys.stderr)
        return 2
    i = argv.index("--") if "--" in argv else len(argv)
    opts, command = argv[:i], argv[i + 1 :]
    if not command and not asks_help:
        print("research run: empty command after `--`", file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser(prog="research run", add_help=True, allow_abbrev=False, description=__doc__.split("\n\n")[1])
    ap.add_argument("--runs-dir", default=None, help="registry root (default $RESEARCH_RUNS or ~/.research/runs)")
    ap.add_argument("--on", default=None, metavar="MACHINE",
                    help="run on an existing authorized machine listed in the machines file; `auto`: an agent's suite or build, "
                         "queued onto vy-nebius-2 from this checkout, 4 CPUs, 16 GB and 60 min unless the run says otherwise, or "
                         "a slot of a CPU node's research pool when it starts sooner there (research/auto.py's `spill`: every CPU node); the "
                         "launch says where it went and when it should start. A Lean try or records run (lean_changed.py --try "
                         "FILE, --records PKG; `verity lean try`) goes only to a machine whose kept Lean tree holds its package "
                         "built, and is refused with what each machine lacks where none does. A --cpus N it places takes a slot of at least N "
                         "cores, and one above every slot it reads and node 2's share is refused. A machine that can start no run takes none, and one "
                         "that refuses the launch for that is passed over for the next, the launch saying which and why. A run "
                         "that waits in a pool's line, whatever on, asks again and moves to a pool where a place has stood 2 "
                         "min, while the VM that launched it is up and holds its asker: a VM holds only so many alive at a time "
                         "(research/asker.py's MAX_ASKERS; the launch and `research status RUN` say). So does a run sent by "
                         "name to a machine's research pool (--pool research), unless --stay. A machine the register marks stopped "
                         "(`research pods stopped NAME`) is refused by name, as a launch would start it (`--back` first); `auto` passes "
                         "over it")
    ap.add_argument("--accept-wait", action="store_true",
                    help="with --on auto: queue the run though it isn't expected to start within 10 minutes "
                         "(research/auto.py's START_WITHIN_MIN). Such a launch is warned in one line, or refused once "
                         "auto.REFUSE is on, and this is how it queues anyway")
    ap.add_argument("--project", default=None, help="ownership/resource boundary; required with --on (also recorded by the harness)")
    ap.add_argument("--source", default=None, metavar="GITDIR", help="with --on: ship `git archive HEAD` of this clean checkout; it becomes the source root "
                                                                       "and tree_sha (the workload still runs in its run dir unless --cwd source)")
    ap.add_argument("--of-record", action="store_true",
                    help="with --on: a run whose shipped tree isn't main's (HEAD not on origin/main, or uncommitted changes) is "
                         "not made a trial (VERITY_BENCH_TRIAL=1, writing no point): for a point of record taken from a branch")
    ap.add_argument("--send", action="append", default=[], metavar="FILE", help="with --on: ship this file to $RESEARCH_RUN_DIR/inputs/")
    ap.add_argument("--env", action="append", default=[], metavar="K=V", help="environment for the workload (local or, with --on, on the machine), recorded as "
                                                                                 "the attempt's params.env (values of secret-named keys, "
                                                                                 "of keys ending in _HOST and of FLEET_JUMP redacted)")
    ap.add_argument("--env-host", action="append", default=[], metavar="MACHINE",
                    help="an --env <MACHINE>_HOST=<its host> read here from the register (`research pods env MACHINE`), so the "
                         "launch names the machine and never its address; repeatable, and an --env of the same key decides")
    ap.add_argument("--exclusive", action="store_true", help="with --on: refuse if another research run is live on the machine")
    ap.add_argument("--wait", action="store_true",
                    help="with --on (or --queue): block until the run ends and exit with its rc (else 1; 3 if refused), for at most "
                         f"{waitcap.WAIT_LIMIT_S} s with the launch (20 minutes: no tool call blocks longer): then it stops waiting, "
                         f"cancels nothing, names the check-back command (`research status RUN`) and exits {waitcap.STILL_GOING}. "
                         "Meanwhile it prints each line the run's slot (slot.py, lean_slot.py) says of its wait. Without it, run returns once the machine has started the run, so a loop of launches doesn't serialize them")
    ap.add_argument("--wait-every", type=float, default=30.0, metavar="S", help="with --wait: fetch the run's records every S seconds (30)")
    ap.add_argument("--wait-max", type=float, default=None, metavar="S",
                    help=f"with --wait: stop waiting after S seconds instead of {waitcap.WAIT_LIMIT_S}; never more than {waitcap.WAIT_LIMIT_S}")
    ap.add_argument("--mem-gb", type=float, default=None, metavar="N",
                    help="with --on: admit only if the machine's memory cgroup has N GB free after live reservations (/workspace/ramlock), "
                         "and reserve them for the run, which the workload reads as $RESEARCH_RUN_MEM_GB (a reservation sets no cgroup "
                         "limit); else MemoryNotAvailable (research.mem). With --queue: the job's memory limit "
                         "(its scope's MemoryMax=), required unless --kind names a registered kind, whose shape gives it")
    ap.add_argument("--mem-wait", type=float, default=0.0, metavar="S",
                    help="with --mem-gb: wait up to S seconds for the memory instead of refusing, in line behind older waiters "
                         "(first come first served, research.mem)")
    ap.add_argument("--reservation", default=None, metavar="NAME",
                    help="with --on a Slurm machine: submit the job under this Slurm reservation, in place of its register "
                         "entry's (a reservation is open to the job only inside its window)")
    ap.add_argument("--pend-min", type=int, default=None, metavar="M",
                    help="with --on a Slurm machine: cancel the job if it is still pending after M minutes, in place of "
                         "vcf-job-run.sh's 20; at most 240, so that a job behind others on the node keeps its place "
                         "until they end")
    ap.add_argument("--mem-limit-gb", type=float, default=None, metavar="N",
                    help="state the memory limit the run's record marks it against, N GB, in place of what it asked and 128 GB "
                         "more (128 GB for a run that asked none); never above the machine's own bound on the run. The record "
                         "says it was stated and who stated it (--as, default $RESEARCH_LANE). It limits nothing: the mark says "
                         "whether the run would have been stopped (research.memmark; `research status RUN` prints it)")
    ap.add_argument("--preflight", default=None, metavar="TOOL",
                    help="with --on --source: run TOOL's declared preflight (Tool.preflight) on the machine before this run, as a --tool TOOL "
                         "run does, and refuse the run when it fails")
    ap.add_argument("--job-user", default=None, metavar="USER",
                    help="run the workload as USER (an unprivileged system user) in a transient system unit, with no sudo, no home and "
                         "a clean environment; the runner keeps its records as itself (research.jobuser)")
    ap.add_argument("--job-namespaces", default=None, metavar="LIST",
                    help="with --job-user: the namespace types its unit may make, a comma-separated list of user, mnt and net (default: "
                         "none), for a workload that sandboxes code of its own. Inside a user namespace it makes, the workload holds "
                         "capabilities over the mount and network namespaces made there, and so reaches kernel code only root "
                         "otherwise does; the unit's own limits stay (research.jobuser)")
    ap.add_argument("--pool", default=None, metavar="NAME",
                    help="with --on --source: run in the machine's NAME pool (`research`: any lane's research runs on vy-nebius-cpu-1, "
                         "on cores no check slot holds; `proofs`): the run takes a slot there and its cwd is its source, or "
                         "with --cwd clone a private clone of it, for a job that writes into the tree (a Lean check that rewrites a lock); "
                         "its --timeout counts from taking the slot, after a wait of up to --pool-wait for one. It waits by the "
                         "machine's own slot.py, `main`'s as installed there, and by its source's only where the machine has none")
    ap.add_argument("--pool-wait", type=float, default=None, metavar="S",
                    help="with --pool: how long to wait in the pool's line for a slot before exiting 75 unrun (default 4 h)")
    ap.add_argument("--slot", default=None, metavar="NAME",
                    help="with --pool: take the slot NAME of the pool's slots file and no other, waiting for it alone; refused at "
                         "launch where the machine's slots file has no such line")
    ap.add_argument("--end", default=None, metavar="UTC",
                    help="with --on MACHINE and --timeout: a booked period's end, an ISO time in UTC ending in Z "
                         "(2026-11-19T05:00:00Z). Refused at launch unless --timeout fits before it; a --pool run gives up its "
                         "wait (exit 75, naming the end) the moment less than its --timeout is left, and once started its bound "
                         "is the lesser of --timeout and the time left")
    ap.add_argument("--stay", action="store_true",
                    help="with --on MACHINE: this machine and no other. Without it, a run in MACHINE's research pool that "
                         "asks no GPUs carries a pair and leaves an asker, which moves it to another machine's research pool "
                         "where a place has stood, as it does a run `--on auto` placed (research/asker.py). Say it for a run "
                         "that fills or reads that machine's own caches, or whose output its caller reads there by its run id")
    ap.add_argument("--as", dest="lane", default=os.environ.get("RESEARCH_LANE"), metavar="LANE",
                    help="with --pool: the lane the slot names; with --mem-limit-gb: who states it (default $RESEARCH_LANE)")
    q = ap.add_argument_group("the queue (--queue): the one queue over the shared nodes (infra/cluster) places and runs the job; "
                                   "--on then pins its node, and --mem-gb is its memory")
    q.add_argument("--queue", action="store_true", help="hand the job to the queue instead of running it on a named machine (needs --source)")
    q.add_argument("--class", dest="queue_class", default="work", metavar="P", help="its priority class (the description's [priorities]; default work)")
    q.add_argument("--gpus", type=int, default=None, metavar="N",
                   help="with --queue: default its kind's (else 0). With --on MACHINE alone: on a machine whose GPUs gpu-lease hands out, "
                        "the workload waits first come first served for N of them (`gpu-lease N --wait`; the wait counts against "
                        "--timeout); a run without --gpus sees no GPU there")
    q.add_argument("--card", action="append", default=[], metavar="N[,N...]",
                   help="with --on MACHINE or --queue: the run's GPUs are exactly these card indices (repeatable, or a comma "
                        "list), leased through gpu-lease's --on, so CUDA_VISIBLE_DEVICES and GPU_LEASE_UUID in the job are "
                        "theirs; --gpus, if given, must be their count")
    q.add_argument("--timed", action="store_true",
                   help="a measurement whose time is the result: a --pool run's workload is not niced (pool runs otherwise "
                        "run under `nice -n 19`, yielding to the checks), its gpu-lease lease (--gpus or --card) is a timed "
                        "one (`gpu-lease --timed`: the node is kept quiet while it is held), and on --queue the job is a "
                        "quiet one (the node's owner only)")
    q.add_argument("--gpu-model", default=None, metavar="M", help="e.g. rtx-pro-6000; a node with other GPUs is never chosen")
    q.add_argument("--cpus", type=int, default=None, metavar="N", help="default: its kind's (else 1); also the workload's OMP, OpenBLAS, MKL and NumExpr threads unless --env sets them")
    q.add_argument("--max-min", type=int, default=None, metavar="M",
                   help="its longest run in minutes, which the GPU lease enforces (default --timeout, else its kind's max_wall_min); "
                        "without --timeout, a GPU job's runner also allows GPU_WAIT_MIN for the lease to be granted")
    q.add_argument("--kind", dest="queue_kind", default="adhoc", metavar="K",
                   help="what the job is: a kind in infra/cluster/kinds/<owner>.toml supplies its shape, time and question (default adhoc)")
    q.add_argument("--question", default=None, metavar="Q", help="the research question it answers, recorded (default: its kind's)")
    q.add_argument("--disk-gb", type=float, default=None, metavar="N",
                   help="the disk it will write: held on the machine while N more GB would fill the disk past 80%% (released at "
                        "75%%); default its kind's disk_gb, else 20")
    q.add_argument("--phase", dest="queue_phase", choices=("cpu", "gpu"), default=None,
                   help="the phase this run is (default: gpu with --gpus, else cpu); a GPU is booked only for a gpu phase, and only "
                        "around the workload, so the runner's custody runs in the CPU allocation")
    q.add_argument("--preemptible", action="store_true", help="it may be stopped for higher-ranked work and requeued (a guest's must be)")
    q.add_argument("--gpu-host", action="store_true",
                   help="a job without --gpus whose workload takes its GPUs with gpu-lease itself, around each GPU step, with "
                        "GPU_LEASE naming the node's lease tool")
    ap.add_argument("--id", default=None, help="use this run id (rYYYYMMDD-HHMMSS-xxxx) instead of allocating one")
    ap.add_argument("--claimed", action="store_true", help=argparse.SUPPRESS)          # machine side: the dir was created by launch-request
    ap.add_argument("--cost-json", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--remote-json", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--exclusive-lock", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--custody-dir", default=None, help=argparse.SUPPRESS)   # machine side: the minted key + store.toml (store.custody)
    ap.add_argument("--store-read-dir", default=None, help=argparse.SUPPRESS)   # machine side: --store-read's key, deleted when the workload ends
    ap.add_argument("--store-read", action="store_true",
                    help="with --on: the workload gets a read-only key to the store's remote (RESEARCH_STORE_CONFIG and AWS_* in its "
                         "environment, minted here like custody's and deleted when it ends), so its `research data fetch` works on a "
                         "machine whose local store lacks the artifact; needs run custody (the default)")
    ap.add_argument("--custody-r2", dest="custody_r2", action="store_true", default=None,
                    help="with --on (the default there): the machine publishes the attempt and every run file (logs included) to the "
                         "store's remote with a key minted here, so custody does not depend on this machine (store.custody)")
    ap.add_argument("--no-custody-r2", dest="custody_r2", action="store_false",
                    help="with --on: no run custody on the remote; the records stay on the machine until `research fetch --all`")
    ap.add_argument("--custody-ttl", default=None, metavar="TTL", help="with --custody-r2: the minted key's lifetime, <n>[s|m|h|d], a bare number in seconds "
                                                                       "(default 6h, at most 24h; it must outlast the run and its upload: a --timeout over "
                                                                       "6h needs it, and one the --timeout outlives is refused; a --pool run's default "
                                                                       "also covers its wait for a slot)")
    ap.add_argument("--run-record", action="store_true",
                    help="a local run: the attempt also carries every run file (logs included; what custody keeps) as its run record, as an "
                         "--on run's custody does: for a pod whose run dir nothing else preserves (store.custody)")
    ap.add_argument("--expect", action="append", default=[], metavar="K=V", help="expected workload fingerprint entry (recorded separately from what the workload observes)")
    ap.add_argument("--require-result", action="store_true", help="a zero exit without a valid result.json exits 65")
    ap.add_argument("--stage", default="run", help="stage name recorded in the job (default: run)")
    ap.add_argument("--tool", default=None, metavar="NAME|module:NAME",
                    help="store Tool declaration (research.store): closure manifest, key params, derivation and reuse_key are computed before launch, "
                         "the attempt is published after")
    ap.add_argument("--scratch", action="append", default=[], metavar="NAME",
                    help="tool cache dir under <store>/scratch/<reuse_key>/NAME (cold per commit, on purpose); `triton` exports TRITON_CACHE_DIR, "
                         "any other NAME exports RESEARCH_SCRATCH_<NAME>")
    ap.add_argument("--campaign", default=os.environ.get("RESEARCH_CAMPAIGN"), help="campaign recorded in the attempt's conditions (default $RESEARCH_CAMPAIGN)")
    ap.add_argument("--local-only", default=os.environ.get("RESEARCH_LOCAL_ONLY") or None, metavar="REASON",
                    help="a local run whose store has no usable remote refuses (exit 3): its records would stay on this disk and nothing "
                         "would preserve them. REASON says what does instead; it is printed and recorded in job.json (default "
                         "$RESEARCH_LOCAL_ONLY). A usable remote is pushed to either way; --on MACHINE gets custody on the remote instead")
    ap.add_argument("--machine", default=None, metavar="NAME",
                    help="with --local-only: the registered machine this run is already on (a Slurm job's node): the workload gets "
                         "RESEARCH_MACHINE=NAME and, where the register here holds NAME's [properties], their copy as inputs/NAME.toml")
    ap.add_argument("--source-identity", default=None, help=argparse.SUPPRESS)   # machine side: JSON {commit, tree, dirty} of the shipped source
    ap.add_argument("--allow-pipe", action="store_true",
                    help="run a workload whose shell script pipes without `pipefail` (`bash -lc 'a | tee f'`), which is refused "
                         "otherwise: the run's exit code is then the pipe's last command's, whatever failed before it "
                         "(research/pipefail.py)")
    ap.add_argument("--cold-lean-build", default=None, metavar="REASON",
                    help="with --on or --queue: run a raw `lake build` of an analysis package (under security/), which is refused "
                         "otherwise: it builds Mathlib cold, where `verity lean try FILE --on auto` (an edit loop) and "
                         "`tools/verity/lean/lean_changed.py --records PKG` (records) restore it from a kept tree. REASON says "
                         "why it builds cold, and is recorded in job.json")
    ns, harness_opts = ap.parse_known_args(opts)
    ns.started = started
    if not ns.claimed and remote.flag_value(harness_opts, "--lane") is None and (lane := launching_lane(ns.lane)):
        harness_opts = [*harness_opts, "--lane", lane]
    from . import launcher

    if why := launcher.refusal(ns.source):
        print(why, file=sys.stderr)
        return 2
    if not ns.claimed and not ns.allow_pipe and (why := pipefail.refusal(command)):
        print(f"research run: refused: {why}", file=sys.stderr)
        return 2
    if (ns.on or ns.queue) and not ns.claimed and not ns.cold_lean_build \
            and (at := treelock.analysis_build(command, remote.flag_value(harness_opts, "--cwd"))):
        print(f"research run: refused: the workload runs a raw `lake build` of an analysis package ({at}), which builds it and "
              "Mathlib cold in the run's tree, where the Lean tools restore them from a kept tree on the node: for an edit loop, "
              "`verity lean try FILE --on auto`; for records, `python3 tools/verity/lean/lean_changed.py --records PKG --update`. "
              "A cold build on purpose: --cold-lean-build REASON (recorded in job.json)", file=sys.stderr)
        return 2
    if ns.id is not None and not ns.claimed:
        from .store import ids as store_ids

        if not store_ids.is_run_id(ns.id):
            print(f"research run: --id {ns.id!r} is not a run id (rYYYYMMDD-HHMMSS-xxxx, x hex): the store refuses its "
                  "attempt, so nothing the run writes, its coins included, would be preserved; omit --id to get one",
                  file=sys.stderr)
            return 2
    if not ns.claimed and (unknown := _unknown_harness_opts(harness_opts)):
        print(f"research run: unrecognized arguments: {' '.join(unknown)}: neither `research run` nor the runner it starts takes "
              "them, here or on a machine (`research run --help`; the runner's are research/telemetry/run.py's add_args)",
              file=sys.stderr)
        return 2
    if ns.env_host:
        from .pods import registry

        try:
            hosts = registry.host_env(ns.env_host)
        except remote.Refused as e:
            print(f"research run: --env-host: {e}", file=sys.stderr)
            return 2
        ns.env = [*(f"{k}={v}" for k, v in hosts.items()), *ns.env]
    if ns.job_namespaces is None:
        ns.job_namespaces = ()
    else:
        from . import jobuser

        try:
            if not ns.job_user:
                raise jobuser.Refused("--job-namespaces lists what a job user's unit may make (--job-user USER); without one the "
                                      "workload runs as the runner, in no unit")
            ns.job_namespaces = jobuser.check_namespaces(ns.job_namespaces)
        except jobuser.Refused as e:
            print(f"research run: {e}", file=sys.stderr)
            return 2
    if ns.wait_max is not None:
        try:
            if not ns.wait:
                raise waitcap.OverLimit("--wait-max is for --wait")
            waitcap.max_s(ns.wait_max)
        except waitcap.OverLimit as e:
            print(f"research run: {e}", file=sys.stderr)
            return 2
    if ns.mem_limit_gb is not None and not (ns.mem_limit_gb > 0 and ns.lane):
        print("research run: --mem-limit-gb N states the run's memory limit: N GB, above 0, and the run's record says who stated "
              "it, so name yourself with --as NAME (or $RESEARCH_LANE)", file=sys.stderr)
        return 2
    if (ns.on or ns.queue) and not ns.claimed and (why := _short_bare_timeout(harness_opts)):
        print(f"research run: refused: {why}", file=sys.stderr)
        return 2
    if ns.accept_wait and ns.on != "auto":
        print("research run: --accept-wait is for --on auto, whose launch it lets queue past its 10 minutes", file=sys.stderr)
        return 2
    if ns.stay and (ns.on in (None, "auto") or ns.queue):
        print("research run: --stay is for --on MACHINE, a machine named by its name: `--on auto` and the queue choose one",
              file=sys.stderr)
        return 2
    if ns.slot and not ns.pool:
        print("research run: --slot NAME is a slot of a pool: give the pool with --pool POOL (and its machine with --on MACHINE)",
              file=sys.stderr)
        return 2
    if ns.end and (ns.queue or ns.on in (None, "auto")):
        print("research run: --end is a booked period's end on a machine you name (--on MACHINE): the queue and `--on auto` "
              "choose when and where a run starts", file=sys.stderr)
        return 2
    try:
        ns.card = _cards(ns.card)
    except ValueError as e:
        print(f"research run: {e}", file=sys.stderr)
        return 2
    if ns.card and ns.gpus is not None and ns.gpus != len(ns.card):
        print(f"research run: --gpus {ns.gpus} and --card {','.join(map(str, ns.card))} ({len(ns.card)} card(s)) disagree: "
              f"give --card alone, or --gpus {len(ns.card)}", file=sys.stderr)
        return 2
    if (ns.card or ns.timed) and not (ns.on or ns.queue):
        print("research run: --card and --timed are for a run on a machine (--on MACHINE) or the queue's (--queue); a local "
              "run takes no lease", file=sys.stderr)
        return 2
    if ns.timed and not (ns.queue or ns.on == "auto" or ns.pool or ns.gpus or ns.card):
        print("research run: --timed un-nices a --pool run and makes a --gpus or --card lease a timed one; this run has "
              "neither, so give --pool, --gpus or --card", file=sys.stderr)
        return 2
    if ns.card and ns.gpus is None:
        ns.gpus = len(ns.card)
    if ns.on == "auto" and (why := _auto_placement(ns, harness_opts)):
        print(f"research run --on auto: {why}", file=sys.stderr)
        return 2
    if ns.machine and (ns.on or ns.queue or not ns.local_only):
        print("research run: --machine NAME names the machine a --local-only run is already on (a Slurm job's node); --on NAME "
              "names the machine itself", file=sys.stderr)
        return 2
    if ns.on not in (None, "auto") and not ns.claimed and (m := _slurm_machine(ns.on)):
        from .pods import slurm

        return slurm.launch(ns, harness_opts, command, m)
    if ns.pend_min is not None:
        print("research run: --pend-min is how long a Slurm machine's job may stay pending: drop it for a machine of ours",
              file=sys.stderr)
        return 2
    if ns.reservation is not None:
        print("research run: --reservation names a Slurm machine's reservation: drop it for a machine of ours", file=sys.stderr)
        return 2
    if ns.on not in (None, "auto") and not ns.queue and not ns.claimed and (why := _stopped_refusal(ns.on)):
        print(f"research run: refused: {why}", file=sys.stderr)
        return 2
    if getattr(ns, "auto", False):
        _auto_size(ns, harness_opts, command)
        from . import auto

        mem = ns.mem_gb if ns.mem_gb is not None else AUTO_MEM_GB
        if why := auto.below_floor(Path(ns.source), command, ns.env, mem):
            print(f"research run --on auto: refused: {why}", file=sys.stderr)
            return 2
        return _auto_launch(ns, harness_opts, command, clones)
    return _run_placed(ns, harness_opts, command, clones)


def _stopped_refusal(name: str) -> str | None:
    """Why a run sent by name at machine `name` is refused, or None: the register marks it stopped (`registry.left_out`, the one
    reading of `stopped_since`), and a launch there would start it again."""
    from .pods import registry

    entry = registry.recorded(name, remote.machines_path()) or {}
    if out := registry.left_out({"stopped_since": entry.get("stopped_since")}, 0):
        return (f"{name} is marked {out} (the register): it was stopped on purpose, and a run sent at it by name would start it. "
                f"Send the run with --on auto, or, if you mean to start it, run `research pods stopped {name} --back` first.")
    return None


def _cards(given: list[str]) -> list[int]:
    """`--card`'s card indices, each given once, in the order given: ValueError, with the form, on anything else."""
    cards = [c.strip() for g in given for c in g.split(",")]
    if not all(re.fullmatch(r"\d{1,3}", c) for c in cards):
        raise ValueError(f"--card {','.join(given)}: a card is its index (0, 1, ...), repeated or comma-separated")
    if len(set(cards)) < len(cards):
        raise ValueError(f"--card {','.join(given)} names a card twice")
    return [int(c) for c in cards]


def launching_lane(as_lane: str | None) -> str | None:
    """The lane a run's job.json records when its launch gives no `--lane`, and so the owner of its retention record: the
    launcher's $TELEMETRY_LANE, else `--as` (default $RESEARCH_LANE), as a handle without its @; None when neither names one."""
    from . import settings

    lane = (settings.get("TELEMETRY_LANE") or as_lane or "").strip().lstrip("@")
    return lane or None


def _named_asks(ns: argparse.Namespace, command: list[str]) -> dict | None:
    """What a run sent by name to the pool `--on auto` spills to (`--on MACHINE --pool research`) asks of `auto`, for its
    launch's asker to ask it again (research.asker): a slot of any size, as slot.py gives it one on MACHINE, its --mem-gb and
    its Lean pool. None for a run that stays: one whose launch says `--stay`, one that asks GPUs (`auto` reads none), one
    that names its slot (`--slot`, the machine's), and one in any other pool (`auto` reads none)."""
    from . import auto

    if ns.stay or ns.pool != auto.SPILL_POOL or ns.gpus or ns.slot:
        return None
    needs = auto.lean_package(command, Path(ns.source) if ns.source else None, ns.env)
    return {"cpus": 1, "mem_gb": ns.mem_gb or 0, "lean": auto.lean_pool(command, ns.env), "needs": needs._asdict() if needs else None}


def _run_placed(ns: argparse.Namespace, harness_opts: list[str], command: list[str], clones: list[Path]) -> int:
    """`research run` once its place is settled: here, on --on's machine, on the queue's, or where `--on auto` sent it. A run dir
    it took (`_take_run_dir`) that no run wrote in is removed as it returns. A run not claimed takes SIGTERM as SystemExit (exit
    143) until then, so a launcher stopped that way removes it too; the handler it had before is put back. SIGKILL leaves it.
    A machine whose request or run dir of the id is another launch's (remote.RunIdTaken) has the run dir here removed; a launch
    that picked its id and was not booked under it by the queue then starts over from where it began with a new id, at most
    FRESH_ID_TRIES times, and any other is refused (exit 3)."""
    import signal
    import threading

    own = not ns.claimed and threading.current_thread() is threading.main_thread()
    before = signal.signal(signal.SIGTERM, _exit_on_sigterm) if own else None
    start = None if ns.claimed or ns.id or ns.queue else copy.deepcopy(ns)
    tried = 0
    try:
        while True:
            try:
                return _run_placed_in(ns, list(harness_opts), list(command), clones)
            except remote.RunIdTaken as e:
                tried += 1
                if (taken := getattr(ns, "taken_dir", None)) is not None:
                    (taken / "remote.json").unlink(missing_ok=True)
                    R.drop_run_dir(taken)
                if start is None or tried >= R.FRESH_ID_TRIES:
                    print(f"research run --on {ns.on}: refused: {e}", file=sys.stderr)
                    return 3
                print(f"research run --on {ns.on}: run id {ns.id} is another launch's there; launching again with a new id",
                      file=sys.stderr)
                vars(ns).clear()
                vars(ns).update(vars(copy.deepcopy(start)))
    except R.RunDirTaken as e:
        print(f"research run: {e}", file=sys.stderr)
        return 2
    finally:
        if (taken := getattr(ns, "taken_dir", None)) is not None:
            R.drop_run_dir(taken)
        if own:
            signal.signal(signal.SIGTERM, signal.SIG_DFL if before is None else before)


def _exit_on_sigterm(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def _slurm_machine(name: str) -> dict | None:
    """Machine `name`'s record where the register here holds it as a Slurm cluster's node, else None. It reads that one file
    and syncs nothing, so a launch on any other machine loads the register only where it always did."""
    from .pods import registry

    m = registry.recorded(name, remote.machines_path())
    return m if m and m.get("provider") == "slurm" and not registry.validate(name, m) else None


def _copy_properties(name: str, run_dir: Path) -> None:
    """A --local-only --machine run's inputs/NAME.toml: NAME's [properties] where the register here holds its record (on a Slurm
    job's node, the copy the payload carries)."""
    from .pods import registry

    if props := registry.recorded_properties(name, remote.machines_path()):
        (run_dir / "inputs").mkdir(exist_ok=True)
        (run_dir / "inputs" / f"{name}.toml").write_text(props)


def _take_run_dir(ns: argparse.Namespace, root: Path) -> Path:
    """The run's dir, made now (`runs.take_run_dir`: --id's, else a fresh id's) and kept on `ns` with its id, so each step of
    the launch that needs it before the next gets the same one."""
    if getattr(ns, "taken_dir", None) is None:
        ns.taken_dir = R.take_run_dir(root, ns.id)
        ns.id = ns.taken_dir.name
    return ns.taken_dir


def _run_placed_in(ns: argparse.Namespace, harness_opts: list[str], command: list[str], clones: list[Path]) -> int:
    if ns.claimed:
        _survive_stray_signals()
    mem_reservation = os.environ.pop("RESEARCH_MEM_RESERVATION", None) if ns.claimed else None    # research.mem: this runner's, not the workload's
    if ns.run_record and (ns.on or ns.queue):
        print("research run: --run-record is for a local run; --on MACHINE and --queue keep every run file through their custody "
              "(--custody-r2, the default there)", file=sys.stderr)
        return 2
    if (ns.on or ns.queue) and (why := remote.pss_bound_problem(harness_opts, Path(ns.source).expanduser() if ns.source else None)):
        print(f"research run: refused: {why}", file=sys.stderr)
        return 3
    end_left = None
    if ns.end and not ns.claimed:
        from .pods.nebius import slot_only  # noqa: PLC0415

        try:
            end_left = slot_only.end_left(ns.end, wall_clock())
            bound = remote.timeout_seconds(remote.flag_value(harness_opts, "--timeout"))
        except ValueError as e:
            print(f"research run: {e}", file=sys.stderr)
            return 2
        fits = f"at most {max(math.floor(end_left), 0)} s" if end_left >= 1 else "none: give a later --end"
        if bound is None:
            print(f"research run: --end {ns.end} bounds a run by its --timeout, which it must fit before the end: give "
                  f"--timeout ({fits})", file=sys.stderr)
            return 2
        if bound > end_left:
            print(f"research run: refused: --timeout {bound:g} s does not fit before --end {ns.end}, "
                  f"{max(end_left, 0):.0f} s from now: give a --timeout of {fits}, or a later --end", file=sys.stderr)
            return 2
    if ns.pool:
        from .pods.nebius import slot_only  # noqa: PLC0415

        cwd = remote.flag_value(harness_opts, "--cwd")
        why = ("is for --on, not --queue" if ns.queue
               else "needs --on MACHINE and --source (the tree's slot.py runs where the machine has none)" if not (ns.on and ns.source)
               else "needs a lane: --as LANE or $RESEARCH_LANE" if not ns.lane
               else f"runs from its source or a clone of it (the tree's slot.py, where it runs, is named from there), not --cwd {cwd}"
               if cwd not in (None, "source", "clone") else None)
        if why:
            print(f"research run: --pool {why}", file=sys.stderr)
            return 2
        try:
            timeout = remote.timeout_seconds(remote.flag_value(harness_opts, "--timeout"))
            wait_s = ns.pool_wait if ns.pool_wait is not None else slot_only.POOL_WAIT_S
            if end_left is not None:
                # slot.py leaves the line by the end itself; this keeps the runner's own timeout (wait plus bound) inside it
                wait_s = max(min(wait_s, end_left - timeout), 1)
            if asks := getattr(ns, "asks", None) or _named_asks(ns, command):
                # a run that may move carries a pair, its own id, so its late twin can take it from this line (research.asker)
                _take_run_dir(ns, R.runs_root(ns.runs_dir))
                ns.asks = asks
                asks["wait_s"] = wait_s
            command = slot_only.in_pool(ns.pool, ns.lane, command, timeout, wait_s, twin=ns.id if asks else None, end=ns.end,
                                        slot=ns.slot, timed=ns.timed)
            if budget := getattr(ns, "budget_gb", None):       # slot.py's own option, before the `--` that ends them
                from . import suite_size  # noqa: PLC0415

                command[(at := command.index("--")):at] = [suite_size.BUDGET_OPT, f"{budget:g}"]
        except ValueError as e:
            print(f"research run: --pool: {e}", file=sys.stderr)
            return 2
        if timeout:
            harness_opts = [*harness_opts, "--timeout", f"{wait_s + timeout:g}"]
            print(f"research run: --pool {ns.pool}: --timeout {timeout:g} s counts from taking a slot (slot.py --run-max); it waits "
                  f"up to {wait_s / 60:g} min for {f'slot {ns.slot}' if ns.slot else 'one'} (--pool-wait"
                  f"{f'; less, once under its --timeout is left before --end {ns.end}' if ns.end else ''}), then exits 75 "
                  "without running", file=sys.stderr)
            if ns.custody_ttl is None and ns.custody_r2 is not False and (ttl := _pool_custody_ttl(wait_s + timeout)):
                ns.custody_ttl = ttl
                print(f"research run: --pool {ns.pool}: its custody key lives {ttl}, past the wait for a slot and the run after it "
                      "(--custody-ttl gives another)", file=sys.stderr)
        if ns.mem_gb is not None:
            # the slot admits and reserves the run, not a launch-time reservation, which was held through the wait for a slot
            # beside the slot's once it ran, so a few waiting runs drove admission below zero; the slot takes the larger of its
            # mem= and this (a 450 GB run in a 193 GB slot reserves 450)
            ns.env = [*ns.env, f"CHECK_RUN_MEM_GB={ns.mem_gb:g}"]
            print(f"research run: --pool {ns.pool}: --mem-gb {ns.mem_gb:g} goes to the slot, which waits for and reserves the larger of "
                  "its own mem= and that" + (f", and gives the run {budget:g} GB to plan its processes on" if budget else ""),
                  file=sys.stderr)
            ns.mem_gb = None
        if cwd is None:
            harness_opts = [*harness_opts, "--cwd", "source"]
    if ns.queue:
        try:
            harness_opts = _normalize_timeout(harness_opts)
        except ValueError as e:
            print(f"research run: --timeout: {e}", file=sys.stderr)
            return 2
        return _run_queued(ns, harness_opts, command)
    queue_only = [flag for flag, given in (("--gpus", ns.gpus is not None and not ns.on), ("--cpus", ns.cpus is not None),
                                           ("--gpu-model", ns.gpu_model), ("--max-min", ns.max_min is not None),
                                           ("--kind", ns.queue_kind != "adhoc"), ("--question", ns.question),
                                           ("--phase", ns.queue_phase), ("--class", ns.queue_class != "work"),
                                           ("--preemptible", ns.preemptible), ("--gpu-host", ns.gpu_host),
                                           ("--disk-gb", ns.disk_gb is not None))
                  if given]
    if queue_only:
        print(f"research run: {', '.join(queue_only)} declare a job to the queue and mean nothing without --queue"
              + ("; without it a run's longest time is --timeout (`--timeout 2h`)" if ns.max_min is not None else ""), file=sys.stderr)
        return 2
    if ns.mem_gb is not None and not ns.on:
        print("research run: --mem-gb admits a run on a shared machine (--on MACHINE); a local run has no reservation to take", file=sys.stderr)
        return 2
    if ns.preflight and not (ns.on and ns.source):
        print("research run: --preflight runs a tool's preflight on the machine, from the tree --source ships (--on MACHINE --source GITDIR)",
              file=sys.stderr)
        return 2
    if ns.store_read and not ns.on:
        print("research run: --store-read hands a machine's workload a read-only store key (--on MACHINE); here the store's own "
              "config already applies", file=sys.stderr)
        return 2
    if (ns.custody_r2 or ns.custody_ttl) and not ns.on:
        print("research run: --custody-r2 / --custody-ttl are for --on MACHINE (a local run's records are already on this disk: "
              "`research data custody RUN --publish` puts them on the remote)", file=sys.stderr)
        return 2
    if ns.custody_r2 is False and ns.custody_ttl:
        print("research run: --custody-ttl is the lifetime of the --custody-r2 key; --no-custody-r2 mints none", file=sys.stderr)
        return 2
    try:
        harness_opts = _normalize_timeout(harness_opts)
    except ValueError as e:
        print(f"research run: --timeout: {e}", file=sys.stderr)
        return 2
    if ns.on and ns.custody_r2 is not False:
        why = _custody_ttl_problem(ns.custody_ttl, harness_opts)
        if why:
            print(f"research run: {why}", file=sys.stderr)
            return 2
        if note := _custody_ttl_warning(ns.custody_ttl, harness_opts):
            print(f"research run: warning: {note}", file=sys.stderr)
    if ns.project:
        harness_opts = ["--project", ns.project, *harness_opts]
    root = R.runs_root(ns.runs_dir)
    if not ns.claimed and (why := R.disk_floor_refusal(root)):
        print(f"research run: refused: {why}", file=sys.stderr)
        return 3
    if ns.on:
        return _run_remote(ns, root, harness_opts, command)
    run_dir = root / ns.id if ns.claimed else _take_run_dir(ns, root)     # a claimed run's dir is its launch request's
    run_id = run_dir.name
    job_pw = job_dir = None
    if ns.job_user:
        from . import jobuser

        try:
            job_pw = jobuser.check_user(ns.job_user)
            job_dir = jobuser.check_run_dir(run_dir, run_id)
        except jobuser.Refused as e:
            print(f"research run: refused: {e}", file=sys.stderr)
            return 3
    # a claimed run's custody was settled by its launcher (--custody-r2, or --no-custody-r2 and `research fetch --all`)
    no_remote = None if ns.claimed else _no_usable_remote()
    if no_remote and not ns.local_only:
        print(f"research run: refused: this store has no usable remote ({no_remote}), so the run's records would stay on this disk "
              f"and nothing would preserve them. Run it with --on MACHINE (custody on the store's remote), give this store a remote "
              f"(~/.research/store.toml [remote], or R2_ENDPOINT, R2_BUCKET and AWS_* in the environment), or name what preserves "
              f"it with --local-only REASON ($RESEARCH_LOCAL_ONLY)", file=sys.stderr)
        return 3
    if no_remote:
        print(f"research run: no usable remote ({no_remote}); --local-only: {ns.local_only}", file=sys.stderr)
    if ns.machine:
        ns.env = [*ns.env, f"RESEARCH_MACHINE={ns.machine}"]
    env_map = _parse_env(ns.env)
    if env_map is None:
        return 2
    if ns.claimed and not env_map:
        env_map = _request_env(ns.remote_json)
    workload_env = {**result.env_defaults(os.environ), **env_map}   # every job's defaults, under --env, which still decides
    from .telemetry.job import address_names, hide, hide_addresses

    hide({**address_names(workload_env, None if ns.claimed else _registered_addresses(), command),
          **((_request(ns.remote_json).get(remote.HIDDEN_ADDRESSES) or {}) if ns.claimed else {})})
    if ns.claimed and (run_dir / "job.json").exists():
        print(f"research run: {run_dir} already exists; a rerun gets a fresh id", file=sys.stderr)
        return 2
    hp = _harness_parser("research run")
    try:
        a = hp.parse_args(["--attempt-dir", str(run_dir), "--stage", ns.stage, "--job", run_id, *harness_opts])
    except SystemExit:
        return 2
    if ns.claimed and not os.environ.get("RESEARCH_STORE"):
        os.environ["RESEARCH_STORE"] = str(root.parent / "store")     # machine side: the store lives beside the runs, <root>/store (what `data pull` reads)
    cwd_basis = _resolve_cwd(a)
    remote_info = json.loads(ns.remote_json) if ns.remote_json else None
    clone_rec = None
    clone_env: dict[str, str] = {}
    if cwd_basis == "clone":
        try:
            clone_rec, clone_env = _make_clone(a, ns, root, run_id, remote_info, clones)
        except clone.Refused as e:
            return _refuse(ns, run_dir, run_id, f"--cwd {a.cwd}: {e}", "CloneRefused", mem_reservation)
    try:
        prep = _prepare_store(ns, a, command, run_id, run_dir, workload_env)
    except (ImportError, LookupError, TypeError) as e:
        print(f"research run: --cwd {a.cwd} / --tool {ns.tool}: {e}", file=sys.stderr)
        return 2
    if no_remote:
        prep["section"]["local_only"] = {"reason": ns.local_only, "no_remote": no_remote}
    prep["section"] = hide_addresses(prep["section"])
    if a.cwd is None:
        # the workload runs in its own run dir, locally and on a machine (a relative `> result.json` used to land in the checkout, and
        # on a machine in <root>/src/<sha>/, which every run of that commit shares: concurrent runs raced on it)
        a.cwd = str(run_dir)
    source_root = Path.cwd()
    tree_lock = treelock.lock_path(root, source_root) if cwd_basis == "source" and treelock.builds_lean(command) else None
    run_dir.mkdir(parents=True, exist_ok=True)
    if ns.machine:
        _copy_properties(ns.machine, run_dir)
    _place_dirty_capture(prep, run_dir)
    cost = json.loads(ns.cost_json) if ns.cost_json else None
    if ns.claimed and remote_info is not None:
        try:
            remote_info["tool_running"] = remote.check_tool(remote_info.get("tool_identity"))
        except remote.ResearchVersionMismatch as e:
            return _refuse(ns, run_dir, run_id, str(e), type(e).__name__, mem_reservation)
    job = record.extend_job(build_job_from(a, command), run_id=run_id, runs_root=root, expected_fingerprint=_parse_expect(ns.expect),
                            cost=cost, remote=remote_info, store=prep["section"], cwd={"path": a.cwd, "basis": cwd_basis})
    if ns.job_user:
        job["run"]["job_user"] = ns.job_user
        if ns.job_namespaces:
            job["run"]["job_namespaces"] = list(ns.job_namespaces)
    if clone_rec:
        job["run"]["cwd_clone"] = clone_rec
    if tree_lock:
        job["run"]["lean_tree_lock"] = str(tree_lock)
    if ns.cold_lean_build:
        job["run"]["cold_lean_build"] = ns.cold_lean_build
    try:                                                          # which build each installed binary is (binprov.py); never stops a run
        from .binprov import snapshot

        if bins := snapshot():
            job["run"]["binaries"] = bins
    except Exception as e:  # noqa: BLE001
        job["run"]["binaries_error"] = f"{type(e).__name__}: {e}"
    from .telemetry.job import write_json_atomic
    from .telemetry.run import run as harness_run

    write_json_atomic(run_dir / "job.json", hide_addresses(job))
    if ns.claimed and remote_info and remote_info.get("request"):
        remote.ack_launch(Path(remote_info["request"]).parent / remote.LAUNCH_ACK, remote.FIRST_RECORD)
    os.environ.update(result.env_for(run_id, run_dir, source_sha=getattr(a, "tree_sha", None)))
    os.environ.update(prep["env"])
    # --env is the workload's: set for the harness (which spawns it with this environment), then restored so the store publish below
    # runs with the caller's environment (a workload-only AWS_* must not become the push credentials)
    apply_env = {k: v for k, v in workload_env.items() if not (ns.claimed and k == "PYTHONPATH")}   # launch_request composed it: tool, tree roots, then this
    if ns.claimed and (remote_info or {}).get("gpus"):
        apply_env.pop("CUDA_VISIBLE_DEVICES", None)          # launch_request hid the GPUs (or gpu-lease names them): --env can't undo it
    apply_env = {**clone_env, **apply_env}
    store_toml, key_env = None, ()
    if ns.job_user and ns.store_read_dir:
        # --store-read's key, for a unit that sees no launch request: its store.toml is copied into the run's control/
        # (jobuser.prepare) and named there, and its variables pass like the run's own --env
        from .store import custody as CU

        store_toml, key_env = Path(ns.store_read_dir) / CU.STORE_TOML, CU.KEY_ENV
        apply_env = {"RESEARCH_STORE_CONFIG": os.path.join(job_dir, jobuser.STORE_CONFIG), **apply_env}
    preserver = None
    if ns.custody_dir:
        # the workload's `research run-preserve PATH`: this runner puts the file with its custody key, which stays its own
        from .store.run_preserve import Preserver

        try:
            preserver = Preserver(run_dir, ns.custody_dir, shared=bool(ns.job_user))
        except OSError as e:            # the workload runs all the same, and its `research run-preserve` finds nothing offered
            print(f"research: run-preserve is not offered to this run's workload: {e}", file=sys.stderr)
    saved_env = {k: os.environ.get(k) for k in apply_env}
    os.environ.update(apply_env)
    spawn, mode, unsafe = command, None, []
    if ns.job_user:
        # inside a queued GPU phase's lease (the request's workload wrap), so gpu-lease and its bookkeeping stay the runner's
        wrap = list(_request(ns.remote_json).get(remote.QUEUE_WORKLOAD_WRAP) or []) if ns.claimed else []
        n = len(wrap) if wrap and command[: len(wrap)] == wrap else 0
        spawn = [*command[:n], *jobuser.spawn_argv(command[n:], ns.job_user, jobuser.unit_name(run_id),
                                                   list({**clone_env, **env_map, **dict.fromkeys(key_env)}), ns.job_namespaces)]
    if tree_lock:
        at = _past_waits(_request(ns.remote_json) if ns.claimed else {}, spawn)
        spawn = [*spawn[:at], *treelock.wrap(tree_lock, source_root), *spawn[at:]]
    print(f"research: run {run_id} -> {run_dir}" + (f"  cwd={a.cwd}" if a.cwd else ""), file=sys.stderr)
    try:
        if ns.job_user:
            mode = jobuser.prepare(job_dir, store_toml)
        rc = harness_run(a, spawn, preserver.poll if preserver else None, _memory_mark(ns, run_id, run_dir, job))
    finally:
        if mode is not None:            # before anything reads the run dir
            removed, unsafe = jobuser.finish(job_dir, jobuser.unit_name(run_id), ns.job_user, job_pw.pw_uid, mode)
            if removed:
                print(f"research: --job-user: deleted {len(removed)} entr{'y' if len(removed) == 1 else 'ies'} the job left that "
                      f"{'is' if len(removed) == 1 else 'are'} neither a file nor a directory: {', '.join(removed[:10])}", file=sys.stderr)
        if preserver is not None:       # no request is taken once the workload has ended, and none is answered after the record
            preserver.close()
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if ns.exclusive_lock:
            remote.release_exclusive(Path(ns.exclusive_lock).parent, run_id)
        if mem_reservation:
            from .mem import release

            release(mem_reservation, run_id)
        _drop_clone(clones, run_dir)
    if unsafe:
        print(f"research: --job-user: refused to publish: {len(unsafe)} entr{'y' if len(unsafe) == 1 else 'ies'} in {run_dir} still "
              f"belong to {ns.job_user} ({', '.join(unsafe[:10])}), so nothing here reads the run dir; its records "
              f"stay on this machine", file=sys.stderr)
        return rc or 3
    if ns.store_read_dir:               # the workload is done with its read-only key
        from .store.custody import CRED_FILE

        (Path(ns.store_read_dir) / CRED_FILE).unlink(missing_ok=True)
    if not ns.custody_dir:
        _publish_attempt(run_dir, prep, run_record=ns.run_record)
    s = R.summarize(run_dir)
    line = f"research: run {run_id} {s['state']} rc={s['rc']} class={s['class'] or '-'} result={s['result']}"
    if s["result"] == "absent":
        line += f" (looked for {run_dir / 'result.json'}: write $RESEARCH_RUN_DIR/result.json)"
    if s["validation"]:
        line += f" validation={s['validation']}"
    print(line + f"  (research inspect {run_id})", file=sys.stderr)
    out = rc
    if ns.require_result and rc == 0 and not s["result_valid"]:
        print(f"research: --require-result: the workload exited 0 but result.json is {s['result']}; exiting {EX_DATAERR}", file=sys.stderr)
        out = EX_DATAERR
    if ns.custody_dir:                  # last: once .custody is written nothing more goes into the run dir (launcher.log included)
        from .store import custody as CU

        conds = prep.get("conditions")
        if conds is not None:
            from . import env as E

            conds["exec.load_end"] = E.load_now()
        print(f"research: custody: publishing the attempt and every run file to the store's remote; the verdict goes to {run_dir / CU.MARKER} "
              f"(`research data custody {run_id}` from any machine)", file=sys.stderr)
        CU.runner_publish(run_dir, Path(ns.custody_dir), tool=prep.get("tool"), conditions=conds)
    return out


#: The longest custody key ``research run`` mints on request; the default stays 6 h.
CUSTODY_TTL_LIMIT_S = 24 * 3600
#: the clock `--end` is measured against (tests replace it)
wall_clock = time.time


def _harness_timeout(harness_opts: list[str]) -> float | None:
    """The harness ``--timeout`` (seconds) among the pass-through options, or ``None`` (normalized by :func:`_normalize_timeout`)."""
    v = remote.flag_value(harness_opts, "--timeout")
    return None if v is None else float(v)


SHORT_TIMEOUT_S = 300


def _short_bare_timeout(harness_opts: list[str]) -> str | None:
    """Why a run sent to a machine is refused for its ``--timeout``: a bare number under :data:`SHORT_TIMEOUT_S` reads as seconds,
    and on a shared machine it is nearly always minutes meant (`--timeout 60` once killed each of a PR's runs 60 s after it took
    its slot). A value with a unit (`90s`, `60m`) passes as written."""
    v = remote.flag_value(harness_opts, "--timeout")
    if v is None or not v.replace(".", "", 1).isdigit():
        return None
    n = float(v)
    if n >= SHORT_TIMEOUT_S:
        return None
    return (f"--timeout {v} is {n:g} seconds (a bare number reads as seconds). For minutes write --timeout {v}m, or --max-min {v} "
            f"with --on auto or --queue; a run that should really stop within {SHORT_TIMEOUT_S // 60} minutes says so with a unit, "
            f"--timeout {v}s")


def _normalize_timeout(harness_opts: list[str]) -> list[str]:
    """``--timeout 40m`` -> ``--timeout 2400``: the harness, the custody-key guard and the lease extension all read seconds.
    ValueError on a malformed value, so it is refused here and not by the machine after launch."""
    out, i = [], 0
    while i < len(harness_opts):
        o = harness_opts[i]
        if o == "--timeout" and i + 1 < len(harness_opts):
            out += [o, f"{remote.timeout_seconds(harness_opts[i + 1]):g}"]
            i += 2
            continue
        out.append(f"--timeout={remote.timeout_seconds(o.split('=', 1)[1]):g}" if o.startswith("--timeout=") else o)
        i += 1
    return out


#: what a run that outlives its custody key needs, since no key lives past `CUSTODY_TTL_LIMIT_S`
CUSTODY_REPAIR = ("if the run outlives the key, publish its custody with a fresh one after it ends: "
                  "`research data custody RUN --publish` (store README, custody)")


def _custody_hours(timeout: float) -> int:
    """The whole hours a custody key lives to outlast a run of ``timeout`` seconds and its upload, at most the limit's."""
    return min(-(-int(timeout) // 3600) + 1, CUSTODY_TTL_LIMIT_S // 3600)


def _pool_custody_ttl(total_s: float) -> str | None:
    """The custody key's lifetime for a pool run that names none, where the default would refuse it. The key is minted at
    launch, and ``total_s`` is the `--timeout` the launcher gives a pool run: its wait for a slot plus the run's own, a sum the
    run never asked for. None where the default lifetime covers it, or no key does (past :data:`CUSTODY_TTL_LIMIT_S`, which
    `_custody_ttl_problem` refuses with what to pass)."""
    from research.store import credentials as C
    from research.store.custody import DEFAULT_TTL

    if total_s <= C.parse_ttl(DEFAULT_TTL) or total_s > CUSTODY_TTL_LIMIT_S:
        return None
    return f"{_custody_hours(total_s)}h"


def _custody_ttl_warning(custody_ttl: str | None, harness_opts: list[str]) -> str | None:
    """A launch whose ``--timeout`` is past :data:`CUSTODY_TTL_LIMIT_S`, with a key at the limit: allowed, and told the repair."""
    timeout = _harness_timeout(harness_opts)
    if timeout is not None and timeout > CUSTODY_TTL_LIMIT_S and custody_ttl:
        return f"--timeout {timeout:g} s is past the custody key's {custody_ttl}: {CUSTODY_REPAIR}"
    return None


def _custody_ttl_problem(custody_ttl: str | None, harness_opts: list[str]) -> str | None:
    """Why a custody launch is refused: an explicit ``--custody-ttl`` over :data:`CUSTODY_TTL_LIMIT_S`, or a ``--timeout`` longer than
    the key's lifetime, the explicit ``--custody-ttl``'s or the default's (the key would expire before the run's upload). A
    ``--timeout`` past the limit takes a key at the limit, and the run that outlives it is repaired after (`_custody_ttl_warning`)."""
    from research.store import credentials as C  # noqa: PLC0415
    from research.store.custody import DEFAULT_TTL  # noqa: PLC0415

    try:
        ttl = C.parse_ttl(custody_ttl or DEFAULT_TTL)
    except C.MintError as e:
        return str(e)
    if custody_ttl and ttl > CUSTODY_TTL_LIMIT_S:
        return (f"--custody-ttl {custody_ttl} is over the {CUSTODY_TTL_LIMIT_S // 3600} h limit: pass at most "
                f"--custody-ttl {CUSTODY_TTL_LIMIT_S // 3600}h, and {CUSTODY_REPAIR}")
    timeout = _harness_timeout(harness_opts)
    if timeout is not None and timeout > CUSTODY_TTL_LIMIT_S and ttl < CUSTODY_TTL_LIMIT_S:
        return (f"--timeout {timeout:g} s is past the {CUSTODY_TTL_LIMIT_S // 3600} h a custody key lives at most: pass "
                f"--custody-ttl {CUSTODY_TTL_LIMIT_S // 3600}h, and {CUSTODY_REPAIR}")
    if timeout is not None and CUSTODY_TTL_LIMIT_S >= timeout > ttl:
        hours = _custody_hours(timeout)
        if custody_ttl:
            return (f"--timeout {timeout:g} s outlives --custody-ttl {custody_ttl} ({ttl} s; a bare number is seconds): the upload "
                    f"would fail; pass a longer one, at most {CUSTODY_TTL_LIMIT_S // 3600}h, such as --custody-ttl {hours}h")
        return (f"--timeout {timeout:g} s outlives the custody key's default lifetime ({DEFAULT_TTL}): the upload would fail; "
                f"pass --custody-ttl (at most {CUSTODY_TTL_LIMIT_S // 3600}h) longer than the run, such as --custody-ttl {hours}h")
    return None


def _survive_stray_signals() -> None:
    """Machine side: the runner's argv carries the workload's command, so `pkill -f <pattern>` aimed at the workload also hits the runner,
    which then died without recording or publishing the run.  SIGTERM and SIGHUP are logged and otherwise ignored: the runner keeps
    supervising and publishes when the workload exits.  A run is stopped through its workload's process group (status.json `pgid`);
    SIGKILL still ends the runner.  A Python handler, not SIG_IGN, so the workload it spawns gets the default disposition back at exec."""
    import signal
    import time

    def note(signum: int, _frame: object) -> None:
        print(f"research: runner got {signal.Signals(signum).name} at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, ignored: it records "
              f"and publishes the run when the workload exits; stop the workload with `research cancel RUN` from any VM, or "
              f"`kill -TERM -<pgid>` (status.json) here, and never SIGKILL the runner", file=sys.stderr, flush=True)

    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, note)


CWD_SOURCE = "source"


def _resolve_cwd(a: argparse.Namespace) -> str:
    """The workload's cwd, resolved in place on `a.cwd`; returns its basis for the record.

    The SOURCE ROOT is this process's cwd: the invoking directory locally, the shipped tree <root>/src/<sha>/ on a machine (launch_request
    starts the runner there; the store's closure and tool declarations are read from it).  `--cwd source` names it, `--cwd source/SUB` or
    a relative `--cwd SUB` a directory under it (an explicit opt-in to running inside a tree other runs may share); an absolute `--cwd`
    is taken as given.  `--cwd clone` (or `clone/SUB`): basis `clone`, `a.cwd` left as given for `_make_clone`, which puts the run's
    own clone of the source root in its place.  No `--cwd`: basis `run_dir`, set by the caller once the store preparation has read
    the source root."""
    if a.cwd is None:
        return "run_dir"
    raw = a.cwd
    if os.path.isabs(raw):
        return "explicit"
    if clone.sub(raw) is not None:
        return "clone"
    if raw == CWD_SOURCE or raw.startswith(CWD_SOURCE + "/"):
        raw = raw[len(CWD_SOURCE):].lstrip("/")
    a.cwd = os.path.abspath(os.path.join(os.getcwd(), raw))
    return "source"


def _make_clone(a: argparse.Namespace, ns: argparse.Namespace, runs_root: Path, run_id: str, remote_info: dict | None,
                clones: list[Path]) -> tuple[dict, dict[str, str]]:
    """`--cwd clone[/SUB]`: clone the source root (this process's cwd, as for `--cwd source`) for this run alone (research.clone) and
    point `a.cwd` at it, or at SUB in it.  On a machine the clone must be the shipped commit; locally the checkout must be clean.
    The directory to remove once the run is over goes on `clones` as soon as it exists.  Returns job.json's run.cwd_clone and the
    workload's environment (`_clone_imports`); clone.Refused when it cannot."""
    sub = clone.sub(a.cwd) or ""
    source_root = Path(os.getcwd())
    shipped = (remote_info or {}).get("source_sha") if ns.claimed else None
    if ns.claimed and not shipped:
        raise clone.Refused("this run has no shipped source tree to clone (--source GITDIR ships one)")
    home = clone.home(runs_root, run_id, machine=ns.claimed)
    clones.append(home)
    tree = home / "tree"
    commit = clone.make(source_root, tree, commit=shipped, clean=not ns.claimed)
    try:
        inside = (tree / sub).resolve().is_relative_to(tree.resolve()) and (tree / sub).is_dir()
    except (OSError, RuntimeError):
        inside = False
    if not inside:
        raise clone.Refused(f"{sub} is not a directory of commit {commit}")
    a.cwd = str(tree / sub) if sub else str(tree)
    env = _clone_imports(source_root, tree, home, remote_info) if ns.claimed else {}
    return {"root": str(tree), "of": str(source_root), "commit": commit}, env


def _clone_imports(of: Path, tree: Path, home: Path, remote_info: dict | None) -> dict[str, str]:
    """A machine's runner has the shipped tree's import roots on PYTHONPATH (launch_request), so the workload would import its code
    from the shared tree: a write beside a module's __file__ would land there, and the run would execute that tree's files, whatever
    another run left in them, while the record describes the clean clone.  Each entry under `of` is moved to the same directory in
    the clone, and `of`'s shim (`pythonpath.shim_packages`: <root>/cache/pyshim/<key>, outside `of` but linking into it, so
    `import verity` reached the shared tree) is replaced by a shim of the clone under `home`, removed with it; in place,
    run.remote.pythonpath too.  Bytecode goes beside the clone: under <root>/cache/pycache every clone path would add its own
    copies, never removed.  Locally the workload imports from whatever its interpreter has installed (an editable install points
    at the invoking checkout); nothing is moved."""
    from .pythonpath import shim_dir, shim_packages

    base = os.path.realpath(of)

    def move(p: str) -> str:
        real = os.path.realpath(p)
        if real == base or real.startswith(base + os.sep):
            return str(tree / os.path.relpath(real, base))
        return shim_dir(tree, pkgs, home / "pyshim") if (pkgs := shim_packages(p, base)) else p

    if remote_info is not None and remote_info.get("pythonpath"):
        remote_info["pythonpath"] = [move(p) for p in remote_info["pythonpath"]]
    entries = [move(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    return {"PYTHONPATH": os.pathsep.join(entries), "PYTHONPYCACHEPREFIX": str(home / "pycache")}


#: how many times `_end_group` looks for the group's members after its SIGKILL, GROUP_END_POLL_S apart, before removing the clone anyway
GROUP_END_POLLS = 100
GROUP_END_POLL_S = 0.05


def _drop_clone(clones: list[Path], run_dir: Path | None = None) -> None:
    """Remove the run's clone, if `clones` still holds it, once its workload has exited or the run ended before it; a failure is
    reported, never fatal.  `run_dir`: the workload ran, and whatever is left of its process group (status.json pgid) is ended
    first (`_end_group`)."""
    while clones:
        home = clones.pop()
        if run_dir is not None:
            _end_group(run_dir)
        if why := clone.remove(home):
            print(f"research: --cwd clone: could not remove {home} ({why}); remove it by hand", file=sys.stderr)


def _end_group(run_dir: Path) -> None:
    """SIGKILL what is left of the workload's process group once its leader has exited: a member that ignored the SIGTERM `research
    cancel` sends, or that the workload left running, would keep writing into the clone while it is removed (rmtree then fails with
    ENOTEMPTY and the clone stays).  The clone is the run's own, so nothing else needs those processes."""
    import signal
    import time

    from .telemetry.procs import live_group

    try:
        pgid = int(json.loads((run_dir / "status.json").read_text())["pgid"])
    except (OSError, ValueError, KeyError, TypeError):
        return
    if not (left := live_group(pgid)):
        return
    print(f"research: --cwd clone: {len(left)} process(es) of the workload's group {pgid} outlived it "
          f"({', '.join(str(st['pid']) + ' ' + st['comm'] for st in left[:5])}); SIGKILL to the group before removing the clone",
          file=sys.stderr)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return
    for _ in range(GROUP_END_POLLS):
        if not live_group(pgid):
            return
        time.sleep(GROUP_END_POLL_S)


def _refuse(ns: argparse.Namespace, run_dir: Path, run_id: str, reason: str, fault: str, mem_reservation: str | None) -> int:
    """Refuse the run before its workload (exit 3).  A claimed run records refused.json, deletes its custody key (nothing will
    publish, so it goes now and not at its expiry, as launch_request's refusals do) and gives back its exclusive lock and memory
    reservation; a local one has nothing to record yet."""
    print(f"research run: refused: {reason}", file=sys.stderr)
    if not ns.claimed:
        return 3
    from .store.custody import CRED_FILE
    from .telemetry.events import utc_now_ms
    from .telemetry.job import write_json_atomic

    write_json_atomic(run_dir / "refused.json", {"run_id": run_id, "reason": reason, "fault": fault, "at_utc": utc_now_ms()})
    if ns.custody_dir:
        (Path(ns.custody_dir) / CRED_FILE).unlink(missing_ok=True)
    if ns.store_read_dir:
        (Path(ns.store_read_dir) / CRED_FILE).unlink(missing_ok=True)
    if ns.exclusive_lock:
        remote.release_exclusive(Path(ns.exclusive_lock).parent, run_id)
    if mem_reservation:
        from .mem import release

        release(mem_reservation, run_id)
    return 3


def _parse_env(items: list[str]) -> dict[str, str] | None:
    """--env K=V ... -> {K: V}; None (after a message) on a malformed item."""
    env: dict[str, str] = {}
    for kv in items:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            print(f"research run: --env wants K=V, got {kv!r}", file=sys.stderr)
            return None
        env[k] = v
    return env


def _request(remote_json: str | None) -> dict:
    """Machine side: the launch request (request.json) that --remote-json names; {} when unreadable."""
    try:
        req = json.loads(Path(json.loads(remote_json or "{}")["request"]).read_text())
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return req if isinstance(req, dict) else {}


def _past_waits(req: dict, spawn: list[str]) -> int:
    """How many leading words of a workload's argv are wrappers that wait for one of the machine's resources before the rest
    runs: the request's GPU lease (a queued phase's workload wrap, a direct run's `remote.gpu_lease_wrap`), then a check slot
    (`[env CHECK_SLOTS=POOL] python3 SLOT [OPTS] --`, `--pool`'s or the command's own). The shared tree's Lean lock goes after
    them (research/treelock.py): a run waiting in a line holds no tree."""
    from .pods.nebius import slot_only

    lease = [*(req.get(remote.QUEUE_WORKLOAD_WRAP) or []), *remote.gpu_lease_wrap(req)]
    n = len(lease) if lease and spawn[: len(lease)] == lease else 0
    if slot_only.through_slot(spawn[n:]):
        n = spawn.index("--", n + (4 if spawn[n] == "env" else 2)) + 1
    return n


def _stated_limit(ns: argparse.Namespace) -> dict | None:
    """`--mem-limit-gb` as the launch request and the run's memory mark carry it: the GB and who stated them."""
    return {"gb": ns.mem_limit_gb, "by": ns.lane} if ns.mem_limit_gb is not None else None


def _memory_mark(ns: argparse.Namespace, run_id: str, run_dir: Path, job: dict) -> Callable[[], dict]:
    """What the harness writes with the run's end: its memory mark (research.memmark), from the launch request, the cgroup
    limits job.json recorded as the runner started, and the run dir's slot record and cgroup samples as they then stand."""
    from . import memmark

    req = _request(ns.remote_json) if ns.claimed else {}
    stated = req.get("mem_limit") if ns.claimed else _stated_limit(ns)
    if ns.job_user:
        from . import jobuser

        elsewhere = f"its own unit {jobuser.unit_name(run_id)}.service (--job-user)"
    else:
        elsewhere = "a GPU lease's scope (gpu-lease)" if req.get(remote.QUEUE_WORKLOAD_WRAP) or remote.gpu_lease_wrap(req) else None
    cgroup = (job.get("environment") or {}).get("cgroup") or {}
    return lambda: memmark.of_run(run_dir, req, cgroup, stated=stated, elsewhere=elsewhere)


def _registered_addresses() -> dict[str, str]:
    """{name: address} of each machine of the register here, for a local run's records; none where the register can't be read."""
    try:
        return remote.registered_addresses(remote.load_machines())
    except (OSError, ValueError, remote.Refused) as e:
        print(f"research run: the register was not read ({type(e).__name__}: {e}), so this run's records hide only its *_HOST "
              "values", file=sys.stderr)
        return {}


def _request_env(remote_json: str | None) -> dict[str, str]:
    """Machine side: the `env` launch-request applied to this process, read back from the request.json that --remote-json names, so the
    attempt records it as params.env like a local --env (the values never travel on a command line); {} when unreadable."""
    try:
        return {str(k): str(v) for k, v in (_request(remote_json).get("env") or {}).items()}
    except AttributeError:
        return {}


def unredact_key_params(command: list[str], redacted: list[str], key_params: set[str]) -> list[str]:
    """`redact_argv` judges a flag by its name (`--auth` looks like a credential), but a flag the Tool declares as a key param is
    part of the derivation identity: a scientific choice (`--auth included-hash`), never a secret.  Put those values back, token
    for token (`redact_argv` keeps the argv's length), unless the value itself is secret-shaped."""
    from .telemetry.job import SECRET_VALUE

    def dest(flag: str) -> str:
        return flag.lstrip("-").replace("-", "_")

    out = list(redacted)
    for i, (orig, red) in enumerate(zip(command, redacted)):
        if orig == red:
            continue
        if orig.startswith("--") and "=" in orig:
            flag, _, value = orig.partition("=")
            if dest(flag) in key_params and not SECRET_VALUE.match(value):
                out[i] = orig
        elif i and command[i - 1].startswith("--") and dest(command[i - 1]) in key_params and not SECRET_VALUE.match(orig):
            out[i] = orig
    return out


def _prepare_store(ns: argparse.Namespace, a: argparse.Namespace, command: list[str], run_id: str, run_dir: Path, env_map: dict[str, str] | None = None) -> dict:
    """Before launch: load the Tool (errors propagate: the user asked for it), collect conditions, resolve params and inputs to
    content identity, compute the closure manifest, derivation id and reuse_key, create --scratch dirs.  Everything after the
    Tool load is best effort: a failure is recorded in the `store` section, never a reason not to run.  `env_map` (--env, over
    every job's defaults: `result.env_defaults`) is recorded as `params.env`, values redacted where the NAME matches SECRET_KEY;
    it is not part of the derivation (a Tool that depends on an environment variable declares it as a key param)."""
    import tempfile

    from . import env as E
    from .store import attempt as A
    from .store import derivation as D
    from .store.tool import content_identity
    from .telemetry.job import SECRET_KEY, redact_argv

    source_root = Path(a.cwd or os.getcwd())
    tool = None
    if ns.tool:
        from .store import tools_registry

        tool = tools_registry.load(ns.tool, source_root)
    argv_red, _ = redact_argv(command)
    env_out: dict[str, str] = {}
    if ns.campaign:
        env_out["RESEARCH_CAMPAIGN"] = ns.campaign
    conds = None
    capture = Path(tempfile.mkdtemp(prefix=f"research-{run_id}-")) / E.DIRTY_CAPTURE   # the run dir holds nothing yet
    try:
        hint = json.loads(ns.source_identity) if ns.source_identity else None
        shipped = getattr(a, "tree_sha", None)
        if hint and shipped and hint.get("commit") != shipped:   # a launcher that read its checkout before shipping: only the sha is known
            hint = {"commit": shipped}
        conds = E.conditions(run_dir=run_dir, project=ns.project, campaign=ns.campaign, exclusive=bool(ns.exclusive_lock), source_root=source_root,
                             source_hint=hint, dirty_capture=capture)
        if tool is not None:
            conds.update(tool.tool_conditions(conds))
            params, key = tool.resolve_params(command, source_root)
            public = set(tool.key_params)
            params = {k: ("<redacted>" if k not in public and SECRET_KEY.search(k) and isinstance(v, str) else v) for k, v in params.items()}
            params["argv"] = unredact_key_params(command, argv_red, public)
            closure = tool.closure_manifest(source_root)
            ident = {"name": tool.name, "version": tool.version, "spec": tool.spec}
            key_params, key_conditions = list(tool.key_params), list(tool.key_conditions)
        else:
            # undeclared: the whole (redacted) command line is the request, and nothing is reusable (reuse_key None below):
            # argv cannot name the files, environment or data the command reads
            params, key, closure = {"argv": argv_red}, {"argv": argv_red}, {}
            ident = {"name": Path(command[0]).name, "version": None, "spec": None}
            key_params, key_conditions = ["argv"], []
        if env_map:
            params["env"] = {k: ("<redacted>" if SECRET_KEY.search(k) else v) for k, v in env_map.items()}
        inputs = {}
        for spec in a.input:                         # harness --input name=path: a fetched artifact is an input; anything else enters the derivation
            name, _, path = spec.partition("=") if "=" in spec else (Path(spec).name, "=", spec)
            if path.startswith("art:"):              # a store id names the input directly (no fetched copy needed on this machine)
                inputs[name] = path
                continue
            cid = content_identity(path, source_root)   # by content, as the key param `input.<name>` (inputs hold art: ids only)
            if isinstance(cid, str) and cid.startswith("art:"):
                inputs[name] = cid
            else:
                key[f"input.{name}"] = cid
        drv = D.derivation_id(ident, inputs, key, conds, key_conditions)
        rk = D.reuse_key(drv, conds) if tool is not None else None
        sroot = A.store_root()
        scratch = {}
        for name in ns.scratch:
            p = D.scratch_dir(sroot, rk, run_id, name)
            scratch[name] = str(p)
            env_out.update(D.scratch_env(name, p))
        section = {"tool": ident, "derivation": drv, "reuse_key": rk, "key_params": key_params, "key_conditions": key_conditions, "params": params,
                   "key_params_resolved": key, "inputs": inputs, "closure": closure, "conditions": conds, "scratch": scratch, "campaign": ns.campaign,
                   "store_root": str(sroot)}
    except Exception as e:  # noqa: BLE001
        section = {"error": f"{type(e).__name__}: {e}", "tool": {"name": tool.name, "version": tool.version, "spec": tool.spec} if tool else None,
                   "campaign": ns.campaign}
        print(f"research run: store preparation failed ({section['error']}); running anyway, the attempt will be published from the records", file=sys.stderr)
    return {"tool": tool, "conditions": conds, "section": section, "env": env_out, "dirty_capture": capture}


def _place_dirty_capture(prep: dict, run_dir: Path) -> None:
    """Move the dirty source's capture (env.DIRTY_CAPTURE) into the run dir, and name it in the store section with the digest it
    reproduces; custody uploads it with the run's own files, and `evict_src` lets the tree go only once that record is preserved.
    No capture (a clean source, `too-large`, any error) leaves the section without one, and the tree stays the run's source."""
    import hashlib
    import shutil

    capture: Path = prep["dirty_capture"]
    try:
        conds = prep["section"].get("conditions") or {}
        if capture.is_file() and conds.get("source.dirty"):
            dest = run_dir / capture.name
            shutil.move(capture, dest)
            with open(dest, "rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            prep["section"]["dirty_capture"] = {"path": capture.name, "bytes": dest.stat().st_size, "sha256": sha,
                                                "dirty_digest": conds.get("source.dirty_digest")}
    except OSError as e:
        prep["section"].pop("dirty_capture", None)
        print(f"research run: the dirty source was not captured ({type(e).__name__}: {e}); its tree stays its only copy", file=sys.stderr)
    finally:
        shutil.rmtree(capture.parent, ignore_errors=True)


def _no_usable_remote() -> str | None:
    """Why the store a local run publishes into (`_publish_attempt`) has no remote it could push to, or None when it has one:
    no `[remote]` and no R2 environment, or a configured remote that does not load here (credentials unset). A failure to tell
    is a reason too: this guard refuses rather than lets an unpreserved run through."""
    from .secret_hint import lost
    from .store import remote as RM

    try:
        if RM.load_remote() is not None:
            return None
        p = RM.config_path()
        if p.is_file():
            return f"{p} has no [remote] table"
        if "RESEARCH_STORE_CONFIG" in os.environ:
            return f"$RESEARCH_STORE_CONFIG names {p}, which does not exist"
        return lost("R2_ENDPOINT", "R2_BUCKET") or f"no {p}, and R2_ENDPOINT / R2_BUCKET are unset"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def _publish_attempt(run_dir: Path, prep: dict, *, run_record: bool = False) -> None:
    from . import env as E
    from .store import attempt as A

    conds = prep.get("conditions")
    if conds is not None:
        conds["exec.load_end"] = E.load_now()
    out = A.publish(run_dir, tool=prep.get("tool"), conditions=conds, run_record=run_record)
    if out.get("published"):
        if out.get("already"):
            pres = "  (already in the store)"
        elif out.get("preserved"):
            pres = "  PRESERVED on the remote"
        elif out.get("preserve_error"):
            pres = f"  NOT preserved: {out['preserve_error']}  (`research data push {run_dir.name}` retries)"
        else:
            pres = f"  local only ({out.get('preserve_skipped', 'no remote')}; `research data push {run_dir.name}` with credentials preserves it)"
        print(f"research: attempt published: {out['n_outputs']} outputs drv={out['derivation']} reuse={out['reuse_key'] or '-'}{pres}", file=sys.stderr)
    else:
        retry = f"research data custody {run_dir} --publish" if run_record else "research data attempt publish"
        print(f"research: attempt not published: {out.get('error')}  (store_publish_error.json in the run dir; `{retry}` retries)",
              file=sys.stderr)


GPU_WAIT_MIN = 120
# a queued job's thread pools take its --cpus, as a pod's take its quota (pod_bootstrap.sh): left alone, BLAS and OpenMP start one
# thread per host core inside a scope of a few CPUs. The job's own --env still decides.
THREAD_POOL_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


#: `--on auto`: an agent's suite, build or probe belongs on a node, not its VM. It is
#: queued onto vy-nebius-2's Verity share (infra/cluster/descriptions/nebius.toml: whole cores of its own inside its check slots,
#: never a slot a candidate waits for; it waits on the node while none are free) as kind AUTO_KIND (infra/cluster/kinds/infra.toml),
#: or spills to a CPU node's pool where it starts sooner (research.auto).
AUTO_KIND = "agent-test"
#: AUTO_KIND's shape and time where the run gives none (cluster.kinds' cpu-test phase, kinds/infra.toml's max_wall_min): what a
#: pool slot must give for the run to spill there
AUTO_CPUS, AUTO_MEM_GB, AUTO_MAX_MIN = 4, 16, 60


def _auto_placement(ns: argparse.Namespace, harness_opts: list[str]) -> str | None:
    """`--on auto` is `--queue --on AUTO_NODE --kind AUTO_KIND --cwd source` from this checkout (its --source) as project
    AUTO_PROJECT: the kind gives what the run doesn't declare (4 CPUs, 16 GiB, 60 min; a suites.py run of named suites,
    `_auto_size`), and the workload runs in the shipped tree unless --cwd says otherwise (its environment is the workload's to
    sync, as suites.py does). Fills `ns` and `harness_opts` in place; a reason when it can't."""
    if ns.queue or ns.pool:
        return "it takes no --queue or --pool: it is the queue itself"
    from . import launcher
    from .auto import AUTO_NODE, AUTO_PROJECT

    if not ns.source:
        top = subprocess.run(launcher.git("rev-parse", "--show-toplevel"), capture_output=True, text=True, env=launcher.git_env())
        if top.returncode != 0:
            return "--source GITDIR: no git checkout here to ship"
        ns.source = top.stdout.strip()
    ns.queue, ns.on, ns.preemptible = True, AUTO_NODE, True      # a guest on node 2 is preemptible; a test reruns from the start
    ns.auto = True
    ns.project = ns.project or AUTO_PROJECT
    if remote.flag_value(harness_opts, "--cwd") is None:
        harness_opts += ["--cwd", "source"]                      # a suite or build runs in the tree it tests, not its run dir
    if ns.queue_kind == "adhoc":
        ns.queue_kind = AUTO_KIND
    return None


def _auto_launch(ns: argparse.Namespace, harness_opts: list[str], command: list[str], clones: list[Path]) -> int:
    """`--on auto` once sized: placed (`_auto_spill`) and launched there (`_run_placed`). A machine that refuses the launch as
    one that can start no run (remote.CannotStart, which `_run_remote` leaves in `cannot_start`) is passed over: the job is
    placed again without it, from the documents the first placement read, as a run with an id of its own, and the launch
    says which machine and why. After auto.TRIES such machines it is refused (exit 3) with each one's reason. Any other
    refusal is the launch's answer and is tried nowhere else: the job would be refused there too, or it may have started."""
    from . import auto

    docs: dict = {}
    over: list[str] = []
    while True:
        at = copy.deepcopy(ns)
        if (placed := _auto_spill(at, list(harness_opts), command, docs)) is None:
            return 3 if over else 2
        rc = _run_placed(at, placed, list(command), clones)
        if (why := getattr(at, "cannot_start", None)) is None:
            return rc
        over.append(f"{at.on} ({why})")
        if ns.id:
            print(f"research run --on auto: {at.on} can start no run, and --id {ns.id} names the run it refused: without --id "
                  "the job is placed on another machine", file=sys.stderr)
            return rc
        if len(over) >= auto.TRIES:
            print(f"research run --on auto: refused: each machine it tried can start no run, and it tries at most {auto.TRIES}: "
                  f"{'; '.join(over)}. Give it a machine that starts runs yourself: `research run --on MACHINE`", file=sys.stderr)
            return rc
        docs[at.on] = auto.passed_over(at.on, why)
        print(f"research run --on auto: passed over {at.on}, which can start no run ({why}); placing the job again without it",
              file=sys.stderr)


def _auto_spill(ns: argparse.Namespace, harness_opts: list[str], command: list[str] = (), docs: dict | None = None
                ) -> list[str] | None:
    """`--on auto` once sized: queued onto AUTO_NODE as `_auto_placement` set it, or, where research.auto finds it starts sooner,
    a CPU-phase run of AUTO_KIND sent to a pool instead (`--on MACHINE --pool POOL`, under `--as`, else `auto`), with the
    kind's time as its --timeout. It then says when the run should start (`auto.expect`): a late one is warned in one line,
    or under `auto.REFUSE` refused unless --accept-wait. What it says of a job it places, where it sent it and why (what
    AUTO_NODE and each pool answered, and whether the pool was the last resort) and when it should start, it keeps as
    `ns.placed`, which the launch records (remote.launch's `auto`). The harness options it runs with, or None when it is
    refused (a late run, `auto.Unplaceable`, or a GPU or timed job while AUTO_NODE is down, held or starts no run,
    `auto.closed`). ``docs`` keeps what it read of the machines (`auto.read`): given them again, it places the job from
    them and asks no machine."""
    from . import auto
    from .telemetry.run import RAISE_LIMIT

    docs = {} if docs is None else docs
    untimed = ([f"it is stopped {AUTO_MAX_MIN} min after it starts, the default time limit: {RAISE_LIMIT}"]
              if ns.max_min is None and remote.flag_value(harness_opts, "--timeout") is None else [])
    cpus = ns.cpus or AUTO_CPUS
    budget = ns.mem_gb if ns.mem_gb is not None else AUTO_MEM_GB
    mem = getattr(ns, "reserve_gb", None) or budget            # what a pool's slot reserves: a sized run of many suites, less
    gpu = ns.gpus or ns.gpu_model or ns.card or ns.gpu_host or ns.timed or ns.queue_phase == "gpu"
    target, why = None, "a GPU or timed job, which only the queue books" if gpu else None
    if gpu and not docs:
        docs.update(auto.read(Path(ns.source), cpus, node_only=True))
    if gpu and (closed := auto.closed(docs.get(auto.AUTO_NODE))):
        print(f"research run --on auto: refused: {closed}, and a GPU or timed job runs on no other node", file=sys.stderr)
        return None
    told = None                                                # when it should start; a GPU job's wait is the queue's to say
    if why is None:
        lean = auto.lean_pool(command, ns.env)
        needs = auto.lean_package(command, Path(ns.source) if ns.source else None, ns.env)
        try:
            if not docs:
                docs.update(auto.read(Path(ns.source), cpus, **({"lean": True} if lean else {}), **({"needs": needs} if needs else {})))
            if ns.cpus and (big := auto.too_big(docs, ns.cpus)):
                print(f"research run --on auto: refused: {big}", file=sys.stderr)
                return None
            target, why = auto.choose(docs, cpus, mem, lean_pool=lean, needs=needs)
        except auto.Unplaceable as e:
            print(f"research run --on auto: refused: {e}", file=sys.stderr)
            return None
        wait = auto.expect(docs, target, cpus, mem, lean_pool=lean)
        told = wait.told(f"{target[0]}'s {target[1]} pool" if target else auto.AUTO_NODE)
        if wait.late:
            told = f"it isn't expected to start within {auto.START_WITHIN_MIN} min: {told}"
            cut = auto.smaller(docs, cpus, mem, lean_pool=lean, needs=needs)
            cut = f"`--cpus {cut[0]} --mem-gb {cut[1]:g}` starts now on {cut[2][0]}'s {cut[2][1]} pool" if cut else None
            if auto.REFUSE and not ns.accept_wait:
                print(f"research run --on auto: refused: {told}. --accept-wait queues it there anyway"
                      + (f"; {cut}" if cut else ""), file=sys.stderr)
                return None
            told = f"warning: {told}" + (f". {cut}" if cut else "")
    if target is None:
        ns.placed = {"machine": auto.AUTO_NODE, "pool": None,
                     "said": [f"queued onto {auto.AUTO_NODE} as {ns.queue_kind}, from {ns.source} ({why})", *([told] if told else []),
                              *untimed]}
        for line in ns.placed["said"]:
            print(f"research run --on auto: {line}", file=sys.stderr)
        return harness_opts
    machine, pool = target
    if remote.flag_value(harness_opts, "--timeout") is None:
        harness_opts = [*harness_opts, "--timeout", f"{(ns.max_min or AUTO_MAX_MIN) * 60}"]
    ns.queue, ns.on, ns.pool, ns.lane = False, machine, pool, ns.lane or "auto"
    if ns.cpus:                                                # slot.py then takes a slot of at least that many cores, not any idle one
        ns.env = [*ns.env, f"CHECK_RUN_CORES={ns.cpus}"]
    ns.cpus = ns.max_min = ns.question = ns.disk_gb = None     # the slot's cores are the run's
    ns.mem_gb = mem     # --pool hands it to the slot, which reserves the larger of its mem= and this (a 40-GB slot alone holds a suite to 2 workers)
    ns.budget_gb = budget if budget > mem else None            # and the slot gives the run this much to plan its processes on
    ns.queue_kind, ns.queue_class, ns.queue_phase, ns.preemptible = "adhoc", "work", None, False
    ns.placed = {"machine": machine, "pool": pool, "said": [f"spilled to {machine}'s {pool} pool, from {ns.source} ({why})", told, *untimed]}
    ns.asks = {"cpus": cpus, "mem_gb": mem, "lean": lean,      # what `auto` was asked, for the launch's asker to ask it again
               "needs": needs._asdict() if needs else None}
    for line in ns.placed["said"]:
        print(f"research run --on auto: {line}", file=sys.stderr)
    return harness_opts


def _auto_size(ns: argparse.Namespace, harness_opts: list[str], command: list[str]) -> None:
    """`--on auto` as AUTO_KIND, of a suites.py run (named suites, `--changed REV`'s or all): the memory and time their
    `[tool.verity.tests]` worker_gb and timeout_s call for (research.suite_size), where it gives no --mem-gb, or no --timeout or
    --max-min. A run of many suites reserves less than that memory in a pool's slot (`reserve_gb`, which `_auto_spill` hands
    the slot); on the queue the memory is the job's limit, whole."""
    timed = ns.max_min is not None or remote.flag_value(harness_opts, "--timeout") is not None
    if ns.queue_kind != AUTO_KIND or (ns.mem_gb is not None and timed):
        return
    from . import suite_size

    if not (shape := suite_size.size(Path(ns.source), command, ns.cpus)):
        return
    said = []
    if ns.mem_gb is None and "mem_gb" in shape:
        ns.mem_gb, ns.reserve_gb = shape["mem_gb"], shape.get("reserve_gb")
        said.append(f"{ns.mem_gb} GB" + (f" ({ns.reserve_gb} of it reserved in a pool's slot)" if ns.reserve_gb else ""))
    if not timed and "max_s" in shape:
        ns.max_min = math.ceil(shape["max_s"] / 60)
        said.append(f"{ns.max_min} min")
    if said:
        of = shape["suites"]
        of = ", ".join(of) if len(of) <= 6 else f"its {len(of)} suites ({', '.join(of[:3])}, ...)"
        print(f"research run --on auto: {' and '.join(said)}, from the [tool.verity.tests] of {of}", file=sys.stderr)


def _run_queued(ns: argparse.Namespace, harness_opts: list[str], command: list[str]) -> int:
    """`research run --queue`: the queue places the job (`cluster submit`), then it launches as `--on` the placed machine does, with
    the runner inside the job's CPU allocation and a gpu phase's workload alone inside its GPU lease. Its records, status and logs
    are an `--on` run's."""
    if not ns.source or not ns.project:
        print("research run --queue: --source GITDIR (the tree with infra/cluster, whose kinds/ it resolves) and --project are "
              "required", file=sys.stderr)
        return 2
    timeout = remote.timeout_seconds(remote.flag_value(harness_opts, "--timeout"))
    from .pods.lease import RUN_MARGIN_S

    root = R.runs_root(ns.runs_dir)
    run_id = _take_run_dir(ns, root).name           # before the queue books the job under it
    given_max = ns.max_min * 60 if ns.max_min is not None else timeout
    spec = {"project": ns.project, "submitter": os.environ.get("RESEARCH_LANE") or os.environ.get("USER") or "-",
            "class": ns.queue_class, "kind": ns.queue_kind, "question": ns.question or None, "gpus": ns.gpus,
            "gpu-model": ns.gpu_model, "cpus": ns.cpus, "mem-gb": math.ceil(ns.mem_gb) if ns.mem_gb is not None else None,
            "max-s": int(given_max) if given_max else None, "custody-s": RUN_MARGIN_S,
            "disk-gb": ns.disk_gb,
            "preempt": "requeue" if ns.preemptible else "never", "quiet": ns.timed, "node": ns.on,
            "gpu-ids": ",".join(map(str, ns.card)) or None,
            "gpu-host": ns.gpu_host}
    try:
        placed = remote.queue_placement(Path(ns.source).expanduser(), run_id, spec)
    except remote.Refused as e:
        print(f"research run --queue: refused: {e}", file=sys.stderr)
        return 3
    gpus = int(placed["job"].get("gpus", 0))
    phase = ns.queue_phase or ("gpu" if gpus else "cpu")
    if (phase == "gpu") != bool(gpus):
        print(f"research run --queue: a {phase} phase {'needs GPUs' if phase == 'gpu' else 'takes no GPUs'} (the job has {gpus})",
              file=sys.stderr)
        return 2
    if timeout is None:
        harness_opts = [*harness_opts, "--timeout", str(int(placed.get("max_s") or given_max) + (GPU_WAIT_MIN * 60 if gpus else 0))]
    placed.update(phase=phase)
    placed.setdefault("disk_gb", ns.disk_gb if ns.disk_gb is not None else 20)
    placed.setdefault("kind", ns.queue_kind)
    print(f"research: the queue places run {run_id} ({placed['kind']}, {phase} phase) on {placed['machine']} ({placed['why']})",
          file=sys.stderr)
    for w in placed.get("warnings") or ():
        print(f"research run --queue: warning: {w}", file=sys.stderr)
    ns.on, ns.mem_gb = placed["machine"], None
    if ns.custody_r2 is not False and (why := _custody_ttl_problem(ns.custody_ttl, harness_opts)):
        print(f"research run: {why}", file=sys.stderr)
        return 2
    harness_opts = ["--project", ns.project, *harness_opts]
    return _run_remote(ns, root, harness_opts, command, queue=placed)


#: a Lean records run (`lean_changed.py --records PKG`), which `_run_remote` sends the URLs of the Lean bundles its node may restore
#: from, presigned by the shipped tree's `LEAN_AUDIT` (`url_file`), as `tools/check/check.py --record` sends a check them
LEAN_RECORDS = re.compile(r"lean_changed\.py\b.*\s--records\b")
LEAN_AUDIT = "tools/verity/lean/lean_audit.py"


def lean_records_urls(source: Path | None, command: list[str]) -> Path | None:
    """For a Lean records run from the tree ``source``, that tree's `lean-deps-urls.json` (`url_file`), written in a temporary
    directory: the presigned URLs of the newest recorded checks', mark audits' and records runs' artifact bundles
    (`shared_bundles`) and of the pinned dependency bundles. None for any other run, a tree without `LEAN_AUDIT`, or a store
    that signs nothing; a failure sends none, and the run then builds what its node lacks. Under a trusted launcher tree
    (research.launcher) it is that tree's `LEAN_AUDIT`, whose URLs are of that tree's pins and the heads it holds."""
    from . import launcher

    if source is None or not LEAN_RECORDS.search(" ".join(command)) or not ((source := launcher.code(source)) / LEAN_AUDIT).is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("research_lean_audit_urls", source / LEAN_AUDIT)
        la = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(la)
        urls = la.url_file(Path(tempfile.mkdtemp(prefix="research-lean-urls-")))
        shared = urls and sum(k.startswith(la.SHARED) for k in json.loads(urls.read_text()))
    except Exception as e:  # noqa: BLE001  (no URLs: the run builds what its node lacks)
        print(f"research run: no Lean bundle URLs sent ({type(e).__name__}: {e})", file=sys.stderr)
        return None
    if urls:
        print(f"research run: a Lean records run: sending presigned URLs for {shared} Lean artifact bundle(s) of recent checks, "
              "mark audits and records runs", file=sys.stderr)
    return urls


#: benchmarks' trial switch (`verity_bench.kit`'s TRIAL): a trial's measurements go to a file of their own and write no point
TRIAL_ENV = "VERITY_BENCH_TRIAL"


def branch_trial(source: Path | None, env: dict[str, str], of_record: bool) -> str | None:
    """The line to print when the tree a run ships isn't `main`'s: its HEAD is no ancestor of the checkout's origin/main, or it has
    uncommitted changes. Such a run is a trial (`env` gains TRIAL_ENV=1) unless it says otherwise (--of-record, or its own --env
    TRIAL_ENV). None, `env` untouched, for a run of main's, one that says otherwise, or one that ships no tree; a checkout whose
    origin/main or git state can't be read gets its line and keeps today's environment, since the launcher won't guess."""
    from . import launcher

    if source is None or of_record or TRIAL_ENV in env:
        return None

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(launcher.git(*args), cwd=source, capture_output=True, text=True, env=launcher.git_env())

    status = git("status", "--porcelain", "--untracked-files=all")
    if status.returncode != 0 or git("rev-parse", "--verify", "-q", "origin/main").returncode != 0:
        return (f"research run: can't tell whether {source} is main's (no git status or no origin/main there), so the run is not "
                f"made a trial; pass --env {TRIAL_ENV}=1 if it is one")
    ancestor = git("merge-base", "--is-ancestor", "HEAD", "origin/main").returncode
    if ancestor not in (0, 1):
        return f"research run: can't tell whether {source}'s HEAD is on origin/main, so the run is not made a trial"
    why = [w for w, yes in (("its HEAD isn't on origin/main", ancestor == 1), ("it has uncommitted changes", bool(status.stdout.strip())))
           if yes]
    if not why:
        return None
    env[TRIAL_ENV] = "1"
    return (f"research run: {source} isn't main's ({' and '.join(why)}), so the run is a trial ({TRIAL_ENV}=1: its measurements write "
            f"no point); --of-record or --env {TRIAL_ENV}=0 takes a point of record from it")


def _run_remote(ns: argparse.Namespace, root: Path, harness_opts: list[str], command: list[str], queue: dict | None = None) -> int:
    if not ns.project:
        print("research run --on: --project is required (the machine is bound to a project)", file=sys.stderr)
        return 2
    env = {}
    for kv in ns.env:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            print(f"research run: --env wants K=V, got {kv!r}", file=sys.stderr)
            return 2
        env[k] = v
    if queue:
        cpus = str(int((queue.get("job") or {}).get("cpus") or 1))
        env = {**dict.fromkeys(THREAD_POOL_VARS, cpus), **env}
    if said := branch_trial(Path(ns.source).expanduser() if ns.source else None, env, getattr(ns, "of_record", False)):
        print(said, file=sys.stderr)
    asked_cwd = remote.flag_value(harness_opts, "--cwd")
    if asked_cwd is not None and not os.path.isabs(asked_cwd) and not ns.source:
        print(f"research run --on {ns.on}: --cwd {asked_cwd} is relative to the shipped source tree, and there is none; pass --source GITDIR "
              f"or an absolute --cwd (the default is the run dir)", file=sys.stderr)
        return 2
    if asked_cwd is None and ns.source and command and "/" in command[0] and not os.path.isabs(command[0]):
        print(f"research run --on {ns.on}: {command[0]} is relative, and without --cwd the workload starts in the run dir, not the shipped "
              f"tree; pass --cwd source (or --cwd DIR)", file=sys.stderr)
        return 2
    harness_args = ["--stage", ns.stage, *harness_opts]
    for e in ns.expect:
        harness_args += ["--expect", e]
    if ns.require_result:
        harness_args.append("--require-result")
    # the store flags travel as `research run` flags: the machine-side runner computes derivation/reuse_key in the shipped source tree
    if ns.tool:
        # the machine runs the shipped tree's research package when --source carries one, else THIS launcher's: that one must know the tool
        from .store import tools_registry
        if remote.source_tool_package(Path(ns.source).expanduser() if ns.source else None) is None and ":" not in ns.tool \
                and ns.tool not in tools_registry.REGISTRY:
            print(f"research run --on {ns.on}: launcher research package does not know tool {ns.tool!r}; pass --source with tools/research "
                  f"(registered here: {', '.join(sorted(tools_registry.REGISTRY))})", file=sys.stderr)
            return 3
        harness_args += ["--tool", ns.tool]
    for s in ns.scratch:
        harness_args += ["--scratch", s]
    if ns.campaign:
        harness_args += ["--campaign", ns.campaign]
    if ns.cold_lean_build:
        harness_args += ["--cold-lean-build", ns.cold_lean_build]
    run_dir = _take_run_dir(ns, root)
    run_id = run_dir.name
    custody = ns.custody_r2 is not False
    if not custody:
        print(f"research run --on {ns.on}: --no-custody-r2: this run's records stay on the machine until `research fetch --all {run_id}`",
              file=sys.stderr)
    source = Path(ns.source).expanduser() if ns.source else None
    urls = lean_records_urls(source, command)
    sends = [Path(s).expanduser() for s in ns.send]
    # the request as any machine would take it: what a late twin of the run is launched with too (research.asker)
    what = dict(project=ns.project, command=command, harness_args=harness_args, cwd=None, env=env, exclusive=ns.exclusive,
                mem_gb=ns.mem_gb, mem_wait_s=ns.mem_wait, custody_ttl=(ns.custody_ttl or "6h") if custody else None,
                preflight_tool=ns.preflight, job_user=ns.job_user, job_namespaces=ns.job_namespaces,
                gpus=None if queue else ns.gpus, cards=None if queue else ns.card or None, timed=ns.timed and not queue,
                store_read=ns.store_read, mem_limit=_stated_limit(ns))
    try:
        rec = remote.launch(run_id=run_id, local_dir=run_dir, taken=True, machine_name=ns.on, source=source,
                            sends=[*sends, *([urls] if urls else [])], queue=queue, auto=getattr(ns, "placed", None), **what)
    except remote.RunIdTaken:
        raise
    except remote.Refused as e:
        print(f"research run --on {ns.on}: refused: {e}", file=sys.stderr)
        ns.cannot_start = str(e) if isinstance(e, remote.CannotStart) else None
        return 3
    finally:
        if urls:
            shutil.rmtree(urls.parent, ignore_errors=True)
    launch = rec.get("launch") or {}
    if rec["phase"] == "refused":
        print(f"research: run {run_id} refused on {ns.on} ({launch.get('fault') or 'Refused'}): {launch.get('refused')}  (recorded in {run_dir})", file=sys.stderr)
        ns.cannot_start = remote.cannot_start(launch)
        return 3
    print(f"research: run {run_id} launched on {ns.on} ({rec['pod_id']}) pid={launch.get('runner_pid')} -> {rec['remote_run_dir']}", file=sys.stderr)
    if launch.get("unconfirmed"):
        print(f"research: {ns.on} could not confirm its runner is up ({launch['unconfirmed']}); `research fetch {run_id}` says how it went",
              file=sys.stderr)
    if launch.get("first_record") == "disk-hold":
        print(f"research: {ns.on} holds it for disk before its runner starts (research disk-hold, in its launcher.log)", file=sys.stderr)
    if launch.get("first_record") == "cpu-hold":
        print(f"research: {ns.on} holds it until whole cores of its own are free (research cpu-hold, in its launcher.log)", file=sys.stderr)
    print(f"research: workload cwd: {rec.get('workload_cwd') or remote.WORKLOAD_CWD_DEFAULT}", file=sys.stderr)
    if asks := getattr(ns, "asks", None):
        from . import asker

        asks = {**asks, "home": ns.on, "pool": ns.pool, "commit": rec.get("source_sha")}
        print(f"research: {asker.leave(run_dir, asks, source, what, sends)}", file=sys.stderr)
    if getattr(ns, "wait", False):
        launched_s = time.monotonic() - getattr(ns, "started", time.monotonic())
        return wait_remote(run_id, run_dir, every_s=ns.wait_every, max_s=max(1.0, waitcap.max_s(ns.wait_max) - launched_s))
    print(f"research: observe with `research fetch {run_id}`; the workload does not depend on this session staying alive", file=sys.stderr)
    return 0


def _moved_to(run_dir: Path) -> Path | None:
    """The run dir of the late twin that may be the run in ``run_dir`` (`asker.twin`), found here or on its machine, or None."""
    from . import asker

    if not (tw := asker.twin(run_dir)):
        return None
    try:
        return _run_dir(run_dir.parent, tw["run"], tw["machine"])
    except (FileNotFoundError, LookupError) as e:
        print(f"research: {run_dir.name}: its late twin {tw['run']} was not found on {tw['machine']} ({e}), so the run is not "
              "followed there", file=sys.stderr)
        return None


def wait_remote(run_id: str, run_dir: Path, *, every_s: float, max_s: float = waitcap.WAIT_LIMIT_S, fetch=None, sleep=None,
                clock=None, moved=_moved_to, said=None) -> int:
    """`research run --on ... --wait`: fetch the run's records every `every_s` seconds until it has ended, and return its rc (1 when
    it ended without one, 3 when the machine refused it). While it goes, each line slot.py or lean_slot.py adds to its stderr.log
    (``said``: `remote.slot_lines`), where it waits for a place and behind whom, is printed as it appears. A run that left its line without starting while its late twin may
    run (``moved``) is followed there: the twin's end is the run's. An unreachable machine is waited out, as `research fetch`
    would be, but no wait outlasts `max_s` of `clock` time: then the run goes on, the check-back command is printed, and it
    returns STILL_GOING (research.waitcap)."""
    import time

    from . import asker

    sleep, clock = sleep or time.sleep, clock or time.monotonic
    start = clock()
    fetch = fetch or (lambda d: remote.fetch(d, timeout=max_s - (clock() - start)))
    said = said or (lambda d: remote.slot_lines(d, timeout=max(1.0, min(30.0, max_s - (clock() - start)))))
    told = 0
    while True:
        rec = fetch(run_dir)
        s = R.summarize(run_dir)
        if s["state"] in R.ENDED and not asker.started(s) and (twin := moved(run_dir)):
            on = (remote._read_json(twin / "remote.json") or {}).get("machine")
            print(f"research: run {run_id} left its line without starting ({s['state']}); its late twin {twin.name}"
                  f"{f' on {on}' if on else ''} is the run now, and this waits for it", file=sys.stderr)
            run_id, run_dir, told = twin.name, twin, 0
            continue
        if s["state"] in R.ENDED:
            if s["state"] == "refused":
                rc = 3
            elif s["state"] == "done":
                rc = s["rc"] if isinstance(s["rc"], int) else 0
            else:
                rc = s["rc"] if isinstance(s["rc"], int) and s["rc"] != 0 else 1
            why = f": {s['why']}" if s.get("why") else ""
            print(f"research: run {run_id} {s['state']} (rc {s['rc']}){why}", file=sys.stderr)
            if s.get("custody_refused"):
                print(f"research: run {run_id}: {_refused_text(s['custody_refused'])}", file=sys.stderr)
            return rc
        if (rec or {}).get("last_fetch_error"):
            print(f"research: run {run_id}: machine unreachable (rc {rec['last_fetch_error'].get('rc')}); still waiting", file=sys.stderr)
        else:
            lines = said(run_dir)
            for line in lines[told:]:
                print(f"research: run {run_id}: {line}", file=sys.stderr, flush=True)
            told = max(told, len(lines))
        if (left := max_s - (clock() - start)) <= 0:
            print(waitcap.still_going(f"run {run_id} ({s['state']})", f"research status {run_id}", clock() - start), file=sys.stderr)
            return waitcap.STILL_GOING
        sleep(min(every_s, left))


def _run_dir(root: Path, ref: str, on: str | None, *, unique: bool = False) -> Path:
    """`ref` under the local runs root, else, for a full run id, the run another VM launched, adopted from the machine that holds
    it (`remote.adopt`; `unique`: refused when two machines hold it).  FileNotFoundError names each machine's answer, and the store's
    attempt when it has one; LookupError when `on` names another machine than the local run dir's."""
    try:
        d = R.resolve(root, ref)
    except FileNotFoundError:
        from .store import ids

        if not ids.is_run_id(ref):
            raise
    else:
        if on and (held := (remote._read_json(d / "remote.json") or {}).get("machine")) != on:
            raise LookupError(f"{d.name} is {f'on {held}' if held else 'a local run'} (its local run dir), not on {on}")
        return d
    try:
        return remote.adopt(root, ref, on=on, unique=unique)
    except remote.Refused as e:
        from .pods import slurm

        if (published := slurm.adopt(root, ref)) is not None:
            return published
        raise FileNotFoundError(f"no run {ref!r} under {root}, and {e}{_attempt_hint(ref)}") from None


def _attempt_hint(run_id: str) -> str:
    try:
        from .store.local import LocalStore

        found = LocalStore().get_attempt(run_id) is not None
    except Exception:  # noqa: BLE001  no store, no remote: the hint is optional
        return ""
    return f"; the store has its attempt: `research data show {run_id}`" if found else ""


def cmd_fetch(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="research fetch")
    ap.add_argument("ref")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--on", default=None, metavar="NAME", help="a run another VM launched: look for it on this machine only")
    ap.add_argument("--all", action="store_true", help="every file, verified by sha256; writes preserved.json last")
    ns = ap.parse_args(argv)
    root = R.runs_root(ns.runs_dir)
    if ns.all and (why := R.disk_floor_refusal(root)):          # the records alone are small: observing a run stays possible
        print(f"research fetch --all: refused: {why}", file=sys.stderr)
        return 3
    try:
        run_dir = _run_dir(root, ns.ref, ns.on)
        rec = remote.fetch(run_dir, everything=ns.all)
    except (FileNotFoundError, LookupError, remote.Refused) as e:
        print(f"research fetch: {e}", file=sys.stderr)
        return 1
    if rec.get("last_fetch_error"):
        lo = rec.get("last_observed") or {}
        print(f"research fetch: machine unreachable ({rec['last_fetch_error']['stderr'].strip() or 'rc ' + str(rec['last_fetch_error']['rc'])}); "
              f"last observed {lo.get('state')} at {lo.get('at_utc')}; current status unknown", file=sys.stderr)
        return 4
    s = R.summarize(run_dir)
    if ex := rec.get("launcher_exited"):
        print(f"research fetch: {s['run_id']}: the machine's runner (pid {ex['runner_pid']}) exited without writing status.json; "
              f"launcher.log ends: {ex['last_line'] or '(empty)'}", file=sys.stderr)
    if gone := rec.get("runner_gone"):
        print(f"research fetch: {s['run_id']}: it ended without recording it: {gone['why']}", file=sys.stderr)
    print(f"research: {s['run_id']} observed {rec['observed_utc']}: {s['state']} rc={s['rc']} class={s['class'] or '-'} result={s['result']}"
          + (f"  preserved={'yes' if rec.get('preserved') else 'NO: ' + json.dumps(rec.get('preserve_error'))}" if ns.all else ""))
    if ns.all and rec.get("refused"):
        from .store.private import summary

        print(f"research fetch --all: {s['run_id']}: {len(rec['refused'])} private file(s) refused, not copied and left on the machine: "
              f"{summary(rec['refused'])}", file=sys.stderr)
    marker = rec.get("fetched_marker") if ns.all else None
    if marker and not marker.get("written"):
        print(f"research: {s['run_id']}: .fetched NOT written on the machine ({marker.get('reason')}); a pod guard keeps refusing to terminate",
              file=sys.stderr)
    return 0


def cmd_cancel(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="research cancel", description="stop a remote run the one way that keeps its custody: SIGTERM to its "
                                                                     "workload's process group and its whole cgroup scope, recorded as a "
                                                                     "manual cancel; the runner SIGKILLs what is left 20 s later "
                                                                     "(remote.cancel). A run that hasn't started, held on "
                                                                     "its machine (disk-hold, cpu-hold), is withdrawn: its hold "
                                                                     "ends and refused.json records it Withdrawn. A run that "
                                                                     "has a late twin on another machine is cancelled "
                                                                     "with it: whichever of the two is left. A run on a "
                                                                     "Slurm machine: scancel of its job, through the machine "
                                                                     "that submitted it")
    ap.add_argument("ref", help="a run id or prefix under the runs root; a full run id another VM launched is found on its machine")
    ap.add_argument("--reason", required=True)
    ap.add_argument("--by", default=os.environ.get("RESEARCH_LANE") or os.environ.get("USER") or "-")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--on", default=None, metavar="NAME", help="a run another VM launched: look for it on this machine only")
    ns = ap.parse_args(argv)
    root = R.runs_root(ns.runs_dir)
    try:
        run_dir = _run_dir(root, ns.ref, ns.on, unique=True)
    except (FileNotFoundError, LookupError, remote.Refused) as e:
        print(f"research cancel: {e}", file=sys.stderr)
        return 1
    from . import asker

    dirs = [run_dir]
    if tw := asker.twin(run_dir):
        # a run that moved, or may move, to its late twin: the cancel is of the run, so of whichever of the two is left
        try:
            dirs.append(_run_dir(root, tw["run"], tw["machine"], unique=True))
        except (FileNotFoundError, LookupError, remote.Refused) as e:
            print(f"research cancel: {run_dir.name}: its late twin {tw['run']} was not found on {tw['machine']} ({e}); if its "
                  f"asker was still launching it, `research cancel {tw['run']} --on {tw['machine']}` cancels it once it is there",
                  file=sys.stderr)
        else:
            print(f"research cancel: {run_dir.name} has a late twin, {tw['run']} on {tw['machine']}: cancelling what is left of both",
                  file=sys.stderr)
            dirs = [d for d in dirs if _may_run(d)] or dirs[:1]
    return max(_cancel(d, ns.reason, ns.by) for d in dirs)


def _may_run(run_dir: Path) -> bool:
    """Whether the remote run in ``run_dir`` may still run: its records, fetched now, don't say it ended. A machine that
    doesn't answer leaves it as it was last seen."""
    with contextlib.suppress(remote.Refused):
        remote.fetch(run_dir)
    return R.summarize(run_dir)["state"] not in R.ENDED


def _cancel(run_dir: Path, reason: str, by: str) -> int:
    """`research cancel` of one run: `remote.cancel`, and what it did in words; 0 when the cancel was delivered."""
    try:
        out = remote.cancel(run_dir, reason=reason, by=by)
    except remote.Refused as e:
        print(f"research cancel: {e}", file=sys.stderr)
        return 1
    if job := out.get("slurm_job"):
        print(f"research cancel: {run_dir.name}: scancel of Slurm job {job} through {out['via']} (Slurm's state for it now: "
              f"{out['state'] or 'none, it has dropped the job'}); {out['via']} copies and publishes what the job left "
              f"(`research fetch {run_dir.name}`)")
        return 0
    if out.get("withdrawn"):
        holds = ", ".join(f"research {h['hold']} pid {h['pid']}" for h in out["holds"])
        print(f"research cancel: {run_dir.name}: withdrawn before it started: SIGTERM to its hold ({holds}), recorded as a manual "
              f"cancel; refused.json records it {(out.get('refused') or {}).get('fault')}")
        if out.get("released"):
            print(f"research cancel: {run_dir.name}: removed what its launch staged: {', '.join(out['released'])}")
        return 0
    if not out["delivered"]:
        print(f"research cancel: {run_dir.name}: SIGTERM to process group {out['pgid']} not delivered ({out['why']})", file=sys.stderr)
        return 1
    print(f"research cancel: {run_dir.name}: SIGTERM to its workload's process group {out['pgid']} ({out['processes']} process(es)), "
          f"recorded as a manual cancel; the runner records the exit and publishes custody (`research fetch {run_dir.name}`)")
    scope = out.get("scope") or {}
    if scope.get("scopes"):
        print(f"research cancel: {run_dir.name}: and to the {(scope.get('SIGTERM') or {}).get('n', 0)} other process(es) of its scope(s) "
              f"{', '.join(p.rsplit('/', 1)[-1] for p in scope['scopes'])}")
    if scope.get("fallback"):
        print(f"research cancel: {run_dir.name}: {scope['fallback']}")
    if scope.get("runner_kills_after_s") is not None:
        print(f"research cancel: {run_dir.name}: the runner SIGKILLs what is left of the run {scope['runner_kills_after_s']:g} s after the "
              f"SIGTERM and records it in status.json (`scope_end`)")
    elif scope.get("cancel_killed_after_s") is not None:
        left = scope.get("left") or []
        print(f"research cancel: {run_dir.name}: {scope.get('why')}, so the cancel SIGKILLed what was left of the run "
              f"{scope['cancel_killed_after_s']:g} s after the SIGTERM ({(scope.get('SIGKILL') or {}).get('n', 0)} process(es)); "
              + (f"still there: {', '.join(left)}" if left else "none is left") + f"; status.json `scope_end` {scope.get('status_json')}")
    if ran := _ran_text(R.summarize(run_dir), datetime.now(timezone.utc)):
        print(f"research cancel: {run_dir.name} {ran}")
    return 0


def _utc(text: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(text).astimezone(timezone.utc) if text else None
    except ValueError:
        return None


def _ran_text(s: dict, now: datetime) -> str:
    """How long a run ran, and how much of that its check waited for a check slot (runs.SLOT_FILE): its state reads `running` from
    launch, so a check that waited 95 min for a slot and checked for 12 would otherwise read as 107 min in."""
    if not (start := _utc(s.get("started_utc"))):
        return ""
    sl, mins = s.get("slot") or {}, lambda a, b: f"{max(0.0, (b - a).total_seconds()) / 60:.0f} min"
    text = f"ran {mins(start, now)} since {start:%Y-%m-%dT%H:%MZ}"
    since, took = _utc(sl.get("since")), _utc(sl.get("took"))
    if sl.get("state") == "held" and since and took:
        return f"{text}: waited {mins(since, took)} for a check slot, then checked {mins(took, now)} in slot {sl.get('slot')}"
    if sl.get("state") == "waiting" and since:
        return f"{text}: waiting for a check slot since {since:%H:%MZ} ({mins(since, now)}), so its check never started"
    if sl.get("state") == "left":
        return f"{text}: left the check line without a slot ({sl.get('why')}), so its check never started"
    return text


def cmd_compare(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="research compare", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="ORIGINAL... REPLAY: the replay's verdict against the originals, read from the evidence store by run id (local, "
                    "else its remote), so the run dirs need not exist here. Exit 0 for same, within-band and expected-change, 1 for "
                    "differs. --dirs (or a run the store lacks): the descriptive diff of two run dirs under --runs-dir.",
        epilog=C.__doc__)
    ap.add_argument("runs", nargs="+", metavar="RUN", help="run ids: one or more originals, then the replay")
    ap.add_argument("--expect", default=None, help="a replay_expect value (`refused: FORM`, `blocked: GATE`); default: the latest "
                                                   "replay_expect label on the first original, if any")
    ap.add_argument("--no-expect", action="store_true", help="ignore the originals' replay_expect labels")
    ap.add_argument("--store", default=None, help="store root (default $RESEARCH_STORE or ~/.research/store)")
    ap.add_argument("--dirs", action="store_true", help="the descriptive diff of two run directories (BASELINE CANDIDATE)")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--json", action="store_true")
    ns = ap.parse_args(argv)
    if len(ns.runs) < 2:
        ap.error("needs at least one original and the replay")
    if not ns.dirs:
        from .store import ids as store_ids
        from .store.local import LocalStore, StoreError

        st = LocalStore(ns.store)
        try:
            bad = [r for r in ns.runs if not store_ids.is_run_id(r)]
            if bad:
                raise LookupError(f"{bad[0]}: not a full run id")
            atts = [C.load(st, r) for r in ns.runs]
            expect = None if ns.no_expect else ns.expect
            if expect is None and not ns.no_expect:
                labels = st.labels(ns.runs[0], key=C.EXPECT_KEY)
                expect = str(labels[-1].value) if labels else None
            v = C.verdict(atts[:-1], atts[-1], expect)
        except LookupError as e:
            if len(ns.runs) != 2:
                print(f"research compare: {e}", file=sys.stderr)
                return 1
            print(f"research compare: {e}; comparing the run dirs instead", file=sys.stderr)
        except StoreError as e:
            print(f"research compare: {e}", file=sys.stderr)
            return 1
        except ValueError as e:
            print(f"research compare: {e}", file=sys.stderr)
            return 2
        else:
            print(json.dumps(v.to_doc(), indent=2, sort_keys=True) if ns.json else C.render_verdict(v))
            return 1 if v.verdict == C.DIFFERS else 0
        finally:
            st.close()
    if len(ns.runs) != 2:
        ap.error("--dirs compares exactly two run dirs")
    root = R.runs_root(ns.runs_dir)
    try:
        b, c = R.resolve(root, ns.runs[0]), R.resolve(root, ns.runs[1])
    except (FileNotFoundError, LookupError) as e:
        print(f"research compare: {e}", file=sys.stderr)
        return 1
    rep = C.compare(b, c)
    print(json.dumps(rep, indent=2, sort_keys=True, default=str) if ns.json else C.render(rep))
    return 0


def cmd_env(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="research env", description="the PYTHONPATH a source tree's workspace declares (research.pythonpath)")
    ap.add_argument("--source", required=True, metavar="TREE", help="a checkout or shipped tree with a root pyproject.toml [tool.uv.workspace]")
    ap.add_argument("--rev", default=None, help="read this git revision of TREE instead of its files")
    ap.add_argument("--json", action="store_true")
    ns = ap.parse_args(argv)
    from .pythonpath import import_roots_dir, import_roots_git, pythonpath

    tree = Path(ns.source).expanduser().resolve()
    try:
        derived = import_roots_git(tree, ns.rev) if ns.rev else import_roots_dir(tree)
    except LookupError as e:
        print(f"research env: {e}", file=sys.stderr)
        return 1
    if ns.json:
        print(json.dumps({**derived, "tree": str(tree), "pythonpath": pythonpath(str(tree), derived)}, indent=2))
    else:
        print(f"export PYTHONPATH={pythonpath(str(tree), derived)}")
    for m in derived["missing"]:
        print(f"research env: declared but absent: {m}", file=sys.stderr)
    if not derived["roots"]:
        print(f"research env: {tree}: no import roots ({derived['source']})", file=sys.stderr)
        return 1
    return 0


def cmd_launch_request(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="research launch-request")
    ap.add_argument("--expect-tool", default=None, metavar="IDENTITY", help="the launcher's remote.tool_identity of the package it shipped")
    ap.add_argument("request")
    ns = ap.parse_args(argv)
    try:
        remote.check_tool(ns.expect_tool)                 # before the claim: a mismatched package must not interpret the request
        out = remote.launch_request(Path(ns.request))
    except remote.Refused as e:
        print(json.dumps({"claimed": False, "refused": str(e), "fault": type(e).__name__}))
        return 3
    print(json.dumps(out))
    return 0


def _read_holds(rows: list[dict]) -> None:
    """Each live run's `scope_memory` and `holds` (research.holds' lines) where it executes, one ssh per machine for remote runs,
    or its `scope_memory_error`."""
    from . import holds, scopemem

    remotes = [Path(s["dir"]) for s in rows if s.get("remote_rec")]
    got = remote.node_readings(remotes) if remotes else {}
    for s in rows:
        if s.get("remote_rec"):
            r = got.get(str(Path(s["dir"]))) or {"error": "not read"}
        else:
            doc = scopemem.node([str(s["dir"])])
            r = {"run": doc.pop("runs")[str(s["dir"])], "node": doc, "machine": None}
        if r.get("error"):
            s["scope_memory_error"] = r["error"]
            continue
        s["scope_memory"] = r["run"]["memory"]
        s["holds"] = holds.lines(s.get("run_id") or s["id"], r)


def _fmt(s: dict) -> str:
    cmd = " ".join(s["command"]).replace("\n", " ") if s.get("command") else "?"
    if len(cmd) > 50:
        cmd = cmd[:47] + "..."
    rc = "" if s["rc"] is None else str(s["rc"])
    res = "-" if not s["result_present"] else ("ok" if s["result_valid"] else "BAD")
    val = s["validation"] or "-"
    where = (s.get("remote") or {}).get("machine") or "local"
    return f"{s['id']:<24} {str(s['state']):<10} {rc:>3}  {(s['class'] or ''):<22} {res:<4} {val:<8} {str(s['project']):<10} {where:<11} {str(s['stage']):<16} {cmd}"


def _refused_text(refused: list[dict]) -> str:
    from .store.private import summary

    return (f"{len(refused)} private file(s) refused by custody: never uploaded, left on the run's machine and never evicted: "
            f"{summary(refused)}")


def cmd_status(argv: list[str]) -> int:
    from . import checkview, memmark

    ap = argparse.ArgumentParser(prog="research status")
    ap.add_argument("ref", nargs="?", help="just this run, its records fetched first while it is remote and not finished (a full run "
                                           "id another VM launched is found on its machine); once it has ended, a `mem` line "
                                           "with the most it held, what it asked and its memory limit (research.memmark): the "
                                           "figure to size --mem-gb from")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--on", default=None, metavar="NAME", help="with RUN another VM launched: look for it on this machine only")
    ap.add_argument("--all", action="store_true", help="every run, not just the last 20")
    ap.add_argument("--refresh", action="store_true", help="fetch the records of every non-terminal remote run first, and read each "
                                                          "active one's memory on its machine (research.scopemem)")
    ap.add_argument("--balance", action="store_true", help="show the provider's account ledger (balance, spend limit, current $/h) with its observation time")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--also", action="append", default=[], metavar="FILE",
                    help="with RUN: fetch this file of its run dir with its records (repeatable): a workload's own progress file")
    ap.add_argument("--basis", default=None, metavar="RUN",
                    help="with RUN, a check: time its steps against this finished check (default: the newest other finished "
                         "check on its machine)")
    ns = ap.parse_args(argv)
    root = R.runs_root(ns.runs_dir)
    ledger = None
    if ns.balance:
        try:
            from .pods import runpod
            from .telemetry.events import utc_now_ms

            data = runpod._graphql("{ myself { clientBalance spendLimit currentSpendPerHr } }")["data"]["myself"]
            ledger = {"provider": "runpod", "observed_utc": utc_now_ms(), **data}
        except Exception as e:  # noqa: BLE001
            ledger = {"provider": "runpod", "error": f"{type(e).__name__}: {e}"}
    one = None
    if ns.ref:
        try:
            one = _run_dir(root, ns.ref, ns.on)
        except (FileNotFoundError, LookupError) as e:
            print(f"research status: {e}", file=sys.stderr)
            return 1
    if ns.refresh or one:
        for s in [R.summarize(one)] if one else R.list_runs(root):
            if s.get("remote_rec") and (s["state"] not in R.TERMINAL or (one and (ns.also or not (Path(s["dir"]) / checkview.SPANS).exists()))) \
                    and (s["remote_rec"].get("remote_run_dir") or s["remote_rec"].get("provider") == "slurm"):
                try:
                    remote.fetch(Path(s["dir"]), also=(*ns.also, *checkview.CHECK_FILES) if one else ())
                except remote.Refused as e:
                    print(f"research status: {s['id']}: {e}", file=sys.stderr)
    rows = [R.summarize(one)] if one else R.list_runs(root)
    if not ns.all:
        rows = rows[-20:]
    if one:
        from . import asker

        rows[0]["auto"] = asker.told(rows[0], time.time())
        if twin := _moved_to(one):                              # the run is followed to its late twin: its row comes next
            with contextlib.suppress(remote.Refused):
                remote.fetch(twin)
            rows.append({**(s := R.summarize(twin)), "auto": asker.told(s, time.time())})
    unread = 0
    live = []
    for s in rows:
        rr = s.get("remote_rec")
        if s["state"] not in R.ACTIVE or (rr and not rr.get("remote_run_dir")):
            continue
        if rr and not (ns.refresh or one):
            unread += 1
            continue
        live.append(s)
    _read_holds(live)
    check = _check_view(root, one, ns.basis) if one and checkview.is_check(one) else None
    if ns.json:
        print(json.dumps({"runs_root": str(root), "runs": rows, "ledger": ledger, **({"check": check} if check else {})},
                         indent=2, sort_keys=True))
        return 0
    if ledger:
        if ledger.get("error"):
            print(f"ledger    unavailable: {ledger['error']}")
        else:
            print(f"ledger    runpod balance ${ledger['clientBalance']:.2f}  spend limit ${ledger['spendLimit']}  now ${ledger['currentSpendPerHr']}/h  (observed {both(ledger['observed_utc'])}; the provider's numbers, not a research counter)")
        print()
    if not rows:
        print(f"no runs under {root}")
        return 0
    print(f"{'run':<24} {'state':<10} {'rc':>3}  {'class':<22} {'res':<4} {'valid':<8} {'project':<10} {'where':<11} {'stage':<16} command")
    for s in rows:
        print(_fmt(s))
        for label, text in s.get("holds") or []:
            print(f"{'':<26}{label:<4} {text}")
        for text in s.get("auto") or []:
            print(f"{'':<26}auto {text}")
        if s.get("scope_memory_error"):
            print(f"{'':<26}mem  unread: {s['scope_memory_error']}")
        if one and s["has_status"] and s["state"] not in R.ACTIVE:
            print(f"{'':<26}mem  {memmark.line(s.get('memory'))}")
        if refused := s.get("custody_refused"):
            print(f"{'':<26}priv {_refused_text(refused)}")
        for line in (check or []) if s is rows[0] else []:
            print(f"{'':<26}{line}")
    active = sum(1 for s in rows if s["state"] in R.ACTIVE)
    unfetched = sum(1 for s in rows if s.get("remote_rec") and not s["has_job"] and s["state"] != "refused")
    print(f"\n{len(rows)} shown ({active} active" + (f", {unfetched} remote not yet fetched: `research status --refresh`" if unfetched else "")
          + (f", memory of {unread} active remote run(s): `--refresh` or `research status RUN`" if unread else "") + f") under {root}"
          f"   res: result.json ok/BAD/-absent   valid: the workload's own checker")
    return 0


def _check_view(root: Path, run_dir: Path, basis_ref: str | None) -> list[str]:
    """`checkview.view` of a check run: against ``basis_ref`` (a finished check, fetched when it is remote), else the newest
    other finished check on the run's machine, else none; its first line names the basis."""
    from . import checkview

    basis, why = None, ""
    if basis_ref:
        try:
            basis = _run_dir(root, basis_ref, None)
        except (FileNotFoundError, LookupError) as e:
            why = f"--basis {basis_ref}: {e}"
        else:
            if (remote._read_json(basis / "remote.json") or {}).get("remote_run_dir") and not checkview.finished(basis):
                try:
                    remote.fetch(basis, also=checkview.CHECK_FILES)
                except remote.Refused as e:
                    why = f"--basis {basis_ref}: {e}"
            if not checkview.finished(basis):
                basis, why = None, why or f"--basis {basis_ref} is no finished check"
    elif not checkview.finished(run_dir) and (rec := remote._read_json(run_dir / "remote.json") or {}).get("remote_run_dir"):
        ssh = remote.ssh_argv(rec["host"], rec["port"], user=rec.get("user") or "root")
        try:
            basis = checkview.remote_basis(rec, ssh, root / ".check-basis", remote.ssh_read)
        except (tarfile.TarError, OSError) as e:
            why = f"the machine's newest finished check couldn't be read: {type(e).__name__}: {e}"
    head = [] if checkview.finished(run_dir) and not basis_ref else [
        f"basis   {basis.name}" if basis else f"basis   none{f' ({why})' if why else ''}"]
    return head + checkview.view(run_dir, datetime.now(UTC), basis)


def _slot_text(sl: dict) -> str:
    """A run's check-slot record (runs.SLOT_FILE) in a line: waiting since when and why, the slot it took and when, or why it left."""
    if sl.get("state") == "held":
        return f"check slot {sl.get('slot')} (cores {sl.get('cores')}) taken {sl.get('took')}, after waiting in line since {sl.get('since')}"
    if sl.get("state") == "left":
        return f"left the check line at {sl.get('left')} without a slot, waiting since {sl.get('since')}: {sl.get('why')}"
    return f"waiting in the check line since {sl.get('since')}, not started" + (f": {sl['why']}" if sl.get("why") else "")


def _tool_line(tool: dict | None) -> str:
    if tool is None:
        return "unknown (v0.1 record: the harness alone wrote it)"
    sha = tool.get("research_git_sha")
    state = "" if tool.get("research_dirty") is None else (" (dirty)" if tool.get("research_dirty") else " (clean)")
    ident = f"git {sha[:12]}{state}" if sha else (f"snapshot {tool['research_snapshot']}" if tool.get("research_snapshot") else "no git sha, no snapshot")
    return f"research {tool.get('research_version')} @ {ident}; classifier {tool.get('classifier_version')}"


def cmd_inspect(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="research inspect")
    ap.add_argument("ref", help="run id, unique prefix, or directory; a full run id another VM launched is fetched from its machine")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--on", default=None, metavar="NAME", help="a run another VM launched: look for it on this machine only")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--py-spy", action="store_true", help="instead: print a py-spy dump of the live run's Python processes, read on its "
                                                          "machine (research.telemetry.pyspy)")
    ns = ap.parse_args(argv)
    root = R.runs_root(ns.runs_dir)
    try:
        run_dir = _run_dir(root, ns.ref, ns.on)
    except (FileNotFoundError, LookupError) as exc:
        print(f"research inspect: {exc}", file=sys.stderr)
        return 1
    if ns.py_spy:
        return _inspect_py_spy(run_dir)
    s = R.summarize(run_dir)
    if ns.json:
        print(json.dumps(s, indent=2, sort_keys=True))
        return 0
    print(f"run       {s['run_id']}   ({s['schema'] or 'no job.json'})")
    print(f"dir       {s['dir']}")
    if not s["readable"]:
        print(f"WARNING   job.json schema {s['schema']!r} is not one this research can read; fields below are best effort")
    print(f"exited    {s['state']}  rc={s['rc']} signal={s['signal']} wall_s={s['wall_s']}")
    if s["class"]:
        print(f"class     {s['class']} ({s['certainty']})" + (f": {s['why']}" if s["why"] else ""))
    print(f"result    {s['result']}")
    print(f"validated {s['validation'] or 'no validation reported'}  (the workload's checker; research does not verify proofs)")
    pres = s["preserved"]
    print(f"preserved {'yes: ' + str(pres.get('destination')) if pres else 'no preservation manifest'}")
    print(f"project   {s['project']}  lane={s['lane']}  stage={s['stage']}")
    print(f"source    tree_sha={s['tree_sha']}  workload_digest={s['workload_digest']}")
    if s["fingerprint_expected"] is not None or s["fingerprint_observed"] is not None:
        print(f"expected  {json.dumps(s['fingerprint_expected'], sort_keys=True)}")
        print(f"observed  {json.dumps(s['fingerprint_observed'], sort_keys=True)}")
    if s["measurements"]:
        print("measured  " + "; ".join(f"{m['name']}={m['value']} {m['unit']}" for m in s["measurements"][:12]))
    print(f"tool      {_tool_line(s['tool'])}")
    cost = s["cost"]
    print(f"cost      {('$' + str(cost['usd']) + ' est. (' + cost['basis'] + ')') if cost.get('usd') is not None else 'unknown: ' + str(cost.get('reason'))}")
    print(f"time      started={s['started_utc']}  ended={s['ended_utc']}")
    print(f"command   {' '.join(s['command']) if s['command'] else '?'}")
    if s["remote"]:
        r = s["remote"]
        print(f"remote    {r.get('machine')} ({r.get('pod_id')}) {r.get('root')}  tool={str(r.get('tool')).rsplit('/', 1)[-1]}  source={r.get('source_sha')}"
              + (f"  archive={str(r.get('source_archive_sha256'))[:16]} ({r.get('source_verified')})" if r.get("source_archive_sha256") else ""))
    if s.get("remote_rec"):
        rr = s["remote_rec"]
        lo = rr.get("last_observed") or {}
        print(f"observed  phase={rr.get('phase')} at={rr.get('observed_utc')} state={lo.get('state')}"
              + (f"  ERROR={rr.get('error')}" if rr.get("error") else "")
              + ("  (records shown are a cached copy; `research fetch` refreshes)" if rr.get("observed_utc") else "  (nothing fetched yet)"))
        if q := rr.get("queue"):
            print(f"queue     placed on {q.get('machine')} ({q.get('why')}); {q.get('phase')} phase")
        for line in (rr.get("auto") or {}).get("said") or ():
            print(f"auto      {line}")
    if sl := s.get("slot"):
        print(f"slot      {_slot_text(sl)}")
    if s["state"] in R.ACTIVE and (not s.get("remote_rec") or s["remote_rec"].get("remote_run_dir")):
        row = {**s, "id": Path(s["dir"]).name}
        _read_holds([row])
        for label, text in row.get("holds") or []:
            print(f"{label:<9} {text}")
        if row.get("scope_memory_error"):
            print(f"mem       unread: {row['scope_memory_error']}")
    files = sorted(p.name for p in Path(s["dir"]).iterdir() if p.is_file())
    print(f"files     {', '.join(files)}")
    missing = [n for n, ok in (("job.json", s["has_job"]), ("status.json", s["has_status"])) if not ok]
    if missing:
        print(f"missing   {', '.join(missing)}  (the run died before the harness wrote them)")
    return 0


def _inspect_py_spy(run_dir: Path) -> int:
    from .telemetry import pyspy

    if (run_dir / "remote.json").exists():
        try:
            text = remote.py_spy(run_dir)
        except remote.Refused as e:
            print(f"research inspect: {run_dir.name}: {e}", file=sys.stderr)
            return 1
    else:
        if (state := R.summarize(run_dir)["state"]) not in ("running", "waiting"):
            print(f"research inspect: {run_dir.name} is {state}: no live workload to dump", file=sys.stderr)
            return 1
        results = pyspy.of_run(run_dir)
        if results is None:
            print(f"research inspect: {pyspy.MISSING}", file=sys.stderr)
            return 3
        text = pyspy.render(results)
    sys.stdout.write(text)
    return 0


OPS_COMMANDS = ("keeper", "deploy")
OPS_SRC = Path(__file__).resolve().parents[4] / "infra" / "ops"


def hand_to_ops(cmd: str, rest: list[str]) -> int:
    """`research keeper|deploy ...` is `ops ...` (infra/ops), exec'd in this interpreter with this tree's
    infra/ops first on its path, so a venv synced before verity-ops existed still runs it. research never imports it."""
    env = dict(os.environ)
    if (OPS_SRC / "verity_ops" / "cli.py").is_file():
        env["PYTHONPATH"] = str(OPS_SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, [sys.executable, "-m", "verity_ops", cmd, *rest], env)


def main(argv: list[str] | None = None) -> int:
    # A test's `python -m research` runs its tree's code, and doesn't read at_main.py, which suites don't declare.
    if argv is None and not os.environ.get("PYTEST_CURRENT_TEST"):
        from .at_main import reexec

        reexec(sys.argv[1:])
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if argv[0] == "--version":
        from . import __version__

        print(__version__)
        return 0
    from .secret_hint import recover

    recover()
    cmd, rest = argv[0], argv[1:]
    if cmd in OPS_COMMANDS:
        return hand_to_ops(cmd, rest)
    if cmd == "run":
        return cmd_run(rest)
    if cmd == "status":
        return cmd_status(rest)
    if cmd == "inspect":
        return cmd_inspect(rest)
    if cmd == "fetch":
        return cmd_fetch(rest)
    if cmd == "cancel":
        return cmd_cancel(rest)
    if cmd == "compare":
        return cmd_compare(rest)
    if cmd == "launch-request":
        return cmd_launch_request(rest)
    if cmd == "run-preserve":
        from .store.run_preserve import main as run_preserve_main

        return run_preserve_main(rest)
    if cmd == "env":
        return cmd_env(rest)
    if cmd == "doctor":
        from .doctor import main as doctor_main

        return doctor_main(rest)
    if cmd == "disk-hold":
        from .disk import main as disk_main

        return disk_main(rest)
    if cmd == "cpu-hold":
        from .cores import main as cores_main

        return cores_main(rest)
    if cmd == "job-exec":
        from .jobuser import main as job_exec_main

        return job_exec_main(rest)
    if cmd == "mem":
        from .mem import main as mem_main

        return mem_main(rest)
    if cmd == "tele":
        from .telemetry.cli import main as tele_main

        return tele_main(rest)
    if cmd == "data":
        from .store.cli import main as data_main

        return data_main(rest)
    if cmd == "keep":
        from .retention import keep_main

        return keep_main(rest)
    if cmd == "retention":
        from .retention import main as retention_main

        return retention_main(rest)
    if cmd == "pods":
        from .pods.part import main as pods_main

        return pods_main(rest)
    if cmd == "monitors":
        from .monitors import main as monitors_main

        return monitors_main(rest)
    if cmd == "notes":
        from .notes import main as notes_main

        return notes_main(rest)
    if cmd == "digest":
        from .digest import main as digest_main

        return digest_main(rest)
    if cmd == "queue":
        from .queue import main as queue_main

        return queue_main(rest)
    if cmd == "goals":
        from .goals import main as goals_main

        return goals_main(rest)
    if cmd == "velocity":
        from .velocity import main as velocity_main

        return velocity_main(rest)
    if cmd == "metrics":
        from .metrics import main as metrics_main

        return metrics_main(rest)
    if cmd == "jobs":
        from .jobs.cli import main as jobs_main

        return jobs_main(rest)
    if cmd == "worker":
        from .jobs.cli import worker_main

        return worker_main(rest)
    if cmd == "git":
        from .commitmap import main as git_main

        return git_main(rest)
    if cmd in ("msg", "slack"):
        from .slack import main as slack_main

        if cmd == "slack":
            print("research: `research slack` is `research msg`; use `research msg`", file=sys.stderr)
        return slack_main(rest, prog="research msg")
    if cmd == "lean-times":
        from .lean_times import main as lean_times_main

        return lean_times_main(rest)
    if cmd == "run-times":
        from .run_times import main as run_times_main

        return run_times_main(rest)
    if cmd == "agents":
        from .agents import main as agents_main

        return agents_main(rest)
    age = checkout_age()
    print(f"research: unknown command {cmd!r}" + (f". {age} If {cmd!r} is newer than that, update the checkout "
                                                  "(`git pull`) and retry." if age else "") + f"\n\n{__doc__.strip()}",
          file=sys.stderr)
    return 2


def checkout_age(repo: Path = Path(__file__).resolve().parent) -> str:
    """Where this checkout's HEAD stands: its commit, and how far behind origin/main it is as of the last fetch (no network,
    so a credential prompt can't hang it; no date, since candidates pin theirs). Empty outside a git checkout."""
    import subprocess

    def git(*a: str) -> str:
        p = subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, timeout=20,
                           env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        return p.stdout.strip() if p.returncode == 0 else ""

    try:
        sha = git("rev-parse", "--short", "HEAD")
        behind = git("rev-list", "--count", "HEAD..origin/main")
    except (OSError, subprocess.SubprocessError):
        return ""
    if not sha:
        return ""
    if not behind:
        return f"This checkout is at {sha}."
    n = int(behind)
    return (f"This checkout is at {sha}, "
            + (f"{n} commit{'s' if n != 1 else ''} behind origin/main as of its last fetch." if n else
               "level with origin/main as of its last fetch."))


if __name__ == "__main__":
    sys.exit(main())

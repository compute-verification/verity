"""`suites`: every test suite in the repository, each run in its own process from its own directory, with passes cached.

    uv run tools/check/suites.py                     every suite whose inputs changed since it last passed here
    uv run tools/check/suites.py verity flock        only these suites (a package name, a directory, or a unique part of one;
                                                            `tests` is the repository's own)
    uv run tools/check/suites.py --quick             without the tests marked `slow`
    uv run tools/check/suites.py --changed REV       only the suites the change from REV touches (`touched`), under --quick
                                                            (`--slow` keeps the slow tests): the test modules it reaches keep
                                                            their slow tests (`taken_whole`)
    uv run tools/check/suites.py --fresh             run even where a pass is cached
    uv run tools/check/suites.py --lend-from COMMIT  leave out each suite with no pass here whose key in COMMIT's tree
                                                            is its key here: the check of COMMIT answers for it (`lent_by`)
    uv run tools/check/suites.py --allowances COMMIT run the tests an unexpired allowance at COMMIT names as expected
                                                            failures (`allowed_red`)
    uv run tools/check/suites.py --list              each suite, its inputs, and whether a pass is cached
    uv run tools/check/suites.py flock -- -k tanh    arguments after `--` go to pytest
    uv run tools/check/suites.py vllm --files 1/8    part 1 of 8 of a suite's test files (also `vllm:1/8`, `vllm:1,3/8`)

A suite is a directory whose `pyproject.toml` configures pytest (`[tool.pytest.ini_options]`). Its inputs are its own directory,
the directories of the workspace packages it depends on (its dependencies, extras and dependency groups, and theirs
transitively without their dependency groups, which are their own tests' tooling; a package that lists `exports` under
`[tool.verity.tests]` is those paths of it, what its dependents read, in place of its directory), the paths it lists under
`[tool.verity.tests] inputs` (with `inputs_only = true`, those alone in place of its dependencies' directories, for a suite whose
tests read a little of a large dependency), each of those with its tests under the root's `tests/` (`tests/X` for `X`: the
layout rule, `LAYOUT`), the build outputs it lists under `artifacts` (git ignores them: one a Lake package
builds by what it is built from, `built_from`, any other by its digest), what it
resolves to in `uv.lock` (the lock's entry for each distribution it depends on, transitively, with the workspace's dependency
groups, which bring pytest) and the installed version of each, and the environment (`environment`): Python, the platform, the
base image (the os-release `ID` and `VERSION_ID` and the C library: `base_image`), whether `lake` and `cargo` are on the PATH and
whether the tests may use a GPU, and the `VERITY_*` and `FLOCK_*` variables tests switch on (all but the `where` ones
`settings.py` declares), and the code that runs the suites (`RUNNER`: this runner, its settings, its guard and the layout rule,
not the rest of check, so an edit to `check.py` reruns its own suite alone). Nothing in it names the machine, the checkout's path or the run, so
the same inputs key alike on every node. The cache key hashes all
of them, read from git's view of the working tree, so uncommitted edits count. The tree must be a git checkout: `research run
--source` ships one, so a machine keys a commit as a laptop does. So a change to the lockfile or to another package's
`pyproject.toml` re-runs only the suites whose resolved dependencies it changed. A pass is kept under its key in
`~/.cache/verity/tests` (`VERITY_TEST_CACHE` overrides it) and reused while the key is unchanged, on this machine (a check
slot's cache, `tests-slot-NAME`, finds the passes its machine's other slots keep: `slot_caches`) or, through a
verdict pack (`verdicts.py`; a recorded check imports the newest recorded checks' packs), on any other. A pass names the
recorded run that earned it (`--run`, which check passes), and a reuse prints that run.

A suite nested in another's directory is its own. The outer suite's directory leaves it out of the outer one's key and inputs
(`dropped`), unless another of the outer suite's inputs covers it (a path it declares, a dependency's directory), so an edit to
the nested suite re-runs that suite alone. The guard fails a test of the outer suite that reads one of its files, as it fails any
read outside the inputs (`VERITY_SUITE_DENY`). The repository's own suite keeps every path: its tests read the whole tree. No
suite collects another's tests: pytest ignores each suite under its test paths (`Suite.inner`), the root's own included.

The root's `tests/` mirrors the tree by path (`research.suite_layout`, read as `LAYOUT`): the tests of `X` are at `tests/X`. A
mirrored suite counts as part of the `X` that names it (`LAYOUT.mirror_of`): an input or dependency directory `X` covers
`tests/X` too, as it covered `X/tests`, and the suite at `tests/X` keeps the name `X` gave it: its path `X` without a
`[project]`, and for the virtual member `N-tests` that holds the tests of distribution N (at `tests/X` or `tests/X/tests`, or at
`X/tests` before the move), N (`LAYOUT.suite_name`).

The key is content, not location. Whatever is at or under the suite's own directory is keyed by its path from there (`_rel`,
written `<suite>/...`): the directory's git tree id (which hashes each file's path inside it and its blob, and not the
directory's own name), the declared inputs, build outputs, fixtures and runner files under it, its test modules, and in
`uv.lock` the workspace paths that name it (its `source`, a `requires-dist` on it). An input outside it (a dependency's
directory, a declared path) is keyed by its path from the root, as before. A suite is the same suite after a move by its name:
its distribution's name (`[project] name`, in the pyproject the tree id hashes), `repository` for the root's, and its path for a
suite without one, which is a new suite where it lands; a suite at `tests/X` is named as `X` names it (`LAYOUT.suite_name`). The key also holds the suite's depth (`depth`): its tests find the
root by counting parents of `__file__`, so a suite moved to another depth would read elsewhere. So a suite renamed beside itself,
or moved to the same depth, with every file as it was and every input outside it where it was, hits its pass and its tests'
passes; any changed byte under it, or an outside input moved or changed, misses. What this can't see is a test that names its
own suite's directory from the root (`ROOT / "packages/verity/tests/x"`): such a test fails after the move, which its kept pass
hides until the suite next runs (`check.py --no-cache`, the nightly `audit-main` run). Locate a suite's own files from
`__file__`.

Fixtures too large for git are entries of `artifacts.json` whose paths git does not track. Before the suites run, the
entries under their inputs are fetched (`research data fetch-fixtures`: every byte checked against its id), and each suite's key
adds the ids of those under its inputs, since git's tree ids leave ignored files out. A suite whose fixtures cannot be fetched
fails without running.

Every run loads `guard/verity_suite_guard.py`, which fails the suite if its tests open a repository file outside its inputs,
so a cached pass never hides a change to something the tests read; the workspace metadata, and what a store fetch reads
(`STORE_READS`), every suite may read. Markdown is prose: a suite's directories key without their `*.md`, and its guard fails a
test that opens one, unless the suite lists a `.md` under `inputs` (`markdown`), when its directories key whole. It also records what the key leaves out but the tests
used: the workspace metadata files they opened, the installed distributions they imported outside their resolved
dependencies, and the imports that found nothing. A pass is reused only while each of those is as it was. A Python a test
starts, or a Python started by a program it starts, traces its own opens while it keeps the suite's PYTHONPATH and environment
(`guard/child/`): one that opens a file outside the inputs fails the suite as the test would, and so does one whose tracer
doesn't start; the failure names the test and the file. So does a Python a test starts in the suite's environment with the
tracer taken off its PYTHONPATH, naming the line that started it and its command, past what `STRIPPED` lets its suite have
today; a suite run (`-p verity_suite_guard`) has its own guard. Nothing sees
into other programs (bash, git, `uv`, a Python run with `-I`, `-E` or `-S`, or in an environment without the suite's
variables): what they read is unchecked, and checking it would mean keying their suite on the whole tree. List what they
read under `inputs`, or give the test a stand-in for it. The one exception is the
suite's own build outputs (`artifacts`, a Lean executable reads only what its arguments name): such a program's start is taken
as reading the repository paths it is given, a file with the files beside it and a directory whole, checked against the inputs
like any read, and `lake build` of them in their package as reading nothing the key doesn't hold (`VERITY_SUITE_PROGRAMS`).

A suite runs in its caller's environment and its log is published, so the guard keeps the environment's values out of a
failure's text: `os.environ` prints as its names, and a failing comparison that holds the environment or a copy of it names
the variables that differ and prints neither side. A copy still prints as a call's or a test's argument and in a message, and
a Python a test starts prints as Python does. To see a value, run the test alone by plain pytest, which loads no guard, in
an emptied environment (`env -i`).

Per-test verdicts. In a suite that declares `parallel = true`, whose tests run in any order and in any process, each test that
passed is also kept on its own, even when its suite failed: under its module's key (`module_key`), which is the suite's with the
suite's test modules that the module's tests can't reach left out (`Modules.reach`: what the module and the conftests mention by
import or by name in a string, and so on; every test module whose import acts on the process; none left out when a module
imports by a computed name), and with the other test modules those tests opened recorded beside it (the guard). A run whose
suite key missed deselects every test whose module's key and recorded reads are as they were, and counts it as reused, so a fix
to one test module re-runs that module and what can reach it, not the suite.

Traced. Where the guard traced the run (every file the suite's processes opened or loaded and every directory they listed, its
children's included, `child/verity_suite_reads.py`), a module's pass is kept under a narrower key instead (`traced_key`): the suite's
file inputs, fixtures, runner and configuration whole, its test modules as above, and in place of the directories it depends on the
run's read set (`TRACED`), each file's object id (a file git doesn't hold by its sha256) and each listed directory's names. Such a pass
is reused while every read in its set finds what it found, so a change to a package file no test read re-runs nothing. A module
whose tests started a program no tracer sees into (anything but a Python that loads the tracer or a build output it declares) is kept on the suite's inputs whole,
and so is every module when that happened outside one. A pass of a whole suite traced so (every test ran, none started such a
program) is also kept as the suite's (`PerTest.keep_whole`), under `traced_key` with every test module in it, and a run whose
suite key missed reuses it while its read set holds, without starting pytest: the one traced reuse a suite that doesn't declare
`parallel` gets, since it answers for every test in the order they ran. What tracing can't see: a test that only stats a path (`exists`) and reads
outside the repository; `check.py --no-cache`, the nightly `audit-main` run, reports a kept pass a fresh failure contradicts.

A suite in parts. `NAME --files K/M` (or `NAME:K/M`, `NAME:K1,K2/M`) runs the suite's test files (`test_files`: its
`test_*.py`, a nested suite's left out) in part K of M (`partition`): packed longest first, each file costed at its recorded
seconds (`file_times`: the newest pass of each of its modules here, or `--timings FILE`'s `{suite: {file: seconds}}`), rounded to
two figures so jitter moves nothing, a file with no record at their median; ties go by path. So one tree and one timing record
give one partition, named by its digest (`partition_digest`), and `NAME:K/M@DIGEST` refuses (exit 2) where the record here
partitions otherwise. The guard collects only the part's files (`VERITY_SUITE_PART`). A part's pass is kept under `part_key`, the
suite's key with the other parts' test files left out (those its files can reach by import kept), and its record names the
part (`"part"`); a whole suite's pass answers for each of its parts. `combine_parts` joins a suite's part rows into its verdict:
every K of one partition once, all passed. A suite that declares `[tool.verity.tests] parts = M` is in parts by test id instead
(`id_part_of`), M of them and no other number (exit 2): part K runs the tests whose node id, from the suite's directory, hashes
to K (`verity_suite_guard.id_part`, the sha256 rule circuit-check shards its targets by), so the parts hold each test the
suite collects once on every machine, a test file's tests in several parts. Its every test file is collected and the guard
deselects the other parts' tests; one that holds none of them passes only when the suite collected some (`part_out`), as a
whole suite that collects none fails. Its key is the suite's with the part (`part_key`), and its share an equal one.

`--per-test-min-s` (or `$VERITY_TEST_CACHE_MIN_S`)
keeps only passes that took at least that long; `--no-per-test` turns it off; `--fresh` reuses nothing, runs Lake with its local
artifact cache off (`UNCACHED_ENV`: in the verifier's `lake build` and in every suite's tests, so what they test was compiled
from the tree), and names what failed that a cached pass (the suite's or a test's) answers for: the nightly cold check's signal
that a key misses an input (`check.py --no-cache`, the nightly `audit-main` job, which first imports every pass the commit's
recorded checks hold). A stop mid-run (SIGINT) still keeps the passes of runs that finished.

`--lend-from COMMIT` is for a check of a commit that can count only after COMMIT's own check (the verified queue's candidate
built on a candidate still in flight): a suite with no pass here whose inputs, runner, fixtures and Lake build sources read
the same in COMMIT's tree, every `pyproject.toml`, the lockfile and the check's own code being as they are here, would only
run again what COMMIT's check is running. It is reported `lent`, a row with `"lent": COMMIT`, and counts as passed for
whoever holds this check's verdict until COMMIT's is in; it earns no pass, so none is kept or packed for it and a run
without the flag runs it.

Each suite's pytest runs in a process group of its own, and whatever is left in the group when pytest ends (a multiprocessing
forkserver and its workers, after a kill) is killed with it. A suite whose pytest dies by a signal is reported with it, its peak
RSS and, when the kernel's OOM count rose meanwhile, as an OOM kill, with the machine's memory and the way to a check slot.

Every suite, parallel or not, records each test's outcome under its module's key (a suite that isn't parallel keys every module on
all its files, and reuses nothing): a test that both passed and failed under one key is `nondeterministic`, since its inputs were
identical, and is never reused. Each pass keeps its key's components beside it (`components`: every input's object id, the build
outputs, the resolved dependencies, the environment, the pytest arguments), and `--explain SUITE` diffs a miss against the nearest
pass kept here, naming a changed directory's files from git's trees, and says per test module what it reaches that moved.

`--jobs` is how many test processes run at once, by default the CPUs this process may use but at most one per
`TEST_PROCESS_GB` of available memory. A suite that declares `[tool.verity.tests] parallel = true` spreads its tests
over all of them with pytest-xdist, whose workers load the guard too; each worker's share starts with one of the tests whose
kept passes took longest (`longest`), so the run doesn't wait on a long test that started late. The parallel suites run each
in a lane of its own on whole workers, each process and its `worker_gb` going to the suite with the most left to do a worker
while it still fits, or the one with the most left to do in a lane of its own beside the rest one at a time, whichever ends
first (`shared_lanes`, `wide_lanes`): to do, the seconds the kept passes of the tests it will run took, its
reused ones left out (`todo_seconds`), not its last duration, which a run that reused most of its passes makes small; with
any suite that has no such pass here, they run in one lane, each on all its processes in turn. But a suite that declares
`[tool.verity.tests] workers` and would get fewer there runs in a lane of its own on that many, up to half of what the
parallel suites have (`wide_lanes`,
`held_workers`); beside them the others run side by side on as few of the processes as let
them finish about when the longest of them does (`serial_slots`, from each suite's last duration); each lane goes longest first. Without pytest-xdist installed, a parallel
suite runs in one process. Each test process's thread pools (OpenMP, so torch's, MKL, OpenBLAS, numexpr) get the CPUs divided by
`--jobs` (`threads_per_process`) unless the environment already sets them: sized to the whole node, every xdist worker of every
lane would run a thread per core, and the node's load would reach several times its cores. Each test process also starts with
oneDNN and MKL held off AMX (`ONEDNN_ISA`, `MKL_ISA`), unless the environment already names that variable.

Each suite's verdict is its real one: a failed test fails its suite here wherever else it is red. Whether a failure may stay red
is drive's policy (`research.policy`, tools/check/policy.toml's allowances), judged where drive and the quick tier read
the reports; each failed row says whether it failed for anything besides its failed tests (`beyond_tests`: a read outside its
inputs, an unguarded worker, a timeout, a signal, a nondeterministic test, no guard report), which an allowance of tests alone
never covers. One exception, `--allowances COMMIT` (a recorded check passes its base, where drive reads the allowances, so
no commit's own allowance covers its own failure): each test an unexpired `suite NAME::TEST` allowance at COMMIT names runs as
a non-strict expected failure (`allowed_red`), so a suite that fails only on such tests passes and keeps a pass, which later
checks reuse rather than run it again. The tests it names are among the suite's pytest arguments, so every key holds them: once
the allowance lapses or is dropped the key is another, the test runs again and its failure fails the suite. A failure beyond
them, or of another test, fails as before.

`--timeouts` (`check` passes it) bounds each suite's run by its `[tool.verity.tests] timeout_s`, else `SUITE_TIMEOUT_S`, stretched
for a suite that declares the `timeout_workers` it was measured on and gets fewer (`bound`): a suite still running then has its
process group killed and fails as timed out (`timed_out` in --json), so a hung test costs the check an hour, not its slot until
the run's own timeout.

`--mem-gb GB` (`check` passes its slot's share) is the whole run's: the one-process suites hold `TEST_PROCESS_GB` each, at most
half of it beside parallel suites (`serial_slots`), and the parallel suites' lanes split the rest (`wide_gb`, `wide_lanes`; a
lane held to a suite's `workers` takes what that many book), each
suite with as many xdist workers as its lane's share holds at its `[tool.verity.tests] worker_gb`, what one of them may reach,
else at `TEST_PROCESS_GB`, and each past the first at its `typical_worker_gb` where it declares one, the peak its workers
reach but for its heaviest tests (`workers_gb`); one that overlaps another of its lane waits for its workers' GB.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import contextlib
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def _layout():
    """The tree's own suite layout rule (`research.suite_layout`), so a run over another tree (post_train's `--list`) names and
    keys its suites by that tree's rule rather than its interpreter's; a copy of the check tool without research beside it (a
    test's tree) reads the interpreter's."""
    path = ROOT / "tools" / "research" / "src" / "research" / "suite_layout.py"
    if not path.is_file():
        from research import suite_layout
        return suite_layout
    spec = importlib.util.spec_from_file_location("suites_layout", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


LAYOUT = _layout()


def _policy():
    """The landing policy's reader (`research.policy`, stdlib only), from the tree as `_layout` takes the layout rule."""
    path = ROOT / "tools" / "research" / "src" / "research" / "policy.py"
    if not path.is_file():
        from research import policy
        return policy
    spec = importlib.util.spec_from_file_location("suites_policy", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m                                  # its dataclasses resolve their module by name
    spec.loader.exec_module(m)
    return m


GUARD = HERE / "guard"
#: on the tests' PYTHONPATH: its `sitecustomize` makes every Python a test starts trace what it reads
CHILD = GUARD / "child"
_spec = importlib.util.spec_from_file_location("suites_settings", HERE / "settings.py")
#: every environment variable the runner reads, declared once (`settings.py`)
SETTINGS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SETTINGS)
CACHE = Path(SETTINGS.VERITY_TEST_CACHE or Path(SETTINGS.XDG_CACHE_HOME or Path.home() / ".cache") / "verity" / "tests")
#: a check slot's test cache is `tests-slot-NAME` (`slot.py`)
SLOT_CACHE = "tests-slot-"
#: Files every key includes: the code that decides a suite's verdict, the runner, its settings, its guard and tracer, and the
#: layout rule it names and keys suites by (`LAYOUT`). Not
#: check.py: what it hands the runner that can change a verdict is keyed as such (the pytest arguments, `environment()`'s
#: variables, the tools on the PATH), and its own suite (verity-check) keys it as its own file.
RUNNER = ("tools/check/suites.py", "tools/check/settings.py", "tools/check/guard/verity_suite_guard.py",
          "tools/check/guard/child/sitecustomize.py", "tools/check/guard/child/verity_suite_reads.py",
          "tools/research/src/research/suite_layout.py")
#: the check's own code, which decides the suites a check runs and what it hands the runner: `--lend-from` lends nothing
#: across a change to it (`lent_by`)
OWN_CODE = "tools/check"
XDIST = importlib.util.find_spec("xdist") is not None
TOOLS = ("lake", "cargo")
#: the variables a pass is keyed on: those of these prefixes whose role isn't `where` (`settings.py`: not where results are kept,
#: which are kept, or the runner's own `VERITY_SUITE_*` it sets for the tests)
ENV_PREFIXES = ("VERITY_", "FLOCK_")
#: what a machine's runner gives a run's workload and check's steps never get (check.py's `ENV_PASS`): the run's `RESEARCH_*` and
#: the machine's PYTHONPYCACHEPREFIX. Tests that start runs of their own would inherit them, so a suite run inside a `research
#: run` would reach another verdict than inside check (test_remote_cwd's). Nor the kit's trial switch, which `research run` sets on
#: a run of a tree that isn't `main`'s, a queue's candidate checks among them: a test that wants a trial sets it itself. Nor `OUT`,
#: the run's own result directory: a script a test starts writes its results there unless told otherwise, and one that moves what
#: it doesn't publish (`served_verdicts.py publish`) took the run's own logs with it
RUNNER_PREFIX, RUNNER_ENV = "RESEARCH_", ("PYTHONPYCACHEPREFIX", "VERITY_BENCH_TRIAL", "OUT")
#: check.py's: what its steps get inside a recorded run in place of the RESEARCH_* that named the machine's store (`store_custody`)
CUSTODY_ENV, STORE_REQUIRED_ENV, REGRESSION_ENV = "CHECK_STORE_CUSTODY", "VERITY_STORE_REQUIRED", "VERITY_REGRESSION"
#: the suites whose tests run `lake` or what `lake build` builds in the Lean verifier: check runs them after its `lean-build`
#: step (its `lean-suites`), and on its own this runs that build before them, so they run or skip alike in both. Lake builds a
#: package's path requirements in their own `.lake`, so most packages' builds write the verifier's beside lean-build (main
#: 14acc70d97a8: lean-build found `Flock/RecSparse.olean` gone while two suites built spot-verifier from the pytest
#: step). A suite that builds or runs a Lake package lists its lakefile under `inputs` (what `lake` reads, which no tracer
#: sees), and tests/test_after_lean.py holds every suite that is a Lake package or declares one's lakefile or `.lake` here.
#: The Pythons today's tests start in the suite's environment with the read tracer taken off their PYTHONPATH, which read what no
#: key holds (the guard's `S` lines), as a list that only shrinks: suite -> (its owner's handle, {file holding the line that
#: starts one: how many such lines, or (fewest, most) for lines that run only sometimes}). A file past its count fails the
#: suite naming each line; a run of every test that finds fewer fails asking for the entry to be lowered, and one at zero deleted.
STRIPPED: dict[str, tuple[str, dict[str, int | tuple[int, int]]]] = {
    "benchmarks/prove_path": ("network-accounting", {"benchmarks/prove_path/records_audit.py": 1}),
    "research": ("ci", {
        "tests/tools/research/test_at_main.py": 1,
        "tests/tools/research/test_launcher_tree.py": 1,
        "tests/tools/research/test_monitors.py": 1,
        "tests/tools/research/test_queue.py": 2,
        "tests/tools/research/test_remote_version.py": 1,
        "tests/tools/research/test_research_cancel.py": 2,
        "tests/tools/research/test_run_custody.py": 1,
        "tests/tools/research/test_slack.py": 3,
        "tests/tools/research/test_telemetry.py": 4,
        "tools/research/src/research/jobs/dispatch.py": 1,
        "tools/research/src/research/pods/nebius/dispatch.py": 1,
        "tools/research/src/research/pods/nebius/sky/commit_pack.py": 1,
        "tools/research/src/research/queue.py": 1,
        "tools/research/src/research/quick_tier.py": 2,
        "tools/research/src/research/remote.py": 1,
        "tools/research/src/research/telemetry/run.py": 1,
    }),
    "verity-circuit-check": ("circuits", {
        "tests/tools/verity/circuit_check/conftest.py": 1,
        "tests/tools/verity/circuit_check/test_catalog_fixture.py": 1,
        "tools/verity/circuit_check/src/circuit_check/ambient.py": 1,
    }),
    "verity-vllm": ("vllm", {
        "tests/adapters/vllm/tests/ops/test_pod_bootstrap.py": 3,
        "tests/adapters/vllm/tests/pipeline/test_source_identity.py": 9,
    }),
    "verity-ops": ("infra", {"infra/control/nightly_check.py": 1, "tests/infra/ops/test_deploy.py": 1}),
}
AFTER_LEAN = ("verity-flock", "verity-lean-audit", "verity-difftest", "pous-verifier", "core-identity", "verity-core-composition",
              "verity", "verity-core-evaluate", "verity-core-zk-server",
              "verity/protocols/proof/recursion/verifier/vstar_cli", "verity/protocols/proof/flock/verifier/sigma", "verity-core-sampled-proofs",
              "verity/protocols/registration/verifier/lean", "verity/protocols",
              "verity/protocols/accounting/memory/poub/verifier/lean", "verity/protocols/accounting/memory/poub/verifier",
              "verity/protocols/accounting/memory/poub",
              "verity/protocols/accounting/network/verifier/network", "verity-pouw-window-difftest",
              "verity-pouw-verifier-difftest", "verity/protocols/accounting/compute/pouw/verifier/lean/commit", "benchmarks/pouw/pearlplus_lean",
              "memory-attester-lean", "benchmarks/pous",
              "verity/protocols/proof/spot/verifier", "verity/protocols/proof/spot/verifier/challenger",
              "verity/protocols/proof/spot_flock/verifier/lean",
              "verity/protocols/accounting/network/verifier", "verity-pouw-benchmarks",
              "verity/protocols/accounting/network/prover",
              "verity/circuits/requirement", "verity/runtime", "benchmarks/poub_session", "benchmarks/one_stage", "benchmarks/lists", "benchmarks/loop",
              "verity-network-e2e",
              "verity/protocols/accounting/memory/poub/attester/live_verifier", "verity-network-traces", "verity-vllm", "benchmarks/verifier_cost",
              "benchmarks/inference_only", "adapters/vllm/flock")
#: the toolchain `lean-toolchain` pins, through elan when `lake` is missing (as `ci-pod.sh` does)
ELAN = ('command -v lake >/dev/null || command -v "$HOME/.elan/bin/lake" >/dev/null || { curl -sSf '
        'https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none >/dev/null; }; '
        'export PATH="$HOME/.elan/bin:$PATH"; ')
#: `lake build` in the verifier, one at a time per tree: on a node every run of a commit shares its source tree, and a train's
#: check and its touched-suites run would otherwise build `.lake` there at once, and one's link could find its output gone: a
#: failure no PR caused. It holds the tree's one Lake build lock, the file every test-time build takes
#: (`verity_difftest.BUILD_LOCK`), since Lake builds a package's path requires in their own `.lake`
LAKE_BUILD = ELAN + ('d=$PWD; until [ -z "$d" ] || [ -d "$d/verity/circuits/difftest" ]; do d=${d%/*}; done; '
                     'L=${d:+$d/verity/circuits/difftest/}.lake; mkdir -p "$L" && exec flock "$L/harness-build.lock" lake build')
#: what an uncached run (`--fresh`, and every step of check's `--no-cache`) gives each Lake build it runs and each suite's tests:
#: Lake's local artifact cache off, so every module is compiled from the tree, none unpacked from what an earlier build on the
#: node or `tools/verity/lean/cache.py get` left there. No key holds it, so a fresh pass keys as the pass it is compared with;
#: a test of Lake's cache sets its own
UNCACHED_ENV = {"LAKE_ARTIFACT_CACHE": "false"}
QUICK = ["-m", "not slow"]
#: the guard's (`verity_suite_guard`): the tests of each test file the option names carry the mark, which `whole_args` keeps
WHOLE_MARK, WHOLE_OPT = "verity_whole", "--verity-whole"
#: the guard's: each test the option names runs as a non-strict expected failure (`allowed_red`, `--allowances`)
ALLOWED_OPT = "--verity-allowed-red"
REGISTRY = "artifacts.json"
#: what a store fetch from inside the tree reads of it, which every suite may read: the registry, for repo replicas (indexing the
#: remote's manifest on an empty local store), and the bucket pin, when the remote is the environment's (`R2_*`). Neither changes
#: what a fetch returns, which is checked against its id whichever replica or remote serves it.
STORE_READS = (REGISTRY, "tools/research/store.pod.toml")


_norm = LAYOUT.norm


def _requirement_name(req: str) -> str:
    return _norm(re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", req).group(1))


def cpus() -> int:
    """The CPUs this process may use: its affinity (a container's cpuset) and its cgroup's quota. A pod's `os.cpu_count()` is the
    host's (384 on the check pods, which have 8)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 2
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return n


#: what one test process may hold at its peak, its children included, where its suite declares no `[tool.verity.tests] worker_gb`;
#: a suite whose processes hold more declares it (flock's 16: `test_flock_rows.py` holds a lowering and `flock-rows` at once)
TEST_PROCESS_GB = 4.5


def default_jobs(meminfo: Path = Path("/proc/meminfo"), limit_gb: float | None = None) -> int:
    """The default `--jobs`: the CPUs this process may use (`cpus`), or fewer where the memory available holds fewer test
    processes at `TEST_PROCESS_GB` each. The memory is the machine's MemAvailable or this run's own limit (``limit_gb``, by
    default `slot_mem_gb`: the check slot's, else the cgroup's `memory.max`), whichever is less (sized to
    the machine's memory, a 16 GiB agent-test scope on a node with terabytes free starts more test processes than it holds)."""
    n = cpus()
    limit_gb = slot_mem_gb() if limit_gb is None else limit_gb
    limits = [] if limit_gb is None else [limit_gb]
    with contextlib.suppress(OSError, StopIteration, ValueError, IndexError):
        kb = next(int(ln.split()[1]) for ln in meminfo.read_text().splitlines() if ln.startswith("MemAvailable:"))
        limits.append(kb / 2**20)
    return min(n, max(1, int(min(limits) // TEST_PROCESS_GB))) if limits else n


#: the thread-pool sizes a test process inherits, each left as the environment sets it
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
#: every test process's oneDNN is held off AMX, unless the environment already names the variable. On a CPU with AMX (the flags
#: `amx_bf16 amx_tile`) oneDNN's AMX kernel now and then returns wrong values for a bf16 matrix product whose process is
#: preempted, so a test that compares one with torch fails by chance on a loaded machine. Under this limit oneDNN runs the
#: AVX-512 bf16 kernels instead, the ones a CPU with `avx512_bf16` and no AMX runs anyway. oneDNN reads the variable once, at
#: the process's first primitive, so it is in the environment the process starts with, where no import order can miss it.
#: `research run` gives every job the same (research.result's ONEDNN_ISA).
ONEDNN_ISA = ("ONEDNN_MAX_CPU_ISA", "AVX512_CORE_BF16")
#: and so is its MKL, which torch's CPU bf16 attention and batched products reach and oneDNN's limit does not hold: under
#: either limit alone a preempted bf16 result still varies. MKL reads the variable at its first call (research.result's MKL_ISA).
MKL_ISA = ("MKL_ENABLE_INSTRUCTIONS", "AVX512")


def threads_per_process(jobs: int) -> int:
    """Each test process's thread pools: the CPUs this process may use shared by the ``jobs`` test processes that run at once."""
    return max(1, cpus() // max(1, jobs))


def _git(*args: str, env: dict | None = None, stdin: str | None = None) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, env=env, input=stdin, capture_output=True, text=True, errors="surrogateescape",
                          check=True).stdout


def in_git() -> bool:
    """Whether the root is a git checkout's top level: the one tree `suites` keys."""
    p = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, capture_output=True, text=True)
    return p.returncode == 0 and Path(p.stdout.strip()).resolve() == ROOT


@dataclass(frozen=True)
class Suite:
    name: str
    path: str                    # relative to the repository root; "." for the repository's own suite
    requires: tuple[str, ...]    # names of the distributions it depends on
    inputs: tuple[str, ...]      # paths it declares under [tool.verity.tests] inputs
    parallel: bool = False       # [tool.verity.tests] parallel: its tests may run in several processes at once
    artifacts: tuple[str, ...] = ()   # [tool.verity.tests] artifacts: build outputs its tests run or skip on
    timeout_s: float = 0.0       # [tool.verity.tests] timeout_s: the bound `--timeouts` puts on its run (0: SUITE_TIMEOUT_S)
    inputs_only: bool = False    # [tool.verity.tests] inputs_only: its dependencies' directories are left out (`inputs_of`)
    worker_gb: float = 0.0       # [tool.verity.tests] worker_gb: one xdist worker's peak, which `--mem-gb` divides (0: unbounded);
    #                              each past the first books [tool.verity.tests] typical_worker_gb where declared (`workers_gb`)
    nested: tuple[str, ...] = ()  # the suites under its directory, which its own directory leaves out (`dropped`)
    inner: tuple[str, ...] = ()   # the suites under its test paths, which its pytest ignores (the root's included)
    parts: int = 0               # [tool.verity.tests] parts: the parts by test id check runs it in (`id_part_of`; 0: whole)
    timeout_workers: int = 0     # [tool.verity.tests] timeout_workers: the xdist workers its timeout_s holds for (`bound`; 0: any)
    workers: int = 0             # [tool.verity.tests] workers: the xdist workers it runs on at least, where they fit (`held_workers`)
    typical_worker_gb: float = 0.0


def _pyproject(path: str) -> dict:
    return tomllib.loads((ROOT / path / "pyproject.toml").read_text())


def _requires(project: dict, data: dict, groups: bool = True) -> tuple[str, ...]:
    """The distributions a member names: its dependencies and extras, and with ``groups`` its dependency groups (its own tests'
    tooling, which code that imports it never reads)."""
    reqs = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        reqs += extra
    for group in data.get("dependency-groups", {}).values() if groups else ():
        reqs += [r for r in group if isinstance(r, str)]
    return tuple(sorted({_requirement_name(r) for r in reqs}))


def members() -> dict[str, str]:
    """The workspace packages: {distribution name: directory}, the root's own distribution under "." when it builds one (uv makes
    it a member)."""
    root = _pyproject(".")
    out = {_norm(root["project"]["name"]): "."} if _declared(".", root) is not None else {}
    for path in root.get("tool", {}).get("uv", {}).get("workspace", {}).get("members", []):
        out[_norm(_pyproject(path)["project"]["name"])] = path
    return out


def shipped(path: str) -> list[str]:
    """The paths a workspace package's dependents key on: those it lists under `[tool.verity.tests] exports`, else its directory,
    or for the root, which holds the whole tree, the packages its wheel ships."""
    data = _pyproject(path)
    if (exports := data.get("tool", {}).get("verity", {}).get("tests", {}).get("exports")) is not None:
        return list(exports)
    if path != ".":
        return [path]
    return list(data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"])


def tests_pythonpath() -> str:
    """The tests' PYTHONPATH: the tracer's directory (`CHILD`), then the caller's entries inside this tree. An entry naming another
    checkout, such as an `export PYTHONPATH=...` left in a shell, would run this tree's tests against that checkout's code."""
    return os.pathsep.join([str(CHILD), *(p for p in SETTINGS.PYTHONPATH.split(os.pathsep)
                                          if p and Path(p).resolve().is_relative_to(ROOT))])


#: prints where each top-level module named on its command line would be imported from, without importing any of them
_ORIGINS = ("import importlib.util as u, json, sys; "
            "print(json.dumps({n: getattr(u.find_spec(n), 'origin', None) for n in sys.argv[1:]}))")


def _declared(path: str, data: dict) -> list[str] | None:
    """The package directories (relative to the member) that the member's build configuration ships, or None when it is a
    virtual member, which installs nothing. Hatch's `packages`, uv_build's module, setuptools' packages, else hatch's default
    (`src/<name>` or `<name>`)."""
    tool, project = data.get("tool", {}), data.get("project", {})
    if tool.get("uv", {}).get("package") is False or not project or "build-system" not in data:
        return None
    if (wheel := tool.get("hatch", {}).get("build", {}).get("targets", {}).get("wheel", {})).get("packages"):
        return list(wheel["packages"])
    module = _norm(project["name"]).replace("-", "_")
    if (ub := tool.get("uv", {}).get("build-backend")) is not None:
        names = ub.get("module-name", module)
        return [f"{ub.get('module-root', 'src')}/{n.replace('.', '/')}" for n in ([names] if isinstance(names, str) else names)]
    if (st := tool.get("setuptools")) is not None:
        listed, where = st.get("packages"), ["."]
        if isinstance(listed, list):
            base = st.get("package-dir", {}).get("", ".")
            return [f"{base}/{p}" for p in listed if "." not in p]
        if isinstance(listed, dict):
            where = listed.get("find", {}).get("where", ["."])
        return [str(p.parent.relative_to(ROOT / path)) for w in where for p in sorted((ROOT / path / w).glob("*/__init__.py"))]
    return [p for p in (f"src/{module}", module) if (ROOT / path / p / "__init__.py").is_file()][:1]


def importable(pkgs: dict[str, str]) -> dict[str, str]:
    """The members' importable top-level packages, as their build configurations declare them: {import name: member directory}.
    A member that builds but whose packages can't be found maps "" to its directory."""
    out = {}
    for d in pkgs.values():
        found = _declared(d, _pyproject(d))
        if found is None:
            continue
        names = {Path(p).name.removesuffix(".py") for p in found if not Path(p).is_absolute()}
        for n in names or {""}:
            out.setdefault(n, d)
    return dict(sorted(out.items()))


def foreign(pkgs: dict[str, str], env: dict[str, str], python: str = sys.executable) -> str | None:
    """The members' packages that `python` under `env` would import from outside this tree, or can't import at all, each with
    where from, or None. A virtualenv installed from another checkout runs this tree's tests against that checkout's code; one
    that lacks a member's package can't say which code it would run."""
    names = importable(pkgs)
    away = {f"{d}'s package": "nowhere (its build configuration declares none)" for n, d in names.items() if not n}
    if names := sorted(n for n in names if n):
        r = subprocess.run([python, "-P", "-c", _ORIGINS, *names], env=env, capture_output=True, text=True)
        if r.returncode:
            return f"{python} can't say where it imports them from: {r.stderr.strip()[-300:]}"
        for n, o in json.loads(r.stdout.splitlines()[-1]).items():
            if not o:
                away[n] = "nowhere (not importable)"
            elif not Path(o).resolve().is_relative_to(ROOT):
                away[n] = o
    return ", ".join(f"{n} from {o}" for n, o in sorted(away.items())) or None


#: installs the workspace into the tree's own environment: `uv run` of this script installs only the runner's dependencies
SYNC = ("uv", "sync", "-q", "--all-packages", "--extra", "torch-cpu")


def fresh(env: dict[str, str]) -> bool:
    """Whether this Python is the tree's own environment and, under ``env`` as `foreign` probes it (a launcher's shims on the
    PYTHONPATH don't count), imports neither the root's packages nor torch, as `uv run` of this script leaves a freshly shipped
    tree, so `SYNC` replaces nothing anyone chose there (a GPU environment's torch)."""
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve() or shutil.which("uv") is None:
        return False
    names = [Path(p).name for p in shipped(".")] + ["torch"]
    r = subprocess.run([sys.executable, "-P", "-c", _ORIGINS, *names], env=env, capture_output=True, text=True)
    return r.returncode == 0 and not any(json.loads(r.stdout.splitlines()[-1]).values())


def resync(argv: list[str]) -> None:
    """Install the workspace into this environment (`SYNC`) and run ``argv`` again, marked ``--synced`` so it never syncs twice."""
    print(f"suites: {sys.prefix} holds none of the workspace yet: `{' '.join(SYNC)}`", file=sys.stderr)
    if subprocess.run(SYNC, cwd=ROOT).returncode == 0:
        os.execv(sys.executable, [sys.executable, argv[0], "--synced", *argv[1:]])


def metadata() -> list[str]:
    """The workspace's metadata: every pyproject.toml, and the lockfile. A suite's key holds what it resolves to (`resolved`);
    the tests may read the files themselves, which the guard records."""
    listed = [p for p in _git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "pyproject.toml",
                              "*/pyproject.toml").split("\0") if p]
    return sorted(set(listed)) + ["uv.lock"]


def discover() -> list[Suite]:
    suites, testpaths = [], {}
    dirs = LAYOUT.member_dirs(lambda d: _pyproject(d) if (ROOT / d / "pyproject.toml").is_file() else {})
    for f in metadata()[:-1]:
        path = str(Path(f).parent)
        data = _pyproject(path)
        if "pytest" not in data.get("tool", {}):
            continue
        project = data.get("project", {})
        name = LAYOUT.suite_name(path, project, dirs)
        base = "" if path == "." else path + "/"
        testpaths[path] = [base + t.strip("/") if t not in (".", "") else path
                           for t in data["tool"]["pytest"].get("ini_options", {}).get("testpaths", ["."])]
        tests = data["tool"].get("verity", {}).get("tests", {})
        parts = tests.get("parts", 0)
        if "parts" in tests and (type(parts) is not int or parts < 2):
            raise ValueError(f"{path}/pyproject.toml: [tool.verity.tests] parts = {parts!r}: the number of parts by test id check "
                             "runs the suite in is an integer of at least 2; leave it out to run the suite whole")
        held = tests.get("timeout_workers", 0)
        if "timeout_workers" in tests and (type(held) is not int or held < 1 or "timeout_s" not in tests):
            raise ValueError(f"{path}/pyproject.toml: [tool.verity.tests] timeout_workers = {held!r}: the xdist workers its timeout_s "
                             "was measured on is an integer of at least 1, beside timeout_s")
        least = tests.get("workers", 0)
        if "workers" in tests and (type(least) is not int or least < 2 or tests.get("parallel") is not True):
            raise ValueError(f"{path}/pyproject.toml: [tool.verity.tests] workers = {least!r}: the xdist workers a parallel suite "
                             "runs on at least is an integer of at least 2, beside parallel = true")
        typical = tests.get("typical_worker_gb", 0)
        if "typical_worker_gb" in tests and (type(typical) not in (int, float) or not 0 < typical <= tests.get("worker_gb", 0)):
            raise ValueError(f"{path}/pyproject.toml: [tool.verity.tests] typical_worker_gb = {typical!r}: what each xdist worker "
                             "past the first may reach is a positive number of GB, at most its worker_gb, beside worker_gb")
        suites.append(Suite(name, path, _requires(project, data), tuple(tests.get("inputs", [])), tests.get("parallel", False) is True,
                            tuple(tests.get("artifacts", [])), float(tests.get("timeout_s", 0)), tests.get("inputs_only", False) is True,
                            float(tests.get("worker_gb", 0)), parts=parts, timeout_workers=held, workers=least,
                            typical_worker_gb=float(typical)))
    named = Counter(s.name for s in suites)
    if clash := sorted(n for n, k in named.items() if k > 1):
        raise ValueError(f"two suites have each of the names {', '.join(clash)}: a suite at `tests/X` takes the name `X` gave it "
                         "(`LAYOUT.suite_name`), so the suite at `X` and its mirror can't both configure pytest; move what is left at "
                         "`X` to `tests/X`")
    inner = {s.path: tuple(sorted(t.path for t in suites if t.path != s.path and _under(t.path, testpaths[s.path])))
             for s in suites}
    # the repository's own suite keeps every path: its tests (test_repository, test_boundaries, test_doc_paths) read the whole tree
    return [replace(s, nested=tuple(sorted(t.path for t in suites if t.path != s.path and _under(t.path, [s.path]))),
                    inner=inner[s.path])
            if s.path != "." else replace(s, inner=inner[s.path]) for s in suites]


#: what each Lake package's build is keyed by, per checkout and package (`built_from`), and under the package "" the checkout's tree
#: they were read from: its sources don't change while a run keys its suites
_SOURCES: dict[tuple[Path, str], str | None] = {}


def lake_sources(pkg: str) -> list[str] | None:
    """The repository paths `lake build` in the Lake package at ``pkg`` reads: the package and each package it requires by path
    (its lakefile's `require ... path` and its manifest's path entries, which list the inherited ones too). A package it requires
    from git is fetched at the revision its manifest pins, which the package's tree holds. None when its build may read anything
    else: a `lakefile.lean` (not parsed here), a require its manifest pins no revision for, or a path outside the tree."""
    d = ROOT / pkg
    if not (d / "lakefile.toml").is_file() or (d / "lakefile.lean").exists():
        return None
    reqs = [r for r in tomllib.loads((d / "lakefile.toml").read_text()).get("require", []) if isinstance(r, dict)]
    m = d / "lake-manifest.json"
    entries = [e for e in json.loads(m.read_text()).get("packages", []) if isinstance(e, dict)] if m.is_file() else []
    pinned = {e.get("name") for e in entries if e.get("type") == "git" and e.get("rev")}
    if any(not isinstance(r.get("path"), str) and r.get("name") not in pinned for r in reqs):
        return None
    out = {pkg}
    for s in [r["path"] for r in reqs if isinstance(r.get("path"), str)] + [e["dir"] for e in entries
                                                                           if e.get("type") == "path" and isinstance(e.get("dir"), str)]:
        rel = os.path.relpath(os.path.normpath(d / s), ROOT)
        if rel.startswith("..") or not ((ROOT / rel / "lakefile.toml").is_file() or (ROOT / rel / "lakefile.lean").is_file()):
            return None
        out.add(rel)
    return sorted(out)


def built_from(artifact: str) -> str | None:
    """What a build output under a Lake package's `.lake/build/` is keyed by: the git trees of what its build reads
    (`lake_sources`), not the bytes built or whether a node's tree holds them yet. A test that runs one builds it first (`lake
    build`, as the difftest harness's `build` and `pouw.verifier` do), and Lake rebuilds it from those sources whatever an earlier
    run left in the tree; the Lean verifier's are built before the suites that declare them, by check's lean-build step
    (`AFTER_LEAN`) or this runner's `lean_build`. So a node that built them, one that didn't, and a plan that builds nothing
    (`check.py --plan`) key such a suite alike. None for any other output."""
    pkg, sep, _ = artifact.partition("/.lake/build/")
    if not sep:
        return None
    if (ROOT, pkg) not in _SOURCES:
        src = lake_sources(pkg)
        if src is not None and (ROOT, "") not in _SOURCES:
            _SOURCES[ROOT, ""] = worktree()
        ids = object_ids(_SOURCES[ROOT, ""], src) if src is not None else {}
        _SOURCES[ROOT, pkg] = (None if src is None or "absent" in ids.values()
                               else f"built from {ids[pkg] if len(ids) == 1 else _digest(ids)}")
    return _SOURCES[ROOT, pkg]


def artifact_ids(suite: Suite) -> dict[str, str]:
    """Each declared build output as the key sees it: what the Lean verifier builds, by its sources (`built_from`); any other, a
    file's sha256, "directory", or "absent" (git ignores build outputs, so the tree's object ids never see them)."""
    out = {}
    for a in suite.artifacts:
        p = ROOT / a
        if src := built_from(a):
            out[a] = src
        elif p.is_file():
            with open(p, "rb") as f:
                out[a] = hashlib.file_digest(f, "sha256").hexdigest()
        else:
            out[a] = "directory" if p.is_dir() else "absent"
    return out


def closure(suite: Suite, pkgs: dict[str, str]) -> list[str]:
    """Directories of the workspace packages `suite` depends on, directly (its dependencies, extras and dependency groups) or
    through another's dependencies and extras: a dependency's groups are its own tests' tooling, not what code importing it reads."""
    seen: dict[str, str] = {}
    todo = [r for r in suite.requires if r in pkgs]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen[name] = pkgs[name]
        data = _pyproject(pkgs[name])
        todo += [r for r in _requires(data["project"], data, groups=False) if r in pkgs]
    return sorted(s for p in seen.values() if p != suite.path for s in shipped(p))


#: what `git add -A` says of a path another check step changes while git reads the tree: a file deleted between git listing and
#: opening it, and a repository whose clone hasn't checked out a commit yet. Either is left out of the tree; any other error is git's.
_IN_FLIGHT = re.compile(r"^error: (open\(\".*\"\): No such file or directory|unable to index file '.*'|'.*' does not have a commit "
                        r"checked out)$")


def worktree() -> str:
    """The tree git would commit now: tracked files as they are on disk, plus untracked files that aren't ignored."""
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "index"
        real = ROOT / _git("rev-parse", "--git-path", "index").strip()
        if real.exists():
            shutil.copy2(real, index)          # its mtime too: git re-reads an entry as recent as the index (racy git)
        env = dict(os.environ, GIT_INDEX_FILE=str(index))
        add = subprocess.run(["git", "add", "-A", "--ignore-errors"], cwd=ROOT, env=env, capture_output=True, text=True,
                             errors="surrogateescape")
        errors = [line for line in add.stderr.splitlines() if not line.startswith(("warning:", "hint:"))]
        if add.returncode and not (errors and all(_IN_FLIGHT.match(line) for line in errors)):
            raise RuntimeError(f"`git add -A` into a scratch index failed ({add.returncode}):\n{add.stderr.strip()}")
        return _git("write-tree", env=env).strip()


def object_ids(tree: str, paths: list[str]) -> dict[str, str]:
    """Each path's git object id in `tree`."""
    specs = [tree if p == "." else f"{tree}:{p}" for p in paths]
    out = _git("cat-file", "--batch-check=%(objectname)", stdin="\n".join(specs) + "\n").splitlines()
    return {p: ("absent" if line.endswith(" missing") else line) for p, line in zip(paths, out)}


def markdown(suite: Suite) -> bool:
    """Whether the suite's tests read Markdown, which it says by listing a `.md` file under `inputs`: its directories key whole.
    Any other suite's directories key without their `*.md` (`input_ids`), and its guard fails a test that opens one, so an edit
    to prose alone re-runs only the suites that read it."""
    return any(p.endswith(".md") for p in suite.inputs)


_PROSE: dict[tuple[str, str, bool, tuple[str, ...]], str] = {}
#: each digest `input_ids` wrote -> the git tree it read it from, which `components` keeps beside the key for `--explain`
_TREES: dict[str, str] = {}
#: each digest of a directory with nested suites left out -> those suites' paths from the directory, for `--explain`
_NESTED: dict[str, list[str]] = {}


def input_ids(tree: str, paths: list[str], prose: bool = True, cut: list[str] = ()) -> dict[str, str]:
    """`object_ids`, with each directory, when not ``prose``, as a digest of its files but its `*.md` (each by its path from the
    directory, as git's tree id hashes them), and one that holds suites of ``cut`` (`dropped`) as a digest without their files."""
    ids = object_ids(tree, paths)
    for p in paths:
        inner = tuple(sorted(c for c in cut if c != p and _under(c, [p])))
        if (prose and not inner) or ids[p] == "absent" or not (ROOT / p).is_dir():
            continue
        if (tree, p, prose, inner) not in _PROSE:
            base = "" if p == "." else p + "/"
            files = sorted((f.removeprefix(base), i) for f, i in own_ids(tree, p).items()
                           if (prose or not f.endswith(".md")) and not _under(f, list(inner)))
            if inner:
                rel = [c.removeprefix(base) for c in inner]
                d = ("cut+md:" if prose else "cut:") + _digest({"files": files, "nested": rel})
                _NESTED[d] = rel
            else:
                d = "nomd:" + _digest(files)
            _PROSE[tree, p, prose, inner] = d
        _TREES[_PROSE[tree, p, prose, inner]] = ids[p]
        ids[p] = _PROSE[tree, p, prose, inner]
    return ids


def locked(text: str | None = None) -> dict[str, dict]:
    """{distribution: its entries in uv.lock, and the names they depend on (dependencies, extras, groups)}; of ``text``, another
    revision's lock, when given."""
    lock = ROOT / "uv.lock"
    if text is None:
        text = lock.read_text() if lock.exists() else ""
    by: dict[str, list] = {}
    for p in tomllib.loads(text).get("package", []):
        by.setdefault(_norm(p["name"]), []).append(p)
    out = {}
    for n, entries in by.items():
        deps = [d for p in entries for d in p.get("dependencies", [])]
        deps += [d for p in entries for g in ("optional-dependencies", "dev-dependencies") for ds in p.get(g, {}).values() for d in ds]
        out[n] = {"entries": entries, "requires": sorted({_norm(d["name"]) for d in deps})}
    return out


#: Where uv.lock writes a workspace path: a source (`{ editable = "verity" }`) and a requirement's (`requires-dist`).
_LOCAL = frozenset({"editable", "virtual", "directory", "path"})
#: How a key writes the suite's own directory, so that the same files in another directory key alike (`_rel`).
SELF = "<suite>"


def _relocated(doc, own: str):
    """``doc`` (lock entries) with each workspace path at or under ``own`` written from it (`SELF`); every other path as it is."""
    if isinstance(doc, list):
        return [_relocated(x, own) for x in doc]
    if isinstance(doc, dict):
        return {k: (_rel(own, v) if k in _LOCAL and isinstance(v, str) else _relocated(v, own)) for k, v in doc.items()}
    return doc


def _rel(own: str, path: str) -> str:
    """``path`` (repository-relative) as a key writes it for the suite at ``own``: from `SELF` when it is at or under ``own``, else
    as it is; the repository's own suite (".") keys every path as it is."""
    if own == "." or not (path == own or path.startswith(own + "/")):
        return path
    return SELF + path[len(own):]


def _abs(own: str, path: str) -> str:
    """The inverse of `_rel`."""
    return own + path[len(SELF):] if own != "." and (path == SELF or path.startswith(SELF + "/")) else path


def _rel_keys(own: str, d: dict) -> dict:
    """``d`` with its keys (paths, or `fixture:` and a path) written by `_rel`."""
    return {(f"fixture:{_rel(own, k.removeprefix('fixture:'))}" if k.startswith("fixture:") else _rel(own, k)): v for k, v in d.items()}


def depth(suite: "Suite") -> int:
    """How many directories the suite is below the root: its tests find the root by counting parents (`Path(__file__).parents[4]`),
    so a suite moved to another depth reads elsewhere, and its key moves with it."""
    return 0 if suite.path == "." else suite.path.count("/") + 1


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _state(name: str, lock: dict[str, dict], own: str = ".") -> list:
    """[the sha256 of its lock entries, with the workspace paths at or under ``own`` written from it (`_relocated`), its installed
    version]."""
    return [_digest(_relocated(lock[name]["entries"], own)) if name in lock else None, _version(name)]


def resolved(names: list[str], lock: dict[str, dict], own: str = ".") -> dict[str, list]:
    """`_state` of ``names`` and of everything they depend on in the lock, for the suite at ``own``."""
    out: dict[str, list] = {}
    todo = [_norm(n) for n in names]
    while todo:
        n = todo.pop()
        if n in out or n not in lock:
            continue
        out[n] = _state(n, lock, own)
        todo += lock[n]["requires"]
    return out


def roots(suite: Suite, pkgs: dict[str, str]) -> list[str]:
    """What a suite resolves from: its own distribution, the workspace packages it lists as inputs, and the workspace's
    dependency groups, which every suite runs with (pytest)."""
    root = _pyproject(".")
    own = root.get("project", {}).get("name") if suite.path == "." else _pyproject(suite.path).get("project", {}).get("name")
    by_path = {p: n for n, p in pkgs.items()}
    groups = [_requirement_name(r) for g in root.get("dependency-groups", {}).values() for r in g if isinstance(r, str)]
    return sorted({*([own] if own else []), *(by_path[p] for p in suite.inputs if p in by_path), *groups})


def flock_lean() -> Path:
    """The Lean verifier, the package check's `lean-build` step builds (check.py's `FLOCK_LEAN`)."""
    return ROOT / "verity" / "protocols" / "proof" / "flock" / "verifier"


def lean_on_path() -> None:
    """Put elan's `lake` on this process's PATH, installing elan when there is none, as check's Lean steps have it; the suites'
    keys then see `lake` as they do inside check."""
    p = subprocess.run(["bash", "-c", ELAN + "command -v lake"], capture_output=True, text=True)
    lake = p.stdout.strip().splitlines()[-1] if p.returncode == 0 and p.stdout.strip() else ""
    if lake and shutil.which("lake") is None:
        _on_path(Path(lake).parent)


def _on_path(d: Path) -> None:
    os.environ["PATH"] = os.pathsep.join([str(d), SETTINGS.PATH])


def verifier_exes(suite: Suite) -> list[str]:
    """The verifier's executables `suite` declares under `artifacts` (`flock_lean()`'s `.lake/build/bin/NAME`), by name."""
    bin_ = (flock_lean() / ".lake" / "build" / "bin").relative_to(ROOT).as_posix() + "/"
    return [a[len(bin_):] for a in suite.artifacts if a.startswith(bin_) and "/" not in a[len(bin_):]]


def unbuilt_exes(suite: Suite) -> list[str]:
    """The verifier's executables `suite` declares that lean-build (`lake build`, the package's `defaultTargets`) left unbuilt:
    its tests that run one would skip in every check."""
    bin_ = flock_lean() / ".lake" / "build" / "bin"
    return [e for e in verifier_exes(suite) if not (bin_ / e).is_file()]


def lean_build(log: Path) -> str | None:
    """check's `lean-build` step, `lake build` in the verifier: None when it built (or the tree has no verifier), else why not."""
    lean = flock_lean()
    if not (lean / "lakefile.toml").exists():
        return None
    print(f"suites: `lake build` in {lean.relative_to(ROOT)} (check's lean-build step) before {', '.join(AFTER_LEAN)}")
    with log.open("w") as out:
        rc = subprocess.run(["bash", "-c", LAKE_BUILD], cwd=lean, stdout=out, stderr=subprocess.STDOUT).returncode
    return None if rc == 0 else f"`lake build` in {lean.relative_to(ROOT)} exited {rc}"


def base_image() -> dict:
    """The machine's operating system as the key sees it: its os-release `ID` and `VERSION_ID`, and its C library."""
    try:
        release = platform.freedesktop_os_release()
    except OSError:
        release = {}
    return {"os": f"{release.get('ID', '?')} {release.get('VERSION_ID', '?')}", "libc": " ".join(platform.libc_ver())}


def platform_id() -> dict:
    """The platform as a key sees it: the system, the CPU architecture and the base image (`base_image`). Not the kernel release
    (`platform.platform()` names it), which differs between nodes of one image, nor the host."""
    return {"system": platform.system(), "machine": platform.machine(), "image": base_image()}


def gpus(env) -> bool:
    """Whether a process with environment ``env`` may use a GPU: `nvidia-smi` is on the PATH and `CUDA_VISIBLE_DEVICES` doesn't
    hide every GPU, which is what a GPU test runs or skips on. A run on a node whose GPUs gpu-lease hands out sees none (`research
    run` sets the variable empty, and check passes it to its steps), so it keys its suites as a run on a node without GPUs does."""
    return shutil.which("nvidia-smi") is not None and SETTINGS.raw("CUDA_VISIBLE_DEVICES", env) != ""


def cargo_on_path() -> None:
    """Put rustup's `cargo` on this process's PATH where rustup installs it (~/.cargo/bin, which flock's `check_build.sh` puts first
    too) and the PATH lacks it (a login shell's profile puts it there, `uv run` from a runner doesn't), so the key's `cargo` says
    whether the machine has it, not how the run was started."""
    if shutil.which("cargo") is None and (b := Path.home() / ".cargo" / "bin").joinpath("cargo").is_file():
        _on_path(b)


def keyed_variables(env) -> dict[str, str]:
    """The variables a key holds: those of `ENV_PREFIXES`, which tests switch on, less the `where` ones (`settings.py`) and those
    no test inherits (`RUNNER_ENV`)."""
    return {k: v for k, v in sorted(env.items())
            if k.startswith(ENV_PREFIXES) and k not in RUNNER_ENV and SETTINGS.role_of(k) != SETTINGS.WHERE}


def environment() -> dict:
    """The environment a suite's key holds, each part one a verdict can turn on: the interpreter's version (`.python-version` pins
    one for every machine), the platform (`platform_id`), whether `lake` and `cargo` are on the PATH (`cargo_on_path`) and whether
    this process may use a GPU (`gpus`), which tests skip on, and the variables they switch on (`keyed_variables`). Nothing that
    names the machine, the checkout's path or the run."""
    env = SETTINGS.environ()
    return {"python": platform.python_version(), **platform_id(),
            "tools": {**{t: shutil.which(t) is not None for t in TOOLS}, "gpus": gpus(env)}, "variables": keyed_variables(env)}


def inputs_of(suite: Suite, pkgs: dict[str, str]) -> list[str]:
    """Its directory, its dependencies' directories, and its declared inputs. A declared workspace package is its directory
    alone: the guard allows what this returns, so a test that reads that package's own dependencies fails until they are
    declared too. A suite that declares `inputs_only = true` leaves its dependencies' directories out: its `inputs` name what
    its tests read of them, which the guard holds it to. A path `X` holds its tests too, mirrored at `tests/X` (`LAYOUT.mirrors`)."""
    ins = {suite.path, *([] if suite.inputs_only else closure(suite, pkgs)), *suite.inputs}
    return sorted(ins | LAYOUT.mirrors(ins, lambda p: (ROOT / p).exists()))


def _under(path: str, prefixes: list[str]) -> bool:
    return any(p == "." or path == p or path.startswith(p.rstrip("/") + "/") for p in prefixes)


def dropped(suite: Suite, paths: list[str]) -> list[str]:
    """The suites nested in ``suite``'s directory (`Suite.nested`) that none of its other inputs ``paths`` (`inputs_of`) covers,
    the outermost of them: its own directory leaves them out of its key, and its guard holds its tests to reading none of their
    files, so an edit to a nested suite re-runs that suite and not the one around it. A path it declares (or a dependency's
    directory) that covers a nested suite keeps it."""
    other = [p for p in paths if p != suite.path]
    out = [n for n in suite.nested if not _under(n, other)]
    return [n for n in out if not any(m != n and _under(n, [m]) for m in out)]


def covered(path: str, paths: list[str], cut: list[str] = ()) -> bool:
    """Whether ``path`` is under ``paths``, a suite's inputs, with its nested suites ``cut`` (`dropped`) left out of them: under
    one of those only an input inside it covers it."""
    inner = [c for c in cut if _under(path, [c])]
    return _under(path, [p for p in paths if not inner or _under(p, inner)])


class Unresolved(Exception):
    """`--changed REV` names no commit here, even after fetching it; the message names the fix."""


def _commit(rev: str) -> str:
    return subprocess.run(["git", "rev-parse", "--verify", "-q", f"{rev}^{{commit}}"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def changed_base(rev: str) -> str:
    """The commit `--changed REV` names: a SHA, a branch, or REMOTE/BRANCH, which a tree `research run` ships may lack (proofs, 25
    Oct: `git diff origin/main` exited 128 and no suite ran). A shipped tree's `origin` is the machine's repository
    (<root>/git/verity.git, whose `main` launchers push), and a `--cwd clone` of it has the shipped tree as its `origin`, where
    `origin/main` is itself a remote-tracking ref; so REMOTE/BRANCH is fetched as either into this tree's REMOTE/BRANCH. The
    run's RESEARCH_SOURCE_SHA is no base: it is HEAD's own commit, from which the change is empty."""
    if sha := _commit(rev):
        return sha
    remote, _, branch = rev.partition("/")
    remotes = subprocess.run(["git", "remote"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    if branch and remote in remotes:
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
        for src in (f"refs/heads/{branch}", f"refs/remotes/{remote}/{branch}"):
            subprocess.run(["git", "fetch", "-q", "--no-tags", remote, f"+{src}:refs/remotes/{remote}/{branch}"], cwd=ROOT,
                           capture_output=True, env=env)
            if sha := _commit(rev):                 # a concurrent run of this tree may have written the ref, whatever this fetch did
                return sha
    tried = f", nor could it be fetched from {remote}" if branch and remote in remotes else ""
    raise Unresolved(f"--changed {rev}: {ROOT} has no commit {rev}{tried} (a tree `research run` ships may hold no {rev}). "
                     f"Pass where your branch left a fetched main: `--changed $(git fetch -q origin main && git merge-base HEAD "
                     f"FETCH_HEAD)`, expanded in your own checkout, outside the job's quotes")


def merge_base(rev: str) -> str:
    """Where HEAD left ``rev``'s history, so `--changed origin/main` on a branch behind main is the branch's own change, not
    everything main gained since; ``rev`` itself when HEAD descends from it or the two share no history."""
    r = subprocess.run(["git", "merge-base", rev, "HEAD"], cwd=ROOT, capture_output=True, text=True)
    base = r.stdout.strip()
    if r.returncode != 0 or not base:
        return rev
    exact = subprocess.run(["git", "rev-parse", "--verify", "-q", f"{rev}^{{commit}}"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return rev if base == exact else base


def touched(suites: list[Suite], pkgs: dict[str, str], rev: str, tree: str, lock: dict[str, dict]) -> list[Suite]:
    """The suites whose key the change from ``rev`` to ``tree`` moves by path: a changed file under their inputs (the repository's
    own suite keys on all of them; a suite nested in another's directory is not the other's, `dropped`) or in the runner, or a
    changed resolution in `uv.lock`. What their tests read beside the key
    (`used`) is left out, so a suite this skips can still miss its cached pass."""
    files = [f for f in _git("diff", "--no-renames", "--name-only", "-z", rev, tree).split("\0") if f]   # a rename names its source too
    if any(f in RUNNER for f in files):
        return list(suites)
    before = lock
    if "uv.lock" in files:
        r = subprocess.run(["git", "show", f"{rev}:uv.lock"], cwd=ROOT, capture_output=True, text=True)
        before = locked(r.stdout if r.returncode == 0 else "")

    def moved(s: Suite) -> bool:
        paths = inputs_of(s, pkgs)
        cut = dropped(s, paths)
        return any(covered(f, paths, cut) for f in files if markdown(s) or not f.endswith(".md"))
    return [s for s in suites if moved(s) or resolved(roots(s, pkgs), before, s.path) != resolved(roots(s, pkgs), lock, s.path)]


def fetched_fixtures(tree: str, paths: set[str], registry: str | None = None) -> dict[str, str]:
    """{repo path: art id} of the registry's entries under `paths` that git's view of the tree does not hold; of ``registry``,
    another revision's registry, when given."""
    if registry is None:
        p = ROOT / REGISTRY
        if not p.is_file():
            return {}
        registry = p.read_text()
    reg = {v: k for k, v in json.loads(registry).items() if k.startswith("art:") and isinstance(v, str) and _under(v, sorted(paths))}
    if not reg:
        return reg
    held = object_ids(tree, sorted(reg))
    return {v: k for v, k in reg.items() if held[v] == "absent"}


def fetch_env() -> dict[str, str]:
    """The fixture fetch's environment, with the store the tests reach: a recorded check's steps and a `research run` carry no
    store config, only the run's custody key (`$CHECK_STORE_CUSTODY`, `store_custody`), which goes into this subprocess's
    environment as the tests' own store helpers hand it to theirs (adapters/vllm's `store_io`, Flock's `verifier/ci.py`),
    when no store config is set here.  Without it the fetch read the public export alone, so a fixture registered since failed
    its suite before any test, though the tests that read it would have fetched it."""
    env = SETTINGS.environ()
    custody = Path(SETTINGS.CHECK_STORE_CUSTODY) if SETTINGS.CHECK_STORE_CUSTODY else None
    if (custody is None or SETTINGS.RESEARCH_STORE_CONFIG or (Path.home() / ".research" / "store.toml").is_file()
            or not ((custody / "store.toml").is_file() and (custody / "cred.json").is_file())):
        return env
    cred = json.loads((custody / "cred.json").read_text())
    env["RESEARCH_STORE_CONFIG"] = str(custody / "store.toml")
    env.update({k: cred[k] for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN") if cred.get(k)})
    return env


def fetch_fixtures(fixtures: dict[str, str], log: Path) -> set[str]:
    """Fetch the entries (`research data fetch-fixtures`, in `fetch_env`), its output in `log`; returns the paths that are still
    missing or different afterwards."""
    if not fixtures:
        return set()
    p = subprocess.run([sys.executable, "-m", "research", "data", "fetch-fixtures", "--repo", str(ROOT), "--json", *sorted(fixtures)],
                       cwd=ROOT, capture_output=True, text=True, env=fetch_env())
    log.write_text(p.stdout + p.stderr)
    try:
        rep = json.loads(p.stdout)
    except ValueError:
        err = "\n".join("    " + line for line in p.stderr.strip().splitlines()[:5])
        print(f"fetch-fixtures failed (rc {p.returncode}); log: {log}" + (f"\n{err}" if err else ""))
        return set(fixtures)
    bad = {e["path"] for e in rep["entries"] if e["status"] in ("missing", "stale")}
    blobs = rep["fetch"]["blobs"]
    print(f"fixtures: {len(fixtures)} registry entries checked, {blobs['fetched']} blobs ({blobs['bytes'] / 1e6:.1f} MB) downloaded"
          + (f", {len(bad)} missing (log: {log})" if bad else ""))
    return bad


def _digest(doc) -> str:
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def components(suite: Suite, ids: dict[str, str], env: dict, args: list[str], deps: dict[str, list] | None = None) -> dict:
    """What a suite's key hashes: its name and depth, each input's object id (under its own directory by the path from there:
    `_rel`), the build outputs, the resolved dependencies, the environment and the pytest arguments. A pass keeps them beside it,
    so `--explain` can say what a miss changed; beside them, unhashed, the git tree of each directory keyed without its Markdown
    or its nested suites (`trees`), which lists the files a change moved, and those nested suites (`nested`), whose files it
    leaves out of that list."""
    inputs = _rel_keys(suite.path, ids)
    out = {"suite": suite.name, "depth": depth(suite), "inputs": inputs,
           "artifacts": _rel_keys(suite.path, artifact_ids(suite)), "resolved": deps or {}, "environment": env, "pytest": args}
    if trees := {q: _TREES[i] for q, i in inputs.items() if i in _TREES}:
        out["trees"] = trees
    if nested := {q: _NESTED[i] for q, i in inputs.items() if i in _NESTED}:
        out["nested"] = nested
    return out


def key(suite: Suite, ids: dict[str, str], env: dict, args: list[str], deps: dict[str, list] | None = None) -> str:
    c = components(suite, ids, env, args, deps)
    c.pop("trees", None)
    c.pop("nested", None)
    return _digest(c)


def slot_caches() -> list[Path]:
    """The test caches of this machine's other check slots, beside ``CACHE`` where it is one (`slot.py` gives each slot its
    own, `tests-slot-NAME`); none for any other cache."""
    if not CACHE.name.startswith(SLOT_CACHE):
        return []
    return sorted(p for p in CACHE.parent.glob(f"{SLOT_CACHE}*") if p != CACHE and p.is_dir())


def cached(k: str) -> dict | None:
    """The pass kept under ``k``: here, else in another slot's cache on this machine (`slot_caches`), read and never written
    there; a pass file there that its slot is writing, or deleted since it was seen, reads as none, and stderr says which."""
    f = CACHE / f"{k}.json"
    if f.exists():
        return json.loads(f.read_text())
    for d in slot_caches():
        other = d / f"{k}.json"
        if not other.exists():
            continue
        try:
            return json.loads(other.read_text())
        except (OSError, ValueError) as e:
            print(f"suites: {other} is no pass ({type(e).__name__}: {e}): being written or gone, so it is read as none",
                  file=sys.stderr)
    return None


def holds(hit: dict, tree: str, lock: dict[str, dict], provided: set[str]) -> bool:
    """Whether what a pass used beyond its key is as it was: the metadata files its tests read, the distributions they
    imported outside their resolved dependencies, and the imports no installed distribution provided (``provided``: the
    top-level names installed distributions provide now)."""
    watched = hit.get("watched") or {}
    return ((not watched or object_ids(tree, sorted(watched)) == watched)
            and all(_state(n, lock) == v for n, v in (hit.get("imported") or {}).items())
            and not provided.intersection(hit.get("missing") or []))


def built_alike(artifact: str, base: str, tree: str) -> bool:
    """Whether a suite's build output is keyed in the tree ``base`` as in ``tree``: one a Lake package builds (`built_from`),
    from the same sources. Any other is keyed by what a machine holds of it, which no tree says."""
    pkg, sep, _ = artifact.partition("/.lake/build/")
    src = lake_sources(pkg) if sep else None
    if src is None:
        return False
    ids = object_ids(tree, src)
    return "absent" not in ids.values() and object_ids(base, src) == ids


def lent_by(commit: str, tree: str, asked: dict[Suite, dict[str, str]], inputs: dict[Suite, list[str]],
            cuts: dict[Suite, list[str]]) -> tuple[list[Suite], str]:
    """The suites of ``asked`` (each with what its key holds of ``tree``, `main`'s ``ids``) whose key in ``commit``'s tree is
    their key here, so a check of ``commit`` on the same runner answers for them (`--lend-from`); with none, why. A key is the
    same there when everything it hashes is: the suite's inputs, the runner and its fixtures by the same ids, its build outputs
    from the same sources (`built_alike`), and, since the workspace's metadata decides every suite's inputs, nested suites and
    resolved dependencies, every pyproject.toml and the lockfile as they are here; with one of those changed it lends none.
    Nor with the check's own code changed (`OWN_CODE`): it decides which suites a check runs and how, so only the same
    code runs there every suite it would run here, with this run's environment and pytest arguments."""
    base = subprocess.run(["git", "rev-parse", "--verify", "-q", f"{commit}^{{tree}}"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()
    if not base:
        return [], f"{commit} names no commit here"
    there = {f for f in _git("ls-tree", "-r", "-z", "--name-only", base).split("\0")
             if f in ("uv.lock", "pyproject.toml") or f.endswith("/pyproject.toml")}
    meta = sorted({*metadata(), *there, OWN_CODE})
    was, now = object_ids(base, meta), object_ids(tree, meta)
    if moved := [f for f in meta if was[f] != now[f]]:
        return [], (f"{', '.join(moved[:3])}{f' and {len(moved) - 3} more' if len(moved) > 3 else ''} changed since: the "
                    "workspace's metadata decides every suite's inputs and dependencies, and the check's own code which "
                    "suites a check runs")
    registry = None
    if (r := object_ids(base, [REGISTRY])[REGISTRY]) != object_ids(tree, [REGISTRY])[REGISTRY]:
        registry = "{}" if r == "absent" else _git("cat-file", "blob", r)
    trees = dict(_TREES)                           # `input_ids` notes each digest's tree for `--explain`: this tree's, not the base's
    out = []
    try:
        for s, ids in asked.items():
            paths = inputs[s]
            then = input_ids(base, sorted(set(paths) | set(RUNNER)), markdown(s), cuts[s])
            then.update({f"fixture:{f}": art for f, art in fetched_fixtures(base, set(paths), registry).items()
                         if covered(f, paths, cuts[s])})
            if then == ids and all(built_alike(a, base, tree) for a in s.artifacts):
                out.append(s)
    finally:
        _TREES.clear()
        _TREES.update(trees)
    return out, "" if out else "each one's inputs, fixtures or build sources changed since"


def used(r: "Result", paths: list[str], deps: dict[str, list], tree: str, lock: dict[str, dict]) -> dict:
    """What a pass keeps beside its key, for `holds`."""
    cut = dropped(r.suite, paths)
    watched = sorted(f for f in r.watched or [] if not covered(f, paths, cut))
    return {"watched": object_ids(tree, watched) if watched else {},
            "imported": {n: _state(n, lock) for n in sorted({_norm(d) for d in r.distributions or []} - set(deps))},
            "missing": r.missing or []}


# ---- per-test verdicts ---------------------------------------------------------------------------------------------------------------

#: Under the cache: one entry per test module and key, `per-test/<suite>/<module>--<key>.json`, packed like every verdict.
PER_TEST = "per-test"
#: A passing test whose call took less than this many seconds is not kept (default 0: every pass).
MIN_S_ENV = "VERITY_TEST_CACHE_MIN_S"
#: The newest entries kept per test module: an older one only answers for an older tree.
KEEP_PER_MODULE = 3
#: Under a suite's per-test directory: the read sets traced entries were kept on (`Traced`), each `<digest>.json`.
TRACED = "traced"
#: Under a suite's per-test directory, the stem of its whole-suite traced passes (`PerTest.keep_whole`): no test module's path
#: (each ends in `.py`).
WHOLE = "(suite)"
#: Calls that import a module by a name computed at run time, or run code from a path: `Modules.reach` can't bound what they load.
_COMPUTED = frozenset({"import_module", "__import__", "spec_from_file_location", "run_path", "run_module", "exec", "execfile",
                       "reload", "importorskip"})
#: Directories whose `test_*.py` files are data (a test may hand one to a subprocess): never left out of a key.
_DATA_DIRS = frozenset({"fixtures", "data", "expected", "testdata"})
#: Top-level statements that only define.
_DEFINES = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Pass, ast.Global, ast.Nonlocal)


@dataclass(frozen=True)
class Scan:
    names: frozenset          # the names its imports mention (each dotted part, each name imported), and the `test_...` words
                              # in its strings (a path, a node id, a plugin)
    package: bool             # it imports by a name computed from its own package's (`__name__`, `__package__`)
    computed: bool            # it imports by any other computed name, or a string of it names test modules by a pattern
    effects: bool             # importing it acts on the process: a top-level call, or an assignment to an attribute or item


#: A test module's name in a string; a bare `test_` is the start of a computed one (`f"test_{x}.py"`, `"test_*.py"`).
_TEST_WORD = re.compile(r"\btest_\w*")


def _own_name(e) -> bool:
    return isinstance(e, ast.Name) and e.id in ("__name__", "__package__")


def _effects(body: list) -> bool:
    for s in body:
        if isinstance(s, _DEFINES) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)):
            continue
        if isinstance(s, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
            inner = [*s.body, *getattr(s, "orelse", []), *getattr(s, "finalbody", []), *(x for h in getattr(s, "handlers", []) for x in h.body)]
            if _effects(inner):
                return True
            continue
        if isinstance(s, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = s.targets if isinstance(s, ast.Assign) else [s.target]
            if all(isinstance(e, ast.Name) for t in targets for e in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t])):
                continue
        return True
    return False


def scan(text: str) -> Scan | None:
    """What a module can load by name, and whether importing it acts on the process; None when it doesn't parse."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    names: set[str] = set()
    package = computed = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names.update(p for a in n.names for p in a.name.split("."))
        elif isinstance(n, ast.ImportFrom):
            names.update([*(n.module or "").split("."), *(a.name for a in n.names)])
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            words = set(_TEST_WORD.findall(n.value))
            computed = computed or "test_" in words
            names.update(words)
        elif isinstance(n, ast.Call):
            f = n.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name in _COMPUTED and not (n.args and isinstance(n.args[0], ast.Constant)):
                a = n.args[0] if n.args else None
                own = ((isinstance(a, ast.JoinedStr) and a.values and isinstance(a.values[0], ast.FormattedValue)
                        and _own_name(a.values[0].value)) or (isinstance(a, ast.BinOp) and _own_name(a.left))
                       or any(_own_name(x) for x in n.args[1:]) or any(_own_name(k.value) for k in n.keywords))
                package, computed = package or own, computed or not own
    return Scan(frozenset(names - {""}), package, computed, _effects(tree.body))


class Modules:
    """The Python files under a suite's test paths (`testpaths`), scanned once, and what each of its test modules can reach."""

    def __init__(self, suite: Suite, texts: dict[str, str]):
        cfg = _pyproject(suite.path).get("tool", {}).get("pytest", {}).get("ini_options", {})
        base = "" if suite.path == "." else suite.path + "/"
        self.testpaths = [base + t.strip("/") if t not in (".", "") else suite.path for t in cfg.get("testpaths", ["."])]
        self.inner = list(suite.inner)
        self._narrowable: dict[str, bool] = {}
        self.texts = {p: t for p, t in texts.items() if _under(p, self.testpaths) and not _under(p, self.inner)}
        self.scans = {p: scan(t) for p, t in self.texts.items()}
        by_name: dict[str, list[str]] = {}
        for p in self.texts:
            parts = p.split("/")
            by_name.setdefault(parts[-2] if parts[-1] == "__init__.py" and len(parts) > 1 else parts[-1][:-3], []).append(p)
        self.mentions = {p: [f for n in (s.names if s else ()) for f in by_name.get(n, ())] for p, s in self.scans.items()}
        self.conftests = sorted(p for p in self.texts if p.rsplit("/", 1)[-1] == "conftest.py")
        self.effects = {p for p, s in self.scans.items() if self.narrowable(p) and (s is None or s.effects)}

    def narrowable(self, path: str) -> bool:
        """A test module a key may leave out: a `test_*.py` file under the test paths, outside a data directory."""
        if (got := self._narrowable.get(path)) is None:
            parts = path.split("/")
            got = self._narrowable[path] = (parts[-1].startswith("test_") and parts[-1].endswith(".py")
                                            and not _DATA_DIRS.intersection(parts[:-1]) and _under(path, self.testpaths)
                                            and not _under(path, self.inner))
        return got

    def modules(self) -> list[str]:
        return sorted(p for p in self.texts if self.narrowable(p))

    def reach(self, module: str) -> set[str] | None:
        """The test modules a test of ``module`` can depend on: what its file and the suite's conftests mention by name (an import;
        for a test module also its name in a string: a path, a node id, a plugin), and so on through what those mention; and every
        test module whose import acts on the process (under xdist each worker imports them all). None when one of them imports by a
        computed name: then none is left out. One that imports by a name computed from its own package's reaches that package."""
        seen, todo = set(), [module, *self.conftests]
        while todo:
            p = todo.pop()
            if p in seen or p not in self.scans:
                continue
            seen.add(p)
            s = self.scans[p]
            if s is None or s.computed:
                return None
            if s.package:
                todo += [q for q in self.texts if q.rsplit("/", 1)[0] == p.rsplit("/", 1)[0]]
            todo += self.mentions[p]
        return {p for p in seen if self.narrowable(p)} | self.effects

    def imports(self, module: str) -> set[str]:
        """``module`` and the files under the test paths it mentions by name, and so on through what those mention: `reach`'s
        walk without the conftests and the process-wide effects, every file it passes kept, a computed import not followed."""
        seen, todo = set(), [module]
        while todo:
            p = todo.pop()
            if p not in seen and p in self.scans:
                seen.add(p)
                todo += self.mentions[p]
        return seen


def taken_whole(suites: list[Suite], rev: str, tree: str, cuts: dict[Suite, list[str]]) -> dict[Suite, list[str]]:
    """{suite: its test modules a `--changed --quick` run takes whole, slow tests included}, root-relative: each test module
    (`Modules.narrowable`) that is, or imports by name through its suite's test files (`Modules.imports`), a file under its test
    paths the change from ``rev`` to ``tree`` adds or modifies. A change to the code under test or a conftest takes none: its
    slow tests run in the full check."""
    files = {f for f in _git("diff", "--no-renames", "--name-only", "--diff-filter=d", "-z", rev, tree).split("\0") if f.endswith(".py")}
    out = {}
    for s in suites:
        if not any(_under(f, [s.path]) for f in files):
            continue
        probe = Modules(s, dict.fromkeys((f for f in own_ids(tree, s.path) if f.endswith(".py") and not _under(f, cuts[s])), ""))
        if not files & set(probe.texts):
            continue
        texts = {}
        for f in probe.texts:
            try:
                texts[f] = (ROOT / f).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                texts[f] = ""
        mods = Modules(s, texts)
        if whole := [m for m in mods.modules() if mods.imports(m) & files]:
            out[s] = whole
    return out


def whole_args(suite: Suite, whole: list[str], extra: list[str]) -> list[str]:
    """The pytest arguments of a `--quick` run that takes ``whole`` (`taken_whole`) whole: `QUICK`'s selection, keeping the tests
    the guard marks `WHOLE_MARK` as those of the files `WHOLE_OPT` names."""
    base = "" if suite.path == "." else suite.path + "/"
    return ["-m", f"not slow or {WHOLE_MARK}", *(f"{WHOLE_OPT}={m.removeprefix(base)}" for m in whole), *extra]


def allowed_red(commit: str, now: float) -> tuple[dict[str, list[str]], str]:
    """{suite name: the node ids of its tests that an allowance of `tools/check/policy.toml` at ``commit`` names (`suite
    NAME::TEST`) and that hasn't expired at ``now``} (`--allowances`), and, when ``commit``'s policy can't be read, why there
    are none. A `suite NAME` allowance, which also covers what fails beyond its tests, names no test: its failures stay
    failures here, for the judge to cover."""
    pol = _policy().at(ROOT, commit)
    if isinstance(pol, str):
        return {}, pol
    out: dict[str, list[str]] = {}
    for a in pol.allow:
        name, sep, test = a.id.removeprefix("suite ").partition("::")
        if a.id.startswith("suite ") and sep and a.live(now):
            out.setdefault(name, []).append(test)
    return {n: sorted(ts) for n, ts in out.items()}, ""


def own_sets(whole: list[str] | None, quick: list[str], full: list[str]):
    """For `PerTest`, each test module's pytest arguments in a run that takes ``whole`` whole and runs the rest under ``quick``: a
    module taken whole keeps its passes as a run of ``full`` does, any other as a run of ``quick``, and either reuses both."""
    if not whole:
        return None
    taken = set(whole)
    return lambda m: [full, quick] if m in taken else [quick, full]


def own_ids(tree: str, path: str) -> dict[str, str]:
    """{file: git object id} for every file under ``path``."""
    out = {}
    for line in _git("ls-tree", "-r", "-z", tree, *(["--", path] if path != "." else [])).split("\0"):
        if "\t" in line:
            meta, f = line.split("\t", 1)
            out[f] = meta.split()[2]
    return out


def module_key(suite: Suite, module: str, keep: set[str] | None, mods: Modules, ids: dict[str, str], own: dict[str, str], env: dict,
               args: list[str], deps: dict[str, list] | None) -> str:
    """A test module's key: its suite's (`key`), with the suite's directory taken file by file and the test modules outside
    ``keep`` (`Modules.reach`) left out; with ``keep`` None, none is."""
    inputs = {p: i for p, i in ids.items() if p != suite.path}
    inputs.update({f: i for f, i in own.items() if keep is None or f in keep or not mods.narrowable(f)})
    blob = json.dumps({"suite": suite.name, "depth": depth(suite), "module": _rel(suite.path, module),
                       "inputs": _rel_keys(suite.path, inputs), "artifacts": _rel_keys(suite.path, artifact_ids(suite)),
                       "resolved": deps or {}, "environment": env, "pytest": args}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def traced_key(suite: Suite, module: str, keep: set[str] | None, mods: Modules, ids: dict[str, str], own: dict[str, str], env: dict,
               args: list[str], deps: dict[str, list] | None) -> str:
    """A test module's key when its run traced what its tests read (`PerTest`, "Traced"): its suite's file inputs, fixtures and
    runner whole, its suite's configuration, and the suite's test modules ``keep`` names (all with ``keep`` None); not the
    directories the suite depends on, whose files a traced entry's read set holds one by one."""
    config = "pyproject.toml" if suite.path == "." else f"{suite.path}/pyproject.toml"
    inputs = {p: i for p, i in ids.items() if p != suite.path and not _is_dir(ROOT / p)}
    inputs.update({f: i for f, i in own.items() if f == config or (mods.narrowable(f) and (keep is None or f in keep))})
    blob = json.dumps({"schema": "traced/v2", "suite": suite.name, "depth": depth(suite), "module": _rel(suite.path, module),
                       "inputs": _rel_keys(suite.path, inputs), "artifacts": _rel_keys(suite.path, artifact_ids(suite)),
                       "resolved": deps or {}, "environment": env, "pytest": args}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


@functools.cache
def _is_dir(path: Path) -> bool:
    return path.is_dir()


def per_test_dir(suite: Suite) -> Path:
    """Where a suite's per-test verdicts are kept: under its name, which a move leaves as it is."""
    return CACHE / PER_TEST / suite.name.replace("/", "_")


def _out_of_space(log: Path | None) -> bool:
    """Whether a suite's log shows a full disk (ENOSPC), which fails tests whatever their inputs."""
    if log is None or not log.is_file():
        return False
    return "[Errno 28]" in log.read_text(errors="replace")


class PerTest:
    """One suite's per-test verdicts for one run: which passes it may reuse (`reusable`), and keeping the passes it earns (`keep`)."""

    def __init__(self, suite: Suite, ids: dict[str, str], env: dict, arg_sets: list[list[str]], deps: dict[str, list] | None,
                 tree: str, sets_of=None):
        """``arg_sets``: the pytest arguments the run's passes are kept under (the first) and those it may reuse (any), each test
        module's unless ``sets_of(module)`` gives its own (`own_sets`)."""
        self.suite, self.tree = suite, tree
        self.dir = per_test_dir(suite)
        _is_dir.cache_clear()
        cut = dropped(suite, [p for p in ids if not p.startswith("fixture:")])
        self.own = {f: i for f, i in own_ids(tree, suite.path).items()
                    if (markdown(suite) or not f.endswith(".md")) and not _under(f, cut)}
        self.narrow = suite.parallel             # a suite that doesn't declare order independence keys each module on everything
        texts = {}
        for f in self.own if self.narrow else ():
            if f.endswith(".py"):
                try:
                    texts[f] = (ROOT / f).read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    texts[f] = ""          # scans as nothing reachable, and is kept in every key when it is a test module
        self.mods = Modules(suite, texts)
        if self.narrow:
            self.keeps = {m: self.mods.reach(m) for m in self.mods.modules()}
        else:
            self.keeps = {m: None for m in sorted(f for f in self.own if f.endswith(".py") and self.mods.narrowable(f))}
        sets = {m: sets_of(m) if sets_of else arg_sets for m in self.keeps}
        self.pytest = {m: a[0] for m, a in sets.items()}
        self.keys = {m: [module_key(suite, m, keep, self.mods, ids, self.own, env, a, deps) for a in sets[m]] for m, keep in self.keeps.items()}
        self.tkeys = {m: [traced_key(suite, m, keep, self.mods, ids, self.own, env, a, deps) for a in sets[m]]
                      for m, keep in self.keeps.items()} if self.narrow else {}
        self.wkeys = [traced_key(suite, suite.path, None, self.mods, ids, self.own, env, a, deps) for a in arg_sets]
        self.fixtures = {p.removeprefix("fixture:"): i for p, i in ids.items() if p.startswith("fixture:")}
        self._index: tuple[dict[str, str], dict[str, str]] | None = None
        self._held: dict[str, bool] = {}
        self.components = {"suite_tree": _TREES.get(ids.get(suite.path), ids.get(suite.path)), "depth": depth(suite),
                           "outside": _rel_keys(suite.path, {p: i for p, i in ids.items() if p != suite.path}),
                           "artifacts": _rel_keys(suite.path, artifact_ids(suite)), "environment": _digest(env),
                           "resolved": _digest(deps or {}), "pytest": arg_sets[0]}
        self.nondeterministic: list[str] = []

    def _rel(self, path: str) -> str:
        return _rel(self.suite.path, path)

    def _abs(self, path: str) -> str:
        return _abs(self.suite.path, path)

    def _stem(self, module: str) -> str:
        """An entry's file name before its key: the module's path from the suite's directory."""
        return self._rel(module).removeprefix(SELF + "/").replace("/", "~")

    def _keep(self, keep: set[str] | None) -> list[str] | None:
        return sorted(map(self._rel, keep)) if keep is not None else None

    def _entry(self, module: str, k: str) -> Path:
        return self.dir / f"{self._stem(module)}--{k}.json"

    def _holds(self, e: dict, lock: dict[str, dict], provided: set[str]) -> bool:
        return (all(self.own.get(self._abs(f), "absent") == i for f, i in (e.get("reads") or {}).items())
                and holds(e, self.tree, lock, provided))

    def _tree(self) -> tuple[dict[str, str], dict[str, str]]:
        """({file: git object id}, {directory: a digest of its entries' names}) for the whole tree, once."""
        if self._index is None:
            files = own_ids(self.tree, ".")
            names: dict[str, set[str]] = {}
            for f in files:
                parts = f.split("/")
                for i in range(len(parts)):
                    names.setdefault("/".join(parts[:i]) or ".", set()).add(parts[i])
            self._index = files, {d: _digest(sorted(n)) for d, n in names.items()}
        return self._index

    def _now(self, item: str) -> str:
        """What a traced read (`F<tab>file`, `L<tab>directory`) finds now: a file's git object id, a fixture's id, or the sha256 of
        a file git doesn't hold (a build output); a directory's entry names as git holds them, or as the disk does for one git
        doesn't hold; `absent`. A read under the suite's directory is kept by its path from there (`_rel`)."""
        kind, path = item.split("\t", 1)
        path = self._abs(path)
        files, dirs = self._tree()
        if kind == "L":
            if path in dirs:
                return dirs[path]
            return _digest(sorted(os.listdir(ROOT / path))) if (ROOT / path).is_dir() else "absent"
        if path in files:
            return files[path]
        for f, art in self.fixtures.items():
            if path == f or path.startswith(f.rstrip("/") + "/"):
                return f"{art}:{path[len(f):]}"
        q = ROOT / path
        if not q.is_file():
            return "absent"
        h = hashlib.sha256()
        with open(q, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return "sha256:" + h.hexdigest()

    def _traced(self, digest: str) -> dict[str, str] | None:
        try:
            reads = json.loads((self.dir / TRACED / f"{digest}.json").read_text())["reads"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return reads if isinstance(reads, dict) and _digest(reads) == digest else None

    def traced_holds(self, digest: str) -> bool:
        """Whether every read of the traced read set ``digest`` finds what it found when the set was kept."""
        if digest not in self._held:
            reads = self._traced(digest)
            self._held[digest] = reads is not None and all(self._now(i) == v for i, v in reads.items())
        return self._held[digest]

    def trace(self, items: set[str]) -> str:
        """Keep a run's traced reads, the suite's own test modules left out (`keep` and `reads` hold those), as a read set; its
        digest."""
        return self.keep_reads({"\t".join((k, self._rel(p))): self._now(i) for i in sorted(items)
                                if not (i.startswith("F\t") and self.mods.narrowable(i[2:])) for k, p in [i.split("\t", 1)]})

    def keep_reads(self, reads: dict[str, str]) -> str:
        """Keep ``reads`` ({traced read: what it found}) as a read set under its digest; the digest."""
        d = _digest(reads)
        f = self.dir / TRACED / f"{d}.json"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f".{f.name}.tmp")
            tmp.write_text(json.dumps({"reads": reads}, indent=0, sort_keys=True) + "\n")
            os.replace(tmp, f)
        self._held[d] = True
        return d

    def reusable(self, lock: dict[str, dict], provided: set[str]) -> dict[str, str]:
        """{node id: the module entry it passed in}, for every kept pass whose module's key and recorded reads are as they were:
        a traced entry's (`traced_key`) with its read set as it was, or else an entry keyed on the suite's inputs whole."""
        out = {}
        for m, keys in self.tkeys.items():
            for k in keys:
                p = self._entry(m, k)
                if p.exists():
                    e = json.loads(p.read_text())
                    if e.get("traced") and self._holds(e, lock, provided) and self.traced_holds(e["traced"]):
                        out.update(dict.fromkeys((n for n in e["passed"] if n not in e.get("failed", {})), p.name))
        for m, keys in self.keys.items():
            for k in keys:
                p = self._entry(m, k)
                if p.exists():
                    e = json.loads(p.read_text())
                    if self._holds(e, lock, provided):
                        out.update(dict.fromkeys((n for n in e["passed"] if n not in e.get("failed", {})), p.name))
        return out

    def keep(self, r: "Result", head: str, used_now: dict, min_s: float) -> int:
        """Record the outcomes of a run the guard vouches for (a report, no read outside the inputs, every worker's record), each
        under its module's key, beside those recorded before under the same key and reads: every failure, and every pass of at
        least ``min_s`` seconds. A test with both under one key is `nondeterministic`: its inputs were identical. A run whose
        log shows a full disk keeps no failure, since the machine failed them, not their inputs. The number of passes kept."""
        if not r.reported or r.outside or r.unguarded or not (r.passed or r.failed_tests):
            return 0
        base = "" if self.suite.path == "." else self.suite.path + "/"
        when = time.strftime("%Y-%m-%d %H:%M")
        by_module: dict[str, tuple[dict, dict]] = {}
        for node, s in (r.passed or {}).items():
            if s >= min_s:
                by_module.setdefault(base + node.split("::", 1)[0], ({}, {}))[0][node] = s
        for node in [] if _out_of_space(r.log) else r.failed_tests or []:
            by_module.setdefault(base + node.split("::", 1)[0], ({}, {}))[1][node] = when
        self.dir.mkdir(parents=True, exist_ok=True)
        n = 0
        blind = r.child_outside or {}
        untraced = r.untraced or {}
        run_reads = self.trace(r.traced) if self.narrow and r.traced is not None and "*" not in untraced else None
        for m, (passed, failed) in sorted(by_module.items()):
            if m not in self.keys or m in blind or "*" in blind:     # a child read what no key covers: nothing vouches for it
                continue
            keep = self.keeps[m]
            reads = {self._rel(f): self.own.get(f, "absent") for f in [*(r.reads or {}).get(m, []), *(r.reads or {}).get("*", [])]
                     if keep is not None and f not in keep and self.mods.narrowable(f)}
            traced = run_reads if m not in untraced else None       # a program no tracer sees into: the suite's inputs whole
            k = self.keys[m][0] if traced is None else self.tkeys[m][0]
            p = self._entry(m, k)
            old = json.loads(p.read_text()) if p.exists() else {}
            n += len(passed)
            if traced is None and (old.get("reads", {}) == reads or not old):
                passed, failed = {**old.get("passed", {}), **passed}, {**old.get("failed", {}), **failed}
            elif traced is not None and old.get("reads", {}) == reads and self.traced_holds(old.get("traced") or ""):
                # the kept passes answer for their own read set, which still holds: the entry holds both sets from now on
                passed, failed = {**old.get("passed", {}), **passed}, {**old.get("failed", {}), **failed}
                traced = self.keep_reads({**self._traced(old["traced"]), **self._traced(traced)})
            self.nondeterministic += sorted(set(passed) & set(failed))
            doc = {"suite": self.suite.name, "path": self.suite.path, "module": m, "key": k, "commit": head, "when": when,
                   "passed": dict(sorted(passed.items())), "failed": dict(sorted(failed.items())), "reads": reads,
                   "narrowed": keep is not None, "components": {**self.components, "pytest": self.pytest[m], "keep": self._keep(keep)},
                   **({"traced": traced} if traced is not None else {}), **used_now}
            tmp = p.with_name(f".{p.name}.tmp")
            tmp.write_text(json.dumps(doc, indent=1) + "\n")
            os.replace(tmp, p)
            prefix = f"{self._stem(m)}--"
            older = sorted((q for q in self.dir.iterdir() if q.name.startswith(prefix) and q.suffix == ".json"),
                           key=lambda q: q.stat().st_mtime, reverse=True)[KEEP_PER_MODULE:]
            for q in older:
                q.unlink(missing_ok=True)
        self._collect()
        return n

    def whole(self, lock: dict[str, dict], provided: set[str]) -> dict | None:
        """The suite's traced pass (`keep_whole`) under one of this run's keys whose read set and what it used beside its key hold."""
        for k in self.wkeys:
            p = self.dir / f"{WHOLE}--{k}.json"
            if p.exists():
                e = json.loads(p.read_text())
                if e.get("traced") and holds(e, self.tree, lock, provided) and self.traced_holds(e["traced"]):
                    return e
        return None

    def keep_whole(self, r: "Result", head: str, used_now: dict, run: str | None) -> bool:
        """Keep a passing run as the suite's traced pass, when the guard traced all of it: every test ran (none reused), and none
        started a program no tracer sees into. Kept under `traced_key` with every test module in it, so it answers for the whole
        suite, in any order, which a suite that doesn't declare `parallel` needs."""
        if r.status != "passed" or r.reused or r.traced is None or r.untraced or r.child_outside or not r.reported:
            return False
        k = self.wkeys[0]
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / f"{WHOLE}--{k}.json"
        doc = {"suite": self.suite.name, "path": self.suite.path, "key": k, "commit": head, "run": run,
               "when": time.strftime("%Y-%m-%d %H:%M"), "counts": r.counts, "seconds": round(r.seconds, 1),
               "traced": self.trace(r.traced), **used_now}
        tmp = p.with_name(f".{p.name}.tmp")
        tmp.write_text(json.dumps(doc, indent=1) + "\n")
        os.replace(tmp, p)
        for q in sorted(self.dir.glob(f"{WHOLE}--*.json"), key=lambda q: q.stat().st_mtime, reverse=True)[KEEP_PER_MODULE:]:
            q.unlink(missing_ok=True)
        self._collect()
        return True

    def _collect(self) -> None:
        """Delete the read sets no entry here names any more."""
        if not (self.dir / TRACED).is_dir():
            return
        named = set()
        for q in self.dir.glob("*.json"):
            try:
                named.add(json.loads(q.read_text()).get("traced"))
            except (OSError, ValueError, AttributeError):
                continue
        for q in (self.dir / TRACED).glob("*.json"):
            if q.stem not in named:
                q.unlink(missing_ok=True)

    def explain(self, lock: dict[str, dict], provided: set[str]) -> list[str]:
        """Which modules' kept passes a run would reuse now, and for each other module what moved since its newest entry."""
        reusable = self.reusable(lock, provided)
        mods = {n.split("::", 1)[0] for n in reusable}
        base = "" if self.suite.path == "." else self.suite.path + "/"
        out = [f"per-test: {len(reusable)} tests of {len(mods)} of {len(self.keys)} test modules would be reused"
               + ("" if self.narrow else " (none: the suite doesn't declare parallel = true, so outcomes are recorded, not reused)")]
        for m in sorted(self.keys):
            if m[len(base):] in mods or not self.narrow:
                continue
            prefix = f"{self._stem(m)}--"
            entries = sorted((q for q in self.dir.glob(f"{prefix}*.json")), key=lambda q: q.stat().st_mtime, reverse=True) if self.dir.is_dir() else []
            if not entries:
                out.append(f"  {m}: nothing kept")
                continue
            e = json.loads(entries[0].read_text())
            out.append(f"  {m}: " + "; ".join(self._moved(m, e, lock, provided)))
        return out

    def _moved(self, m: str, e: dict, lock: dict[str, dict], provided: set[str]) -> list[str]:
        was = e.get("components") or {}
        now = {**self.components, "pytest": self.pytest[m], "keep": sorted(self.keeps[m]) if self.keeps[m] is not None else None}
        if not was:
            return ["its entry predates recorded components"]
        wide = [p for p in sorted(set(was.get("outside", {})) | set(now["outside"]))
                if not (e.get("traced") and (ROOT / self._abs(p)).is_dir())]
        why = [f"input {self._abs(p)} changed" for p in wide if was.get("outside", {}).get(p) != now["outside"].get(p)]
        if e.get("traced"):
            reads = self._traced(e["traced"])
            moved = sorted(self._abs(i.split("\t", 1)[1]) for i, v in (reads or {}).items() if self._now(i) != v)
            why += (["its read set isn't kept here"] if reads is None else [f"it read {f}, which changed" for f in moved[:5]]
                    + ([f"and {len(moved) - 5} more"] if len(moved) > 5 else []))
        why += [f"{k} changed" for k in ("depth", "artifacts", "environment", "resolved", "pytest") if was.get(k) != now[k]]
        if (was.get("keep") is None) != (now["keep"] is None):
            why.append("narrowing " + ("is now off: it reaches a computed import" if now["keep"] is None else "is now on"))
        if was.get("suite_tree") != now["suite_tree"]:
            kept = set(now["keep"] or ())
            files = _changed_files(was.get("suite_tree"), now["suite_tree"])
            if files is not None and self.suite.path != ".":
                files = [f"{self.suite.path}/{f}" for f in files]      # the subtree's own paths, as the root's
            if files is not None and not markdown(self.suite):
                files = [f for f in files if not f.endswith(".md")]
            if files is None:
                why.append(f"a file under {self.suite.path} changed (its old tree isn't here to list which)")
            else:
                hit = [f for f in files if (now["keep"] is None or f in kept or not self.mods.narrowable(f))
                       and not (e.get("traced") and not self.mods.narrowable(f))]       # a traced entry's other files: its read set
                why += [f"it reaches {f}, which changed" for f in hit[:5]] + ([f"and {len(hit) - 5} more"] if len(hit) > 5 else [])
        if not self._holds(e, lock, provided) and not why:
            why.append("what its tests read beside the key moved (a test module they opened, or a metadata file or distribution)")
        return why or ["nothing its key reads moved; its entry holds no pass it could reuse (only failures, or a nondeterministic test)"]

    def contradicted(self, r: "Result", lock: dict[str, dict], provided: set[str]) -> list[str]:
        """The tests a fresh run failed that a kept pass, still valid by its key and reads, says passed: a key that misses an input,
        or a test whose outcome isn't a function of its inputs."""
        kept = self.reusable(lock, provided)
        return sorted(n for n in (r.failed_tests or []) if n in kept)


def _changed_files(old: str | None, new: str | None) -> list[str] | None:
    """The files that differ between two of git's tree objects (root-relative paths are not needed: the caller's are the tree's
    own), None when either isn't a tree in this repository (a pass a machine kept before its trees were checkouts is keyed on
    digests, not git's ids)."""
    if not (old and new) or old == new:
        return [] if old == new else None
    r = subprocess.run(["git", "diff-tree", "-r", "--name-only", old, new], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.split() if r.returncode == 0 else None


def explain_changes(was: dict, now: dict, own: str = ".", files: bool = True) -> list[str]:
    """What differs between two suites' key components (`components`), one line each, a changed directory with its files (without
    ``files``, without them: as many lines, and no `git diff-tree`), by their paths from the root for the suite at ``own``."""
    out = []
    wi, ni = was.get("inputs", {}), now["inputs"]
    for q in sorted(set(wi) | set(ni)):
        p = _abs(own, q)
        if q not in wi:
            out.append(f"input {p}: new ({ni[q][:12]})")
        elif q not in ni:
            out.append(f"input {p}: no longer an input")
        elif wi[q] != ni[q]:
            wt, nt = was.get("trees", {}).get(q, wi[q]), now.get("trees", {}).get(q, ni[q])
            changed = _changed_files(wt, nt) if files else None
            if changed is not None and q in now.get("trees", {}):
                nested = now.get("nested", {}).get(q, [])
                changed = [f for f in changed if not (f.endswith(".md") and not ni[q].startswith("cut+md:")) and not _under(f, nested)]
            where = "" if changed is None else f": {', '.join(f'{p.rstrip(chr(47))}/{f}' if p != '.' else f for f in changed[:8])}" + \
                (f" and {len(changed) - 8} more" if len(changed) > 8 else "")
            out.append(f"input {p} changed ({wi[q][:12]} -> {ni[q][:12]}){where}")
    if was.get("depth") != now.get("depth"):
        out.append(f"depth: {was.get('depth')} -> {now.get('depth')} (its tests find the root by counting parents)")
    for k in sorted(set(was.get("artifacts", {})) | set(now["artifacts"])):
        if was.get("artifacts", {}).get(k) != now["artifacts"].get(k):
            out.append(f"build output {_abs(own, k)}: {was.get('artifacts', {}).get(k, 'absent')} -> {now['artifacts'].get(k, 'absent')}")
    wr, nr = was.get("resolved", {}), now["resolved"]
    for d in sorted(set(wr) | set(nr)):
        if wr.get(d) != nr.get(d):
            a, b = wr.get(d) or [None, None], nr.get(d) or [None, None]
            out.append(f"dependency {d}: " + (f"{a[1]} -> {b[1]}" if a[1] != b[1] else "its uv.lock entry changed"))
    we, ne = was.get("environment", {}), now["environment"]
    for k in ("python", "system", "machine", "image"):
        if we.get(k) != ne.get(k):
            out.append(f"{'base image' if k == 'image' else k}: {we.get(k)} -> {ne.get(k)}")
    for t in sorted(set(we.get("tools", {})) | set(ne.get("tools", {}))):
        a, b = we.get("tools", {}).get(t), ne.get("tools", {}).get(t)
        if a != b:
            out.append(f"GPUs: {'usable' if a else 'none'} -> {'usable' if b else 'none'}" if t == "gpus" else
                       f"tool {t}: {'on the PATH' if a else 'absent'} -> {'on the PATH' if b else 'absent'}")
    wv, nv = we.get("variables", {}), ne.get("variables", {})
    for v in sorted(set(wv) | set(nv)):
        if wv.get(v) != nv.get(v):
            out.append(f"variable {v}: {wv.get(v, '(unset)')!r} -> {nv.get(v, '(unset)')!r}")
    if was.get("pytest") != now["pytest"]:
        out.append(f"pytest arguments: {was.get('pytest')} -> {now['pytest']}")
    return out


def explain(s: Suite, now: dict, keys: list[str], hit: dict | None, per: "PerTest | None", tree: str, lock: dict[str, dict],
            provided: set[str]) -> list[str]:
    """Why ``s`` would run: its key against the nearest pass kept here (fewest differing components), and its per-test reuse."""
    if hit:
        return [f"{s.name}: cached: a pass under this key, from {_since(hit)}"]
    if per and (w := per.whole(lock, provided)):
        return [f"{s.name}: cached: a traced pass of the whole suite, from {_since(w)}, every file its run read as it was"]
    out = []
    held = next((c for c in map(cached, keys) if c), None)
    if held:
        out.append(f"{s.name}: a pass under this key exists but no longer holds: {HELD}")
    near = nearest(kept_passes().get(s.name, []), now, s.path)
    if near is None and not held:
        out.append(f"{s.name}: missed; {NO_PASS}")
    elif near is not None:
        out.append(f"{s.name}: missed; the nearest pass kept here ({_since(near[0])}) differs in:")
        out += [f"  {line}" for line in near[1]] or [f"  {SAME_KEY}"]
    return out + (per.explain(lock, provided) if per else [])


HELD = ("what its tests read beside the key moved (a metadata file they opened, or a distribution they imported outside their "
        "resolved dependencies)")
NO_PASS = "no pass of it kept here records its key's components (passes kept before `--explain` don't)"
SAME_KEY = "nothing its key reads (a different pytest selection?)"


def kept_passes() -> dict[str, list[dict]]:
    """Every pass kept here that records its key's components (`components`), by suite name."""
    out: dict[str, list[dict]] = {}
    for f in CACHE.glob("*.json") if CACHE.is_dir() else ():
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and isinstance(d.get("suite"), str) and "components" in d and "part" not in d:
            out.setdefault(d["suite"], []).append(d)
    return out


def nearest(passes: list[dict], now: dict, own: str) -> tuple[dict, list[str]] | None:
    """The pass of ``passes`` whose components differ least from ``now``, with what differs (`explain_changes`)."""
    if not passes:
        return None
    best = min(passes, key=lambda d: (len(explain_changes(d["components"], now, own, files=False)), d.get("when", "")))
    return best, explain_changes(best["components"], now, own)


def forced_by(s: Suite, now: dict, passes: list[dict], held: bool, fresh: bool) -> dict:
    """What makes ``s`` run rather than reuse a pass, for `--json` and check's reuse report: the inputs of its key that differ
    from the nearest pass kept here (``nearest``: that pass's run and commit), or why there is none to compare."""
    if fresh:
        return {"why": ["--fresh"]}
    if held:
        return {"why": [f"a pass under this key no longer holds: {HELD}"]}
    near = nearest(passes, now, s.path)
    if near is None:
        return {"why": [NO_PASS]}
    best, lines = near
    return {"why": lines or [SAME_KEY], "nearest": {k: best.get(k) for k in ("run", "commit", "when")}}


def _durations() -> dict[str, float]:
    f = CACHE / "durations.json"
    return json.loads(f.read_text()) if f.exists() else {}


#: how many of a suite's longest tests the guard gets, of which it starts the longest it collected at the heads of the workers'
#: shares: a run of some of a suite's files, or one that reuses passes, collects few of the suite's longest
#: (one that collects none of the suite's longest can run its own longest two back to back on one worker)
HEAVY_CANDIDATES = 1000


def _last_passes(dirs: list[Path]) -> dict[str, tuple[str, float]]:
    """{node id: (when, setup and call seconds)} of each test's newest kept pass in the per-test directories ``dirs``."""
    last: dict[str, tuple[str, float]] = {}
    for d in dirs:
        for p in d.glob("*.json") if d.is_dir() else ():
            try:
                e = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            for node, s in (e.get("passed") or {}).items() if isinstance(e, dict) else ():
                if isinstance(s, (int, float)):
                    last[node] = max(last.get(node, ("", 0.0)), (e.get("when") or "", float(s)))
    return last


def longest(suite: Suite, n: int) -> list[str]:
    """The ``n`` tests of ``suite`` whose setup and call took longest when their passes were last kept (`PerTest`), longest first,
    of the test modules the tree holds: of which the guard starts the longest it collected at the heads of the workers' shares
    (`heavy_first`). An order only, which no key or verdict reads."""
    last = _last_passes([per_test_dir(suite)])
    held = {m for m in {node.split("::", 1)[0] for node in last} if (ROOT / suite.path / m).is_file()}
    last = {node: v for node, v in last.items() if node.split("::", 1)[0] in held}
    return sorted(last, key=lambda node: (-last[node][1], node))[:n]


def todo_seconds(suite: Suite, part: Part | None, modules=None, reuse=(), longest: bool = False) -> float | None:
    """What a parallel suite's run has to do, as its lanes' share reads it (`shared_lanes`): the seconds the newest kept pass
    of each test it will run took (`_last_passes`), at least 1. Those are the tests of its test ``modules`` (None: any), in
    its part (a part by test id: its share of them), whose passes it doesn't ``reuse``; None when none of them has a kept
    pass here. Not its last run's seconds: those of a run that reused most of its passes would leave a run that reuses none a
    worker or two. With ``longest``, the longest of those tests' seconds (of the whole suite's, for a part by test id): no
    number of workers ends the run sooner."""
    base = "" if suite.path == "." else suite.path + "/"
    files = set(part.files) if part is not None and part.by != "id" else None
    skip, seen, total, most = set(reuse), False, 0.0, 0.0
    for node, (_when, s) in _last_passes([per_test_dir(suite)]).items():
        f = base + node.split("::", 1)[0]
        if (modules is not None and f not in modules) or (files is not None and f not in files):
            continue
        seen = True
        total += 0.0 if node in skip else s
        most = most if node in skip else max(most, s)
    if not seen:
        return None
    if longest:
        return most
    return max(1.0, total * (part.share if part is not None and part.by == "id" else 1.0))


# ---- a suite in parts (`--files`) ----------------------------------------------------------------------------------------------------

#: `NAME:KS/M[@DIGEST]`: parts KS (``1`` or ``1,3``) of suite NAME's test files in M parts, of the partition whose digest starts
#: with DIGEST when given
PART_SPEC = re.compile(r"(?P<name>.+):(?P<ks>[1-9]\d*(?:,[1-9]\d*)*)/(?P<m>[1-9]\d*)(?:@(?P<digest>[0-9a-f]{6,64}))?")
#: under the run's logs: the part the guard keeps at collection (`VERITY_SUITE_PART`)
PART_ENV = "VERITY_SUITE_PART"


def is_test_file(name: str) -> bool:
    """pytest's default `python_files`, which every suite here keeps."""
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def test_files(suite: Suite, tree: str, cut: list[str] = ()) -> list[str]:
    """The units `--files` splits ``suite`` into: its test modules (`Modules.narrowable`: `test_*.py` under its test paths, outside
    a data directory) in git's view of ``tree``, root-relative, without those of the nested suites ``cut`` (`dropped`)."""
    own = [f for f in own_ids(tree, suite.path) if is_test_file(f.rsplit("/", 1)[-1]) and not _under(f, list(cut))]
    mods = Modules(suite, dict.fromkeys(own, ""))
    return [f for f in own if mods.narrowable(f)]


def file_times(suite: Suite, dirs: list[Path] | None = None) -> dict[str, float]:
    """Each of ``suite``'s test files' recorded seconds, root-relative: the sum of its tests' setup and call seconds in their newest
    kept passes (`PerTest`; under ``dirs``, default this machine's per-test directory). A file none of whose tests a pass recorded
    has none."""
    base = "" if suite.path == "." else suite.path + "/"
    out: dict[str, float] = {}
    for node, (_when, s) in _last_passes(dirs if dirs is not None else [per_test_dir(suite)]).items():
        f = base + node.split("::", 1)[0]
        out[f] = out.get(f, 0.0) + s
    return {f: round(s, 3) for f, s in sorted(out.items())}


def _coarse(s: float) -> float:
    """A file's seconds as the partition reads them: two significant figures, so a rerun's jitter rarely moves a file to another
    part (which rekeys both parts)."""
    return float(f"{s:.2g}") if s > 0 else 0.0


def file_costs(files: list[str], times: dict[str, float]) -> dict[str, float]:
    """Each of ``files`` at its recorded seconds (`_coarse`), a file with none at the median of those with one, 1 s when none has."""
    known = [_coarse(times[f]) for f in files if isinstance(times.get(f), (int, float))]
    mid = float(statistics.median(known)) if known else 1.0
    return {f: _coarse(times[f]) if isinstance(times.get(f), (int, float)) else mid for f in files}


def partition(files: list[str], times: dict[str, float], m: int) -> list[list[str]]:
    """``files`` in ``m`` parts, longest first (`file_costs`, ties by path) onto the part with the least so far (the lowest index on a
    tie), each part's files sorted: a function of the files, their recorded seconds and ``m`` alone, so every machine holding one
    timing record splits one tree alike, and every file is in exactly one part."""
    if m < 1:
        raise ValueError(f"{m} parts: at least 1")
    cost = file_costs(sorted(set(files)), times)
    load, parts = [0.0] * m, [[] for _ in range(m)]
    for f in sorted(cost, key=lambda f: (-cost[f], f)):
        k = min(range(m), key=lambda i: (load[i], i))
        load[k] += cost[f]
        parts[k].append(f)
    return [sorted(p) for p in parts]


def partition_digest(parts: list[list[str]]) -> str:
    return _digest(parts)


@dataclass(frozen=True)
class Part:
    """Parts ``ks`` of a suite's test files in ``m`` parts (`partition`), or of its tests by id (``by`` "id", `id_part_of`)."""
    ks: tuple[int, ...]
    m: int
    files: tuple[str, ...]       # the test files of parts ks, root-relative (by id: none, every file is collected)
    every: tuple[str, ...]       # all the suite's test files, which the m parts hold once each
    digest: str                  # the partition's (`partition_digest`; by id, `ID_PARTITION`'s for m)
    share: float                 # the files' share of the suite's recorded seconds (`file_costs`; by id, len(ks) / m)
    by: str = "file"

    @property
    def spec(self) -> str:
        return f"{','.join(map(str, self.ks))}/{self.m}"

    def row(self) -> dict:
        return {"ks": list(self.ks), "m": self.m, "files": len(self.files), "of": len(self.every), "digest": self.digest,
                "share": round(self.share, 6), **({"by": self.by} if self.by != "file" else {})}


#: the rule a suite in parts by test id is split by (`id_part_of`), which its parts' digest names
ID_PARTITION = "sha256 of the node id/v1"


def id_part_of(suite: Suite, ks: tuple[int, ...], m: int) -> Part:
    """Parts ``ks`` of the tests of ``suite``, which declares `parts` = ``m``: the tests whose node id (from the suite's
    directory) hashes to one of ``ks`` (`verity_suite_guard.id_part`), whatever a timing record says, each part priced at an
    equal share of the suite's seconds."""
    if m != suite.parts:
        raise ValueError(f"{suite.name}: parts of {m}: {suite.path}/pyproject.toml declares [tool.verity.tests] parts = "
                         f"{suite.parts}, by test id: name its parts {suite.name}:K/{suite.parts}")
    return Part(tuple(sorted(ks)), m, (), (), _digest({"by": ID_PARTITION, "m": m}), len(ks) / m, "id")


def part_of(suite: Suite, ks: tuple[int, ...], m: int, tree: str, cut: list[str], times: dict[str, float]) -> Part:
    """Parts ``ks`` of ``suite``'s test files (`test_files`) partitioned by ``times`` (`file_times`'s); of its tests by id when it
    declares `parts` (`id_part_of`)."""
    if any(k > m for k in ks) or len(set(ks)) != len(ks):
        raise ValueError(f"{suite.name}: parts {','.join(map(str, ks))} of {m}: each K once, 1 <= K <= {m}")
    if suite.parts:
        return id_part_of(suite, ks, m)
    every = test_files(suite, tree, cut)
    parts = partition(every, times, m)
    cost = file_costs(every, times)
    mine = sorted(f for k in ks for f in parts[k - 1])
    total = sum(cost.values())
    return Part(tuple(sorted(ks)), m, tuple(mine), tuple(every), partition_digest(parts),
                sum(cost[f] for f in mine) / total if total > 0 else len(mine) / max(1, len(every)))


def part_reach(part: Part, mods: Modules) -> set[str] | None:
    """The test modules a run of ``part`` can depend on: its files and what each reaches (`Modules.reach`), None when one of them
    reaches by a computed name (then every test module is kept)."""
    keep = set(part.files)
    for f in part.files:
        r = mods.reach(f)
        if r is None:
            return None
        keep |= r
    return keep


def part_key(suite: Suite, part: Part, keep: set[str] | None, mods: Modules, ids: dict[str, str], own: dict[str, str], env: dict,
             args: list[str], deps: dict[str, list] | None) -> str:
    """A part's key: its suite's (`key`) with the suite's directory taken file by file, of its test modules only those ``keep``
    names (`part_reach`; all with ``keep`` None), and the part's files. So it moves with its files, what they reach and the inputs
    every part shares (conftests, helpers, fixtures, the suite's dependencies), and not with another part's files.  A part by test
    id: its suite's key and the part, so it moves with every input of the suite."""
    if part.by == "id":
        return _digest({"schema": "part-ids/v1", "suite": key(suite, ids, env, args, deps), "ks": list(part.ks), "m": part.m,
                        "by": part.digest})
    inputs = {p: i for p, i in ids.items() if p != suite.path}
    inputs.update({f: i for f, i in own.items() if keep is None or f in keep or not mods.narrowable(f)})
    blob = json.dumps({"schema": "part/v1", "suite": suite.name, "depth": depth(suite),
                       "files": sorted(_rel(suite.path, f) for f in part.files), "inputs": _rel_keys(suite.path, inputs),
                       "artifacts": _rel_keys(suite.path, artifact_ids(suite)), "resolved": deps or {}, "environment": env,
                       "pytest": args}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def part_context(suite: Suite, part: Part, tree: str, cut: list[str]) -> tuple[Modules, dict[str, str], set[str] | None]:
    """(the suite's test modules scanned, its own files' object ids as `PerTest` keeps them, ``part``'s `part_reach`); none of them
    for a part by test id, whose key is its suite's whole (`part_key`)."""
    if part.by == "id":
        return None, {}, None
    own = {f: i for f, i in own_ids(tree, suite.path).items() if (markdown(suite) or not f.endswith(".md")) and not _under(f, cut)}
    texts = {}
    for f in own:
        if f.endswith(".py"):
            try:
                texts[f] = (ROOT / f).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                texts[f] = ""
    mods = Modules(suite, texts)
    return mods, own, part_reach(part, mods)


def combine_parts(rows: list[dict]) -> list[dict]:
    """`--json` rows (each suite's or part's) with each suite's parts joined into one row for the suite: passed when its rows are
    every part of one partition exactly once and each passed (or was cached); else failed, with why (a part that failed, one
    missing or twice, parts of different partitions: machines whose timing records differ) and whether it failed for anything
    besides its parts' failed tests (`beyond_tests`). Rows of whole suites pass through."""
    out, by = [], {}
    for r in rows:
        if isinstance(r.get("part"), dict):
            by.setdefault(r["name"], []).append(r)
        else:
            out.append(r)
    for name, rs in by.items():
        ps = [r["part"] for r in rs]
        ks = sorted(k for p in ps for k in p["ks"])
        m = ps[0]["m"]
        why = []
        if len({(p["m"], p["digest"]) for p in ps}) != 1:
            why.append("its parts are of different partitions (their machines' timing records differ: pass one --timings)")
        elif ks != list(range(1, m + 1)):
            twice = sorted({k for k in ks if ks.count(k) > 1})
            gone = sorted(set(range(1, m + 1)) - set(ks))
            why.append(f"its parts aren't each of 1..{m} once (twice: {twice or 'none'}; missing: {gone or 'none'})")
        bad = [r for r in rs if r.get("status") not in ("passed", "cached")]
        beyond = bool(why) or any(r.get("status") != "failed" or r.get("beyond_tests") is not False for r in bad)
        why += [f"part {r['part']['ks']}/{m} {r.get('status')}" for r in bad]
        status = "failed" if why else "passed"
        out.append({"suite": rs[0]["suite"], "name": name, "status": status, "why": why, "beyond_tests": beyond,
                    "seconds": round(sum(r.get("seconds") or 0 for r in rs), 1),
                    "failed_tests": [t for r in rs for t in (r.get("failed_tests") or [])],
                    "parts": [{"ks": r["part"]["ks"], "status": r.get("status"), "key": r.get("key"), "seconds": r.get("seconds")}
                              for r in rs],
                    "partition": {"m": m, "digests": sorted({p["digest"] for p in ps})}})
    return out


@dataclass
class Result:
    suite: Suite
    status: str                  # passed, cached, failed
    seconds: float = 0.0
    counts: dict | None = None
    outside: dict | None = None  # file read outside the inputs (a cached module as its source) -> the test module that read it ("*": a conftest or session fixture)
    unmarked_slow: list | None = None
    log: Path | None = None
    since: dict | None = None    # for a cached pass, the run it came from
    key: str = ""
    workers: int = 1
    unguarded: list | None = None    # xdist workers that sent the guard no record
    reported: bool = True            # whether the guard wrote its report
    watched: list | None = None      # workspace metadata files the tests read
    distributions: list | None = None    # installed distributions the tests imported
    missing: list | None = None      # top-level imports that found nothing
    passed: dict | None = None       # node id -> setup and call seconds, for each test that passed
    failed_tests: list | None = None     # node ids of the tests that failed
    reads: dict | None = None        # test module (or "*") -> the suite's other test modules it opened
    reused: int = 0                  # tests left out because a kept pass answers for them (`PerTest`)
    contradicts: list | None = None  # in a fresh run: what failed that a cached pass answers for
    nondeterministic: list | None = None     # tests that both passed and failed under one key
    child_outside: dict | None = None    # test module (or "*") -> what a process its tests started read outside the inputs
    traced: set | None = None        # "F<tab>file" / "L<tab>directory" every process of the run read (None: the guard traced nothing)
    untraced: dict | None = None     # test module (or "*") -> programs its tests started that no tracer sees into
    ran_all: bool = False            # pytest itself passed: every test it ran passed
    child_reads: list | None = None  # (kind, file or why, tests): "O" a file a child read outside the inputs, "E" a child untraced
    signal: str = ""                 # the signal pytest died by ("" when it exited)
    peak_rss_gb: float = 0.0         # pytest's peak RSS, its reaped children's included
    oom: bool = False                # SIGKILL while the kernel's OOM-kill count rose
    leftover: int = 0                # processes still in the suite's group when pytest ended, killed
    timed_out: float = 0.0           # the bound (seconds) the run reached, its process group then killed (0: it ended by itself)
    lent: str = ""                   # for a suite left out under `--lend-from`, the commit whose check answers for it (`lent_by`)

    @property
    def beyond_tests(self) -> bool:
        """Whether it failed for anything besides its failed tests: a read outside its inputs (its own or a child's), an untraced
        child, an unguarded worker, a timeout, a signal, a nondeterministic test, or no guard report."""
        return bool(self.outside or self.child_outside or self.child_reads or self.unguarded or self.timed_out or self.signal
                    or self.nondeterministic or not self.reported)


#: pytest with the guard loaded by name (`-p`), which xdist repeats in each worker, from `guard/`: appended to sys.path, and
#: holding that one module only, so it shadows nothing a suite imports.
_PYTEST = "import sys, pytest; sys.path.append(sys.argv.pop(1)); sys.exit(pytest.main(sys.argv[1:]))"
#: xdist's scheduling: an idle worker takes queued tests from a busy one, which evens out suites whose tests differ in length.
DIST = ["--dist", "worksteal"]
#: `--timeouts`: a suite's run is bounded by its `timeout_s`, else this. The longest passes on vy-nebius-2 took about an hour
#: (verity-circuit-check, which declares its own); a suite that hangs holds its check slot until the run's own timeout (a test
#: blocked on a FIFO nobody writes holds it until it is killed by hand).
SUITE_TIMEOUT_S = 3600.0


def bound(s: Suite, workers: int) -> float:
    """What `--timeouts` lets ``s`` run on ``workers`` xdist workers: its `timeout_s`, else `SUITE_TIMEOUT_S`, stretched by how
    many fewer workers it got than the `timeout_workers` that bound was measured on, so a slot too small for those still lets
    the suite finish at the rate it was measured to run; never less. Still a bound on a hang, not a schedule."""
    t = s.timeout_s or SUITE_TIMEOUT_S
    return t * max(1.0, s.timeout_workers / max(1, workers))
#: what `run` arms the bound with (a test injects one that fires at once)
Timer = threading.Timer
#: each suite's pytest `--basetemp` is `b` in `<tmp>/<BASETEMP>-<suites.py's pid>m*`, which holds its `OWNER` marker beside it
#: (pytest empties the `--basetemp` it is given) and is removed when the suite ends: pytest's own keeps its last three runs, and a
#: flock suite's is ~45 GB, and a few of them left behind fill a machine's disk. Keep the path short: a test's AF_UNIX
#: socket under tmp_path has at most 107 bytes of path. The `m` after the pid: an older suites.py's sweep removes
#: `<BASETEMP>-<pid>-*` whose pid it can't see, and skips these
BASETEMP = "verity-suite"
OWNER = "owner.json"
#: a basetemp without a readable marker of this boot and pid namespace is removed once nothing in it changed for this long
UNOWNED_AGE_S = 24 * 3600


def _stat(proc: Path, pid: int | str) -> list[str]:
    """`/proc/<pid>/stat`'s fields from the third (state) on: [3] is the session, [19] the start time in clock ticks."""
    return (proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()


def _identity(proc: Path) -> tuple[str, str]:
    """This boot and this process's pid namespace: a pid means the same process only under both."""
    return (proc / "sys" / "kernel" / "random" / "boot_id").read_text().strip(), os.readlink(proc / "self" / "ns" / "pid")


def mark_basetemp(d: Path, session: int | None = None, proc: Path = Path("/proc")) -> None:
    """Write ``d``'s owner marker: this process and, once pytest is started, its session (`start_new_session`), each by pid and
    start time, so neither a reused pid nor a sweep that can't see them (another pid namespace or boot) counts them gone."""
    boot, ns = _identity(proc)
    doc = {"boot": boot, "pidns": ns, "owners": [[os.getpid(), int(_stat(proc, "self")[19])]], "sessions": []}
    if session is not None:
        with contextlib.suppress(OSError, IndexError, ValueError):
            doc["sessions"].append([session, int(_stat(proc, session)[19])])
    tmp = d / f".{OWNER}.tmp"
    tmp.write_text(json.dumps(doc))
    tmp.replace(d / OWNER)


def _newer(d: Path, cutoff: float) -> bool:
    """Whether ``d`` or anything under it changed after ``cutoff``; stops at the first that did."""
    stack = [d]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    if e.stat(follow_symlinks=False).st_mtime > cutoff:
                        return True
                    if e.is_dir(follow_symlinks=False):
                        stack.append(Path(e.path))
        except OSError:
            continue
    return False


def sweep_basetemps(tmp: Path | None = None, proc: Path = Path("/proc"), now: float | None = None) -> list[Path]:
    """Remove the basetemps no suite uses any more (its suites.py killed before it could remove them); returns them.

    One is in use while its marker shows this boot and pid namespace and an owner alive with its start time, or a process left
    in pytest's session (pytest outlives a suites.py killed by SIGKILL, and a sweep that ignored it would take running suites'
    basetemps). One without such a marker (an older suites.py's, the guard's
    `verity-suite-host-*`, another namespace's or boot's) is removed only once nothing in it changed for `UNOWNED_AGE_S`."""
    now = time.time() if now is None else now
    try:
        me = _identity(proc)
    except OSError:
        me = None
    table: dict[int, tuple[int, int]] | None = None

    def processes() -> dict[int, tuple[int, int]]:
        nonlocal table
        if table is None:
            table = {}
            for p in proc.iterdir():
                with contextlib.suppress(OSError, IndexError, ValueError):
                    if p.name.isdigit():
                        f = _stat(proc, p.name)
                        table[int(p.name)] = (int(f[19]), int(f[3]))
        return table

    def used(doc: dict) -> bool:
        ps = processes()
        return (any(ps.get(pid, (None,))[0] == start for pid, start in doc["owners"])
                or any(sid == s and st >= start for st, s in ps.values() for sid, start in doc["sessions"]))

    gone = []
    for d in (tmp or Path(tempfile.gettempdir())).glob(f"{BASETEMP}-*"):
        try:
            st = d.lstat()
        except OSError:
            continue
        if not d.is_dir() or d.is_symlink() or st.st_uid != os.getuid():
            continue
        try:
            doc = json.loads((d / OWNER).read_text())
            owned = me is not None and (doc["boot"], doc["pidns"]) == me
            if owned and used(doc):
                continue
        except (OSError, ValueError, KeyError, TypeError):
            owned = False
        if not owned and (st.st_mtime > now - UNOWNED_AGE_S or _newer(d, now - UNOWNED_AGE_S)):
            continue
        shutil.rmtree(d, ignore_errors=True)
        gone.append(d)
    return gone


def store_custody() -> None:
    """Inside a `research run` whose custody key is staged, the tests reach the evidence store through it and require it, and the
    vLLM reference regression runs against the store's references, as check's steps do (check.py's `env()`, "The evidence store"
    and "The vLLM reference regression"). `run` drops RESEARCH_*, the machine's store among them, so without this a
    test that fetches a fixture skipped as "the evidence store is not reachable" under this runner and passed under a bare pytest
    (test_lean_session.py's ZK server wire-tamper negatives among them), and the regression skipped where check runs it. Set
    here, before `environment()`, so both key the pass and a pass earned with those skips is never reused for one without."""
    run_dir, run_id = SETTINGS.RESEARCH_RUN_DIR, SETTINGS.RESEARCH_RUN_ID
    if SETTINGS.is_set(CUSTODY_ENV) or not run_dir or not run_id:
        return
    d = Path(run_dir).resolve().parent.parent / "requests" / run_id / "custody"
    if (d / "store.toml").is_file() and (d / "cred.json").is_file():
        os.environ[CUSTODY_ENV], os.environ[STORE_REQUIRED_ENV], os.environ[REGRESSION_ENV] = str(d), "1", "1"


def read_report(report: Path) -> dict | None:
    """The guard's report, or None when there is none to read: missing, empty, or cut short by a pytest that died in its
    session finish.  None fails that suite alone (not `reported`); the invocation's other suites keep their verdicts."""
    try:
        rep = json.loads(report.read_text())
    except (OSError, ValueError) as e:
        if report.exists():
            print(f"suites: {report}: no report ({type(e).__name__}: {e})", file=sys.stderr)
        return None
    return rep if isinstance(rep, dict) else None


def stripped_breaches(name: str, sites: dict[str, tuple[str, set[str]]], whole: bool) -> list[tuple[str, set[str]]]:
    """Where suite ``name``'s Pythons started with the read tracer off their PYTHONPATH (``sites``: the line that started each ->
    its command and the tests that ran it) break `STRIPPED`: a file with more such lines than its entry, and, in a run of every
    test (``whole``), one with fewer. Each with the tests to name."""
    allowed = STRIPPED.get(name, ("", {}))[1]
    by_file: dict[str, list[str]] = {}
    for site in sites:
        by_file.setdefault(site.rpartition(":")[0] if site.rpartition(":")[2].isdigit() else site, []).append(site)
    out = []
    for f in sorted(by_file.keys() | allowed.keys()):
        lo, hi = allowed[f] if isinstance(allowed.get(f), tuple) else (allowed.get(f, 0),) * 2
        found = sorted(by_file.get(f, []))
        if len(found) > hi:
            lines = "; ".join(f"{s} starts {sites[s][0]}" for s in found)
            out.append((f"{f} starts {len(found)} Pythons in the suite's environment with the read tracer "
                        f"(tools/check/guard/child) taken off their PYTHONPATH, where `STRIPPED` in tools/check/suites.py lets "
                        f"{name} have {hi}: {lines}. Keep the tracer on the PYTHONPATH the test was given, or give the test a "
                        "stand-in for it", {w for s in found for w in sites[s][1]}))
        elif whole and len(found) < lo:
            out.append((f"{f} starts {len(found)} Pythons with the read tracer taken off their PYTHONPATH, fewer than the "
                        f"{lo} `STRIPPED` in tools/check/suites.py lists for {name}: "
                        + ("delete its entry" if not found else f"lower its entry to {len(found)}") + " in this change",
                        set()))
    return out


def run(suite: Suite, allowed: list[str], args: list[str], logs: Path, workers: int = 1, watch: list[str] = (),
        reuse: list[str] = (), timeout_s: float = 0.0, threads: int = 0, part: Part | None = None) -> Result:
    slug = suite.path.replace("/", "_") if suite.path != "." else LAYOUT.ROOT_SUITE
    log, report = logs / f"{slug}.log", logs / f"{slug}.json"
    report.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(RUNNER_PREFIX) and k not in RUNNER_ENV}
    for var in THREAD_VARS if threads > 0 else ():
        env.setdefault(var, str(threads))
    env.setdefault(*ONEDNN_ISA)
    env.setdefault(*MKL_ISA)
    env.update(VERITY_SUITE_ROOT=str(ROOT), VERITY_SUITE_ALLOW=json.dumps(allowed), VERITY_SUITE_DENY=json.dumps(dropped(suite, allowed)),
               VERITY_SUITE_REPORT=str(report),
               VERITY_SUITE_WATCH=json.dumps(list(watch)), VERITY_SUITE_MARKDOWN="1" if markdown(suite) else "0",
               VERITY_SUITE_PROGRAMS=json.dumps(list(suite.artifacts)))
    env.pop("VERITY_SUITE_REUSE", None)
    env.pop("VERITY_SUITE_MODULE", None)
    env.pop(PART_ENV, None)
    (logs / f"{slug}.part.json").unlink(missing_ok=True)
    if part is not None:
        base = "" if suite.path == "." else suite.path + "/"
        which = ({"by": "id"} if part.by == "id" else
                 {"mine": [f.removeprefix(base) for f in part.files], "every": [f.removeprefix(base) for f in part.every]})
        (logs / f"{slug}.part.json").write_text(json.dumps({"dir": str(ROOT / suite.path), "ks": list(part.ks), "m": part.m, **which}))
        env[PART_ENV] = str(logs / f"{slug}.part.json")
    (logs / f"{slug}.reuse.json").unlink(missing_ok=True)
    reads_log = logs / f"{slug}.reads"
    reads_log.unlink(missing_ok=True)
    env.update(VERITY_SUITE_READS=str(reads_log), VERITY_SUITE_DIR=str(ROOT / suite.path), PYTHONPATH=tests_pythonpath())
    if reuse:
        (logs / f"{slug}.reuse.json").write_text(json.dumps(sorted(reuse)))
        env["VERITY_SUITE_REUSE"] = str(logs / f"{slug}.reuse.json")
    env.pop("VERITY_SUITE_HEAVY", None)
    (logs / f"{slug}.heavy.json").unlink(missing_ok=True)
    if workers > 1 and (first := longest(suite, HEAVY_CANDIDATES)):
        (logs / f"{slug}.heavy.json").write_text(json.dumps(first))
        env["VERITY_SUITE_HEAVY"] = str(logs / f"{slug}.heavy.json")
    spread = ["-n", str(workers), *DIST] if workers > 1 else []
    own = not any(a == "--basetemp" or a.startswith("--basetemp=") for a in args)
    basetemp = Path(tempfile.mkdtemp(prefix=f"{BASETEMP}-{os.getpid()}m")) if own else None
    if basetemp:
        with contextlib.suppress(OSError, IndexError, ValueError):
            mark_basetemp(basetemp)
    start, ooms = time.monotonic(), oom_kills()
    with log.open("w") as out:
        p = subprocess.Popen([sys.executable, "-P", "-c", _PYTEST, str(GUARD), "-p", "verity_suite_guard", "-p", "no:cacheprovider",
                              *(f"--ignore={ROOT / q}" for q in suite.inner), *spread, *([f"--basetemp={basetemp / 'b'}"] if basetemp else []), *args], cwd=ROOT / suite.path,
                             env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        if basetemp:
            with contextlib.suppress(OSError, IndexError, ValueError):
                mark_basetemp(basetemp, session=p.pid)
        with _GROUPS_LOCK:
            _GROUPS.add(p.pid)
        expired = threading.Event()

        def expire() -> None:
            expired.set()
            kill_group(p.pid)

        bound = Timer(timeout_s, expire) if timeout_s > 0 else None
        if bound:
            bound.daemon = True
            bound.start()
        try:
            status, usage = _wait4(p.pid)
        finally:
            if bound:
                bound.cancel()
            with _GROUPS_LOCK:
                _GROUPS.discard(p.pid)
            leftover = kill_group(p.pid)
            if basetemp:
                shutil.rmtree(basetemp, ignore_errors=True)
    rc = p.returncode = os.waitstatus_to_exitcode(status)
    seconds = time.monotonic() - start
    sig = signal.Signals(-rc).name if rc < 0 else ""
    timed_out = timeout_s if expired.is_set() else 0.0
    oom = sig == "SIGKILL" and not timed_out and ooms is not None and (oom_kills() or 0) > ooms
    rep = read_report(report) or {}
    # 5: nothing left to run: every test's pass reused, a part by file with no files, a part by test id that holds none of the
    # tests the suite collected (`part_out`: none when it collected none, which fails as the whole suite would), or a part or a
    # suite whose every test a selection (`--quick`'s `-m "not slow"`) leaves out (`deselected`: a suite that collects none fails)
    empty = part is not None and ((not part.files) if part.by != "id" else (rep.get("part_out") or 0) > 0)
    left_out = ("-m" in args or "-k" in args) and (part is not None or (rep.get("deselected") or 0) > 0)
    ran_all = rc == 0 or (rc == 5 and (bool(reuse) or empty or left_out))
    reported = bool(rep)
    reads, child_outside, by = {m: set(fs) for m, fs in (rep.get("reads") or {}).items()}, {}, {}
    stripped: dict[str, tuple[str, set[str]]] = {}
    traced = set(rep["traced"]) if isinstance(rep.get("traced"), list) else None
    untraced = {m: set(v) for m, v in (rep.get("untraced") or {}).items()}
    base = "" if suite.path == "." else suite.path + "/"
    for line in reads_log.read_text().splitlines() if reads_log.exists() else ():
        kind, module, rel, test = (line.split("\t", 3) + ["", "", ""])[:4]
        if kind == "R":
            reads.setdefault(module, set()).add(rel)
        elif kind in ("O", "E"):
            child_outside.setdefault(module, []).append(rel)
            who = test or ("a session fixture or conftest" if module == "*" else f"{module.removeprefix(base)} (on import)")
            by.setdefault((kind, rel), set()).add(who)
        elif kind in ("F", "L") and traced is not None:
            traced.add(f"{kind}\t{rel}")
        elif kind == "X":
            untraced.setdefault(module, set()).add(rel)
        elif kind == "S":
            site, _, cmd = rel.partition(" ")
            stripped.setdefault(site, (cmd, set()))[1].add(test or module.removeprefix(base))
    whole = ran_all and not reuse and part is None and not args
    for why, whos in stripped_breaches(suite.name, stripped, whole):
        child_outside.setdefault("*", []).append(why)
        by.setdefault(("E", why), set()).update(whos)
    rep["reads"] = {m: sorted(fs) for m, fs in sorted(reads.items())}
    out = rep.get("outside") or {}
    rep["outside"] = dict.fromkeys(out, "*") if isinstance(out, list) else out      # a report written before the attribution
    # a child's read outside the inputs is the test's own: no key covers it, so nothing vouches for a pass
    passed = ran_all and reported and not rep["outside"] and not rep["unguarded"] and not child_outside and not timed_out
    return Result(suite, "passed" if passed else "failed", seconds, rep.get("counts"), rep.get("outside"),
                  rep.get("unmarked_slow"), log, workers=workers, unguarded=rep.get("unguarded"), reported=reported,
                  watched=rep.get("watched"), distributions=rep.get("distributions"), missing=rep.get("missing"),
                  passed=rep.get("passed"), failed_tests=rep.get("failed"), reads=rep.get("reads"), reused=len(reuse),
                  child_outside={m: sorted(set(fs)) for m, fs in child_outside.items()}, traced=traced,
                  untraced={m: sorted(v) for m, v in untraced.items()}, ran_all=ran_all,
                  child_reads=[(k, rel, sorted(w)) for (k, rel), w in sorted(by.items())], signal=sig,
                  peak_rss_gb=usage.ru_maxrss / 2**20, oom=oom, leftover=leftover, timed_out=timed_out)


#: the process groups of the suites running now: a ^C reaches suites.py's group only, so `main` passes it on to these
_GROUPS: set[int] = set()
_GROUPS_LOCK = threading.Lock()


def _wait4(pid: int):
    while True:
        try:
            _, status, usage = os.wait4(pid, 0)
            return status, usage
        except InterruptedError:
            continue


def oom_kills() -> int | None:
    """The kernel's count of OOM kills since boot (`/proc/vmstat`), or None where it isn't there."""
    try:
        for line in Path("/proc/vmstat").read_text().splitlines():
            if line.startswith("oom_kill "):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def kill_group(pgid: int, sig: int = signal.SIGKILL) -> int:
    """Signal what is left in a suite's process group; how many processes that was (0 where /proc can't say)."""
    n = 0
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if int((d / "stat").read_text().rsplit(")", 1)[1].split()[2]) == pgid:
                n += 1
        except (OSError, ValueError, IndexError):
            pass
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass
    return n


def memory_gb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError):
        return None


class Slots:
    """`--jobs` test processes, handed out in the order the suites were planned: a suite waits for its turn, then for as many
    free slots as it runs processes."""

    def __init__(self, n: int):
        self.free, self.turn, self.cond = n, 0, threading.Condition()

    @contextmanager
    def take(self, turn: int, n: int):
        with self.cond:
            self.cond.wait_for(lambda: self.turn == turn and self.free >= n)
            self.free -= n
            self.turn += 1
            self.cond.notify_all()
        try:
            yield
        finally:
            with self.cond:
                self.free += n
                self.cond.notify_all()


#: the memory a check slot gives the run it holds (`tools/check/slot.py`'s SLOT_MEM_ENV)
SLOT_MEM_ENV = "CHECK_SLOT_MEM_GB"
#: after a stop's SIGINT, how long a suite's process group has to end before it is killed
STOP_GRACE_S = 30.0


#: the memory `research run --mem-gb` reserved for the run (remote.py), which on a CPU node is no cgroup limit
RUN_MEM_ENV = "RESEARCH_RUN_MEM_GB"


def slot_mem_gb() -> float | None:
    """The memory this run may use: its check slot's, else its `research run --mem-gb` reservation's, else its cgroup's limit: a
    suite sized to the whole node outgrows a slot or a reservation that nothing else bounds."""
    for env in (SLOT_MEM_ENV, RUN_MEM_ENV):
        v = SETTINGS.get(env) or ""
        if v.replace(".", "", 1).isdigit():
            return float(v)
    return cgroup_mem_gb()


def cgroup_mem_gb(root: Path = Path("/")) -> float | None:
    """The tightest cgroup v2 `memory.max` over this process, in GiB, or None when none is set: a job outside a check slot
    (the cluster queue's scope) sizes itself to it."""
    try:
        rel = next(line[3:].strip() for line in (root / "proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
    except (OSError, StopIteration):
        return None
    top, limits = root / "sys/fs/cgroup", []
    d = top / rel.strip("/")
    for c in (d, *d.parents):
        if not c.is_relative_to(top):
            break
        with contextlib.suppress(OSError):
            if (m := (c / "memory.max").read_text().strip()).isdigit():
                limits.append(int(m))
    return min(limits) / 2**30 if limits else None


def wide_workers(s: Suite, n: int, mem_gb: float | None) -> int:
    """A parallel suite's xdist workers on a lane of ``n`` processes: fewer where ``mem_gb`` holds fewer (`workers_gb`), at its
    `worker_gb`, else at `TEST_PROCESS_GB` (a suite's undeclared workers can reach several GB each)."""
    if mem_gb is None:
        return n
    return max(1, min(n, fitting(s, mem_gb)))


def worker_gb(s: Suite) -> float:
    return s.worker_gb if s.worker_gb > 0 else TEST_PROCESS_GB


def more_gb(s: Suite) -> float:
    return s.typical_worker_gb if s.typical_worker_gb > 0 else worker_gb(s)


def workers_gb(s: Suite, n: int) -> float:
    return 0.0 if n < 1 else worker_gb(s) + (n - 1) * more_gb(s)


def fitting(s: Suite, gb: float) -> int:
    return 0 if gb < worker_gb(s) else 1 + int((gb - worker_gb(s)) // more_gb(s))


def wide_gb(mem_gb: float | None, serial: int) -> float | None:
    """The GB the parallel suites share: ``mem_gb`` less `TEST_PROCESS_GB` for each of the ``serial`` processes that run the
    one-process suites beside them. Parallel suites that overlap sample their workers' GB from it in turn, so two side by side can't
    each size to the whole (circuit_check's 53 workers and flock's 30, each sized to all of --mem-gb, reached 800 GB
    together)."""
    return None if mem_gb is None else max(0.0, mem_gb - serial * TEST_PROCESS_GB)


@dataclass
class Lane:
    """Parallel suites run one at a time, each on as many xdist workers as ``procs`` processes and ``gb`` hold (`wide_workers`)."""
    suites: list[Suite]
    procs: int
    gb: float | None


def held_workers(s: Suite, procs: int, gb: float | None) -> int:
    """The xdist workers a suite's `[tool.verity.tests] workers` holds it to at least on ``procs`` processes and ``gb``: as many
    as it declares, up to half the processes and half of ``gb`` at its `worker_gb`, so the suites beside it keep the rest (0:
    none declared)."""
    if not s.workers:
        return 0
    return min(s.workers, procs // 2, *([] if gb is None else [fitting(s, gb / 2)]))


def wide_lanes(wide: list[Suite], seconds: list[float | None], procs: int, gb: float | None, own: bool | None = None,
               longest: list[float | None] | None = None) -> list[Lane]:
    """The parallel suites' lanes on ``procs`` processes and ``gb`` (``seconds``: what each one's run has to do, `todo_seconds`,
    None when that isn't known), split by their seconds (`shared_lanes`, a lane each with ``own``, the longest beside the rest
    without); but a suite that declares `workers` and would get fewer there (it reuses most of its passes, or a longer suite
    took the larger share) has a lane of its own with what it holds to (`held_workers`), and the others split the rest: a suite
    whose workers' count bounds its run (circuit_check's, whose catalog each worker builds before any test runs) isn't left a
    few by a short last run. Unless ``own`` is given, of the two splits the one whose lanes end first, each suite taking its
    seconds over its workers (`wide_workers`) or its ``longest`` test's, whichever is more, and a lane each on a tie: a lane
    of its own holds its processes and GB until the line ends, idle once a short suite has passed, where one at a time leaves
    them to the next, and the held lane each split leaves differs."""
    if own is None:
        of = {id(s): (t or 0.0, m or 0.0) for s, t, m in zip(wide, seconds, longest or [None] * len(wide))}

        def end(lanes: list[Lane]) -> float:
            return max(sum(max(of[id(s)][1], of[id(s)][0] / wide_workers(s, x.procs, x.gb)) for s in x.suites) for x in lanes)

        return min((wide_lanes(wide, seconds, procs, gb, o) for o in (True, False)), key=end)
    lanes = shared_lanes(wide, seconds, procs, gb, own)
    for i, s in enumerate(wide):
        n = held_workers(s, procs, gb)
        [lane] = [x for x in lanes if s in x.suites]
        if len(wide) > 1 and n > wide_workers(s, lane.procs, lane.gb):
            g = None if gb is None else workers_gb(s, n)
            return [Lane([s], n, g), *wide_lanes(wide[:i] + wide[i + 1:], seconds[:i] + seconds[i + 1:], procs - n,
                                                 None if gb is None else gb - g, own)]
    return lanes


def shared_lanes(wide: list[Suite], seconds: list[float | None], procs: int, gb: float | None, own: bool = True) -> list[Lane]:
    """The parallel suites' lanes on ``procs`` processes and ``gb`` (``seconds``: what each one's run has to do, `todo_seconds`,
    None when that isn't known). With ``own``, each in a lane of its own on one worker, then each further process, with what
    it books of ``gb`` (`more_gb`), to the suite with the most seconds a worker whose next worker still fits, so that they end
    about together on whole workers whichever of the two bounds them; without, the longest in a lane of its own beside the rest one
    at a time, the two sharing both in proportion to their seconds. One lane for fewer than two suites or processes, too few
    processes or too little ``gb`` for one worker in each lane at its `worker_gb`, or any suite whose seconds aren't known:
    counted at nothing, it would run on what the others leave, one worker for a suite that may need an hour of them, while
    each suite of one lane gets all of its processes in turn."""
    if len(wide) < 2 or procs < 2 or not all(seconds):
        return [Lane(wide, procs, gb)]
    if not own:
        i = max(range(len(wide)), key=lambda j: seconds[j])
        big, rest = wide[i], wide[:i] + wide[i + 1:]
        f = seconds[i] / sum(seconds)
        p = min(procs - 1, max(1, round(f * procs)))
        g = None if gb is None else f * gb
        if g is not None and (g < worker_gb(big) or gb - g < max(map(worker_gb, rest))):
            return [Lane(wide, procs, gb)]
        return [Lane([big], p, g), Lane(rest, procs - p, None if gb is None else gb - g)]
    if procs < len(wide) or (gb is not None and gb < sum(map(worker_gb, wide))):
        return [Lane(wide, procs, gb)]
    n = [1] * len(wide)
    left = None if gb is None else gb - sum(map(worker_gb, wide))
    for _ in range(procs - len(wide)):
        fits = [j for j, s in enumerate(wide) if left is None or more_gb(s) <= left]
        if not fits:
            break
        j = max(fits, key=lambda j: seconds[j] / n[j])
        n[j] += 1
        left = None if left is None else left - more_gb(wide[j])
    return [Lane([s], k, None if gb is None else workers_gb(s, k)) for s, k in zip(wide, n)]


def serial_slots(seconds: list[float | None], parallel: int, jobs: int, mem_gb: float | None = None) -> int:
    """How many of the ``jobs`` slots the suites that run in one process share (``seconds``: each one's last duration, None when
    none is recorded), the rest going to the ``parallel`` suites' lanes (`wide_lanes`). The fewest that let
    the one-process suites, longest first, finish about when their longest does, plus a slot for each with no recorded duration
    up to a quarter of the jobs (a fresh test cache, as the lander's `--fresh` runs have, times none): the parallel suites keep
    every slot the others couldn't use.  With ``mem_gb``, no more than it holds at `TEST_PROCESS_GB` each (a job sized
    to its CPUs alone can run more test processes than its scope holds, and the OOM killer takes the whole scope)."""
    if not parallel:
        r = jobs
    elif not seconds:
        return 0
    else:
        timed = [s for s in seconds if s is not None]
        need = (-(-sum(timed) // max(timed)) if timed and max(timed) > 0 else len(timed)) + min(len(seconds) - len(timed), jobs // 4)
        r = max(1, min(int(need), jobs - 1))
    # Beside parallel suites, at most half of mem_gb: this reservation lasts the whole run, while a parallel suite's workers are
    # fixed when it starts, before these finish (all of 150 GB left a worker_gb = 16 suite one worker).
    return r if mem_gb is None else max(1, min(r, int((mem_gb / 2 if parallel else mem_gb) // TEST_PROCESS_GB)))


def select(suites: list[Suite], names: list[str]) -> list[Suite]:
    if not names:
        return suites
    chosen = []
    for n in names:
        exact = [s for s in suites if n in LAYOUT.names(s.path, s.name)]
        hits = exact or [s for s in suites if n in s.name or n in s.path]
        if len(hits) != 1:
            sys.exit(f"suites: {n!r} matches {len(hits)} suites: {', '.join(s.name for s in hits) or 'none'} (see --list)")
        chosen += hits
    return list(dict.fromkeys(chosen))


def _since(d: dict | None) -> str:
    """The commit and time a kept pass records, or `?` for what it lacks."""
    d = d or {}
    return f"{(d.get('commit') or '?')[:10]} {d.get('when') or '?'}" + (f" in run {d['run']}" if d.get("run") else "")


def _count(r: Result) -> str:
    c = r.counts or {}
    c = {**c, "reused": r.reused}
    return ", ".join(f"{c[k]} {k}" for k in ("passed", "reused", "failed", "error", "skipped") if c.get(k)) or "no tests"


def failing_path(out: Path) -> Path:
    """Beside `--json`'s ``out``: the suites failed so far, rewritten as each one fails, so a check that keeps going is known to
    have failed while it runs (the verified queue reads it through `research status --also`)."""
    return out.with_name(f"{out.stem}.failed.json")


def failing(out: Path, results: list[Result]) -> None:
    doc = [{"name": r.suite.name, "suite": r.suite.path, "failed_tests": r.failed_tests or [], "beyond_tests": r.beyond_tests,
            "outside": r.outside or {}, "child_outside": r.child_outside or {},
            "log": r.log.name if r.log else None} for r in results if r.status == "failed"]
    tmp = failing_path(out).with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(failing_path(out))


_stopping = False


def _first_sigterm_stops(signum: int, frame: object) -> None:
    """The first SIGTERM raises KeyboardInterrupt; a later one is dropped, since `uv run` forwards the SIGTERM the group got and the
    second one would interrupt the stop the first started."""
    global _stopping
    if not _stopping:
        _stopping = True
        raise KeyboardInterrupt


def scratch_tmp(environ: dict[str, str] | None = None) -> str | None:
    """Why ``TMPDIR`` may not hold the tests' temporary files, else None: it lies in the shared scratch beside the runs root of
    this `research run` (`clone.py`'s `<runs root>/../scratch`), a directory other users can change, which the custody tests
    refuse, and whose deep paths put a Unix socket's path past its 107 bytes."""
    tmp, run_dir = SETTINGS.get("TMPDIR", environ), SETTINGS.get("RESEARCH_RUN_DIR", environ)
    if not tmp or not run_dir:
        return None
    scratch = Path(run_dir).resolve().parent.parent / "scratch"
    if not Path(tmp).resolve().is_relative_to(scratch):
        return None
    return (f"TMPDIR={tmp} is inside {scratch}, the runs' shared scratch, where tests that refuse a directory another user can "
            f"change, or bind a Unix socket under it, fail: unset TMPDIR, or point it at a directory outside {scratch}")


def main(argv: list[str] | None = None) -> int:
    # a manual stop (`research cancel`) sends SIGTERM to the run's process group, which the suites' own groups aren't in: as
    # SIGINT, it stops them and removes their `--basetemp`s (a cancelled check's can hold tens of GB)
    signal.signal(signal.SIGTERM, _first_sigterm_stops)
    script, argv = argv is None, sys.argv[1:] if argv is None else argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(prog="suites", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suites", nargs="*", help="suites to run (default: all)")
    ap.add_argument("--quick", action="store_true", help="deselect the tests marked slow, but with --changed those of the test "
                    "modules the change reaches (`taken_whole`)")
    ap.add_argument("--changed", metavar="REV", help="of those, only the suites the change from REV to the tree touches (`touched`), "
                    "under --quick unless --slow")
    ap.add_argument("--slow", action="store_true", help="with --changed, keep the tests marked slow (a run without --changed keeps "
                    "them anyway)")
    ap.add_argument("--fresh", action="store_true", help="run even where a pass is cached")
    ap.add_argument("--lend-from", metavar="COMMIT", help="leave out each suite with no pass here whose key in COMMIT's tree is "
                    "its key here (`lent_by`), reported as `lent`: the check of COMMIT answers for it. Only for a check whose "
                    "verdict counts once COMMIT's own has (the verified queue's check of a candidate built on the candidate "
                    "COMMIT, which lands after it and is dropped with it)")
    ap.add_argument("--allowances", metavar="COMMIT", help="run each test that an unexpired `suite NAME::TEST` allowance of "
                    "tools/check/policy.toml at COMMIT names as a non-strict expected failure (`allowed_red`; check passes its "
                    "base, where the verified queue reads the allowances), so its suite passes, and keeps a pass, while the "
                    "allowance stands; the tests it names are among the suite's pytest arguments, so a lapsed allowance is "
                    "another key, which runs the test again and fails on it")
    ap.add_argument("--synced", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--timeouts", action="store_true",
                    help=f"kill a suite's process group once it has run its [tool.verity.tests] timeout_s (default {SUITE_TIMEOUT_S:.0f}) "
                         "and fail it as timed out (`check` passes this)")
    ap.add_argument("--list", action="store_true", help="list the suites, their inputs, and whether a pass is cached")
    ap.add_argument("--skip", action="append", default=[], metavar="SUITE", help="leave this suite out (repeatable)")
    ap.add_argument("--jobs", "-j", type=int, default=None,
                    help="test processes at once, a parallel suite's xdist workers included (default: the CPUs this process may use, "
                         f"at most one per {TEST_PROCESS_GB} GB of available memory); 1 only with --why-serial")
    ap.add_argument("--why-serial", metavar="TEXT", help="why this run takes --jobs 1, kept in its log")
    ap.add_argument("--mem-gb", type=float, default=slot_mem_gb(), metavar="GB",
                    help=f"the memory the tests may use: a parallel suite runs at most GB / worker_gb workers ({TEST_PROCESS_GB} GB "
                         f"undeclared; default: the check slot's ${SLOT_MEM_ENV}, so a quick tier in a slot stays inside it)")
    ap.add_argument("--logs", type=Path, help="write each suite's log and report here (default: under the cache)")
    ap.add_argument("--json", type=Path, help="write the outcome of every selected suite here")
    ap.add_argument("--run", metavar="RUN", help="the recorded run this is (check passes its own): kept with each pass, so a reuse of it "
                    "on any machine names the run that earned it")
    ap.add_argument("--per-test-min-s", type=float, default=None, metavar="S",
                    help=f"keep per-test passes only of tests whose call took at least S seconds (default ${MIN_S_ENV}, else 0)")
    ap.add_argument("--no-per-test", action="store_true", help="neither reuse nor keep per-test passes")
    ap.add_argument("--explain", metavar="SUITE", help="say why SUITE would run: its key against the nearest pass kept here, and its "
                    "per-test reuse; runs nothing")
    ap.add_argument("--lean-built", action="store_true", help=f"the Lean verifier is built and `lake` is on the PATH (check's "
                    f"lean-suites step): don't run `lake build` before {', '.join(AFTER_LEAN)}")
    ap.add_argument("--files", metavar="K/M", help="run part K (or parts K1,K2,...) of each named suite's test files in M parts, "
                    "packed longest first by their recorded seconds (`partition`), or of its tests by id where it declares "
                    "[tool.verity.tests] parts = M; every part runs the suite whole; a suite named NAME:K/M takes its own")
    ap.add_argument("--timings", type=Path, metavar="FILE", help="the timing record --files partitions by: JSON {suite name: {test "
                    "file: seconds}} (default: this machine's per-test record, `file_times`)")
    a = ap.parse_args(argv)
    specs: dict[str, tuple[tuple[int, ...], int, str | None]] = {}
    if a.files and not re.fullmatch(r"[1-9]\d*(?:,[1-9]\d*)*/[1-9]\d*", a.files):
        ap.error(f"--files {a.files}: K/M or K1,K2,.../M")
    for i, n in enumerate(a.suites):
        if (m := PART_SPEC.fullmatch(n if ":" in n or not a.files else f"{n}:{a.files}")) is not None:
            a.suites[i] = m["name"]
            ks, was = tuple(int(k) for k in m["ks"].split(",")), specs.get(m["name"])
            if was is not None and (was[1], was[2]) != (int(m["m"]), m["digest"]):
                ap.error(f"{n}: another part of {m['name']} is of {was[1]} parts")
            specs[m["name"]] = ((*was[0], *ks) if was else ks, int(m["m"]), m["digest"])
    if a.files and not a.suites:
        ap.error("--files splits the suites it names: name one")
    if a.lend_from and (a.fresh or a.quick or a.changed):
        ap.error("--lend-from takes none of --fresh, --quick and --changed: it leaves out what a whole check of COMMIT runs under "
                 "the same key, and reuses its verdict")
    if a.allowances and (a.quick or a.changed):
        ap.error("--allowances takes neither --quick nor --changed: it is for a check's whole run of each suite")
    if a.slow and a.quick:
        ap.error("--slow keeps the tests marked slow and --quick leaves them out: drop one")
    if a.slow and not a.changed:
        ap.error("--slow is for --changed: a run without --changed keeps the tests marked slow already, so drop --slow")
    implied = bool(a.changed and not a.slow and not a.quick)
    a.quick = a.quick or implied
    if a.jobs == 1 and not a.why_serial:
        ap.error("--jobs 1 runs every test serially, often for hours: give its reason with --why-serial TEXT, or omit --jobs, whose "
                 f"default runs as many test processes as the CPUs and memory allow (here {default_jobs()})")
    a.jobs = default_jobs() if a.jobs is None else a.jobs
    sys.stdout.reconfigure(line_buffering=True)
    if why := SETTINGS.refusals(of_record=False):
        print("\n".join(f"suites: {w}" for w in why), file=sys.stderr)
        return 2
    if not (a.list or a.explain) and (why := scratch_tmp()):
        print(f"suites: {why}", file=sys.stderr)
        return 2
    if not in_git():
        print(f"suites: {ROOT} is not a git checkout, and suites are keyed from git's view of the tree: run them in a checkout "
              f"(`research run --on` ships one; a tree the archive stream or an older launcher shipped isn't)", file=sys.stderr)
        return 2
    store_custody()

    pkgs, suites = members(), discover()
    probing = dict(os.environ, PYTHONPATH=tests_pythonpath())
    if not (a.list or a.explain) and (away := foreign(pkgs, probing)):
        if script and not a.synced and fresh(probing):
            resync(sys.argv)
        print(f"suites: {sys.executable} would run this tree's tests against another checkout's code ({away}); run them with "
              f"{ROOT}'s own environment: `{' '.join(SYNC)} && uv run tools/check/suites.py` there", file=sys.stderr)
        return 2
    if a.fresh:
        os.environ.update(UNCACHED_ENV)
    skipped = select(suites, a.skip) if a.skip else []
    chosen = [s for s in select(suites, [a.explain] if a.explain else a.suites) if s not in skipped]
    args = (QUICK if a.quick else []) + extra
    tree, base = worktree(), None
    if a.changed:
        try:
            rev = changed_base(a.changed)
        except Unresolved as e:
            print(f"suites: {e}", file=sys.stderr)
            return 2
        base = merge_base(rev)
        chosen = touched(chosen, pkgs, base, tree, locked())
        since = f"{a.changed[:12]}" + (f" (its merge-base with HEAD, {base[:12]})" if base != rev else "")
        print(f"suites: the change from {since} touches {len(chosen)}: {', '.join(s.name for s in chosen) or 'none'}")
        if implied:
            print("suites: --changed runs the quick tier (the tests marked slow only in the test modules the change reaches); "
                  "--slow keeps them all")
    if a.jobs == 1 and a.why_serial:
        print(f"suites: --jobs 1: {a.why_serial}")
    build_lean = (not (a.list or a.explain or a.lean_built) and any(s.name in AFTER_LEAN for s in chosen)
                  and (flock_lean() / "lakefile.toml").exists())
    if build_lean:
        lean_on_path()
    cargo_on_path()
    env = environment()
    inputs = {s: inputs_of(s, pkgs) for s in chosen}
    cuts = {s: dropped(s, inputs[s]) for s in chosen}
    whole = taken_whole(chosen, base, tree, cuts) if base and a.quick else {}
    for s, ms in whole.items():
        print(f"suites: {s.name}: {len(ms)} test modules the change reaches run whole, slow tests included: "
              + ", ".join(ms[:6]) + (f" and {len(ms) - 6} more" if len(ms) > 6 else ""))
    args_of = {s: whole_args(s, whole[s], extra) if s in whole else args for s in chosen}
    if a.allowances:
        red, why = allowed_red(a.allowances, time.time())
        if why:
            print(f"suites: --allowances {a.allowances}: {why}, so no test runs as an expected failure")
        for s in chosen:
            if tests := red.get(s.name):
                args_of[s] = [*args_of[s], *(f"{ALLOWED_OPT}={t}" for t in tests)]
                print(f"suites: {s.name}: {len(tests)} tests an unexpired allowance at {a.allowances[:12]} names run as expected "
                      f"failures: {', '.join(tests)}")
    fixtures = fetched_fixtures(tree, {p for ps in inputs.values() for p in ps})
    logs = a.logs or CACHE / "logs" / f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    logs.mkdir(parents=True, exist_ok=True)
    if not (a.list or a.explain):
        sweep_basetemps()
    # the repository's own suite keys on the whole tree but reads tracked files only, so it alone never makes a fetch
    needed = {p: art for p, art in fixtures.items() if any(covered(p, [x for x in ps if x != "."], cuts[s]) for s, ps in inputs.items())}
    fetch_log = logs / f"fetch-fixtures-{os.getpid()}.log"            # check's pytest and lean-suites steps share `logs`
    unfetched = set() if a.list or a.explain else fetch_fixtures(needed, fetch_log)
    parts: dict[Suite, Part] = {}
    reach: dict[Suite, set[str] | None] = {}
    timings = json.loads(a.timings.read_text()) if a.timings else {}
    split = {select(suites, [n])[0]: v for n, v in specs.items()}
    for s in chosen:
        if spec := split.get(s):
            ks, m, want = spec
            try:
                parts[s] = part_of(s, ks, m, tree, cuts[s], {} if s.parts else timings[s.name] if s.name in timings else file_times(s))
            except ValueError as e:
                print(f"suites: {e}", file=sys.stderr)
                return 2
            if want and not parts[s].digest.startswith(want):
                print(f"suites: {s.name}:{parts[s].spec}: this machine's partition is {parts[s].digest[:12]}, not the {want} its "
                      f"caller named: their timing records differ, so its files would be others; pass the caller's --timings",
                      file=sys.stderr)
                return 2
            if parts[s].ks == tuple(range(1, m + 1)):       # every part is the suite: run whole, its pass answers for each part
                del parts[s]
    plan, ids_of = [], {}
    meta, lock, provided = metadata() + list(STORE_READS), locked(), set(importlib.metadata.packages_distributions())
    for s in chosen:
        paths = inputs[s]
        ids = input_ids(tree, sorted(set(paths) | set(RUNNER)), markdown(s), cuts[s])
        ids.update({f"fixture:{p}": art for p, art in fixtures.items() if covered(p, paths, cuts[s])})
        deps = resolved(roots(s, pkgs), lock, s.path)
        keys = [key(s, ids, env, args_of[s], deps)] + ([key(s, ids, env, extra, deps)] if a.quick else [])   # a full pass also covers --quick
        if s in parts:                     # its own pass, then (a pass of the whole suite answers for each of its parts) the suite's
            mods, own, reach[s] = part_context(s, parts[s], tree, cuts[s])
            keys = [part_key(s, parts[s], reach[s], mods, ids, own, env, x, deps) for x in [args_of[s]] + ([extra] if a.quick else [])] + keys
        hit = next((c for c in map(cached, keys) if c and holds(c, tree, lock, provided)), None)
        plan.append((s, paths, keys, hit, deps))
        ids_of[s] = ids

    if a.explain:
        [(s, _paths, keys, hit, deps)] = plan
        ids = ids_of[s]
        now = components(s, ids, env, args_of[s], deps)
        per = None if a.no_per_test else PerTest(s, ids, env, [args_of[s]] + ([extra] if a.quick else []), deps, tree,
                                                 own_sets(whole.get(s), args, extra))
        print("\n".join(explain(s, now, keys, hit, per, tree, lock, provided)))
        return 0

    if a.list:
        for s, paths, keys, hit, _deps in plan:
            state = f"cached from {_since(hit)}" if hit else "not cached"
            print(f"{s.name:28} {s.path:28} {state}\n    inputs: {', '.join(paths)}"
                  + (f"\n    nested suites left out: {', '.join(cuts[s])}" if cuts[s] else ""))
            if s in parts and parts[s].by == "id":
                print(f"    part {parts[s].spec} by test id: the tests whose node id hashes to {parts[s].spec.partition('/')[0]}, "
                      f"every test file collected")
            elif s in parts:
                p = parts[s]
                print(f"    part {p.spec} of partition {p.digest[:12]}: {len(p.files)} of its {len(p.every)} test files, "
                      f"{p.share:.1%} of its recorded seconds:\n      " + "\n      ".join(p.files))
        return 0

    head = _git("rev-parse", "HEAD").strip()
    dirty = bool(_git("status", "--porcelain").strip())
    results: list[Result] = [Result(s, "cached", since=hit, key=hit["key"]) for s, _, _, hit, _ in plan if hit and not a.fresh]
    blocked = [s for s, paths, _, hit, _ in plan
               if (a.fresh or not hit) and any(covered(p, [x for x in paths if x != "."], cuts[s]) for p in unfetched)]
    for s in blocked:
        print(f"failed  {s.name:28} its fixtures could not be fetched: "
              f"{', '.join(sorted(p for p in unfetched if covered(p, inputs[s], cuts[s])))[:300]} (log: {fetch_log})")
        results.append(Result(s, "failed", log=fetch_log))
    todo = [(s, paths, keys, deps) for s, paths, keys, hit, deps in plan if (a.fresh or not hit) and s not in blocked]
    per = {s: PerTest(s, ids_of[s], env, [args_of[s]] + ([extra] if a.quick else []), deps, tree, own_sets(whole.get(s), args, extra))
           for s, _paths, _keys, deps in todo if not a.no_per_test}
    whole = {s: w for s, pt in per.items() if not a.fresh and (w := pt.whole(lock, provided))}
    results += [Result(s, "cached", since=w, key=w["key"]) for s, w in whole.items()]
    todo = [t for t in todo if t[0] not in whole]
    per = {s: pt for s, pt in per.items() if s not in whole}
    if a.lend_from and todo:
        try:
            lent, why = lent_by(a.lend_from, tree, {s: ids_of[s] for s, *_ in todo}, inputs, cuts)
        except subprocess.CalledProcessError as e:           # a tree git can't read lends nothing: every suite runs
            lent, why = [], f"git can't read its tree ({(e.stderr or '').strip()[-200:]})"
        print(f"suites: {a.lend_from[:12]}'s check answers for {len(lent)} of the {len(todo)} suites with no pass here"
              + (f": {why}" if why else ""))
        results += [Result(s, "cached", since={"commit": a.lend_from}, key=keys[0], lent=a.lend_from)
                    for s, _paths, keys, _deps in todo if s in lent]
        todo = [t for t in todo if t[0] not in lent]
        per = {s: pt for s, pt in per.items() if s not in lent}
    if build_lean and any(s.name in AFTER_LEAN for s, *_ in todo) and (why := lean_build(logs / "lean-build.log")):
        for s, *_ in todo:
            if s.name in AFTER_LEAN:
                print(f"failed  {s.name:28} {why} (log: {logs / 'lean-build.log'})")
                results.append(Result(s, "failed", log=logs / "lean-build.log"))
        todo = [t for t in todo if t[0].name not in AFTER_LEAN]
    if (build_lean or a.lean_built) and not (a.list or a.explain) and (flock_lean() / "lakefile.toml").exists():
        unbuilt = {s: gone for s, *_ in todo if s.name in AFTER_LEAN and (gone := unbuilt_exes(s))}
        for s, gone in unbuilt.items():
            print(f"failed  {s.name:28} lean-build left {', '.join(gone)} unbuilt, which it declares under `artifacts`, so its "
                  "tests would skip: add it to the verifier's defaultTargets (its lakefile.toml)")
            results.append(Result(s, "failed", log=logs / "lean-build.log"))
        todo = [t for t in todo if t[0] not in unbuilt]
    here = kept_passes() if todo else {}
    forced = {s: forced_by(s, components(s, ids_of[s], env, args_of[s], deps), here.get(s.name, []),
                           any(map(cached, keys)), a.fresh) for s, _paths, keys, deps in todo}
    known = _durations()

    def label(s: Suite) -> str:
        return f"{s.name}:{parts[s].spec}" if s in parts else s.name

    def last(s: Suite) -> float | None:
        """Its last run's seconds, a part's as its own last run's, else as its share of its suite's."""
        if (k := known.get(label(s))) is not None:
            return k
        return None if (k := known.get(s.name)) is None else k * (parts[s].share if s in parts else 1.0)

    todo.sort(key=lambda t: -(last(t[0]) if last(t[0]) is not None else float("inf")))
    for r in results:
        if r.lent:
            print(f"lent    {label(r.suite):28} its key in {r.lent[:12]}'s tree is its key here ({r.key[:12]}): not run")
        elif r.status == "cached":
            print(f"cached  {label(r.suite):28} passed at {_since(r.since)}"
                  + (" (traced: every file its run read is as it was)" if (r.since or {}).get("traced") else ""))
    for s in skipped:
        print(f"skipped {s.name:28} (--skip)")
    jobs = max(1, a.jobs)
    spread = jobs if XDIST else 1
    if spread == 1 and jobs > 1 and any(t[0].parallel for t in todo):
        print("pytest-xdist is not installed: each parallel suite runs in one process")
    per = {s: pt for s, pt in per.items() if any(t[0] is s for t in todo)}
    reuse = {s: [] if a.fresh or not s.parallel else sorted(pt.reusable(lock, provided)) for s, pt in per.items()}
    wide = [t[0] for t in todo if t[0].parallel and spread > 1]
    one = [t[0] for t in todo if t[0] not in wide]
    work, most = ({s: todo_seconds(s, parts.get(s), per[s].keeps if s in per else None, reuse.get(s, ()), longest=m) for s in wide}
                  for m in (False, True))
    wide.sort(key=lambda s: -(work[s] if work[s] is not None else float("inf")))
    r = serial_slots([last(s) for s in one], len(wide), jobs, a.mem_gb)
    lanes = [Lane(one, r, None), *(wide_lanes(wide, [work[s] for s in wide], jobs - r, wide_gb(a.mem_gb, r),
                                              longest=[most[s] for s in wide]) if wide else [])]
    lane_of = {s: k for k, lane in enumerate(lanes) for s in lane.suites}
    procs = [Slots(lane.procs) for lane in lanes]
    memory = [Slots(int(lane.gb)) if lane.gb is not None else None for lane in lanes]
    turns = {s: lane.suites.index(s) for lane in lanes for s in lane.suites}
    beside = f", beside {len(one)} others on {r}" if one else ""
    if len(lanes) > 2:
        print("suites: " + ", ".join(f"{x.suites[0].name} on {x.procs} processes" if len(x.suites) == 1 else
                                     f"{len(x.suites)} parallel suites one at a time on {x.procs}" for x in lanes[1:]) + beside)
    elif wide and one:
        print(f"suites: {len(wide)} parallel suites one at a time on {jobs - r} processes{beside}")
    min_s = a.per_test_min_s if a.per_test_min_s is not None else float(SETTINGS.get(MIN_S_ENV) or 0)
    hit_of = {s: hit for s, _paths, _keys, hit, _deps in plan}
    stopping = threading.Event()

    def start(s: Suite, paths: list[str]) -> Result:
        lane, mem = lanes[lane_of[s]], memory[lane_of[s]]
        n = wide_workers(s, lane.procs, lane.gb) if s in wide else 1
        gb = min(int(lane.gb), math.ceil(workers_gb(s, n))) if mem else 0
        with procs[lane_of[s]].take(turns[s], n), (mem.take(turns[s], gb) if mem else nullcontext()):
            if stopping.is_set():                  # interrupted: start no suite
                return Result(s, "failed", reported=False)
            return run(s, paths + meta + list(RUNNER), args_of[s], logs, n, [m for m in meta if not covered(m, paths, cuts[s])],
                       reuse.get(s, []), bound(s, n) if a.timeouts else 0.0, threads_per_process(jobs),
                       parts.get(s))

    def finish(fut) -> None:
        s, k, paths, deps = futures[fut]
        r = fut.result()
        r.key = k
        results.append(r)
        if a.json and r.status == "failed":
            failing(a.json, results)
        known[label(s)] = r.seconds
        u = used(r, paths, deps, tree, lock)
        if s in parts and reach[s] is not None:
            # a test module of another part its tests opened (as data, by path) is as much its input as one they import
            opened = sorted({f for fs in (r.reads or {}).values() for f in fs} - reach[s])
            u["watched"] = {**u["watched"], **(object_ids(tree, opened) if opened else {})}
        if a.fresh and r.status == "failed":
            r.contradicts = (["(the suite)"] if hit_of.get(s) else []) + (per[s].contradicted(r, lock, provided) if s in per else [])
        kept = per[s].keep(r, head, u, min_s) if s in per else 0
        if s in per and s not in parts:
            per[s].keep_whole(r, head, u, a.run)
        r.nondeterministic = sorted(set(per[s].nondeterministic)) if s in per else []
        print(f"{r.status:7} {label(s):28} {_count(r)} in {r.seconds:.0f} s" + (f" on {r.workers} workers" if r.workers > 1 else "")
              + (f"; {kept} per-test passes kept" if kept and per[s].narrow else f"; {kept} outcomes recorded" if kept else ""))
        if s in forced:
            print(f"        ran because: {'; '.join(forced[s]['why'][:3])}" + (" ..." if len(forced[s]["why"]) > 3 else ""))
        if r.timed_out:
            print(f"        TIMED OUT: still running after {r.timed_out:g} s, so its process group was killed; a suite that needs "
                  f"longer declares [tool.verity.tests] timeout_s, and the timeout_workers it holds for, in {s.path}/pyproject.toml")
        elif r.signal:
            mem = memory_gb()
            print(f"        {'OOM-KILLED' if r.oom else 'killed by ' + r.signal}: pytest died by {r.signal} at a peak RSS of "
                  f"{r.peak_rss_gb:.1f} GB" + (f" on a machine with {mem:.0f} GB" if mem else "")
                  + (f"; declare what a worker needs as [tool.verity.tests] worker_gb in {s.path}/pyproject.toml, which "
                     "`research run --on auto` sizes its run by" if r.oom else ""))
        if r.leftover:
            print(f"        killed {r.leftover} processes its tests left in the suite's process group")
        if r.child_reads:
            def who(w: list[str]) -> str:
                return " and ".join(w) if len(w) < 3 else f"{w[0]}, {w[1]} and {len(w) - 2} more"
            files = [f"{rel}: read by a process that {who(w)} started" for k, rel, w in r.child_reads if k == "O"]
            blind = [f"a Python that {who(w)} started could not start its read guard ({why.removeprefix('the tracer did not start: ')})"
                     if why.startswith("the tracer did not start: ") else why + (f" (run by {who(w)})" if w else "")
                     for k, why, w in r.child_reads if k == "E"]
            lines = files + blind
            print("        processes its tests started read outside its inputs, so nothing vouches for its pass:\n          "
                  + "\n          ".join(lines[:10]) + (f"\n          and {len(lines) - 10} more" if len(lines) > 10 else "")
                  + (f"\n        list each file under [tool.verity.tests] inputs in {s.path}/pyproject.toml with a comment saying why, "
                     "or give the test a stand-in for it" if files else ""))
        if r.nondeterministic:
            print(f"        NONDETERMINISTIC: {', '.join(r.nondeterministic[:5])}{' ...' if len(r.nondeterministic) > 5 else ''} both passed "
                  "and failed under one key: their inputs were identical, so each is flaky; delete it, don't rerun or fix it")
        if r.contradicts:
            print(f"        CONTRADICTS a cached pass: {', '.join(r.contradicts[:5])}{' ...' if len(r.contradicts) > 5 else ''}"
                  " -- a key misses an input, or a test's outcome isn't a function of its inputs")
        if r.status == "passed":
            CACHE.mkdir(parents=True, exist_ok=True)
            (CACHE / f"{k}.json").write_text(json.dumps({"suite": s.name, "path": s.path, "key": k, "commit": head, "dirty": dirty,
                                                          "run": a.run, "when": time.strftime("%Y-%m-%d %H:%M"), "counts": r.counts,
                                                          "reused": r.reused, "seconds": round(r.seconds, 1), **u,
                                                          **({"part": parts[s].row()} if s in parts else {}),
                                                          "components": components(s, ids_of[s], env, args_of[s], deps)}, indent=1) + "\n")
        elif r.outside:
            few = [p + (f" (read by {m})" if m != "*" else " (read by a conftest or session fixture)")
                   for p, m in list(r.outside.items())[:3]]
            print(f"        its tests read {len(r.outside)} files outside its inputs, for example {', '.join(few)}:"
                  f" depend on the package, or list the path under [tool.verity.tests] inputs in {s.path}/pyproject.toml"
                  f" (a file of a dependency that lists `exports`: under those, if its dependents read it)")
        elif r.unguarded:
            print(f"        xdist workers {', '.join(r.unguarded)} sent the guard no record of what they read\n        log: {r.log}")
        elif r.log is not None and not (r.ran_all and r.child_reads):     # failed on its children's reads alone: said above
            if not r.reported:
                print("        the guard wrote no report, so nothing vouches for what the tests read")
            tail = (r.log.read_text().splitlines()[-25:] if r.log.is_file()
                    else ["its log is gone: a test removed or moved it, so its failing tests can't be read here"])
            print("        " + "\n        ".join(tail) + f"\n        log: {r.log}")

    if a.json and any(r.status == "failed" for r in results):
        failing(a.json, results)
    elif a.json:
        failing_path(a.json).unlink(missing_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(todo))) as pool:
        futures = {pool.submit(start, s, paths): (s, keys[0], paths, deps) for s, paths, keys, deps in todo}
        handled = set()
        try:
            for fut in concurrent.futures.as_completed(futures):
                handled.add(fut)
                finish(fut)
        except KeyboardInterrupt:
            # a stop (check.py's, or ^C) reaches the suites' pytest processes too: keep what each finished run's guard vouches for
            stopping.set()
            with _GROUPS_LOCK:
                for g in list(_GROUPS):
                    kill_group(g, signal.SIGINT)

            def kill_rest() -> None:                        # a pytest that ignores SIGINT (a node short of memory) would hold
                with _GROUPS_LOCK:                          # the stop until its run ended
                    for g in list(_GROUPS):
                        kill_group(g, signal.SIGKILL)

            stop = threading.Timer(STOP_GRACE_S, kill_rest)
            stop.daemon = True
            stop.start()
            for fut in futures:
                if fut not in handled:
                    finish(fut)
            raise
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "durations.json").write_text(json.dumps(known, indent=1, sort_keys=True) + "\n")
    written = _git("diff-tree", "-r", "--name-only", tree, worktree()).split() if todo else []
    if written:
        print(f"\nthe tests changed {len(written)} files in the repository (tests write under tmp_path):\n  " + "\n  ".join(written[:20]))

    slow = [(r.suite.name, t, s) for r in results for t, s in (r.unmarked_slow or [])]
    if slow:
        print(f"\n{len(slow)} tests took over 5 s without the `slow` mark, so --quick still runs them:")
        for name, test, secs in sorted(slow, key=lambda x: -x[2])[:10]:
            print(f"  {secs:6.1f} s  {name}: {test}")
    failed = [r for r in results if r.status == "failed"]
    ran = sum(r.seconds for r in results)
    lends = sum(bool(r.lent) for r in results)
    print(f"\n{len(results)} suites: {len(results) - len(failed)} passed ({sum(r.status == 'cached' for r in results) - lends} cached"
          f"{f', {lends} lent' if lends else ''}), {len(failed)} failed; {ran / 60:.1f} min of test time; logs in {logs}")
    if a.json:
        a.json.write_text(json.dumps([{"suite": r.suite.path, "name": r.suite.name, "status": r.status, "key": r.key,
                                       "seconds": round(r.seconds, 1), "workers": r.workers, "counts": r.counts,
                                       "failed_tests": r.failed_tests, "beyond_tests": r.beyond_tests,
                                       "log": str(r.log) if r.log else None, "outside": r.outside, "child_outside": r.child_outside, "unguarded": r.unguarded,
                                       "since": r.since, "reused": r.reused,
                                       "contradicts": r.contradicts, "nondeterministic": r.nondeterministic,
                                       "timed_out": r.timed_out, "forced_by": forced.get(r.suite),
                                       **({"lent": r.lent} if r.lent else {}),
                                       **({"part": parts[r.suite].row()} if r.suite in parts else {})} for r in results]
                                     + [{"suite": s.path, "name": s.name, "status": "skipped"} for s in skipped], indent=1) + "\n")
    return 1 if failed or written else 0


if __name__ == "__main__":
    sys.exit(main())

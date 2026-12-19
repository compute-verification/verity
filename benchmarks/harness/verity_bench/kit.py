"""The harness kit: the calls benchmarks' runners share, each written once.

- `lease(gpus, minutes, on=None, cores=None)`: the `gpu-lease` argv a job's command follows, with its bound.
- `host_stamp()`: where a number was measured, as one dict: the card, each GPU's UUID and clocks, the driver, CUDA, the node
  and the commit. With no GPU it says so: `card` is ``"none"``, beside `why`.
- `card_short(name)`: the card's name in a measurement's member, from the one card record under `cards_directory()` whose
  `driver` holds the stamp's `card` exactly; `is_card(card, short)` says whether a stamp's card is the one a workload
  names, and `wrong_card(workload, short, card)` why not.
- `machine_properties(name, directory=...)`: a machine record's `[properties]` (what a job may do there: its toolkit, profiler,
  clock lock, lease and the rest), each with the command that read it, from ``directory/<name>.toml``, checked field by field;
  with neither given, the run's own machine's, which `research run --on` put in ``$RESEARCH_RUN_DIR/inputs/$RESEARCH_MACHINE.toml``.
- `toolkit(version)`: the CUDA toolkit's directory at that version, ``$CUDA_HOME`` where set and not another, else the run's machine's
  `[properties]`'; `card_sku(name)` and `card_arch(name)`: the `sku` and `arch` of the card `card_short` finds;
  `datasheet_bandwidth(name)` its data sheet's stated memory bandwidth; `card_nodes(sku)` the node files carrying a card, and `session_node(name, slot)` the node a PoUB session on it registers;
  `machine_arch()` the run's machine's card's; `run_card_sku()` the `sku` of the card the run is on (its host stamp's).
  `benchmarks/kernels/machine.py` prints them for a shell script.
- `paired(arm, stock, confidence=0.95)`: an arm's ratio over stock from matched repetitions, its interval and `n`.
- `writer(out).measurement(name, value, unit, ..., mark=..., period=None, over=None, member=None)`: appends one measurement to the run's result: under a research run
  (`RESEARCH_RUN_DIR` set) `$RESEARCH_RUN_DIR/result.json`, where `research` reads it, and outside one `out/result.json`.
  Inside pytest it writes nothing into the research run the process started under (`refuse_the_started_run`).
  A trial run (`VERITY_BENCH_TRIAL` set to anything but 0, `is_trial`) writes each measurement to
  `out/trial-measurements.json` instead, and its result says ``trial: true``: a trial's numbers reach no metric's line,
  and every record step refuses a labelled trial with `trial_why`.
  `writer(out).validation(status, checker, detail, evidence=())` writes the run's validation there, once, and
  `writer(out, kind)` writes a result of that `kind`, the artifact kind `research` stores it as.
  `writer(out).fingerprint(**fields)`, `.measurement_file(path)` and `.artifact(path)` add what actually ran and the files
  `research` keeps; the first of them writes all three of its keys, so a result that uses none holds none.
- `record_dir(arg)`, `ran_with(coins, parameters, detail=None, verified=False)` and `report(name, text, doc, measured,
  ...)`: the core benchmarks' interface (`tests/test_metrics_registry.py`'s docstring), written in
  `kit_report`: what a command takes, the one line of its coins and parameters, and its last step, which prints and
  writes its number.

**A result** is `RESULT_SCHEMA`, the form `research` reads a run's `result.json` in: `run_id`, `measurements` and the run's
`validation` (`status`, `checker`, `detail` and `evidence`, the files it stands on, as paths relative to the result's
directory: under a research run, the run's). Each measurement is the form a reader of numbers takes, `value`, `unit`,
`commit` and `run`, with its `name`, its `mark`, its metric's `version` (`kit_report.VERSIONS`, 1 where it gives
none), its 95% interval (`ci95`, ``[low, high]``), its `target`, the `verdict` of its check against that target, the
`inputs` it was computed from (other measurements' names, run or `art:` ids), the `host` stamp it was written under and,
under a research run, the `command` the run was launched as (its `job.json`'s, a list of words), so a reader can tell a metric's own
command's measurement from any other run's; a measurement with
no value (`value` None) may say why (`why`, held only where given), and any measurement may carry keys of its
benchmark's own (`extra`), such as what its number rests on. Each held only where given, `parameters` names the
security parameters its value depends on, each by name with its `value`, `from` (the configuration's file or name it
was read from) and, where given, its `basis`, and `calibration` the calibration numbers it uses, each its `path` under
`calibration/` and the `key` read; a metric `kit_report.NEEDS` lists needs them. **A mark** says how the value was had, one of `MARKS`,
which every measurement gives, one with no value the mark it would have had: ``"measured"``, computed from a run of
record's own records (its timings, its verifier's output, the registered parameters it ran at); ``"modeled"``, from a
model or stated figures no run measured, or scaled past what a run covered; ``"partial"``, measured on part of what its
name covers. The writer also puts it first among the `inputs`, where the console's Metrics tab reads it until it reads
`mark`. A measurement of a figure that is over a span of time or of compute says which, each as its own field and held
only where given: `period`, one of `PERIODS` (a verification phase, a week, a month or a year), and `over`, one of
`OVER` (the world's compute or one datacenter's). A measurement of one of a metric's lines says which as `member`, a
non-empty string held only where given: whatever tells it from the metric's other lines, a guarantee, a lead, an area, or
a configuration as a slug of lower-case words joined by hyphens, model, card, then arm where arms differ
(`llama-3.2-1b-h200`). The writer appends: every writer of a research run, whatever its `out`, appends to the run's one
result and keeps what the run already wrote there.
A result holds one run's measurements, one a name, period, `over` and member (a name given none is one of them), and one
validation, so a rerun writes a fresh directory.

**A measurement is a number, and its verdict is its target check.** Nothing under `benchmarks/` writes a verdict of record or
a seal: a verdict of record is its protocol's verifier's, and a seal its Commit's. So the writer refuses a value that isn't
a number, a verdict with no target, and a verdict in a verifier's or a seal's words (`OF_RECORD`); a target check says
where the value stands against its target (``"within target"``). **A validation is the run's own gates**, never a
protocol's security verdict: its `status` is the schema's ``"passed"`` or ``"failed"`` and nothing else, which is the
whole guard, and its `detail` says in the gates' own words what passed or failed.

Standard library and `verity_bench.settings` only (`record_dir` imports research's store client only for a run id), so a
kernel's runner imports it without vLLM or torch.
"""

from __future__ import annotations

import atexit
import contextlib
import csv
import fcntl
import json
import math
import numbers
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from verity_bench import settings

RESULT_SCHEMA = "research/result/v0.1"
RESULT = "result.json"
#: what the stamp asks nvidia-smi of each GPU, in this order
QUERY = ("name", "uuid", "driver_version", "clocks.sm", "clocks.mem")
#: a query that hasn't answered by then is taken as failed, so a sick GPU can't hold a finished job's lease
QUERY_TIMEOUT_S = 60
#: the words of a verdict of record (a verifier's decision, a stage's PASS or FAIL) and of a seal, each in every form a
#: verdict takes (the verb's and its noun's), which no measurement's verdict uses
OF_RECORD = frozenset(["accept", "accepts", "accepted", "accepting", "acceptance",
                       "reject", "rejects", "rejected", "rejecting", "rejection",
                       "pass", "passes", "passed", "passing", "fail", "fails", "failed", "failing", "failure",
                       "seal", "seals", "sealed", "sealing"])
#: the statuses of a validation the writer writes: whether the run's own gates held (the schema's third, ``not_run``, is a
#: result with no validation)
VALIDATION_STATUSES = ("passed", "failed")
#: the result's two lists of files relative to its directory, which `research` keeps with the run: the detailed records and
#: what else is worth keeping
FILES = ("measurement_files", "artifacts")
#: how a measurement's value was had, its `mark`: from a run of record's own records, from a model or stated figures no
#: run measured, or measured on part of what its name covers
MARKS = ("measured", "modeled", "partial")
#: the monitoring period a measurement's value is over, its `period`: one verification phase, a week, a month or a year
PERIODS = ("phase", "week", "month", "year")
#: the compute a measurement's value is over, its `over`: the world's or one datacenter's
OVER = ("world", "datacenter")
#: the first word of an input, which the console's Metrics tab reads a mark from (as `markOf` does)
LEADING_WORD = re.compile(r"^([a-z]+)\b")
#: a result's `kind`, as `research` stores an artifact's: a name and a version
KIND = re.compile(r"[a-z0-9][a-z0-9-]*/v[0-9]+")
#: the variable that makes a run a trial, and the file a trial's measurements go to in place of its result
TRIAL, TRIAL_FILE = "VERITY_BENCH_TRIAL", "trial-measurements.json"
TRIAL_LINE = "a trial run ({var}): its {n} measurements are in {path}, and none reaches a metric's line"
#: what a metric's `needs` (`kit_report.NEEDS`) may list, each with the measurement's field that names it and its form
NEEDED = {"parameter": "parameters", "calibration": "calibration"}
NEEDS_FIX = {"parameter": "{NAME: {'value': V, 'from': 'tools/verity/configurations/APP.toml'}} (the security parameter's value, from "
                          "the configuration it is read from)",
             "calibration": "[{'path': 'calibration/...', 'key': 'KEY'}] (each calibration number it uses, by its file "
                            "and the key read)"}
#: the directory every calibration number a measurement names is under
CALIBRATION = "calibration/"


# ---- the lease ---------------------------------------------------------------------------------------------------------------


def lease(gpus: int, minutes: float, *, on: str | None = None, cores: str | None = None) -> list[str]:
    """The `gpu-lease` argv a job's command follows: the wait for `gpus` GPUs of the node (only those `on` lists, and the
    job pinned to the CPUs `cores` lists, where given), held for the job's bound of `minutes` (gpu-lease's `--max-min`, in
    whole minutes). The job takes the lease itself, since `research run --gpus` is refused on a node whose GPUs gpu-lease
    doesn't hand out."""

    if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus < 1:
        raise ValueError(f"a lease holds one GPU or more, not {gpus!r}")
    if not (isinstance(minutes, numbers.Real) and math.isfinite(minutes) and minutes > 0):
        raise ValueError(f"a lease needs its bound in minutes, not {minutes!r}")
    return ["gpu-lease", str(gpus), "--wait", *(["--on", on] if on else []), *(["--cores", cores] if cores else []),
            "--max-min", str(math.ceil(minutes)), "--"]


# ---- the host stamp ----------------------------------------------------------------------------------------------------------


def _run(argv: Sequence[str]) -> tuple[int, str]:
    """A query's exit and what it printed (its stderr when it failed); 127 and why when it couldn't run or didn't answer."""

    try:
        r = subprocess.run(list(argv), capture_output=True, text=True, timeout=QUERY_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired) as ex:
        return 127, f"{type(ex).__name__}: {ex}"
    return r.returncode, r.stdout if r.returncode == 0 else r.stderr or r.stdout


def commit(root: Path | None = None) -> str | None:
    """The commit of the tree the job runs: the one `research run` shipped, else the HEAD of the checkout at `root` (this
    file's where None); None where neither says."""

    if sha := settings.RESEARCH_SOURCE_SHA:
        return sha
    rc, out = _run(["git", "-C", str(root or Path(__file__).resolve().parent), "rev-parse", "HEAD"])
    return out.strip() or None if rc == 0 else None


def _mhz(cell: str) -> int | None:
    return int(cell) if cell.isdigit() else None


def _gpus() -> tuple[list[dict], str | None]:
    """Each GPU's row of `QUERY` (the lease's GPUs where the job holds one, else every GPU of the host), or none and why."""

    if shutil.which("nvidia-smi") is None:
        return [], "no nvidia-smi on PATH"
    leased = settings.GPU_LEASE_UUID
    rc, out = _run(["nvidia-smi", *(["-i", leased] if leased else []), f"--query-gpu={','.join(QUERY)}",
                    "--format=csv,noheader,nounits"])
    if rc:
        return [], f"nvidia-smi exited {rc}: {' '.join(out.split())[:200]}"
    rows = [row for row in csv.reader(out.splitlines(), skipinitialspace=True) if row]
    if bad := [row for row in rows if len(row) != len(QUERY)]:
        return [], f"nvidia-smi answered {', '.join(bad[0])!r}, not {', '.join(QUERY)}"
    if not rows:
        return [], "nvidia-smi lists no GPU"
    return [dict(zip(QUERY, (cell.strip() for cell in row), strict=True)) for row in rows], None


def host_stamp() -> dict:
    """Where a number was measured, as one dict a result carries: `card` (the GPUs' name), `gpus` (each one's `uuid` and its
    SM and memory clocks as nvidia-smi reads them then, `sm_mhz` and `mem_mhz`), `driver`, `cuda` (the newest CUDA the driver
    serves, from nvidia-smi's header; a build's toolkit is its build record's), `node` and `commit`. The GPUs are the job's
    lease's (`GPU_LEASE_UUID`), else every GPU of the host. With no GPU, `card` is ``"none"``, `gpus` is empty and `why`
    says how it knows: a host with none stamps like any other, and a GPU job's stamp can't pass for one."""

    gpus, why = _gpus()
    cuda = None
    if gpus:
        rc, out = _run(["nvidia-smi"])
        found = re.search(r"CUDA Version:\s*([0-9.]+)", out) if rc == 0 else None
        cuda = found.group(1) if found else None
    stamp: dict = {
        "card": ", ".join(dict.fromkeys(g["name"] for g in gpus)) or "none",
        "gpus": [{"uuid": g["uuid"], "sm_mhz": _mhz(g["clocks.sm"]), "mem_mhz": _mhz(g["clocks.mem"])} for g in gpus],
        "driver": ", ".join(dict.fromkeys(g["driver_version"] for g in gpus)) or None,
        "cuda": cuda, "node": platform.node(), "commit": commit()}
    if why:
        stamp["why"] = why
    return stamp


def cards_directory() -> Path:
    return Path(__file__).resolve().parents[3] / "calibration/hardware/cards"


def nodes_directory() -> Path:
    return cards_directory().parent / "nodes"


def _gpu_cards(directory: Path) -> list[dict]:
    from verity.site.device import load_card, skus

    return [load_card(sku, directory=directory) for sku in skus("gpu", directory=directory)]


def card_record(name: str, *, directory: Path | None = None) -> dict:
    """The card record in ``directory`` (`cards_directory` by default) whose ``driver`` has ``name``, the name nvidia-smi
    gives the card (a stamp's `card`), exactly (`verity.site.device.gpu_card_reporting`); refused, naming what to add, unless
    exactly one record holds it and has a ``short``, the card's name in a measurement's member."""

    from verity.site.device import gpu_card_reporting

    directory = directory or cards_directory()
    try:
        card = gpu_card_reporting(name, directory=directory)
    except KeyError as e:
        raise SystemExit(f"{e.args[0]}, and give it a `short`, the card's name in a measurement's member") from None
    if not card.get("short"):
        raise SystemExit(f"card record {card['sku']!r} under {directory} has {name!r} in `driver` and no `short`: give it "
                         "one, the card's name in a measurement's member")
    return card


def card_short(name: str, *, directory: Path | None = None) -> str:
    """The ``short`` of `card_record`'s record for ``name``."""
    return card_record(name, directory=directory)["short"]


def card_sku(name: str, *, directory: Path | None = None) -> str:
    """The ``sku`` of `card_record`'s record for ``name``: its file's name in ``directory``."""
    return card_record(name, directory=directory)["sku"]


def card_nodes(sku: str, *, directory: Path | None = None, cards: Path | None = None) -> list[str]:
    """The node files' kinds in ``directory`` (`nodes_directory` by default) whose ``device.sku`` is ``sku``."""
    from verity.site.device import load_node, node_kinds

    cards = cards or cards_directory()
    directory = directory or nodes_directory()
    return [k for k in node_kinds(directory=directory)
            if load_node(k, directory=directory, cards_directory=cards)["device"]["sku"] == sku]


def session_node(name: str | None, slot: str | int, *, kind: str | None = None, directory: Path | None = None,
                 cards: Path | None = None) -> str:
    """The node a PoUB session registers, ``local/<kind>/<slot>``: ``kind`` where given, else the one node file carrying
    the card nvidia-smi names ``name``, else that card's ``sku`` where none does, and ``cpu`` for a session with no card
    (``name`` None); refused, naming the files, where several node files carry the card."""
    if kind is not None:
        return f"local/{kind}/{slot}"
    if name is None:
        return f"local/cpu/{slot}"
    sku = card_sku(name, directory=cards)
    nodes = card_nodes(sku, directory=directory, cards=cards)
    if len(nodes) > 1:
        raise SystemExit(f"the node files {', '.join(nodes)} all carry {sku}, the card here: name the session's node "
                         "with --node")
    return f"local/{nodes[0] if nodes else sku}/{slot}"


def datasheet_bandwidth(name: str, *, directory: Path | None = None) -> int:
    """``memory.datasheet_bandwidth`` of `card_record`'s record for ``name``, bytes a second: the data sheet's stated
    memory bandwidth; refused by name where the record has none."""
    directory = directory or cards_directory()
    card = card_record(name, directory=directory)
    entry = card.get("memory", {}).get("datasheet_bandwidth")
    if entry is None:
        raise SystemExit(f"the card record {card['sku']} ({directory}/{card['sku']}.toml) has no "
                         "memory.datasheet_bandwidth, the data sheet's stated memory bandwidth: add it, its source the "
                         "data sheet")
    return int(entry["value"])


def run_card_sku(*, directory: Path | None = None) -> str:
    """The ``sku`` of the card the run is on: `card_sku` of `host_stamp`'s card, the lease's GPUs' name, else the host's;
    refused by name on a host with no GPU."""
    stamp = host_stamp()
    if stamp["card"] == "none":
        raise SystemExit(f"no GPU here ({stamp.get('why')}), so no card the run is on: run it on its GPU, or name the card's sku")
    return card_sku(stamp["card"], directory=directory)


def card_arch(name: str | None = None, *, sku: str | None = None, directory: Path | None = None) -> str:
    """The ``arch`` of `card_record`'s record for ``name``, or, for a build on a machine with no card, of the record
    ``sku`` (its file's name in ``directory``): the target (``sm_90a``) machine code is built for."""
    from verity.site.device import load_card

    if (name is None) == (sku is None):
        raise TypeError("card_arch takes the name nvidia-smi gives a card or a card file's sku, one of them")
    if sku is None:
        return card_record(name, directory=directory)["arch"]
    directory = directory or cards_directory()
    try:
        card = load_card(sku, directory=directory)
    except KeyError as e:
        raise SystemExit(e.args[0]) from None
    if card["kind"] != "gpu" or not card.get("arch"):
        raise SystemExit(f"card {sku!r} ({directory}/{sku}.toml) is no build target: it needs kind \"gpu\" and an `arch`")
    return card["arch"]


def _gencode(arch: str) -> str:
    from verity.site.device import load_architecture

    found = load_architecture(arch, directory=cards_directory().parent / "architectures")
    return f"arch={found['virtual']},code={found['name']}"


def arch_gencode(arch: str) -> str:
    """nvcc's ``-gencode`` value for the target ``arch`` (``sm_90a``): ``arch=<virtual>,code=<name>`` of its architecture
    file (`verity.site.device.load_architecture`, in the architectures beside the cards); refused by name where none states it."""
    try:
        return _gencode(arch)
    except KeyError as e:
        raise SystemExit(f"target {arch!r}: {e.args[0]}") from None


def card_gencode(name: str | None = None, *, sku: str | None = None, directory: Path | None = None) -> str:
    """`arch_gencode` of the card `card_arch` finds for ``name`` or ``sku``; refused by the card's name where no
    architecture file states its ``arch``."""
    try:
        return _gencode(card_arch(name, sku=sku, directory=directory))
    except KeyError as e:
        raise SystemExit(f"{f'card {sku!r}' if sku else f'the card nvidia-smi names {name!r}'}: {e.args[0]}") from None


def machine_arch(*, directory: Path | None = None) -> str:
    """The ``arch`` of the run's machine's card: `machine_properties()`'s ``card``, a card record's name in ``directory``,
    with no card needed; refused by name where it is unread."""
    from verity.site.device import load_card

    card = machine_properties()["card"]["value"]
    if card == "unread":
        raise SystemExit(f"machine {settings.RESEARCH_MACHINE!r}: its [properties] have card unread: read it there")
    return load_card(card, directory=directory or cards_directory())["arch"]


def _text(v: Any) -> bool:
    return isinstance(v, str) and v != ""


def _count(v: Any) -> bool:
    return type(v) is int and v > 0


def _texts(v: Any, *keys: str) -> bool:
    return isinstance(v, dict) and all(_text(v.get(k)) for k in keys)


#: a machine record's `[properties]`, each field with the check its value passes unless it is ``"unread"``
MACHINE_PROPERTIES: dict[str, Any] = {
    "kind": _text, "card": _text, "cards": lambda v: type(v) is int and v >= 0, "cpus": _count, "threads_per_core": _count,
    "numa": lambda v: isinstance(v, list) and all(
        isinstance(e, dict) and set(e) == {"card", "node", "cpus"} and type(e["card"]) is int and type(e["node"]) is int
        and _text(e["cpus"]) for e in v),
    "toolkit": lambda v: v == "none" or _texts(v, "directory", "version", "loader") and isinstance(v.get("others", []), list)
    and all(_texts(o, "directory", "version") for o in v.get("others", [])),
    "compiler": lambda v: type(v) is bool, "profiler": lambda v: v in ("allowed", "needs-root", "refused"),
    "clock_lock": lambda v: type(v) is bool, "root": lambda v: type(v) is bool, "lease": _text,
    "launcher": lambda v: _texts(v, "start") and isinstance(v.get("sets"), list) and all(_text(s) for s in v["sets"]),
    "python": _text, "job_cap_minutes": lambda v: v == "none" or _count(v)}


def machine_properties(name: str | None = None, *, directory: Path | None = None) -> dict:
    """The `[properties]` of machine `name`'s record, ``directory/<name>.toml`` (the notes' `machines.d`), as written: each
    field of `MACHINE_PROPERTIES` ``{ value, read }``, `read` the command that read `value`, and `value` ``"unread"`` or one
    its check takes: a `toolkit` is ``{ directory, version, loader }`` (`others`: more ``{ directory, version }``) or
    ``"none"``, `numa` a list of ``{ card, node, cpus }``, `launcher` ``{ start, sets }``, `profiler` ``"allowed"``,
    ``"needs-root"`` or ``"refused"``, `job_cap_minutes` minutes or ``"none"``; `cards` 0 for a machine with no card, which
    then names none (`card` ``"none"`` or ``"unread"``, `numa` empty). Refused by name otherwise.
    Unnamed, the machine is ``$RESEARCH_MACHINE`` and the directory ``$RESEARCH_RUN_DIR/inputs``, where `research run --on`
    puts the copy; a run with no ``RESEARCH_MACHINE`` (a local one) is refused."""
    run_copy = directory is None
    if name is None:
        if not settings.is_set("RESEARCH_MACHINE"):
            raise SystemExit("no machine named: RESEARCH_MACHINE is unset, which `research run --on` sets; outside such a run, "
                             "name the machine and the directory of its record")
        name = settings.RESEARCH_MACHINE
    path = (Path(settings.RESEARCH_RUN_DIR) / "inputs" if run_copy else directory) / f"{name}.toml"

    def refuse(why: str) -> SystemExit:
        return SystemExit(f"machine {name!r}: {path} {why}")

    if run_copy and not path.is_file():
        raise refuse("is not there: the launch copies a machine's [properties] into the run only where its record has the table")
    try:
        table = tomllib.loads(path.read_text()).get("properties")
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise refuse(f"is unreadable ({type(e).__name__}: {e})") from None
    if not isinstance(table, dict):
        raise refuse("has no [properties] table")
    if missing := sorted(MACHINE_PROPERTIES.keys() - table.keys()):
        raise refuse(f"lacks {', '.join(missing)} in [properties]: give each {{ value, read }}, value \"unread\" if not read")
    if extra := sorted(table.keys() - MACHINE_PROPERTIES.keys()):
        raise refuse(f"has {', '.join(extra)} in [properties], which are none of {', '.join(MACHINE_PROPERTIES)}")
    for field_, check in MACHINE_PROPERTIES.items():
        entry = table[field_]
        if not isinstance(entry, dict) or set(entry) != {"value", "read"} or not _text(entry["read"]):
            raise refuse(f"gives {field_} as {entry!r}, not {{ value, read }} with read the command that read it")
        if entry["value"] != "unread" and not check(entry["value"]):
            raise refuse(f"gives {field_} the value {entry['value']!r}, which its check refuses (machine_properties' docstring)")
    if table["cards"]["value"] == 0:
        if (card := table["card"]["value"]) not in ("none", "unread"):
            raise refuse(f"gives cards 0 and yet names the card {card!r}: a machine with no card gives card \"none\"")
        if isinstance(numa := table["numa"]["value"], list) and numa:
            raise refuse(f"gives cards 0 and yet places cards {[e['card'] for e in numa]} in numa: a machine with no card "
                         "gives numa []")
    return table


def machine_cpus(name: str | None = None, *, directory: Path | None = None) -> int:
    """The processors machine `name`'s record gives (`[properties]` `cpus`, read as `machine_properties` reads it), which a
    served point's host-quiet gate bounds the load by; refused by name where the record gives it ``"unread"``."""

    entry = machine_properties(name, directory=directory)["cpus"]
    if entry["value"] == "unread":
        name = name or settings.RESEARCH_MACHINE
        raise SystemExit(f"machine {name!r}: its record gives cpus \"unread\", and a served point's host-quiet gate is "
                         f"bounded by it: read it on the machine and write in its record's [properties] "
                         f"cpus = {{ value = N, read = \"nproc\" }}")
    return entry["value"]


class NotListed(SystemExit):
    """The run's machine's `[properties]` are read and list no CUDA toolkit at the version asked for."""


def toolkit(version: str) -> str:
    """The directory of CUDA toolkit `version` (major.minor, as a machine's `[properties]` write it): ``$CUDA_HOME`` where it
    is set and its ``version.json``, where it has one, is that version; else the one the run's machine's properties
    (`machine_properties()`) list at exactly that version, the version asked for and not the first listed. Refused by name
    otherwise, as `NotListed` where the properties list none, and where ``$CUDA_HOME``'s ``version.json`` gives no
    ``cuda.version``."""
    from verity_config.settings import SHARED

    if home := SHARED.get("CUDA_HOME"):
        if not (said_in := Path(home) / "version.json").is_file():
            return home
        try:
            said = json.loads(said_in.read_text())["cuda"]["version"]
        except (ValueError, KeyError, TypeError) as e:
            raise SystemExit(f"CUDA_HOME={home}: {said_in} gives no cuda.version ({type(e).__name__}: {e})") from None
        if said == version or said.startswith(f"{version}."):
            return home
    try:
        found = machine_properties()["toolkit"]["value"]
    except SystemExit as e:
        raise SystemExit(f"no CUDA toolkit {version}: set CUDA_HOME to its directory, or run on a machine `research run --on` "
                         f"names: {e}") from None
    name = settings.RESEARCH_MACHINE
    if found == "unread":
        raise SystemExit(f"machine {name!r}: its [properties] have toolkit unread: read it there, or set CUDA_HOME")
    listed = [] if found == "none" else [found, *found.get("others", [])]
    at = [t["directory"] for t in listed if t["version"] == version]
    if not at:
        raise NotListed(f"machine {name!r}: its [properties] list no CUDA toolkit {version} under toolkit (they list "
                        f"{', '.join(t['version'] for t in listed) or 'none'}): set CUDA_HOME")
    return at[0]


def machine_toolkit() -> str:
    """The directory of the CUDA toolkit the run's machine's properties (`machine_properties()`) list first, its
    default; refused by name where they list none or it is unread."""
    found = machine_properties()["toolkit"]["value"]
    name = settings.RESEARCH_MACHINE
    if found in ("unread", "none"):
        raise SystemExit(f"machine {name!r}: its [properties] have toolkit {found}: set CUDA_HOME")
    return found["directory"]


def gpu_target(sku: str, *, directory: Path | None = None) -> dict[str, Any]:
    from verity.site.device import load_architecture, load_card, number

    directory = directory or cards_directory()
    card = load_card(sku, directory=directory)
    names = [d["value"] for d in card.get("driver", ())]
    if card["kind"] != "gpu" or len(names) != 1:
        raise SystemExit(f"card {sku!r} ({directory}/{sku}.toml) is no compile target: it needs kind \"gpu\" and one `driver` "
                         f"name, and has kind {card['kind']!r}, driver {names}")
    try:
        arch = load_architecture(str(card.get("arch")), directory=cards_directory().parent / "architectures")
    except KeyError as e:
        raise SystemExit(f"card {sku!r} ({directory}/{sku}.toml) is no compile target: its {e.args[0]}") from None
    return {"device_name": names[0], "compute_capability": [int(x) for x in arch["capability"].split(".")],
            "num_sms": int(number(card["sm"]["count"]))}


def is_card(card: str, short: str, *, directory: Path | None = None) -> bool:
    """Whether every card a stamp's `card` names (``, ``-joined) is one record's whose ``short`` is ``short``; a name
    no single record holds, or one without a ``short``, is not."""

    def held(name: str) -> bool:
        try:
            return card_record(name, directory=directory)["short"] == short
        except SystemExit:
            return False

    return all(held(name) for name in card.split(", "))


def wrong_card(workload: str, short: str, card: str, *, directory: Path | None = None) -> str | None:
    directory = directory or cards_directory()
    if is_card(card, short, directory=directory):
        return None
    from verity.site.device import gpu_card_called

    try:
        want = " or ".join(d["value"] for d in gpu_card_called(short, directory=directory).get("driver", ()))
    except KeyError as e:
        return f"spec {workload!r} names no one card: {e.args[0]}"
    return (f"the card is a {card}, not the {short} of spec {workload!r} ({want}): run it on a node whose card is a "
            f"{want}, or name this card where the spec lists it (`SPEC@CARD`)")


# ---- the paired ratio --------------------------------------------------------------------------------------------------------


def _order_statistics(n: int, confidence: float) -> tuple[int, int] | None:
    """The 1-based order statistics (lo, hi) whose span covers the median with at least `confidence`: the largest lo with
    P(Binomial(n, 1/2) < lo) at most (1 - confidence) / 2, and hi = n + 1 - lo (the 6th and 15th of 20 at 0.95); None when
    n reps can't bound the median at `confidence`."""

    tail, lo, cdf = (1 - confidence) / 2, 0, 0.0
    while lo < n:
        nxt = cdf + math.comb(n, lo) / 2**n
        if nxt > tail:
            break
        cdf, lo = nxt, lo + 1
    return (lo, n + 1 - lo) if lo else None


def paired(arm: Sequence[float], stock: Sequence[float], confidence: float = 0.95) -> dict:
    """An arm's cost over stock's from matched repetitions (rep i of the arm beside rep i of stock, each one cost): `ratio`,
    the median of the reps' ratios; `gamma`, the ratio less one, the arm's overhead; `n`; the sorted `ratios`; the
    overhead's interval at `confidence` from the ratios' order statistics, exact sign-test bounds on the median, under the
    key of its level (`ci95` at 0.95), None when `n` reps can't bound the median at it; and `half_width`, the interval's
    half-width as a share of the median ratio, None with the interval and where that ratio is 0 (most of the arm's reps
    cost nothing), which nothing is a share of."""

    if not 0 < confidence < 1:
        raise ValueError(f"a confidence is between 0 and 1, not {confidence!r}")
    if len(arm) != len(stock) or not arm:
        raise ValueError(f"paired reps go one for one: {len(arm)} arm reps beside {len(stock)} stock reps")
    if any(s <= 0 for s in stock):
        raise ValueError("a stock rep cost nothing: a ratio needs every stock rep above zero")
    ratios = sorted(a / b for a, b in zip(arm, stock, strict=True))
    median = statistics.median(ratios)
    ci = f"ci{confidence * 100:g}"
    out: dict = {"gamma": median - 1, "ratio": median, "n": len(ratios), "ratios": ratios, ci: None, "half_width": None}
    if (bounds := _order_statistics(len(ratios), confidence)) is None:
        return out
    lo, hi = bounds
    out[ci] = [ratios[lo - 1] - 1, ratios[hi - 1] - 1]
    if median:
        out["half_width"] = max(median - ratios[lo - 1], ratios[hi - 1] - median) / median
    return out


# ---- the writer --------------------------------------------------------------------------------------------------------------


def _number(what: str, x: Any) -> int | float:
    if isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x):
        raise ValueError(f"a measurement's {what} is a finite number, not {x!r}: a verdict of record or a seal is never a "
                         "measurement, and nothing under benchmarks/ writes one")
    return int(x) if isinstance(x, numbers.Integral) else float(x)


def _target_check(verdict: Any, target: Any) -> str | None:
    """A measurement's verdict, or ValueError where it isn't the check of its value against its target."""

    if verdict is None:
        return None
    if not isinstance(verdict, str) or not verdict.strip():
        raise ValueError(f"a measurement's verdict says in words where its value stands against its target, not {verdict!r}")
    if words := sorted(set(re.findall(r"[a-z]+", verdict.casefold())) & OF_RECORD):
        raise ValueError(f"the verdict {verdict!r} reads as a verdict of record or a seal ({', '.join(words)}), which "
                         "nothing under benchmarks/ writes: say where the value stands against its target (\"within "
                         "target\")")
    if target is None:
        raise ValueError(f"the verdict {verdict!r} has no target: a measurement's verdict is its check against `target`, and "
                         "a verdict of record is its verifier's to write")
    return verdict


def _inside(rel: Any) -> bool:
    """Whether `rel` is a path relative to a result's directory and inside it, as a string."""

    return isinstance(rel, str) and bool(rel) and not Path(rel).is_absolute() and ".." not in Path(rel).parts


def _text(x: Any) -> bool:
    return isinstance(x, str) and bool(x.strip())


def _parameters(name: str, given: Any) -> dict:
    shape = ("{NAME: {'value': a number or a string, 'from': the configuration's file or name it was read from, "
             "'basis': how it was had, where given}}")
    if not isinstance(given, Mapping) or not given:
        raise ValueError(f"{name}'s parameters are {shape}, not {given!r}")
    out = {}
    for p, v in given.items():
        if not (_text(p) and isinstance(v, Mapping) and {"value", "from"} <= set(v) <= {"value", "from", "basis"}
                and _text(v["from"]) and (_text(v["value"]) or (not isinstance(v["value"], bool) and isinstance(
                    v["value"], numbers.Real) and math.isfinite(v["value"]))) and ("basis" not in v or _text(v["basis"]))):
            raise ValueError(f"{name}'s parameter {p!r} is {shape}, not {v!r}")
        out[p] = dict(v)
    return out


def _calibration(name: str, given: Any) -> list[dict]:
    shape = (f"a list of {{'path': a file under {CALIBRATION}, 'key': the key read in it, a census id where it is "
             "one}}")
    if isinstance(given, (str, bytes, Mapping)) or not isinstance(given, Sequence) or not given:
        raise ValueError(f"{name}'s calibration is {shape}, not {given!r}")
    for c in given:
        if not (isinstance(c, Mapping) and set(c) == {"path", "key"} and _inside(c["path"])
                and c["path"].startswith(CALIBRATION) and _text(c["key"])):
            raise ValueError(f"{name}'s calibration is {shape}, not {given!r}: {c!r} isn't one")
    return [dict(c) for c in given]


def _needs(entry: Mapping[str, Any]) -> None:
    name = entry.get("name")
    missing = [n for n in kit_report.NEEDS.get(name, ()) if not entry.get(NEEDED[n])]
    if missing:
        raise ValueError(f"{name}'s metrics.toml row needs {' and '.join(missing)} ({', '.join(kit_report.NEEDS[name])}), "
                         f"and the measurement names none: pass {' and '.join(NEEDED[n] + '=' + NEEDS_FIX[n] for n in missing)}")


def is_trial(environ: Mapping[str, str] | None = None) -> bool:
    """Whether a run is a trial: `TRIAL` set to anything but ``0`` in `environ` (an attempt's ``params.env``), else in
    this process's environment."""

    return (settings.get(TRIAL, environ) or "0") != "0"


#: the label a record's run or art carries naming what supersedes it
SUPERSEDED_BY = "superseded_by"


def superseded(store: Any, target: str) -> list[str]:
    """What supersedes a record's run or art: the values of its `SUPERSEDED_BY` labels, empty where none."""

    return [str(lab.value) for lab in store.labels(target, key=SUPERSEDED_BY)]


def trial_attempt(attempt: Mapping[str, Any]) -> bool:
    """Whether `research run` started the attempt as a trial (`--env VERITY_BENCH_TRIAL=1`, its ``params.env``)."""

    return is_trial((attempt.get("params") or {}).get("env") or {})


def trial_why(run: str, attempt: Mapping[str, Any], result: Mapping[str, Any] | None = None) -> str | None:
    """Why a labelled `run` is never of record, where it is a trial: its `result` says ``trial`` (passed where the
    record step reads it) or its attempt set `TRIAL`; with the launch that makes it of record, the same command and
    `--env` without the variable. None where it is no trial."""

    if not ((result or {}).get("trial") is True or trial_attempt(attempt)):
        return None
    params = attempt.get("params") or {}
    env = "".join(f" --env {shlex.quote(f'{k}={v}')}" for k, v in sorted((params.get("env") or {}).items()) if k != TRIAL)
    argv = shlex.join(str(word) for word in params.get("argv") or ())
    return (f"{run} is a trial run ({TRIAL}), and a trial is never of record: to make one of record, launch the same "
            f"command without {TRIAL}: `research run ...{env} -- {argv or 'COMMAND'}`")


_TRIALS_SAID: set[Path] = set()


def _say_trial(place: Path) -> None:
    n = len(json.loads(place.read_text(encoding="utf-8"))) if place.is_file() else 0
    print(TRIAL_LINE.format(var=TRIAL, n=n, path=place), file=sys.stderr)


@contextlib.contextmanager
def _locked(directory: Path) -> Iterator[None]:
    """One appender at a time in `directory`: two processes of a job each keep their measurement."""

    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Writer:
    """`writer(out)`: the one writer of `out/result.json`, for the run `run` under the host stamp `stamp`. `out` is the
    directory the result is in: under a research run the run's own, whatever `writer` was given. `kind`, where given,
    is the result's `kind`, the artifact kind `research` stores it as (`bench-result/v1` where it has none): the
    writer writes it into the result and refuses a result of another kind. `command`, where given, is the command the
    run was launched as (`run_command`), which each measurement holds. `trial` (`is_trial` when the writer is made): a
    trial run's result holds ``trial: true`` and no measurement, each of which goes, as it would have been, to
    `trial_file` instead, and the process says so on stderr once, at its exit (`TRIAL_LINE`)."""

    out: Path
    run: str
    stamp: Mapping
    kind: str | None = None
    command: Sequence[str] | None = None
    trial: bool = field(default_factory=is_trial)

    def trial_file(self) -> Path:
        """Where a trial's measurements go: the research run's ``out/`` under one (where `report` writes), else beside
        the result."""

        return (Path(settings.RESEARCH_RUN_DIR) / "out" if settings.is_set("RESEARCH_RUN_DIR") else self.out) / TRIAL_FILE

    def measurement(self, name: str, value: float | None, unit: str, interval: Sequence[float] | None = None,
                    target: float | None = None, verdict: str | None = None, inputs: Iterable[str] = (),
                    why: str | None = None, *, mark: str | None = None, period: str | None = None,
                    over: str | None = None, member: str | None = None,
                    extra: Mapping[str, Any] | None = None, parameters: Mapping[str, Mapping[str, Any]] | None = None,
                    calibration: Sequence[Mapping[str, str]] | None = None) -> dict:
        """Appends one measurement to `out/result.json` and returns it, the one way a benchmark writes a number (what it
        holds and refuses: `_entry`). It also refuses a name, period, `over` and member the result already holds, a
        result of another run, and, a trial's too, a measurement of a metric `kit_report.NEEDS` lists that names none of
        what it needs."""

        entry = self._entry(name, value, unit, interval, target, verdict, inputs, why, mark=mark, period=period, over=over,
                           member=member, extra=extra, parameters=parameters, calibration=calibration)
        self._append([entry], (name, period, over, member))
        return entry

    def keep(self, entries: Sequence[Mapping[str, Any]]) -> None:
        """Appends measurements a caller wrote whole, as given and unchecked, where `measurement` appends: serving cost's
        (`overhead_node.write_result`), until it writes them through `measurement`."""

        self._append([dict(e) for e in entries])

    def _append(self, entries: list[dict], key: tuple | None = None) -> None:
        for e in entries:
            _needs(e)
        with self._open() as (path, doc):
            place = self.trial_file() if self.trial else path
            if not self.trial:
                held = doc["measurements"]
            else:
                held = json.loads(place.read_text(encoding="utf-8")) if place.is_file() else []
            if key is not None and any((m.get("name"), m.get("period"), m.get("over"), m.get("member")) == key
                                       for m in held):
                name, period, over, member = key
                raise ValueError(f"{place} already holds a measurement named {name} at period={period!r}, over={over!r} and "
                                 f"member={member!r}: a result holds one a name, period, over and member (a rerun writes a "
                                 "fresh directory)")
            held += entries
            if self.trial:
                place.parent.mkdir(parents=True, exist_ok=True)
                tmp = place.with_name(f"{TRIAL_FILE}.tmp.{os.getpid()}")
                tmp.write_text(json.dumps(held, indent=1, allow_nan=False) + "\n", encoding="utf-8")
                os.replace(tmp, place)
                if place not in _TRIALS_SAID:
                    _TRIALS_SAID.add(place)
                    atexit.register(_say_trial, place)

    def _entry(self, name: str, value: float | None, unit: str, interval: Sequence[float] | None = None,
               target: float | None = None, verdict: str | None = None, inputs: Iterable[str] = (),
               why: str | None = None, *, mark: str | None = None, period: str | None = None,
               over: str | None = None, member: str | None = None, extra: Mapping[str, Any] | None = None,
               parameters: Mapping[str, Mapping[str, Any]] | None = None,
               calibration: Sequence[Mapping[str, str]] | None = None) -> dict:
        """One measurement as `measurement` appends it: `value` in `unit` (None where the benchmark has no finite value
        to give, and then `why`, in words, where given), its `mark`, its 95% `interval` (low, high), which the result
        holds as `ci95`, the key `paired` gives it under, its metric's `version`, 1 unless `name` is in
        `kit_report.VERSIONS`, which no caller gives, its `target`, the `verdict` of its check against that target, and the
        `inputs` it was computed from, with this run, its commit, the host stamp and, where the writer has it, the run's
        `command`, and beside them the keys of `extra`, each a JSON value the benchmark states of the number. The mark, one of `MARKS`,
        is required, a value of None's too, which takes the mark its value would have had. It is also the first of
        `inputs`, the bare word, unless the given first input already opens with it (``"modeled: ..."``), which the
        console's Metrics tab reads it from until it reads `mark`. `period` (one of `PERIODS`) and `over` (one of `OVER`)
        say what span of time and of compute the value is over, and `member` which member of a set it is for, each its own
        field where given, as are `parameters` and `calibration` (`_parameters`, `_calibration`). It refuses what isn't a
        measurement (a value that isn't a number, a verdict with no target or
        in a verdict of record's or a seal's words, a `why` beside a value), a missing or unknown mark and a first input
        that opens with another one, a period or an `over` it doesn't know, a member that isn't a non-empty string,
        parameters or calibration not in their form, and an `extra` key the entry already has a meaning for or a value
        that isn't JSON."""

        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"a measurement has a name, not {name!r}")
        if not isinstance(mark, str) or mark not in MARKS:
            raise ValueError(f"{name}'s mark is one of {', '.join(map(repr, MARKS))}, how its value was had (a value of "
                             f"None takes the one it would have had), not {mark!r}: pass mark=...")
        if period is not None and (not isinstance(period, str) or period not in PERIODS):
            raise ValueError(f"{name}'s period is one of {', '.join(map(repr, PERIODS))}, the monitoring period its value "
                             f"is over, or None where it is over none, not {period!r}: pass period=... with one of them")
        if over is not None and (not isinstance(over, str) or over not in OVER):
            raise ValueError(f"{name}'s over is one of {', '.join(map(repr, OVER))}, the compute its value is over, or None "
                             f"where it is over no such scope, not {over!r}: pass over=... with one of them")
        if member is not None and (not isinstance(member, str) or not member.strip()):
            raise ValueError(f"{name}'s member names which member of a set its value is for, a non-empty string, or None "
                             f"where it is for no one member, not {member!r}")
        if not isinstance(unit, str):
            raise ValueError(f"{name}'s unit is a string, not {unit!r}")
        if why is not None and (value is not None or not isinstance(why, str) or not why.strip()):
            raise ValueError(f"{name}'s why says in words why it has no value, beside a value of None, not {why!r} beside "
                             f"{value!r}")
        inputs = [inputs] if isinstance(inputs, (str, bytes)) else list(inputs)
        if not all(isinstance(i, str) and i for i in inputs):
            raise ValueError(f"{name}'s inputs are the names of what it was computed from, each a string, not {inputs!r}")
        opens = (found := LEADING_WORD.match(inputs[0])) and found.group(1) if inputs else None
        if opens in MARKS and opens != mark:
            raise ValueError(f"{name}'s first input opens with the mark {opens!r} and its mark is {mark!r}: give the one "
                             f"mark it has, as mark= and at the head of its first input")
        if opens != mark:
            inputs = [mark, *inputs]
        if interval is not None:
            try:
                low, high = interval
            except (TypeError, ValueError):
                raise ValueError(f"{name}'s interval is (low, high), not {interval!r}") from None
            if (low := _number("interval", low)) > (high := _number("interval", high)):
                raise ValueError(f"{name}'s interval is (low, high), not {interval!r}")
            interval = [low, high]
        spans = {key: x for key, x in (("period", period), ("over", over), ("member", member)) if x is not None}
        entry = {"name": name, "value": None if value is None else _number("value", value), "unit": unit, "mark": mark,
                 **spans, "version": kit_report.VERSIONS.get(name, 1), "commit": self.stamp["commit"], "run": self.run,
                 "ci95": interval,
                 "target": None if target is None else _number("target", target),
                 "verdict": _target_check(verdict, target), "inputs": inputs, "host": dict(self.stamp)}
        if why is not None:
            entry["why"] = why
        if parameters is not None:
            entry["parameters"] = _parameters(name, parameters)
        if calibration is not None:
            entry["calibration"] = _calibration(name, calibration)
        if self.command is not None:
            entry["command"] = list(self.command)
        for key, held in (extra or {}).items():
            if not isinstance(key, str) or key in entry or key in ("why", "period", "over", "member", "command",
                                                                     *NEEDED.values()):
                raise ValueError(f"{name}'s extra key {key!r} is a key the measurement already has a meaning for")
            try:
                json.dumps(held, allow_nan=False)
            except (TypeError, ValueError):
                raise ValueError(f"{name}'s extra {key} is a JSON value, not {held!r}") from None
            entry[key] = held
        return entry

    def validation(self, status: str, checker: str, detail: str, evidence: Sequence[str] = ()) -> dict:
        """Writes the run's validation into `out/result.json` and returns it: `status`, ``"passed"`` or ``"failed"``, whether
        the run's own gates held; the `checker` that says so, by name; its `detail` in words; and the `evidence`, the files
        it stands on, as paths relative to `out`, in a list. It refuses a second validation in one result, any other status,
        a checker or a detail that isn't a string, evidence that isn't a list of relative paths inside `out`, and a result
        of another run. The status is the whole guard against a protocol's security verdict, which is its verifier's to
        write: a detail says what passed or failed in the gates' own words, and the writer takes any."""

        if not isinstance(status, str) or status not in VALIDATION_STATUSES:
            raise ValueError(f"a validation's status is {' or '.join(map(repr, VALIDATION_STATUSES))}, whether the run's own "
                             f"gates held, not {status!r}: a verdict of record or a seal is never a run's validation, and "
                             "nothing under benchmarks/ writes one")
        for what, text in (("checker", checker), ("detail", detail)):
            if not isinstance(text, str):
                raise ValueError(f"a validation's {what} is a string, not {text!r}")
        if not isinstance(evidence, (list, tuple)):
            raise ValueError(f"a validation's evidence is a list of paths relative to {self.out}, not {evidence!r}")
        for rel in evidence:
            if not _inside(rel):
                raise ValueError(f"a validation's evidence is a list of paths relative to {self.out} and inside it, each a "
                                 f"string, not {rel!r}")
        block = {"status": status, "checker": checker, "detail": detail, "evidence": list(evidence)}
        with self._open() as (path, doc):
            if doc.get("validation") is not None:
                raise ValueError(f"{path} already holds a validation: a result holds one, the run's own (a rerun writes a "
                                 "fresh directory)")
            doc["validation"] = block
        return block

    def fingerprint(self, **fields: Any) -> dict:
        """Adds `fields` to the result's `workload_fingerprint`, what actually ran (a script, its arguments, a mode), and
        returns the fingerprint. It always holds `source_sha`, the commit `research run` shipped (`RESEARCH_SOURCE_SHA`;
        None outside one), which the writer reads, so it refuses a field of that name, a field the fingerprint already
        holds and a value that isn't JSON. Like `measurement_file` and `artifact`, it writes all three of the keys."""

        if "source_sha" in fields:
            raise ValueError("a fingerprint's source_sha is the commit research run shipped, which the writer reads "
                             "(RESEARCH_SOURCE_SHA), not a field to give")
        for key, value in fields.items():
            try:
                json.dumps(value, allow_nan=False)
            except (TypeError, ValueError):
                raise ValueError(f"a fingerprint's {key} is a JSON value, not {value!r}") from None
        with self._open() as (path, doc):
            held = self._attach(path, doc)["workload_fingerprint"]
            if again := sorted(held.keys() & fields.keys()):
                raise ValueError(f"{path}'s fingerprint already holds {', '.join(again)}: a fingerprint holds each once")
            held.update(fields)
        return dict(held)

    def measurement_file(self, rel: str) -> str:
        """Names one file of the run's detailed records in the result's `measurement_files` and returns it: a path relative
        to the result's directory and inside it, as `evidence` is, which `research` keeps with the run. A file is named
        once, here or as an artifact."""

        return self._name("measurement_files", rel)

    def artifact(self, rel: str) -> str:
        """Names one file or directory worth keeping in the result's `artifacts` and returns it, as `measurement_file`
        does."""

        return self._name("artifacts", rel)

    def _name(self, key: str, rel: str) -> str:
        if not _inside(rel):
            raise ValueError(f"a result's {key} are paths relative to {self.out} and inside it, each a string, not {rel!r}")
        rel = Path(rel).as_posix()
        with self._open() as (path, doc):
            named = self._attach(path, doc)
            if any(Path(p).as_posix() == rel for k in FILES for p in named[k]):
                raise ValueError(f"{path} already names {rel}: a file is named once, as a measurement file or an artifact")
            named[key].append(rel)
        return rel

    @staticmethod
    def _attach(path: Path, doc: dict) -> dict:
        """`doc` with the three keys `research` reads besides its measurements and validation: `workload_fingerprint` with
        its `source_sha`, and `FILES`' two lists, each added where it is missing."""

        if not isinstance(doc.setdefault("workload_fingerprint", {}), dict):
            raise ValueError(f"{path}'s workload_fingerprint isn't an object: the writer adds only to a {RESULT_SCHEMA} result")
        doc["workload_fingerprint"].setdefault("source_sha", settings.RESEARCH_SOURCE_SHA)
        for key in FILES:
            held = doc.setdefault(key, [])
            if not isinstance(held, list) or not all(isinstance(p, str) for p in held):
                raise ValueError(f"{path}'s {key} aren't a list of paths: the writer adds only to a {RESULT_SCHEMA} result")
        return doc

    @contextlib.contextmanager
    def _open(self) -> Iterator[tuple[Path, dict]]:
        """`out/result.json`'s path and this run's result to change, under `out`'s lock: what the caller leaves in the
        result replaces the file whole, and a caller that raises leaves the file as it was."""

        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / RESULT
        with _locked(self.out):
            doc = self._read(path)
            if self.trial:
                doc["trial"] = True
            yield path, doc
            tmp = path.with_name(f"{RESULT}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n", encoding="utf-8")
            os.replace(tmp, path)

    def _read(self, path: Path) -> dict:
        """The result at `path` to append to: this run's, or a new one where there is none."""

        if self.kind is not None and not KIND.fullmatch(self.kind):
            raise ValueError(f"a result's kind is NAME/vN, as research stores it, not {self.kind!r}")
        if not path.exists():
            return {"schema": RESULT_SCHEMA, **({"kind": self.kind} if self.kind else {}), "run_id": self.run,
                    "measurements": []}
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as ex:
            raise ValueError(f"{path} isn't JSON ({ex}): the writer appends only to a {RESULT_SCHEMA} result") from ex
        if not isinstance(doc, dict) or doc.get("schema") != RESULT_SCHEMA:
            raise ValueError(f"{path} isn't a {RESULT_SCHEMA} result: the writer appends only to one")
        if doc.get("run_id") != self.run:
            raise ValueError(f"{path} holds run {doc.get('run_id')}'s measurements, and this run is {self.run}: a run writes "
                             "its own directory")
        if not isinstance(doc.setdefault("measurements", []), list):
            raise ValueError(f"{path}'s measurements aren't a list: the writer appends only to a {RESULT_SCHEMA} result")
        if self.kind is not None and doc.setdefault("kind", self.kind) != self.kind:
            raise ValueError(f"{path} is a {doc['kind']} result, and this writer writes a {self.kind} one: a run "
                             "writes one kind of result")
        return doc


#: the environment this process started with, which no monkeypatch or conftest changes (Linux; elsewhere the kit's import)
_START = Path("/proc/self/environ")
_PLACES = ("RESEARCH_RUN_DIR", "OUT")


def _started_under() -> tuple[Path, ...]:
    if _START.is_file():
        environ = {k: v for k, _, v in (e.partition("=") for e in os.fsdecode(_START.read_bytes()).split("\0"))
                   if k in _PLACES}
    else:
        environ = {n: v for n in _PLACES if (v := settings.raw(n)) is not None}
    return tuple(Path(settings.get(n, environ)).resolve() for n in _PLACES if settings.is_set(n, environ))


#: `$RESEARCH_RUN_DIR` and `$OUT` as this process started: the places of the research run it runs under, which a test
#: inherits
STARTED_UNDER = _started_under()


def under_pytest() -> bool:
    # pytest's own modules load before any conftest or test module; PYTEST_CURRENT_TEST misses collection and imports
    return "_pytest" in sys.modules


def refuse_the_started_run(place: str | os.PathLike) -> None:
    """Inside pytest, refuses to write `place` where it is in `STARTED_UNDER`, so a test's figures never become the
    measurements of the run it runs under; a test that plays a run sets its own `RESEARCH_RUN_DIR`, which it may write."""
    if not under_pytest():
        return
    p = Path(place).resolve()
    if run := next((d for d in STARTED_UNDER if p.is_relative_to(d)), None):
        raise ValueError(f"inside pytest the kit writes nothing into the research run this process started under, and "
                         f"{place} is in {run}: name a test's tmp_path as the place, or run the suite with "
                         "tools/check/suites.py, which drops the run's variables")


def writer(out: str | os.PathLike, kind: str | None = None) -> Writer:
    """The writer of this run's result (`RESEARCH_RUN_ID`, ``local`` outside one), stamped with the host now, of `kind`
    where given (`Writer.kind`). Under a research run (`RESEARCH_RUN_DIR` set) the result is
    `$RESEARCH_RUN_DIR/result.json`, the one file `research` reads a run's result from, whatever `out` is, so its evidence
    paths are relative to the run's directory; outside one it is `out/result.json`. Inside pytest it refuses the run the
    process started under (`refuse_the_started_run`)."""

    where = settings.RESEARCH_RUN_DIR if settings.is_set("RESEARCH_RUN_DIR") else out
    refuse_the_started_run(where)
    return Writer(Path(where), settings.RESEARCH_RUN_ID, host_stamp(), kind, run_command())


def run_command() -> list[str] | None:
    """The command `research run` ran this run as, from its `job.json` (`execution.command`, which research writes
    before the run's command starts, with secrets and machines' addresses already redacted), or None outside a research
    run, where the run's directory holds no `job.json`, or where it gives no list of strings. A `job.json` that isn't
    JSON raises: research wrote it."""

    job = Path(settings.RESEARCH_RUN_DIR) / "job.json" if settings.is_set("RESEARCH_RUN_DIR") else None
    if job is None or not job.is_file():
        return None
    execution = json.loads(job.read_text(encoding="utf-8")).get("execution")
    argv = execution.get("command") if isinstance(execution, dict) else None
    return argv if isinstance(argv, list) and all(isinstance(a, str) for a in argv) else None


# the core benchmarks' interface, written in kit_report and called as the kit's
from verity_bench import kit_report  # noqa: E402

COINS, NOT_STATED, PARAMETERS = kit_report.COINS, kit_report.NOT_STATED, kit_report.PARAMETERS
NoRecord, Record, ran_with = kit_report.NoRecord, kit_report.Record, kit_report.ran_with
record, record_dir, report = kit_report.record, kit_report.record_dir, kit_report.report

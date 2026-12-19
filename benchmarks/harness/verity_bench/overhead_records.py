"""`verity bench overhead`'s store side: it launches the node side (`overhead_node.sh`, `overhead_node`) as a recorded
`research run` on one GPU of a node, stores a finished sweep's points as a versioned art, labels a timed run of record, and
renders the table of γ from labelled runs alone.

A record is named in the store, never in code (`served_table`'s rule): the current points of a card, model and precision
are the newest art of kind `POINTS_KIND` labelled `run_of_record=overhead-points` and not `superseded_by` a newer one; a run
of record is a run labelled `run_of_record=overhead`.

**The source check** (`of_record`): an overhead of record comes only from a labelled run of the door. A
γ stands when its run is labelled, ran the door's node job as the door launches it (`door_why`), passed with exit 0 from a
clean tree, wrote an `overhead.json` of `RUN_SCHEMA` the
node side found nothing against, was timed at the points of an art of record that nothing supersedes, ran its arm's cubin
from the `art:` it was sent (`run --cubin ART`; the art's bytes a binary the run's SASS gate passed, `cubin_why`; a cubin
built in the run is development only), and its own point passed the door's rules (`overhead.point_whys`: every linear timed, at least 20 paired reps, an
interval within ±5%, the cross-check, the arm's reference verifier accepting every row: run by the node job on its own
transcript, so the developer's side's word, its `checked_by` `piece`, `not recorded` for a run that predates the field). `table` refuses every other
figure and says why; a reader of γ outside this package (the protocol table, the one-pager, a goal) takes it from
`verity bench overhead table --json`, whose rows carry `of_record` and `why`.

**What a figure says of itself**: the table states what every γ is over (`overhead.covers`, its `covers`), and each row
carries the note of its own run (`overhead.y_note`: its `commits_y` and `note`, in both rendered tables' last column), so a
γ whose arm timed no y tree is never quoted as one that did.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import tempfile
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from verity_bench import jobs, kit, settings
from verity_bench.kit_report import NOT_RECORDED, PIECE
from verity_bench import overhead as O
from verity_bench.served_table import RUN_OF_RECORD, SUPERSEDED_BY, records

POINTS_RECORD, RUN_RECORD = "overhead-points", "overhead"
POINTS_KIND = "verity-bench-overhead-points/v1"
BY = "benchmarks"
NODE_JOB = "benchmarks/harness/overhead_node.sh"
#: the options the door gives each node job (`launch_points`, `launch_run`); the node job sets the rest itself
DOOR_OPTIONS = {"points": {"--card", "--model", "--precision"},
                "run": {"--card", "--scheme", "--points", "--points-art", "--point", "--cubin", "--cubin-art",
                        "--keep-reports"}}
#: the variables a run of the door sets with `--env` (`launch_argv`): its interpreter, and whether it is a trial; any other
#: could change what the node job runs
DOOR_ENV = frozenset({"VERITY_BENCH_VENV", kit.TRIAL})
#: the run's bound, which its GPU lease enforces too: the sweep's and a timed run's
MINUTES = {"points": 150, "run": 60}
CENSUS = Path("calibration/census")
#: the reading of each census line the table quotes: the data sheet's figure, beside the card's own (`readings`)
READING = "datasheet"
DATACENTER, WORLD = "dc-12500-machines-600s", "world-inference-2027"
#: the one conversion from FLOP to Boolean gates, with its source and status
GATES = Path("calibration/slowdown/data/hardware.toml")
#: the table a research run of `table` keeps beside its result, relative to the run's directory (`record`)
TABLE = "out/overhead-table.json"
#: the line under each γ table: who ran the check a γ of record needs, and under what coins
REFERENCE_VERIFIER = (f"A γ of record needs its arm's reference verifier to accept every row; `checked by` `{PIECE}`: the "
                      "node job runs it (`verify.py --every-row`) on the node's own transcript, a replay that recomputes "
                      "the scheme in the clear, so its accept is the developer's side's word, not an audit. `overhead.json` "
                      "records no coins of it: the arm's verifier writes what it drew under the run's `verdicts/`.")
#: the unit of every γ `record` writes
GAMMA_UNIT = "busy SM-seconds over stock's, less one: a fraction, not a percent"
#: each model as the words that open its member, `MODEL-CARD` (`measurements`)
MEMBER_MODEL = {"llama3.1-70b": "llama-3.1-70b", "llama3.2-1b": "llama-3.2-1b"}

Executor = Callable[[Sequence[str], Path], int]


def _execute(argv: Sequence[str], root: Path) -> int:
    return subprocess.run(list(argv), cwd=root, check=False).returncode


def launch_argv(root: Path, node: str, minutes: float, job: Sequence[str], sends: Sequence[Path] = (), *,
                gpu: str | None = None, cores: str | None = None) -> list[str]:
    """The node side as a `research run` on one GPU of `node` (the GPU `gpu` and the CPUs `cores`, where given), from this
    checkout."""

    env = [f"VERITY_BENCH_VENV={v}"] if (v := settings.VERITY_BENCH_VENV) else []
    env += [f"{kit.TRIAL}=1"] if kit.is_trial() else []
    return ["research", "run", "--on", node, "--project", "verity", "--campaign", "overhead",
            "--source", str(root), "--cwd", "source", "--timeout", f"{minutes:g}m", "--require-result",
            *[x for f in sends for x in ("--send", str(f))], *[x for e in env for x in ("--env", e)],
            "--", *kit.lease(1, minutes, on=gpu, cores=cores), "bash", NODE_JOB, *job]


def launch_points(root: Path, node: str, card: str, model: str, precision: str, minutes: float | None = None,
                  execute: Executor | None = None, *, gpu: str | None = None, cores: str | None = None) -> int:
    job = ["points", "--card", card, "--model", model, "--precision", precision]
    return (execute or _execute)(launch_argv(root, node, minutes or MINUTES["points"], job, gpu=gpu, cores=cores), root)


def launch_run(store: Any, root: Path, node: str, card: str, scheme: str, point: str, points: str | None = None,
               minutes: float | None = None, execute: Executor | None = None, cubin: str | None = None, *,
               model: str = O.KERNEL_MODEL, gpu: str | None = None, cores: str | None = None,
               keep_reports: bool = False) -> int:
    """A scheme's timed run at the card's and `model`'s points of record (or the art `points`, which must be theirs), which
    it ships to the node with the art `cubin`, the one cubin the scheme's arm loads (without it the run is development
    only); with `keep_reports`, a profiling pass that keeps its Nsight reports in `$OUT` and is never of record."""

    if cubin is not None:
        if O.scheme(scheme).arm is None:
            raise ValueError(f"--cubin: {scheme} has no arm to load it")
        try:
            payload = store.get_manifest(cubin).payload
        except Exception as ex:
            raise ValueError(f"--cubin {cubin} isn't in the store ({type(ex).__name__}: {ex})") from ex
        if getattr(payload, "type", None) != "file":
            raise ValueError(f"--cubin {cubin} isn't one file: it names the art of the one cubin the arm loads")
    else:
        O.scheme(scheme)
    art = points or current_points(store, card, model)
    if art is None:
        raise ValueError(f"no points of record for the {card} and {model}: run `verity bench overhead points --model {model} "
                         f"--on NODE` on a node with the {card}, then `verity bench overhead points --store RUN`")
    held = {k: store.get_manifest(art).meta.get(k) for k in ("card", "model")}
    if held != {"card": card, "model": model}:
        raise ValueError(f"{art} holds the points of the {held['card']} and {held['model']}, not the {card} and {model}")
    with tempfile.TemporaryDirectory() as tmp:
        sent = [Path(tmp) / "points.json"]
        shutil.copyfile(store.fetch(art), sent[0])
        job = ["run", "--card", card, "--scheme", scheme, "--points", "points.json", "--points-art", art, "--point", point]
        if cubin is not None:
            (Path(tmp) / "cubin").mkdir()
            sent.append(Path(store.fetch(cubin, Path(tmp) / "cubin")))
            job += ["--cubin", sent[-1].name, "--cubin-art", cubin]
        if keep_reports:
            job.append("--keep-reports")
        return (execute or _execute)(launch_argv(root, node, minutes or MINUTES["run"], job, sent, gpu=gpu, cores=cores),
                                     root)


# ---- reading the store -------------------------------------------------------------------------------------------------------


def door_why(attempt: Mapping, run: str, sub: str) -> str | None:
    """Why `run` isn't a run of the door's `sub`: its command isn't the node job `bash NODE_JOB sub` with the door's options
    (`DOOR_OPTIONS`), under the gpu-lease that holds its GPU (the door's own, or `research run --gpus`'s) or alone, or it set
    a variable with `--env` the door doesn't (`DOOR_ENV`); what `research run` records in every job's `params.env`
    (`research.result.env_defaults`) is admitted at its default alone."""
    from research.result import env_defaults

    argv = [str(x) for x in attempt.get("argv") or []]
    cmd = argv[argv.index("--") + 1:] if argv[:1] == ["gpu-lease"] and "--" in argv else argv
    options = {x.partition("=")[0] for x in cmd[3:] if x.startswith("-")}
    if cmd[:3] != ["bash", NODE_JOB, sub] or options - DOOR_OPTIONS[sub]:
        return (f"{run} isn't a run of the door: it ran `{shlex.join(argv)[:300]}`, not `bash {NODE_JOB} {sub}` with the "
                f"door's options (launch it with `verity bench overhead {sub}`)")
    env, defaults = (attempt.get("params") or {}).get("env") or {}, env_defaults({})
    if extra := sorted(k for k, v in env.items() if k not in DOOR_ENV and defaults.get(k) != v):
        return f"{run} set {', '.join(extra)} with --env, which a run of the door doesn't: it sets only {', '.join(sorted(DOOR_ENV))}"
    return None


def run_files(store: Any, run: str, sub: str) -> tuple[dict | None, str]:
    """A run's attempt and its run files' art, or (None, why) when it isn't a passing run of the door's `sub` from a clean
    tree."""

    attempt = store.get_attempt(run)
    if attempt is None:
        return None, f"{run} is not in the store or on its remote"
    if why := door_why(attempt, run, sub):
        return None, why
    status, source, out = attempt.get("status") or {}, attempt.get("source") or {}, attempt.get("outputs") or {}
    if status.get("validation") != "passed" or status.get("rc") != 0 or source.get("dirty"):
        return None, (f"{run} isn't a passing run from a clean tree (validation {status.get('validation')}, rc "
                      f"{status.get('rc')}, dirty {bool(source.get('dirty'))})")
    files = out.get("run_files") or out.get("run_record")
    if not files:
        return None, f"{run} kept no run files"
    return attempt, files


def _json(store: Any, files: str, path: str) -> dict:
    return json.loads((Path(store.fetch(files, paths=[path])) / path).read_text())


def trial_why(store: Any, attempt: Mapping, run: str) -> str | None:
    """Why `run` is never of record as a trial: its result says ``trial`` or its attempt set `kit.TRIAL`; or why its
    result can't tell. The result is the attempt's `result` art, whose meta is the run's `kit.RESULT`: its run files
    hold only the files it lists."""

    art = (attempt.get("outputs") or {}).get("result")
    if not art:
        return f"{run} has no result art, so not whether it is a trial"
    try:
        result = store.get_manifest(art).meta
    except Exception as ex:  # noqa: BLE001 - the store's NotFound, named in the why
        return f"{run}'s result {art} can't be read ({type(ex).__name__}: {ex}), so not whether it is a trial"
    return kit.trial_why(run, attempt, result)


def current_points(store: Any, card: str, model: str = O.KERNEL_MODEL, precision: str = "fp8") -> str | None:
    """The points art of record of a card, model and precision: the newest such art labelled, and not superseded."""

    found = [art for art in records(store).get(POINTS_RECORD, []) if art.startswith("art:")
             and {k: store.get_manifest(art).meta.get(k) for k in ("card", "model", "precision")}
             == {"card": card, "model": model, "precision": precision} and not kit.superseded(store, art)]
    return max(found, key=lambda art: store.get_manifest(art).meta.get("version", 0), default=None)


def of_record(store: Any, run: str) -> tuple[dict | None, list[str]]:
    """A run's `overhead.json` and why it can't stand as a whole (each point's own whys are in it), or (None, whys)."""

    attempt, files = run_files(store, run, "run")
    if attempt is None:
        return None, [files]
    try:
        doc = _json(store, files, "out/overhead.json")
    except (OSError, ValueError, KeyError) as ex:
        return None, [f"{run} has no readable out/overhead.json ({type(ex).__name__}: {ex})"]
    whys = [why] if (why := trial_why(store, attempt, run)) else []
    if doc.get("schema") != O.RUN_SCHEMA:
        whys.append(f"{run}'s overhead.json is {doc.get('schema')!r}, not {O.RUN_SCHEMA}")
    if RUN_RECORD not in [lab.value for lab in store.labels(run, key=RUN_OF_RECORD)]:
        whys.append(f"{run} isn't labelled {RUN_OF_RECORD}={RUN_RECORD}")
    whys += doc.get("whys") or []
    art = str(doc.get("points_art") or "")
    if not art.startswith("art:"):
        whys.append("its points come from no stored art")
    else:
        m = store.get_manifest(art)
        if POINTS_RECORD not in [lab.value for lab in store.labels(art, key=RUN_OF_RECORD)]:
            whys.append(f"its points {art} aren't of record")
        if later := kit.superseded(store, art):
            whys.append(f"its points {art} are superseded by {', '.join(later)}: time it at the current points")
        if m.payload is None or m.payload.sha256 != doc.get("points_sha256"):
            whys.append(f"the points it was timed at aren't {art}'s")
    if (arm := doc.get("arm")) and str(arm.get("cubin_art") or "").startswith("art:") and (why := cubin_why(store, arm)):
        whys.append(why)
    return doc, whys


def cubin_why(store: Any, arm: Mapping) -> str | None:
    """Why the arm's `cubin_art` isn't a binary the run's SASS gate passed (its bytes, by sha256), or None."""

    art = arm["cubin_art"]
    try:
        m = store.get_manifest(art)
    except Exception as ex:  # noqa: BLE001 - the store's NotFound, named in the why
        return f"its cubin {art} isn't in the store ({type(ex).__name__}: {ex})"
    blobs = {sha for sha, _ in m.payload.blobs()} if m.payload else set()
    if not blobs & {b.get("sha256") for b in arm.get("gated") or [] if b.get("ok")}:
        return f"its cubin {art} isn't a binary the run's SASS gate passed"
    return None


def gamma_rows(store: Any) -> list[dict]:
    """Every (scheme, card, model, point)'s γ from the newest labelled run that times it, of record or with why not."""

    best: dict[tuple, dict] = {}
    for run in records(store).get(RUN_RECORD, []):
        if run.startswith("art:"):
            continue
        doc, whys = of_record(store, run)
        if doc is None:
            best.setdefault(("?", "?", "?", run), {"scheme": None, "card": None, "model": None, "point": None, "run": run,
                                                   "of_record": False, "why": "; ".join(whys)})
            continue
        for name, p in (doc.get("points") or {}).items():
            arm = doc.get("arm")
            row = {"scheme": doc.get("scheme"), "card": doc.get("card"), "model": doc.get("model"), "point": name,
                   "m": p.get("m"), "run": run,
                   "points_art": doc.get("points_art"), "gamma": p.get("gamma"), "gamma_least_sm": p.get("gamma_least_sm"),
                   "gamma_weight_side_bound": p.get("gamma_weight_side_bound"), "aa": p.get("aa"),
                   "epsilon": p.get("epsilon"), "perplexity": p.get("perplexity"), "gate": p.get("gate"),
                   "linears": p.get("linears"), "commits_y": None if arm is None else bool(arm.get("commits_y")),
                   "note": O.row_note(arm, doc.get("card")),
                   "checked_by": "—" if arm is None else p.get("checked_by") or NOT_RECORDED}
            why = whys + list(p.get("whys") or [])
            row |= {"of_record": not why, "why": "; ".join(why) or None}
            best[(row["scheme"], row["card"], row["model"], name)] = row
    return [best[k] for k in sorted(best, key=lambda k: tuple(map(str, k)))]


# ---- writing the store -------------------------------------------------------------------------------------------------------


def store_points(store: Any, run: str, by: str = BY) -> str:
    """A finished sweep's points.json as the next version of its card's, model's and precision's points art, labelled of
    record; the version it replaces is labelled `superseded_by` it."""

    attempt, files = run_files(store, run, "points")
    if attempt is None or (why := trial_why(store, attempt, run)):
        raise ValueError(files if attempt is None else why)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(store.fetch(files, paths=["out/points.json"])) / "out" / "points.json"
        doc = json.loads(path.read_text())
        if doc.get("schema") != O.POINTS_SCHEMA or doc.get("error") or None in (doc.get("c"), doc.get("l")):
            raise ValueError(f"{run}'s points.json isn't a finished sweep: {doc.get('error') or doc.get('schema')}")
        if doc.get("rule") != O.RULE:
            raise ValueError(f"{run} swept under the rule {doc.get('rule')}, not the door's {O.RULE}")
        prior = current_points(store, doc["card"], doc["model"], doc["precision"])
        version = 1 + (store.get_manifest(prior).meta.get("version", 0) if prior else 0)
        meta = {k: doc[k] for k in ("card", "model", "precision", "c", "l")} | {"run": run, "version": version,
                                                                              "supersedes": prior}
        copy = Path(tmp) / "points.json"
        shutil.copyfile(path, copy)
        art = store.put_artifact(POINTS_KIND, meta, file=copy)
    store.push(art)
    store.add_label(art, RUN_OF_RECORD, POINTS_RECORD, by=by)
    if prior:
        store.add_label(prior, SUPERSEDED_BY, art, by=by)
    store.push_labels([art, *([prior] if prior else [])])
    return art


def record_run(store: Any, run: str, by: str = BY) -> list[str]:
    """Labels a timed run of record when the run as a whole stands; returns its points' whys (a point that doesn't stand
    stays in the table, refused, with its why)."""

    doc, whys = of_record(store, run)
    whys = [w for w in whys if not w.endswith(f"isn't labelled {RUN_OF_RECORD}={RUN_RECORD}")]
    if doc is None or whys:
        raise ValueError(f"{run} can't be of record: {'; '.join(whys)}")
    store.add_label(run, RUN_OF_RECORD, RUN_RECORD, by=by)
    store.push_labels([run])
    return [f"{n}: {'; '.join(p['whys'])}" for n, p in (doc.get("points") or {}).items() if p.get("whys")]


# ---- the table ---------------------------------------------------------------------------------------------------------------


def census(root: Path) -> dict:
    """The stated parameters the table scales γ by: the census's datacenter and world, each card's datasheet rate, and the
    one FLOP-to-gates conversion."""

    def ids(name: str) -> dict:
        return {d["id"]: d for d in json.loads((root / CENSUS / name).read_text())}

    deployments, world, hardware = ids("deployments.json"), ids("adversary.json"), ids("hardware.json")
    dc = deployments[DATACENTER]
    gates = tomllib.loads((root / GATES).read_text())["units"]
    return {"datacenter": DATACENTER, "gpus": dc["machines"] * dc["gpus_per_machine"], "window_s": dc["window_s"],
            "world": WORLD, "world_flop_per_year": world[WORLD]["total_flop"],
            "flop_per_s": {c.gpu: next(r for r in hardware[c.datasheet]["readings"] if r["name"] == READING)["flop_per_second"]
                           for c in O.DOOR},
            "gates_per_flop": gates["gates_per_flop"]["value"],
            "gates_basis": f"{GATES} units.gates_per_flop ({gates['gates_per_flop']['status']}, {gates['basis']})"}


def build(store: Any = None, *, root: Path | None = None, local_only: bool = False) -> dict:
    root = root or jobs.repository_root()
    completion = jobs.StoreCompletion(store, root=root, local_only=local_only)
    if not local_only:
        completion.pull_labels()
    rows = gamma_rows(completion.store)
    c = census(root)
    for row in rows:
        g = (row.get("gamma") or {}).get("gamma")
        sch = O.SCHEMES.get(row["scheme"] or "")
        if row["of_record"] and g is not None and sch is not None and sch.arm:
            row["periods"] = O.periods(g, c["gpus"], c["window_s"], c["world_flop_per_year"], c["flop_per_s"][row["card"]],
                                       c["gates_per_flop"])
    return {"schema": "verity-bench/overhead-table/v1", "census": c, "covers": O.covers(), "rows": rows}


#: what a metric's row says of its readings: ``own``, the kernel model's on the row's card is the metric's own reading;
#: ``members``, every reading is a member
READINGS = ("own", "members")


def metric_row(row: str) -> tuple[str, str, str, bool]:
    """A metric's row, ``scheme/card/point own`` or ``scheme/card/point members``: its scheme, card and point, and whether
    it has an own reading; ValueError otherwise."""
    where, _, readings = row.partition(" ")
    parts = where.split("/")
    if len(parts) != 3 or readings not in READINGS:
        raise ValueError(f"metric row {row!r} is not 'scheme/card/point {' or '.join(READINGS)}'")
    return parts[0], parts[1], parts[2], readings == "own"


def measurements(table: Mapping, metrics: Mapping[str, str]) -> list[dict]:
    """The measurements `record` writes: for each of `metrics`, an id for the γ of a row (`metric_row`), and for each
    model that row's γ of record with its interval (the kernel model's on the row's card as the metric's own reading
    where the row says ``own``, every other as its `member`, `MEMBER_MODEL`'s words and the card), measured, held to the
    scheme gate (`overhead.GAMMA_MAX`) as its target, from its run and its points' art, with its note, whether its run
    timed y's commitment (`commits_y`, where the row says) and what the γ is over; where the table has no γ of record
    there, no value and why."""

    rows = {(r["scheme"], r["card"], r["model"], r["point"]): r for r in table["rows"]}
    out = []
    for name, row in metrics.items():
        scheme, card, point, has_own = metric_row(row)
        for model in O.MODELS:
            own = has_own and model == O.KERNEL_MODEL
            r = rows.get((scheme, card, model, point))
            g = (r or {}).get("gamma") or {}
            m: dict[str, Any] = {"name": name, "unit": GAMMA_UNIT, "mark": "measured", "target": O.GAMMA_MAX,
                                 "extra": {"covers": table["covers"] if model == O.KERNEL_MODEL else O.covers(model)}}
            if not own:
                m["member"] = f"{MEMBER_MODEL[model]}-{card}"
            if r is None or not r["of_record"] or g.get("gamma") is None:
                why = (r or {}).get("why") or (f"no labelled run times {scheme} at {card}'s {point}"
                                               + ("" if own else f" on {model}") + f" (`{RUN_OF_RECORD}={RUN_RECORD}`)")
                out.append(m | {"value": None, "why": f"no γ of record: {why}"})
                continue
            verdict = "within target" if g["gamma"] <= O.GAMMA_MAX else "over target"
            out.append(m | {"value": g["gamma"], "interval": g.get("ci95"), "verdict": verdict,
                            "inputs": [r["run"], r["points_art"]],
                            "extra": m["extra"] | ({"note": r["note"]} if r.get("note") else {})
                            | ({"commits_y": r["commits_y"]} if r.get("commits_y") is not None else {})})
    return out


def record(table: Mapping, metrics: Mapping[str, str]) -> None:
    """Writes a table (`build`) into this research run's result (`kit.writer`): the table as `TABLE`, named a measurement
    file and the validation's evidence, the runs of record it read in the fingerprint, `measurements` under `metrics`' ids,
    and the validation: passed when each metric has a γ of record of its own, else failed, naming those without one."""

    writer = kit.writer(settings.RESEARCH_RUN_DIR)
    kept = writer.out / TABLE
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    writer.fingerprint(benchmark="overhead", runs=sorted({r["run"] for r in table["rows"] if r["of_record"]}))
    writer.measurement_file(TABLE)
    written = measurements(table, metrics)
    for m in written:
        writer.measurement(**m)
    own = [m for m in written if "member" not in m]
    missing = [m["name"] for m in own if m["value"] is None]
    detail = (f"{len(own) - len(missing)} of {len(own)} metrics have a γ of record (the source check, `of_record`)"
              + (f"; none for {', '.join(missing)}" if missing else ""))
    writer.validation("failed" if missing else "passed", "verity_bench.overhead_records.of_record", detail, [TABLE])


def _g(x: Mapping | None) -> str:
    if not x or x.get("gamma") is None:
        return "—"
    ci = x.get("ci95")
    return f"{x['gamma']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")


def _eps(e: Mapping | None) -> str:
    if not e:
        return "—"
    if "why" in e:
        return f"— ({e['why']})"
    worst = max((eps for v in e.values() if isinstance(v, Mapping) and (eps := v.get("epsilon")) is not None),
                default=None)
    return "—" if worst is None else f"≤ {worst:.3g} (worst linear)"


def render(table: Mapping) -> str:
    rows = table["rows"]
    out = _section(table["census"], [r for r in rows if r["model"] in (O.KERNEL_MODEL, None)], table["covers"])
    for model in O.MODELS:
        if model != O.KERNEL_MODEL:
            own = [r for r in rows if r["model"] == model]
            out += f"\n## {model}\n\n" + (_section(table["census"], own, O.covers(model)) if own else
                                           f"No labelled run times {model} (`{RUN_OF_RECORD}={RUN_RECORD}`): it has no γ.\n")
    return out


def _section(c: Mapping, rows: list[dict], covers: str) -> str:
    lines = ["| Scheme | Card | Point | m | γ, × stock − 1 [95% CI] | over least-SM stock | weight side bound | A/A | ε | γ ≤ 10 | Reference verifier checked by | Run | Note |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    refused = []
    for r in rows:
        if not r["of_record"]:
            refused.append(r)
            continue
        gate = r.get("gate") or {}
        lines.append(f"| {r['scheme']} | {r['card']} | {r['point']} | {r['m']} | {_g(r['gamma'])} | {_g(r['gamma_least_sm'])} "
                     f"| {_g(r['gamma_weight_side_bound'])} | {_g(r['aa'])} | {_eps(r['epsilon'])} | "
                     f"{'yes' if gate.get('passes') else 'no'} | {r.get('checked_by') or NOT_RECORDED} | {r['run']} | {r.get('note') or ''} |")
    lines += ["", covers,
              "", REFERENCE_VERIFIER,
              "", (f"Per monitoring period, over all compute: the {c['datacenter']} datacenter's {c['gpus']:,} GPUs in "
                   f"{c['window_s']} s windows, spending the share γ/(1+γ) of its compute on proving, and the world's "
                   f"{c['world_flop_per_year']:.3g} FLOP a year of useful work ({c['world']}), to which proving adds γ times it. "
                   "γ is measured on one card at one operating point; every total is scaled from it, not proved. Gates at "
                   f"{c['gates_per_flop']:g} a FLOP ({c['gates_basis']}); the datacenter's FLOP at its card's rate under the census line's `{READING}` reading."), "",
              "| Scheme | Card | Point | Share | Time period | DC GPU-hours | DC gates | World FLOP | World gates | Note |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        if p := r.get("periods"):
            for n in ("window", *O.PERIODS_H):
                q = p[n]
                lines.append(f"| {r['scheme']} | {r['card']} | {r['point']} | {p['share']:.2%} | {n} | "
                             f"{q['datacenter_gpu_h']:.3g} | {q['datacenter_gates']:.3g} | {q['world_flop']:.3g} | "
                             f"{q['world_gates']:.3g} | {r.get('note') or ''} |")
    if refused:
        lines += ["", "Refused (not of record):", ""]
        lines += [f"- {r['scheme']} at {r['card']} {r['point']} (run {r['run']}): {r['why']}" for r in refused]
    return "\n".join(lines) + "\n"

"""Run serving phases, each with a process and time limit. Close and replay can share both.
A work directory can retain builds by digest, checkpoints by configuration and recordings by job.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import functools
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.serving import batching, hook_control, hub, storage, traffic
from benchmarks.serving.artifacts import write_json
from benchmarks.serving.comparison import output_pattern, pairing_failure, plan_issue, stock_stability
from benchmarks.serving.evidence import replay_evidence
from benchmarks.serving.protocol import ServingTrial, measurement_window, rate_plan, traffic_arguments

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PHASES = ("cpu", "build", "ties", "checkpoint", "plain", "settings", "record", "close", "replay", "figures")
DEFAULT = PHASES[1:]
MINUTES = {"cpu": 15, "build": 40, "ties": 15, "checkpoint": 40, "plain": 60, "settings": 60, "record": 60, "close": 20,
           "replay": 60, "figures": 5}
"""Each phase's time box, in minutes, unless TIMEOUTS gives another."""
GRACE_S = 180.0
"""How long a phase told to end has to stop the servers it launched (benchmark.py's `stop` gives each 120 s) before its group
is killed."""
KINDS = ("selectors", "stock")
"""The two builds: the canonical selectors, and vLLM's own cooperative top-k for the plain arm."""


def module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@functools.cache
def benchmark() -> Any:
    return module("serving_benchmark", HERE / "benchmark.py")


@functools.cache
def build_ext() -> Any:
    return module("dsa_topk_build_ext", ROOT / "adapters/vllm/serving_kernels/dsa_topk/build_ext.py")


@functools.cache
def generator() -> Any:
    """checkpoint.py, which writes a generated checkpoint."""
    return module("serving_checkpoint", HERE / "checkpoint.py")


def supported() -> dict[str, Any]:
    """Resolve single-level configuration inheritance before choosing the build or checkpoint path."""
    from verity_vllm.configuration import resolve_entry

    entries = tomllib.loads((ROOT / "adapters/vllm/supported.toml").read_text())
    return {name: resolve_entry(entries, name) for name in entries}


def configuration(name: str) -> str:
    """``name``, else supported.toml's one configuration; exits naming them where neither is."""
    names = sorted(supported())
    if name in names or (not name and len(names) == 1):
        return name or names[0]
    sys.exit(f"CONFIGURATION={name!r}: name one of {names}")


@contextlib.contextmanager
def locked(path: Path) -> Iterator[None]:
    """Held while another job holding ``path`` waits: one job makes a thing in WORK at a time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def put(made: Path, final: Path) -> None:
    """``made`` (beside ``final``) renamed to ``final``, what stood there removed: a reader finds the old whole or the
    new whole."""
    if final.exists():
        stale = final.parent / f".stale-{final.name}-{os.getpid()}"
        final.rename(stale)
        shutil.rmtree(stale)
    made.rename(final)


# ---- builds -------------------------------------------------------------------------------------------------------

def digests() -> dict[str, str]:
    k = build_ext()
    return {"selectors": k.digest(), "stock": k.stock_digest()}


def build_name(kind: str, digest: str, capability: str) -> str:
    return f"{kind}-{digest[:16]}-cc{capability}"


def held(directory: Path, digest: str, capability: str) -> str | None:
    """Why ``directory`` is not a build of ``digest`` for ``capability``, None where it is."""
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        return f"{directory} holds no manifest.json"
    entry = json.loads(manifest.read_text())["builds"].get(f"cc{capability}")
    if entry is None:
        return f"{manifest} holds no cc{capability} build"
    if entry["digest"] != digest:
        return f"{manifest}'s cc{capability} build is of sources {entry['digest'][:16]}, these are {digest[:16]}"
    library = directory / entry["library"]
    if not library.is_file() or hashlib.sha256(library.read_bytes()).hexdigest() != entry["sha256"]:
        return f"{library} is not the library its manifest names"
    return None


def compile_build(out: Path, kind: str, src: Path | None) -> None:
    """build_ext.py into ``out``."""
    argv = [sys.executable, str(ROOT / "adapters/vllm/serving_kernels/dsa_topk/build_ext.py"), "--out", str(out)]
    subprocess.run(argv + (["--stock"] if kind == "stock" else []) + (["--src", str(src)] if src else []), check=True)


def vllm_sources() -> Path | None:
    """The installed vLLM's own tree, where it holds the selectors' sources; else None, and build_ext.py fetches them."""
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        return None
    src = Path(spec.origin).parents[1]
    return src if (src / "csrc/libtorch_stable/topk.cu").is_file() else None


def capability_of_card() -> str:
    k = build_ext()
    major, minor = k.target(k.card(None))[1]
    return f"{major}.{minor}"


def build(builds: Path, name: str, out: Path, capability: str | None = None) -> dict[str, Any]:
    """Each of `KINDS` for this card in ``builds``: the one there of these sources' digest, else built and put there,
    saying why. Refused, building nothing, where the selectors' sources are not the digest supported.toml names."""
    want = supported()[name]["build"]["extensions"]["canonical-dsa-topk"]
    made = digests()
    if made["selectors"] != want:
        sys.exit(f"the selectors' sources are digest {made['selectors'][:16]}, supported.toml's {name} names "
                 f"{want[:16]}: nothing built")
    capability = capability or capability_of_card()
    result: dict[str, Any] = {}
    for kind in KINDS:
        final = builds / build_name(kind, made[kind], capability)
        with locked(builds / f".{final.name}.lock"):
            why = held(final, made[kind], capability) if final.exists() else f"WORK holds no {final.name}"
            if why is None:
                print(f"{kind}: reused {final}")
                result[kind] = {"path": str(final), "reused": True}
                continue
            others = sorted(p.name for p in builds.glob(f"{kind}-*-cc{capability}") if p != final)
            print(f"{kind}: {why}; building digest {made[kind][:16]}"
                  + (f" (WORK also holds {', '.join(others)}, of other sources)" if others else ""))
            tmp = builds / f".tmp-{final.name}-{os.getpid()}"
            shutil.rmtree(tmp, ignore_errors=True)
            compile_build(tmp, kind, vllm_sources())
            if (bad := held(tmp, made[kind], capability)) is not None:
                sys.exit(f"{kind}: the build is not what it was asked for: {bad}")
            put(tmp, final)
            result[kind] = {"path": str(final), "reused": False}
    write_json(out, result)
    return result


def found(builds: Path, kind: str, capability: Callable[[], str]) -> Path | None:
    """The build of ``kind`` in ``builds`` of these sources' digest: the one there, else the one for this card."""
    digest = digests()[kind]
    there = sorted(builds.glob(f"{kind}-{digest[:16]}-cc*"))
    if len(there) > 1:
        there = [p for p in there if p.name == build_name(kind, digest, capability())]
    return there[0] if len(there) == 1 else None


def nvidia_capability() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "-i", "0"],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


# ---- the checkpoint -----------------------------------------------------------------------------------------------

def pin(repo: str, revision: str) -> dict[str, Any]:
    """adapters/vllm/manifests/checkpoints.json's entry for ``repo`` at ``revision``; exits where it has none."""
    found_ = next((c for c in json.loads((ROOT / "adapters/vllm/manifests/checkpoints.json").read_text())["checkpoints"]
                   if (c["repo"], c["revision"]) == (repo, revision)), None)
    if found_ is None:
        sys.exit(f"adapters/vllm/manifests/checkpoints.json pins no {repo}@{revision}")
    return found_


def private_stage(root: Path, name: str) -> Path:
    """Stable model path for pinned Hub jobs, without sharing files or accepting an existing directory."""
    config = supported()[name]
    source = config["checkpoint"]
    if "repo" in source:
        manifest = pin(source["repo"], source["revision"])
        # vLLM hashes the model path for FlashInfer tuning, but omits its own version.
        identity = json.dumps([config, manifest], sort_keys=True, separators=(",", ":")).encode()
        directory = root / f"verity-checkpoint.{os.getuid()}.{hashlib.sha256(identity).hexdigest()}"
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            pass  # A concurrent job, stale directory or symlink is never ours to use or clean up.
        else:
            return directory
    return Path(tempfile.mkdtemp(prefix="verity-checkpoint.", dir=root))


def stage(directory: Path, name: str, present: bool) -> None:
    """The checkpoint of configuration ``name`` into ``directory``, or ``present`` there, and checked. A hub
    checkpoint's shards are each held to their sha256 in adapters/vllm/manifests/checkpoints.json. A generated one is
    written by checkpoint.py from its base's config.json and tokenizer files, the only files fetched of the base, and
    its shards held to the lengths its tensors make."""
    from verity_vllm.configuration import Generated, Hub, load

    start = time.monotonic()
    c = load(name)
    if isinstance(c.checkpoint.source, Generated):
        try:
            generated(directory, c, present)
        except (ValueError, OSError) as e:
            sys.exit(f"{name}: {e}")
        print(f"{directory}: generated from {c.checkpoint.source.base}'s config.json, in {time.monotonic() - start:.0f} s")
        return
    assert isinstance(c.checkpoint.source, Hub)
    want = pin(c.checkpoint.source.repo, c.checkpoint.source.revision)
    try:
        hub.stage(directory, want, present=present)
    except ValueError as e:
        sys.exit(str(e))


def generated(directory: Path, c: Any, present: bool) -> None:
    """``c``'s generated checkpoint written into ``directory``, or ``present`` there, and checked; ValueError where not."""
    from verity_vllm.configuration import Hub, load

    k = generator()
    if not present:
        base = load(c.checkpoint.source.base).checkpoint.source
        assert isinstance(base, Hub)
        want = pin(base.repo, base.revision)
        from huggingface_hub import snapshot_download

        fetched = Path(tempfile.mkdtemp(prefix="base.", dir=directory.parent))
        try:
            snapshot_download(want["repo"], revision=want["revision"], local_dir=fetched,
                              allow_patterns=["config.json", *k.COPIED])
            k.generate(c.name, fetched, directory)
        finally:
            shutil.rmtree(fetched)
    data = (directory / "config.json").read_bytes()
    if hashlib.sha512(data).hexdigest() != c.checkpoint.config_sha512:
        raise ValueError(f"{directory}/config.json is not {c.name}'s")
    k.check(json.loads(data), directory)


def kept(directory: Path, name: str) -> None:
    """The checkpoint of ``name`` at ``directory`` in WORK: the one there where it passes its check, else staged beside
    it and put there, saying why."""
    with locked(directory.parent / f".{directory.name}.lock"):
        if directory.exists():
            try:
                stage(directory, name, present=True)
                print(f"reused {directory}")
                return
            except SystemExit as e:
                print(f"{directory} fails its check ({e}): staging it again")
        tmp = directory.parent / f".tmp-{directory.name}-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        stage(tmp, name, present=False)
        put(tmp, directory)


# ---- the job ------------------------------------------------------------------------------------------------------

class Killed(Exception):
    """The job was asked to end (SIGTERM or SIGINT)."""


def ask_to_end(signum: int, frame: Any) -> None:
    raise Killed(signal.Signals(signum).name)


def run(argv: Sequence[str], log: Path, seconds: float, env: Mapping[str, str]) -> int | None:
    """``argv`` into ``log`` in a process group of its own; its exit, None where it outran ``seconds`` and its group
    was killed. A `Killed` job kills it first."""
    with log.open("w") as f:
        p = subprocess.Popen(list(argv), stdout=f, stderr=subprocess.STDOUT, env=dict(env), cwd=ROOT,
                             start_new_session=True)
        try:
            return p.wait(seconds)
        except subprocess.TimeoutExpired:
            f.write(f"\nsession: the phase outran its {seconds:g} s and is killed\n")
            return None
        finally:
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(GRACE_S)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(p.pid, signal.SIGKILL)
                    p.wait()


def failure_reason(phase: str, item: dict[str, Any]) -> str:
    """Only refine replay's phase summary. Keep each rank's original refusal and private detail local."""
    reason = item["reason"]
    if phase == "replay" and reason == "launch-diverged":
        first = (item.get("aligned") or {}).get("first_divergence") or {}
        kind = first.get("divergence_kind")
        if kind in ("missing", "extra", "signature", "argument", "layout", "weights", "carried-shape",
                    "carried-value", "prior-value"):
            return f"launch-{kind}"
    return reason


def required_arms(stock: bool, recorder: bool) -> set[str]:
    """Serving evidence needed by the requested strict comparisons."""
    arms: set[str] = set()
    if stock:
        arms.update(("plain", "record"))
    if recorder:
        arms.update(("settings", "record"))
    return arms


@dataclass
class Job:
    """One job's phases: their outputs in ``out``, what persists in ``work`` (None: the job's ``scratch`` alone)."""

    out: Path
    scratch: Path
    work: Path | None
    name: str
    configuration: str
    phases: Sequence[str]
    workloads: str
    blocks: str
    record: str | None = None
    window: str = ""
    response_mode: str = "full"
    prefix_policy: str = "shared"
    prompt_profile: str = "original"
    stock_scheduler: str = "matched"
    server_metrics: str = "off"
    rate: float = 0.0
    rates: str = ""
    timing_seed: int = 0
    resume_every: int | None = None
    compile_once: bool = False
    require_decode_batch: bool = False
    require_turnover: bool = False
    hook_control: bool = False
    require_paired: bool = False
    require_recorder_pairs: bool = False
    require_stable_stock: bool = False
    plain_job: str | None = None
    checkpoint: Path | None = None
    stage_dir: Path | None = None
    cpu_python: str = sys.executable
    minutes: Mapping[str, float] = field(default_factory=dict)
    capability: Callable[[], str] = nvidia_capability
    rows: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def keep(self) -> Path:
        return self.work if self.work is not None else self.scratch

    def build(self, kind: str) -> Path | None:
        if (self.out / "build.json").is_file():
            return Path(json.loads((self.out / "build.json").read_text())[kind]["path"])
        return found(self.keep / "builds", kind, self.capability)

    def staged(self) -> Path:
        """Where the checkpoint is: CHECKPOINT, else WORK's for the configuration, else the job's own."""
        if self.checkpoint is not None:
            return self.checkpoint
        if self.work is not None:
            return self.work / "checkpoints" / self.configuration
        return self.stage_dir or self.scratch / "checkpoint"

    def store(self) -> Path | None:
        """The store ``close``, ``replay`` and ``figures`` read: RECORD's, else this job's; never another job's."""
        store = self.keep / "records" / (self.record or self.name) / "store"
        return store if (store / "record.json").is_file() else None

    def plain(self, arm: str = "plain") -> Path:
        """Where ``plain`` (``settings``) leaves its rows and ``figures`` reads them: PLAIN's job, else this one's."""
        return self.keep / "plain" / (self.plain_job or self.name) / f"{arm}.json"

    def phase(self, name: str) -> tuple[list[str], dict[str, str], list[Path]] | str:
        """Phase ``name``'s command, its environment beyond the job's and what it leaves in WORK; else what it needs
        and no job has left."""
        py, script = sys.executable, str(HERE / "benchmark.py")
        selectors, stock, checkpoint = self.build("selectors"), self.build("stock"), self.staged()
        serving = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   **({"VERITY_VLLM_SELECTORS": str(selectors)} if selectors else {})}
        have_checkpoint = (checkpoint / "config.json").is_file()
        if name == "cpu":
            return [self.cpu_python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/adapters/vllm"], {}, []
        if name == "build":
            return [py, str(HERE / "session.py"), "build", str(self.keep / "builds"), self.configuration,
                    str(self.out / "build.json")], {}, [self.keep / "builds"]
        if name == "checkpoint":
            how = ["--present"] if self.checkpoint is not None else ["--keep"] if self.work is not None else []
            return [py, str(HERE / "session.py"), "stage", *how, str(checkpoint), self.configuration], {}, \
                [checkpoint] if self.work is not None else []
        if name == "ties":
            if selectors is None:
                return "the selectors' build (phase build)"
            return [py, str(HERE / "ties.py"), "--out", str(self.out / "ties"), "--ext",
                    str(selectors)], {}, []
        if not have_checkpoint and name in ("plain", "settings", "record", "replay"):
            return f"the checkpoint at {checkpoint} (phase checkpoint)"
        if name in ("plain", "settings", "record"):
            if name == "plain" and stock is None:
                return "vLLM's cooperative top-k built for the card (phase build)"
            if name != "plain" and selectors is None:
                return "the selectors' build (phase build)"
            trial = ServingTrial(configuration=self.configuration, checkpoint=checkpoint,
                                workloads=self.workloads, prefix_policy=self.prefix_policy,
                                prompt_profile=self.prompt_profile,
                                stock_scheduler=self.stock_scheduler, server_metrics=self.server_metrics,
                                response_mode=self.response_mode, window=self.window,
                                rate=self.rate, rates=self.rates, timing_seed=self.timing_seed)
            destination = self.keep / "records" / self.name / "store"
            args = trial.command(name, self.out / name, stock=stock, store=destination)
            if self.hook_control and name == "record":
                args.append("--hook-control")
            return [py, script, *args], serving, [destination if name == "record" else self.plain(name)]
        store = self.store()
        if store is None and name != "figures":
            return f"a record in {self.keep / 'records'} (phase record{', RECORD=' + self.record if self.record else ''})"
        if name == "close":
            assert store is not None
            return [py, script, "close", "--store", str(store), "--out", str(self.out / "close")], {}, \
                [store / "close.json"]
        if name == "replay":
            assert store is not None
            if selectors is None:
                return "the selectors' build (phase build)"
            partial = ["--partial-close", str(self.out / "close" / "close.json")] if self.partial_close() else []
            resume = ["--resume-every", str(self.resume_every)] if self.resume_every is not None else []
            return [py, script, "replay", "--store", str(store), "--checkpoint", str(checkpoint), "--blocks",
                    self.blocks, "--out", str(self.out / "replay"), *partial, *resume], serving, [store / "replay.json"]
        use_plain = not self.require_recorder_pairs or "plain" in self.phases
        return [py, script, "figures", *(["--store", str(store)] if store else []),
                *(["--plain", str(self.plain())] if use_plain else []),
                *(["--prompt-profile", self.prompt_profile] if self.prompt_profile != "original" else []),
                *(["--rates", self.rates] if self.rates else []),
                *(["--require-paired", self.workloads] if self.require_paired else []),
                *(["--require-recorder-pairs", self.workloads] if self.require_recorder_pairs else []),
                "--settings", str(self.plain("settings")), "--out", str(self.out)], {}, []

    def items(self, name: str) -> list[dict[str, Any]]:
        """The rows phase ``name`` wrote, a workload or epoch each."""
        path = self.out / name / f"{name}.json"
        if not path.is_file():
            return []
        doc = json.loads(path.read_text())
        return doc.get("workloads") or doc.get("epochs") or []

    def partial_close(self) -> bool:
        """Only a completed, mixed advice-cap result permits diagnostic replay of sibling epochs."""
        close = self.rows.get("close", {})
        items = close.get("items") or []
        return (not self.record and self.rows.get("record", {}).get("pass") is True
                and close.get("reason") == "advice-too-long" and close.get("pass") is False
                and any(r.get("pass") is True for r in items)
                and any(r.get("pass") is False for r in items)
                and all(r.get("pass") is True or r.get("reason") == "advice-too-long" for r in items))

    def replay_issue(self, replayed: list[dict[str, Any]]) -> tuple[str, str] | None:
        """Check the current close against the replay and the same recording before scratch cleanup."""
        store = self.store()
        if store is None:
            return benchmark().NO_EVIDENCE, "missing recording after replay"
        record = json.loads((store / "record.json").read_text())
        world = benchmark().named(self.configuration).world
        closed = self.rows["close"]["items"]
        issue = plan_issue(record) or replay_evidence(record["workloads"], closed, replayed, world, store=store)
        if issue:
            return benchmark().NO_EVIDENCE, issue
        if not (self.require_decode_batch or self.require_turnover):
            return None
        from verity_vllm.errors import Refused

        try:
            listed = traffic.workloads(self.workloads, self.rates, self.prompt_profile)
            reports = batching.audit(store, record["workloads"], closed, listed)
        except (OSError, ValueError, KeyError, TypeError, Refused) as e:
            return benchmark().NO_EVIDENCE, f"invalid decode batch evidence: {e}"
        write_json(self.out / "decode_batches.json", reports)
        for report in reports:
            if report["blocks_at_target"] < 2:
                return "decode-batch-short", f"{report['name']} reached target in fewer than two blocks"
            if self.require_turnover and not report["replacement_requests"]:
                return "no-batch-turnover", f"{report['name']} never verified a replacement with a continuing request"
        return None

    def collect_close(self, elapsed: float) -> float | None:
        """Publish close separately. Only count a complete, current report and never bill compilation to replay."""
        store = self.store()
        path = self.out / "close" / "close.json"
        try:
            if store is None:
                raise ValueError("recording missing")
            data = path.read_bytes()
            if data != (store / "close.json").read_bytes():
                raise ValueError("inconsistent close reports")
            report = json.loads(data)
            items, seconds = report["epochs"], report["compile_s"]
            if (not items or report["configuration"] != self.configuration or type(seconds) not in (float, int)
                    or not 0 <= seconds <= elapsed):
                raise ValueError("missing close evidence or invalid duration")
            for r, c in zip(self.rows["record"]["items"], items, strict=True):
                if (r["name"] != c["name"] or type(c["epoch"]) is not int or r["epoch"] != c["epoch"]
                        or type(c["pass"]) is not bool or c["pass"] != (c["reason"] is None)):
                    raise ValueError("inconsistent close row")
        except (KeyError, TypeError, ValueError, OSError):
            self.rows["close"] = benchmark().row("close", False, "no-evidence", "missing or inconsistent close report")
            return None
        bad = next((r for r in items if not r["pass"]), None)
        left = [str(store / "close.json")] if self.work is not None else []
        self.rows["close"] = benchmark().row("close", bad is None, bad and bad["reason"], bad and bad.get("detail"),
                                             seconds, items=items, left=left)
        return seconds

    def go(self, name: str, env: Mapping[str, str]) -> dict[str, Any]:
        combined = name == "replay" and self.compile_once
        got = self.phase(name)
        if isinstance(got, str):
            if combined:
                self.rows["close"] = benchmark().row("close", False, "unmet", f"needs {got}")
            return benchmark().row(name, False, "unmet", f"needs {got}")
        argv, more, leaves = got
        log = self.out / f"{name}.log"
        (self.out / name).mkdir(parents=True, exist_ok=True)
        minutes = self.minutes.get(name, MINUTES[name])
        if combined:
            argv.extend(["--close-out", str(self.out / "close")])
            minutes += self.minutes.get("close", MINUTES["close"])
            self.rows["close"] = benchmark().row("close", False, "killed", "interrupted during close and replay")
        start = time.monotonic()
        print(f"session: {name} (at most {minutes:g} min)", flush=True)
        self.rows[name] = benchmark().row(name, False, "killed", "the job ended inside it")
        rc = RUN(argv, log, minutes * 60, {**env, **more})
        seconds = time.monotonic() - start
        items = self.items(name)
        if combined:
            compile_s = self.collect_close(seconds)
            if compile_s is None:
                reason = "timeout" if rc is None else "no-evidence"
                return benchmark().row(name, False, reason, "incomplete close and replay", items=items, combined_s=seconds)
            seconds -= compile_s
            if rc == 0 and not self.rows["close"]["pass"]:
                return benchmark().row(name, False, "no-evidence", "replay passed a failed close", seconds, items=items)
        doc = {}
        if name in ("plain", "settings") and (self.out / name / f"{name}.json").is_file():
            shutil.copyfile(self.out / name / f"{name}.json", self.out / f"{name}.json")
            doc = json.loads((self.out / f"{name}.json").read_text())
            write_json(self.plain(name), doc)
        left = [str(p) for p in leaves if p.exists() and self.work is not None and p.is_relative_to(self.work)]
        if rc is None:
            return benchmark().row(name, False, "timeout", f"over {minutes:g} min", seconds, items=items, left=left)
        if rc == 0:
            if name == "plain" and self.require_stable_stock:
                expected = traffic.workloads(self.workloads, self.rates, self.prompt_profile)
                problem = stock_stability(doc, expected, prefix_policy=self.prefix_policy, scheduler=self.stock_scheduler)
                if problem:
                    return benchmark().row(name, False, problem, "stock repeat check failed", seconds, items=items, left=left)
            if name == "replay" and self.rows.get("close", {}).get("pass") is True:
                if issue := self.replay_issue(items):
                    return benchmark().row(name, False, *issue, seconds, items=items, left=left)
            return benchmark().row(name, True, None, None, seconds, items=items, left=left)
        bad = next((i for i in items if i["pass"] is False), None)
        if bad is not None:
            return benchmark().row(name, False, failure_reason(name, bad), f"{bad['name']}: {bad['detail']}",
                                seconds, items=items,
                                left=left)
        if (name == "replay" and rc == 1 and self.partial_close()
                and any(i["pass"] is None and i["reason"] == "advice-too-long" for i in items)):
            return benchmark().row(name, False, "partial-close", "an epoch could not close", seconds,
                                   items=items, left=left)
        reason, detail = benchmark().refusal(log, rc)
        required = required_arms(self.require_paired, self.require_recorder_pairs)
        if (name == "figures" and rc == 1 and required and not self.record and not self.plain_job
                and all(self.rows.get(arm, {}).get("pass") is True for arm in required)):
            base = "plain" if self.require_paired else "settings"
            left, record = (self.rows[arm]["items"] for arm in (base, "record"))
            isolated = self.prefix_policy == "isolated"
            pattern = None
            if base == "plain" and self.rows.get("settings", {}).get("pass") is True:
                pattern = output_pattern(left, self.rows["settings"]["items"], record, isolated=isolated)
            reason = pattern or pairing_failure(left, record, isolated=isolated, base=base) or reason
        return benchmark().row(name, False, reason, detail, seconds, items=items, left=left)

    def summary(self) -> dict[str, Any]:
        rows = [self.rows.get(p, benchmark().row(p, None)) for p in self.phases]
        s = {"configuration": self.configuration, "job": self.name, "work": str(self.work) if self.work else None,
             "phases": rows, "ok": bool(rows) and all(r["pass"] is True for r in rows)}
        write_json(self.out / "summary.json", s)
        return s

    def __call__(self, env: Mapping[str, str]) -> int:
        try:
            ended: str | None = None
            required = required_arms(self.require_paired, self.require_recorder_pairs)
            for name in self.phases:
                if self.compile_once and name == "close" and ended is None:
                    continue  # The following replay process produces both reports.
                # Completed serving comparisons remain independent of offline verification.
                independent = (name == "figures" and ended in ("close", "replay") and bool(required)
                               and not self.record and not self.plain_job
                               and all(self.rows.get(arm, {}).get("pass") is True for arm in required))
                if ended is None or independent or (name == "replay" and ended == "close" and self.partial_close()):
                    self.rows[name] = self.go(name, env)
                else:
                    self.rows[name] = benchmark().row(name, None, "not run", f"{ended} failed")
                if ended is None and self.rows[name]["pass"] is False:
                    ended = name
                self.summary()
        except Killed:
            print(last(self.summary(), self.out))
            return 143
        s = self.summary()
        print(last(s, self.out))
        return 0 if s["ok"] else 1


RUN: Callable[[Sequence[str], Path, float, Mapping[str, str]], int | None] = run
"""How a phase's process runs: `run`."""


def last(s: Mapping[str, Any], out: Path) -> str:
    """The job's last line: its first failure, else that every phase passed."""
    failed = next((r for r in s["phases"] if r["pass"] is False), None)
    if failed is not None:
        return f"session: FAILED {failed['name']}: {failed['reason']}: {failed['detail']}"
    return f"session: every phase passed ({', '.join(r['name'] for r in s['phases'])}); {out}"


def minutes(text: str) -> dict[str, float]:
    """TIMEOUTS, ``phase=minutes,...``."""
    out = {}
    for item in filter(None, text.split(",")):
        name, _, value = item.partition("=")
        if name not in PHASES:
            sys.exit(f"TIMEOUTS: {name!r} is not one of {PHASES}")
        out[name] = float(value)
    return out


def phases(text: str) -> list[str]:
    listed = [p for p in text.replace(",", " ").split() if p] or list(DEFAULT)
    if bad := [p for p in listed if p not in PHASES]:
        sys.exit(f"PHASES: {bad} are not phases; they are {' '.join(PHASES)}")
    return listed


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("job", help="run the phases")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--job", required=True, help="this job's name: its record in WORK is records/NAME")
    s.add_argument("--configuration", default="")
    s.add_argument("--work", type=Path, default=None)
    s.add_argument("--phases", default="")
    s.add_argument("--workloads", default=None)
    s.add_argument("--compile-once", action="store_true",
                   help="use one process and the sum of the time boxes for consecutive close and replay")
    s.add_argument("--sample-storage", action="store_true", help="sample scratch and shared memory space every five seconds")
    s.add_argument("--require-decode-batch", action="store_true",
                   help="require the full requested MTP verification width in two replay blocks per workload")
    s.add_argument("--require-turnover", action="store_true",
                   help="also require a replacement and a continuing request to verify drafts together across blocks")
    s.add_argument("--resume-every", type=int, help="record a boundary every N steps and verify each request spans blocks")
    s.add_argument("--max-concurrency", type=int, help="cap client workers per workload")
    s.add_argument("--hook-control", action="store_true", help="measure before and after trace activation")
    s.add_argument("--require-recorder-pairs", action="store_true",
                   help="require matched settings and recording trials in figures")
    s.add_argument("--require-stable-stock", action="store_true", help="check exact repeats in a stock-only session")
    s.add_argument("--require-paired", action="store_true", help="require every stock and recording series to qualify in figures")
    traffic_arguments(s)
    s.add_argument("--blocks", default="0")
    s.add_argument("--record", default=None)
    s.add_argument("--plain", default=None)
    s.add_argument("--checkpoint", type=Path, default=None)
    s.add_argument("--checkpoint-stage", type=Path, default=Path("/dev/shm"))
    s.add_argument("--cpu-python", default=sys.executable)
    s.add_argument("--timeouts", default="")
    s = sub.add_parser("build", help="the builds for this card in BUILDS, reused by digest or built")
    s.add_argument("builds", type=Path)
    s.add_argument("configuration")
    s.add_argument("out", type=Path)
    s = sub.add_parser("stage", help="the checkpoint staged into DIRECTORY and checked")
    s.add_argument("directory", type=Path)
    s.add_argument("configuration")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--present", action="store_true", help="check the checkpoint already there, fetching nothing")
    g.add_argument("--keep", action="store_true", help="WORK's: reuse the one there where it passes its check")
    s = sub.add_parser("configuration", help="print the configuration the job serves")
    s.add_argument("name", nargs="?", default="")
    a = ap.parse_args(argv)
    if a.command == "configuration":
        print(configuration(a.name))
    elif a.command == "build":
        build(a.builds, a.configuration, a.out)
    elif a.command == "stage":
        (kept if a.keep else lambda d, n: stage(d, n, a.present))(a.directory, a.configuration)
    else:
        return job(a)
    return 0


def job(a: argparse.Namespace) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    name = configuration(a.configuration)
    listed = phases(a.phases)
    workloads = a.workloads or traffic.WORKLOADS
    if a.compile_once or a.resume_every is not None:
        required_phases = ["record", "close", "replay"]
        if a.record or [p for p in listed if p in required_phases] != required_phases:
            option = "--compile-once" if a.compile_once else "--resume-every"
            raise SystemExit(f"{option} needs this job's record, close and replay in order")
    if a.compile_once and ("close", "replay") not in zip(listed, listed[1:]):
        raise SystemExit("--compile-once needs consecutive close and replay")
    if (a.require_decode_batch or a.require_turnover) and a.resume_every is None:
        option = "--require-turnover" if a.require_turnover else "--require-decode-batch"
        raise SystemExit(f"{option} needs --resume-every")
    if a.resume_every is not None:
        if not a.workloads:
            raise SystemExit("--resume-every needs explicit workloads")
        workloads = traffic.resume_workloads(workloads, a.resume_every)
    workloads = traffic.limit_concurrency(workloads, a.max_concurrency)
    rates = rate_plan(workloads, a.rates, a.rate)
    measurement_window(a.window, rates[0] if rates else a.rate, a.response_mode)
    serving = set(listed) & {"plain", "settings", "record"}
    strict = a.require_paired or a.require_recorder_pairs
    requests = (traffic.workloads(workloads, a.rates, a.prompt_profile, require_turnover=a.require_turnover)
                if strict or serving else [])
    if a.hook_control:
        if serving != {"record"} or a.record or a.plain or strict:
            raise SystemExit("--hook-control requires recording as the only serving arm and no prior jobs")
        hook_control.validate(requests, a.prefix_policy, warmup=True)
    if a.require_recorder_pairs:
        required = required_arms(a.require_paired, a.require_recorder_pairs)
        if a.plain or a.record or "figures" not in listed or not required <= set(listed[:listed.index("figures")]):
            raise SystemExit("--require-recorder-pairs needs current settings and record before figures"
                             + (" and current plain for --require-paired" if a.require_paired else ""))
    if a.require_stable_stock and (serving != {"plain"} or a.require_paired or a.plain):
        raise SystemExit("--require-stable-stock needs only the current plain serving arm")
    if strict or a.require_stable_stock:
        if a.require_paired and "figures" not in listed:
            raise SystemExit("--require-paired needs the figures phase")
        counts = Counter(w.name for w in requests)
        if any(count < 2 for count in counts.values()):
            raise SystemExit("strict checks need at least two repeats of each workload")
    scratch = Path(tempfile.mkdtemp(prefix="verity-session."))
    made = [scratch]
    signal.signal(signal.SIGTERM, ask_to_end)
    signal.signal(signal.SIGINT, ask_to_end)
    try:
        stage_dir = None
        if a.checkpoint is None and a.work is None:
            stage_dir = private_stage(a.checkpoint_stage, name)
            made.append(stage_dir)
        session = Job(out=a.out, scratch=scratch, work=a.work, name=a.job, configuration=name, phases=listed,
                   workloads=workloads, blocks=a.blocks, resume_every=a.resume_every, record=a.record, plain_job=a.plain,
                   compile_once=a.compile_once, require_decode_batch=a.require_decode_batch, require_turnover=a.require_turnover,
                   hook_control=a.hook_control, require_paired=a.require_paired, require_recorder_pairs=a.require_recorder_pairs,
                   require_stable_stock=a.require_stable_stock,
                   response_mode=a.response_mode, window=a.window,
                   rate=a.rate, rates=a.rates, timing_seed=a.timing_seed,
                   prefix_policy=a.prefix_policy, prompt_profile=a.prompt_profile,
                   stock_scheduler=a.stock_scheduler, server_metrics=a.server_metrics,
                   checkpoint=a.checkpoint, stage_dir=stage_dir, cpu_python=a.cpu_python,
                   minutes=minutes(a.timeouts))
        if not a.sample_storage:
            return session(os.environ)
        with storage.monitor(a.out, scratch, stage=stage_dir) as diagnostics:
            return session({**os.environ, **diagnostics})
    finally:
        for p in made:
            shutil.rmtree(p, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

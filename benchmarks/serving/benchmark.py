"""What recording costs vLLM's serving, how much of the replay aligns with the plan, and how many calls the proof
backend's precheck accepts, one command a phase: ``plain`` and ``record`` serve a list of small workloads on one engine
start each, the plain arm stock vLLM and the recording arm with the adapter, each workload its own epoch; ``close``
compiles each recorded epoch from the store's files alone; ``replay`` replays and aligns each on a second engine, writing
its launch stream, which ``align`` aligns again with no engine; ``figures`` puts them together. Each writes
``OUT/<command>.json``, a row a workload or epoch: ran, pass, reason, detail, seconds; it continues past a refused one,
and exits 1 where any was. `BENCHMARK` is `verity bench serving`: each pass served by stock, an arm (`ARMS`) and
stock again, interleaved, then close and replay over the recorded passes."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import asdict, replace
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import Any

from benchmarks import workload as W
from benchmarks.serving import batching, emissions, hook_control, margins
from benchmarks.serving.artifacts import Publisher, posted as posted, write_json
from benchmarks.serving.baseline import SCHEDULERS, STOCK as STOCK, stock
from benchmarks.serving.evidence import (Unmatched, has_request_digests, paired, repeat_issues,
                                         replay_evidence, replay_gap, replay_totals, trials, unshown as unshown)
from benchmarks.serving.client import drive
from benchmarks.serving.transport import Loopback
from benchmarks.serving.prompts import PROFILES, encoder
from benchmarks.serving.comparison import COMPARISONS, compare, plan_issue
from benchmarks.serving.telemetry import DIAGNOSTICS
from benchmarks.serving.protocol import (PREFIX_POLICIES, RESPONSE_MODES, ServingTrial, Window, isolate as isolate,
                                         measurement_window, rate_plan, traffic_arguments)
from benchmarks.serving.traffic import (EVERY_STEPS, WORKLOADS, Traffic, Workload as Workload, engine_groups, passes,
                                        request_digest as request_digest, request_hashes as request_hashes, workloads)
from benchmarks.bench import Benchmark, Guard, Measured, Number, Parameter, Refused, digests

def refusal(log: Path, rc: object, start: int = 0) -> tuple[str, str]:
    """The last refusal ``log`` names past byte ``start``, as (reason, detail), else (``exit rc``, its last line)."""
    from verity_vllm.errors import REASONS

    text = ""
    if log.is_file():
        with log.open("rb") as f:
            f.seek(start)
            text = f.read().decode(errors="replace")
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    pattern = re.compile(rf"Refused: ({'|'.join(map(re.escape, REASONS))}): (.*)")
    hits = [m for line in lines if (m := pattern.search(line))]
    if hits:
        return hits[-1][1], hits[-1][2][:2000]
    return f"exit {rc}", (lines[-1] if lines else "no output")[:2000]


def row(name: str, passed: bool | None, reason: str | None = None, detail: str | None = None,
        seconds: float | None = None, **more: Any) -> dict[str, Any]:
    """A phase's, workload's or epoch's outcome: ``passed`` None where it did not run."""
    return {"name": name, "ran": passed is not None, "pass": passed, "reason": reason, "detail": detail,
            "seconds": None if seconds is None else round(seconds, 1), **more}


def timed_row(name: str, start: float, failure: tuple[str, str] | None, **more: Any) -> dict[str, Any]:
    reason, detail = failure or (None, None)
    return row(name, failure is None, reason, detail, time.monotonic() - start, **more)


def health(port: int, timeout: float) -> int:
    """Probe only this worker. No environment proxy or redirects."""
    with contextlib.closing(HTTPConnection("127.0.0.1", port, timeout=timeout)) as connection:
        connection.request("GET", "/health")
        with connection.getresponse() as response:
            return response.status


class Server:
    """A served engine on ``port``: its process group, stopped by `stop`."""

    def __init__(self, process: subprocess.Popen, port: int) -> None:
        self.process, self.port = process, port
        self.transport = Loopback(port)

    def post(self, body: Mapping[str, Any], *, window: Window | None = None) -> dict:
        return self.transport.post(body, window=window)

    def alive(self) -> bool:
        if self.process.poll() is not None:
            return False
        try:
            return health(self.port, 10) == 200
        except (OSError, HTTPException):
            return False

    def stop(self) -> None:
        try:
            self.transport.close()
        finally:
            stop(self.process)


def flags(arguments: Mapping[str, Any]) -> list[str]:
    """vLLM's engine arguments as its server's command-line flags: a mapping as JSON, a bool as the flag or its
    ``--no-`` form, None left out."""
    out: list[str] = []
    for key, value in arguments.items():
        flag = "--" + key.replace("_", "-")
        if value is None:
            continue
        if isinstance(value, bool):
            out.append(flag if value else "--no-" + flag[2:])
        elif isinstance(value, Mapping):
            out += [flag, json.dumps(value, sort_keys=True)]
        else:
            out += [flag, str(value)]
    return out


def serving(arguments: Mapping[str, Any], capture_sizes: Sequence[int]) -> dict[str, Any]:
    """The served engine's arguments: ``arguments`` with CUDA graphs captured at ``capture_sizes``, eager where none."""
    if not capture_sizes:
        return {**arguments, "enforce_eager": True}
    compilation = dict(arguments.get("compilation_config") or {})
    return {**arguments, "compilation_config": {**compilation, "cudagraph_capture_sizes": list(capture_sizes)}}


def provenance(configuration: Any, arguments: Mapping[str, Any], checkpoint: Path, seed: int, warmup: bool,
               prefix_policy: str) -> dict[str, Any]:
    """The shared launch contract and observations, collected before starting the server.

    Device inventory describes the host or lease. Worker placement is attested separately by the recorder.
    """
    from verity_measure.result import commit, gpus
    from verity_vllm.configuration import Generated
    from verity_vllm.recorder.trace import versions

    config = (checkpoint / "config.json").read_bytes()
    digest = hashlib.sha512(config).hexdigest()
    if digest != configuration.checkpoint.config_sha512:
        raise ValueError("checkpoint config differs from the serving configuration")
    api = registries().serving(configuration.build.vllm).api
    installed = dict(versions(configuration, api))
    if installed != {"vllm": configuration.build.vllm, **configuration.build.libraries}:
        raise ValueError(f"installed build differs from the serving configuration: {installed}")
    head, dirty = commit()
    try:
        devices, driver = gpus()
    except (OSError, subprocess.CalledProcessError):
        devices, driver = (), None
    source = configuration.checkpoint.source
    if isinstance(source, Generated):
        # Registered sizes are read-only. asdict cannot deepcopy a mapping proxy.
        source = replace(source, sizes=dict(source.sizes))
    return {"commit": head, "dirty": dirty, "configuration": configuration.name, "seed": seed, "warmup": warmup,
            "prefix_policy": prefix_policy, "config_sha512": digest, "layers": json.loads(config)["num_hidden_layers"],
            "checkpoint_source": asdict(source), "installed": installed,
            "inventory": {"devices": list(devices), "driver": driver},
            "engine": {k: v for k, v in stock(arguments).items() if k != "model"}}


def on_path(environ: Mapping[str, str], site: str) -> str:
    """``environ``'s PYTHONPATH with ``site`` first."""
    return os.pathsep.join(p for p in (site, environ.get("PYTHONPATH")) if p)


def environment(base: Mapping[str, str], configured: Mapping[str, str], invariant: tuple[str, str], plugin: str,
                record: str | None, site: str, plain: Mapping[str, str] | None = None) -> dict[str, str]:
    """An arm's server environment. The plain arm's (``record`` None) is ``base`` with no plugin but ``plain``
    (`stock_topk`); the recording arm's adds the configuration's variables, its batch-invariance setting, the recorder
    plugin's variable ``plugin`` set to ``record`` and ``site``, which declares the plugin, first on PYTHONPATH."""
    env = {k: v for k, v in base.items() if k != plugin}
    if record is None:
        return {**env, **(plain or {})}
    return {**env, **configured, invariant[0]: invariant[1], plugin: record, "PYTHONPATH": on_path(env, site)}


def plugin_site(directory: Path, pyproject: Path) -> Path:
    """``directory`` made a site that declares the distribution ``pyproject`` names with its entry points, so vLLM
    finds the adapter's plugin where the adapter is imported from this tree and not installed."""
    project = tomllib.loads(pyproject.read_text())["project"]
    name, version = project["name"], project["version"]
    info = directory / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (info / "entry_points.txt").write_text("".join(
        f"[{group}]\n" + "".join(f"{k} = {v}\n" for k, v in points.items()) + "\n"
        for group, points in project["entry-points"].items()))
    return directory


def stock_topk(site: Path, build: Path, environ: Mapping[str, str]) -> dict[str, str]:
    """The plain arm's one setting beside stock vLLM: the DSA top-k plugin declared in ``site``, first on PYTHONPATH,
    routing ``cooperative_topk`` to vLLM's own compiled for the card in ``build`` (``dsa_topk``'s ``stock-rebuilt``)."""
    from verity_vllm.recorder.arming import serving_kernel

    k = serving_kernel("dsa_topk")
    k.site(site)
    return {k.ENV: k.STOCK_MODE, k.EXT_ENV: str(build), "PYTHONPATH": on_path(environ, str(site))}


def unset(environ: MutableMapping[str, str], variables: Collection[str]) -> None:
    """Remove ``variables`` from ``environ``: the plain arm serves without them, and the recording arm and the second
    engine set the configuration's own, so the header states those alone."""
    for k in variables:
        environ.pop(k, None)


def recorded(advice: Path, log: Path) -> None:
    """Refuse a recording arm whose engine core ran no recorder: the recorder opens the epoch's ``advice`` at its first
    request."""
    if not advice.exists():
        raise RuntimeError(f"the recording arm served with no recorder: no {advice} after its requests, so vLLM did "
                           f"not load the plugin verity_vllm (vllm.general_plugins; VLLM_PLUGINS) ({log})")


EXTENSIONS = "verity_vllm.extensions:DEFAULT"


def recording(configuration: str, store: Path, every_steps: int, *, deferred: bool = False) -> str:
    """The recorder plugin's setting."""
    return json.dumps({"configuration": configuration, "store": str(store), "every_steps": every_steps,
                       "extensions": EXTENSIONS, **({"deferred": True} if deferred else {})}, sort_keys=True)


def replaying(configuration: str) -> str:
    """The second engine's setting, which its processes arm their pins from as they start."""
    return json.dumps({"configuration": configuration, "extensions": EXTENSIONS}, sort_keys=True)


def aligned(rows: Sequence[Any]) -> dict[str, Any]:
    """Launches aligned before each (replay block, step, rank)'s first divergence over those planned, with every row
    (`verity_vllm.adapter.Aligned`) and the first that diverged."""
    planned, done = sum(r.planned for r in rows), sum(r.aligned for r in rows)
    first = next((dict(vars(r)) for r in rows if r.reason is not None), None)
    steps = {(r.replay_block, r.step) for r in rows}
    unequal = {(r.replay_block, r.step) for r in rows if not r.tokens}
    return {"ratio": done / planned if planned else 0.0, "aligned": done, "planned": planned,
            "steps": len(steps),
            "steps_tokens_equal": len(steps - unequal),
            "first_divergence": first, "rows": [dict(vars(r)) for r in rows]}


def prechecked(share: Any) -> dict[str, Any]:
    """Calls whose template the precheck accepts over calls, with the calls refused by each condition and each refused
    template's message (`verity_vllm.compiler.circuit.Prechecked`)."""
    return {"ratio": share.accepted / share.calls if share.calls else 0.0, "accepted": share.accepted,
            "calls": share.calls, "refused": dict(share.refused), "messages": dict(share.messages)}


def chosen(text: str, count: int) -> list[int]:
    """The block indices ``text`` names (``all``, or ``I,J,...``) among ``count``; ValueError for one out of range."""
    if text == "all":
        return list(range(count))
    picked = [int(x) for x in text.split(",")]
    if bad := [i for i in picked if not 0 <= i < count]:
        raise ValueError(f"--blocks {bad}: the epoch has {count} blocks")
    return picked


def vocab(checkpoint: Path) -> int:
    return int(json.loads((checkpoint / "config.json").read_text())["vocab_size"])


#: what vLLM's engine core logs as it dies starting (vllm/v1/engine/core.py run_engine_core)
ENGINE_DIED = "EngineCore failed to start"
_PREFIX = re.compile(r"^(\(\w+ pid=\d+\)\s*)?([A-Z]+ \S+ \S+ \[[^]]+\]\s?)?")
_RAISED = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt|Exit)\b(:.*)?$")
_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+), in (\S+)')


def first_error(log: Path) -> str | None:
    """The exception a server's ``log`` names as its cause, with the frame it was raised in and its process and level
    prefixes removed: the first raised after the engine core's `ENGINE_DIED`, else the last; None for no traceback."""
    if not log.is_file():
        return None
    lines = [_PREFIX.sub("", line.rstrip()) for line in log.open(errors="replace")]
    raised: list[tuple[int, str]] = []
    frame, inside = None, False
    for i, line in enumerate(lines):
        if line.startswith("Traceback (most recent call last)"):
            inside, frame = True, None
        elif inside and (m := _FRAME.match(line)):
            frame = f"{Path(m[1]).name}:{m[2]} in {m[3]}"
        elif inside and _RAISED.match(line):
            raised.append((i, line[:1000] + (f" (at {frame})" if frame else "")))
            inside = False
    died_at = next((i for i, line in enumerate(lines) if ENGINE_DIED in line), None)
    after = [r for i, r in raised if died_at is not None and i > died_at]
    return after[0] if after else raised[-1][1] if raised else None


def died(log: Path, at: int) -> tuple[bool, int]:
    """Whether ``log`` past byte ``at`` says the engine core died starting, and the byte read to."""
    with log.open("rb") as f:
        f.seek(max(at - len(ENGINE_DIED), 0))
        data = f.read()
    return ENGINE_DIED.encode() in data, max(at - len(ENGINE_DIED), 0) + len(data)


def launch(arguments: Mapping[str, Any], env: Mapping[str, str], port: int, log: Path, startup_s: float) -> Server:
    """The server, once it answers its health check. Refused, its process group killed, where it exits or its engine
    core dies first, naming the first exception its log holds, or where it is not ready in ``startup_s``."""
    # Reserve before spawning. The child serves on this same descriptor so a
    # sibling cannot acquire the port while vLLM imports or loads the model.
    with socket.socket() as listener, log.open("w") as output:
        listener.bind(("127.0.0.1", port))
        host, port = listener.getsockname()
        fd = listener.fileno()
        argv = [sys.executable, "-m", "benchmarks.serving.api_server", str(fd),
                "--host", host, "--port", str(port), *flags(arguments)]
        server = subprocess.Popen(argv, env=dict(env), stdout=output, stderr=subprocess.STDOUT,
                                  pass_fds=(fd,), start_new_session=True)
    deadline, unready, read = time.monotonic() + startup_s, "no answer", 0
    while time.monotonic() < deadline:
        dead, read = died(log, read)
        if server.poll() is not None or dead:
            how = f"exited {server.returncode}" if server.poll() is not None else "lost its engine core"
            stop(server, grace_s=10.0)
            raise RuntimeError(f"the server {how} before it was ready: {first_error(log) or 'no traceback'} ({log})")
        try:
            status = health(port, 2)
            if status == 200 and server.poll() is None:
                return Server(server, port)
            unready = f"status {status}"
        except (OSError, HTTPException) as e:
            unready = str(e)
        time.sleep(1.0)
    stop(server)
    raise RuntimeError(f"the server was not ready in {startup_s:g} s: {unready} ({log})")


def stop(server: subprocess.Popen, grace_s: float = 120.0) -> None:
    if server.poll() is None:
        server.send_signal(signal.SIGINT)
        try:
            server.wait(grace_s)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    with contextlib.suppress(ProcessLookupError):  # the group is already empty when every worker left with the server
        os.killpg(server.pid, signal.SIGKILL)


UNSTATED = ("wiring-inexpressible", "prefix-unattributed", "circuit-malformed")
"""The refusals of an epoch's circuit after its plans are made: they leave the plans measurable."""


def closed(layout: Any, following: Any) -> bool:
    """Whether serving has closed ``layout``'s epoch: its advice unlocked and ``following``'s boundary 0 written."""
    from verity_vllm.recorder.boundary import INDEX

    with layout.advice.open("rb") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return (following.boundary(0) / INDEX).exists()


def served_close(server: Server, layout: Any, following: Any, poke: Mapping[str, Any], tries: int = 30) -> int:
    """Ask serving to close ``layout``'s epoch and wait until it has, sending ``poke`` while it is open: serving closes
    it at its next step. The recorder opens the next epoch before running the waiting requests. Return the number
    of one-token controls served in that next epoch. They are replayed but never timed as workload requests."""
    layout.stop.touch()
    for sent in range(tries):
        if closed(layout, following):
            return sent
        response = server.post(poke)
        if response["usage"]["completion_tokens"] != 1:
            raise RuntimeError("expected a single boundary token")
    if closed(layout, following):
        return tries
    raise RuntimeError(f"serving did not close epoch {layout.directory} in {tries} steps")


def named(name: str) -> Any:
    """supported.toml's configuration ``name``."""
    from verity_vllm.configuration import load

    return load(name)


def registries() -> Any:
    """The `Extensions` the adapter is given: the package's own."""
    from verity_vllm.extensions import DEFAULT

    return DEFAULT


def setup(name: str, checkpoint: Path) -> tuple[Any, dict[str, Any]]:
    """The configuration ``name`` and the engine arguments it serves ``checkpoint`` with."""
    from verity_vllm.replay.engine import arguments

    configuration = named(name)
    api = registries().serving(configuration.build.vllm).api
    return configuration, serving(arguments(configuration, api, checkpoint), configuration.capture_sizes)


def clean_environment() -> None:
    """Unset what an arm or the second engine sets itself (`unset`)."""
    from verity_vllm.pins import PINS
    from verity_vllm.recorder.arming import BATCH_INVARIANT, REPLAY, VARIABLES, serving_kernel
    from verity_vllm.recorder.plugin import ENV

    topk = serving_kernel("dsa_topk")
    unset(os.environ, {*VARIABLES, *(k for p in PINS for k, _ in p.environment), BATCH_INVARIANT, ENV, REPLAY,
                       topk.ENV, topk.LOG_ENV, topk.EXT_ENV, topk.STEPS_ENV})


def adapter_site(out: Path) -> str:
    import verity_vllm

    return str(plugin_site(out / "site", Path(verity_vllm.__file__).resolve().parents[1] / "pyproject.toml"))


def first_free(store: Path) -> int:
    n = 0
    while (store / str(n)).exists():
        n += 1
    return n


def serve(arm: str, a: argparse.Namespace) -> int:
    """``a.workloads`` served by arm ``arm`` (`SERVED`), each its own row: on one engine start per boundary interval
    in every arm, the recording arm's each its own epoch, closed by serving before the next. A
    refused workload leaves the rest to run; an engine that died or did not close an epoch ends the list.

    A row's times are apart: ``startup_s`` (its engine's start to ready), ``warmup_s`` (the workload's shape served
    once with the next seed's requests, which compiles what its sizes compile, the recording arm's as an epoch of its
    own that `epochs` leaves out), ``served`` (the timed pass) and ``close_s`` (serving closing the timed epoch)."""
    from verity_vllm.configuration import Mode
    from verity_vllm.recorder.arming import BATCH_INVARIANT, REPLAY
    from verity_vllm.recorder.plugin import ENV
    from verity_vllm.store import Layout

    a.out.mkdir(parents=True, exist_ok=True)
    rates = rate_plan(a.workloads, a.rates, a.rate)
    window = measurement_window(a.window, rates[0] if rates else a.rate, a.response_mode)
    clean_environment()
    configuration, served = setup(a.configuration, a.checkpoint)
    site = adapter_site(a.out)
    plain = stock_topk(a.out / "site-plain", a.stock_topk, os.environ) if arm == "plain" and a.stock_topk else None
    invariant = (BATCH_INVARIANT, "1" if configuration.mode is Mode.BATCH_INVARIANT else "0")
    listed = workloads(a.workloads, a.rates, a.prompt_profile)
    rows: list[dict[str, Any]] = []
    warmups: list[int] = []
    arguments = stock(served, a.stock_scheduler) if arm == "plain" else served
    overrides = {} if arm == "plain" else {**configuration.environment, invariant[0]: invariant[1]}
    result: dict[str, Any] = {"configuration": configuration.name, "arm": arm,
                              "provenance": provenance(configuration, served, a.checkpoint, a.seed, a.warmup,
                                                       a.prefix_policy),
                              "launch": {"arguments": {k: v for k, v in arguments.items() if k != "model"},
                                         "environment": overrides,
                                         "stock_topk_rebuilt": plain is not None},
                              "warmups": warmups, "workloads": rows}
    diagnostics = DIAGNOSTICS[a.server_metrics]
    result["launch"]["diagnostics"] = diagnostics
    result["provenance"]["server_metrics"] = a.server_metrics
    result["provenance"]["stock_scheduler"] = a.stock_scheduler
    result["provenance"]["prompt_profile"] = a.prompt_profile
    result["provenance"]["response_mode"] = a.response_mode
    result["provenance"]["transport"] = "loopback-http11-keepalive"
    if window is not None:
        result["provenance"]["window"] = asdict(window)
    traffic = {"rates": list(rates)} if rates else {"rate": a.rate}
    result["provenance"]["traffic"] = {**traffic, "timing_seed": a.timing_seed}

    deferred = arm == "record" and a.hook_control
    store: Path | None = None
    if arm == "record":
        store = a.store
        store.mkdir(parents=True, exist_ok=True)
        if deferred:
            if any(store.iterdir()):
                raise ValueError("--hook-control needs an empty store")
            result["provenance"]["hook_control"] = "unrecorded-first-v1"
        shutil.copyfile(a.checkpoint / "config.json", store / "config.json")
        result["store"] = str(store)
    groups = engine_groups(listed)
    # Publish the complete engine order before startup, even if no engine ever returns.
    result["provenance"]["workload_plan"] = [[w.name for w in group] for group in groups.values()]
    write_json(a.out / f"{arm}.json", result)
    traffic_plan = Traffic(model=served["model"], vocabulary=vocab(a.checkpoint), seed=a.seed,
                           transform=encoder(a.prompt_profile, a.checkpoint / "tokenizer.json"),
                           response_mode=a.response_mode, prefix_policy=a.prefix_policy,
                           rate=a.rate, timing_seed=a.timing_seed)
    traffic_plan.validate_window(listed, window)

    publisher = Publisher(store, a.out / "store") if store is not None else None

    def save() -> None:
        write_json(a.out / f"{arm}.json", result)
        if publisher is not None:
            write_json(publisher.store / "record.json", result)
            publisher.publish()

    ended: str | None = None
    for k, (every, group) in enumerate(groups.items()):
        if ended is not None:
            rows += [row(w.name, None, "not run", ended, workload=w._asdict()) for w in group]
            continue
        log = a.out / f"{arm}-{k}.log"
        if arm == "settings":   # the pins armed as a second engine's processes arm them, and no recorder
            env = environment(os.environ, configuration.environment, invariant, REPLAY, replaying(configuration.name), site)
        else:
            record = None if store is None else recording(configuration.name, store, every, deferred=deferred)
            env = environment(os.environ, configuration.environment, invariant, ENV, record, site, plain)
        start = time.monotonic()
        try:
            server = launch({**arguments, **diagnostics}, env, a.port, log, a.startup_s)
        except Exception as e:  # noqa: BLE001 -- the engine's own refusal, if its log names one, else what launch raised
            told = refusal(log, 1)
            reason, detail = told if not told[0].startswith("exit ") else (type(e).__name__, str(e)[:2000])
            rows.append(row(group[0].name, False, reason, detail, time.monotonic() - start, workload=group[0]._asdict()))
            rows += [row(w.name, None, "not run", "its engine did not start", workload=w._asdict()) for w in group[1:]]
            ended = "an earlier engine did not start"
            save()
            continue
        startup_s = round(time.monotonic() - start, 1)
        n = first_free(store) if store is not None else None
        boundary_tokens = 0
        try:
            if deferred:
                assert store is not None
                try:
                    controls = hook_control.measure(server, traffic_plan, group, window)
                    if (store / "0").exists():
                        raise RuntimeError("recorder active during hook control")
                    result["hook_control"] = controls
                    save()
                    (store / "start").touch(exist_ok=False)
                except Exception as e:  # noqa: BLE001 -- preserve the failure and stop before activation
                    rows.append(row(group[0].name, False, "hook-control-failed", str(e)[:2000]))
                    save()
                    return 1
            for w, repeat in passes(group):
                if ended is not None:
                    rows.append(row(w.name, None, "not run", ended, workload=w._asdict()))
                    continue
                more: dict[str, Any] = {"startup_s": startup_s, "repeat": repeat}
                requests, arrivals, evidence = traffic_plan.prepare(w, repeat, warmup=False)
                more.update(evidence)
                at = log.stat().st_size if log.exists() else 0
                start, failed = time.monotonic(), None
                try:
                    if a.warmup:
                        warm, warm_arrivals, evidence = traffic_plan.prepare(w, repeat, warmup=True)
                        more.update(evidence)
                        t = time.monotonic()
                        drive(server, warm, w.concurrency, warm_arrivals)
                        more["warmup_s"] = time.monotonic() - t
                        if deferred and store is not None and n == 0:
                            recorded(Layout(store / "0").advice, log)
                        if store is not None and n is not None and Layout(store / str(n)).advice.exists():
                            t = time.monotonic()
                            poke = {**warm[0], "prompt": warm[0]["prompt"][:1], "max_tokens": 1}
                            boundary_tokens = served_close(server, Layout(store / str(n)), Layout(store / str(n + 1)),
                                                           poke)
                            more["warmup_close_s"] = time.monotonic() - t
                            warmups.append(n)
                            n += 1
                    more["served"], more["outputs"] = drive(server, requests, w.concurrency, arrivals, window=window)
                except Exception as e:  # noqa: BLE001 -- a refused request: the server's refusal names it
                    told = refusal(log, 1, at)
                    failed = told if not told[0].startswith("exit ") else (type(e).__name__, str(e)[:2000])
                if store is not None and n is not None:
                    layout, following = Layout(store / str(n)), Layout(store / str(n + 1))
                    if layout.advice.exists():
                        more["epoch"] = n
                        more["boundary_tokens"] = boundary_tokens
                        try:
                            t = time.monotonic()
                            poke = {**requests[0], "prompt": requests[0]["prompt"][:1], "max_tokens": 1}
                            boundary_tokens = served_close(server, layout, following, poke)
                            more["close_s"] = time.monotonic() - t
                            n += 1
                        except Exception as e:  # noqa: BLE001 -- serving that cannot close ends the list
                            failed = failed or ("boundary-close-failed", f"{type(e).__name__}: {e}"[:2000])
                            ended = f"serving did not close epoch {n}"
                        if failed is None:
                            try:
                                t = time.monotonic()
                                more["recorded_requests"] = emissions.bind(layout, requests, more["outputs"],
                                                                           more["boundary_tokens"])
                                more["verify_outputs_s"] = time.monotonic() - t
                            except emissions.Mismatch as e:
                                failed = (e.reason, str(e)[:2000])
                            except Exception as e:  # noqa: BLE001 -- evidence failure leaves later epochs usable
                                failed = ("emission-check-failed", f"{type(e).__name__}: {e}"[:2000])
                    elif failed is None:
                        try:
                            recorded(layout.advice, log)
                        except RuntimeError as e:
                            failed, ended = ("no-recorder", str(e)), "the engine ran no recorder"
                if ended is None and not server.alive():
                    ended = f"the engine died serving {w.name}"
                    failed = failed or ("engine-died", refusal(log, 1, at)[1])
                rows.append(timed_row(w.name, start, failed, workload=w._asdict(), engine=k, **more))
                save()
            if arm == "plain" and a.probe_margins and all(r["pass"] for r in rows):
                try:
                    result["margin_probe"] = margins.probe(server, traffic_plan, group, rows)
                except (ValueError, KeyError, TypeError, OSError, RuntimeError):
                    result["margin_probe"] = {"error": "incomplete probe"}
                    save()
                    return 1
        finally:
            server.stop()
    if deferred and "hook_control" in result:
        result["trace_over_hook_control"] = hook_control.diagnostic(
            result["hook_control"], rows, result["provenance"])
    save()
    return 0 if all(r["pass"] for r in rows) else 1


@contextlib.contextmanager
def view(store: Path, n: int) -> Iterator[Path]:
    """A store whose first epoch is ``store``'s epoch ``n`` and whose second its following one, as an adapter's
    `begin_epoch` finds them, without ``n``'s stop: links, nothing copied."""
    with tempfile.TemporaryDirectory(prefix="verity-view.") as tmp:
        root = Path(tmp)
        (root / "0").mkdir()
        for entry in (store / str(n)).iterdir():
            if entry.name != "stop":
                (root / "0" / entry.name).symlink_to(entry.resolve())
        if (store / str(n + 1)).exists():
            (root / "1").symlink_to((store / str(n + 1)).resolve())
        yield root


def epochs(store: Path) -> list[tuple[int, str | None]]:
    """The store's epochs serving closed, each with the workload record.json names for it; no warm-up's."""
    names, warm = {}, set()
    if (store / "record.json").is_file():
        doc = json.loads((store / "record.json").read_text())
        names = {r["epoch"]: r["name"] for r in doc["workloads"] if r.get("epoch") is not None}
        warm = set(doc.get("warmups", ()))
    found = sorted(int(p.parent.name) for p in store.glob("*/stop") if p.parent.name.isdigit())
    return [(n, names.get(n)) for n in found if n not in warm and (store / str(n) / "advice").is_file()]


def configuration_of(store: Path, name: str | None) -> str:
    if name:
        return name
    return json.loads((store / "record.json").read_text())["configuration"]


def no_engine(*a: Any) -> Any:
    raise RuntimeError("closing an epoch builds no second engine")


@contextlib.contextmanager
def closing(store: Path, n: int, configuration: Any, checkpoint: Path, second: Callable[..., Any], advice_bits: int,
            *, plans_only: bool = False) -> Iterator[tuple[Any, str | None]]:
    """Epoch ``n`` of ``store`` ended from its files, with its circuit's refusal (None where it is stated); a refusal
    before its plans are made is raised."""
    from verity_vllm import Adapter

    with view(store, n) as root:
        epoch = Adapter(configuration, root, checkpoint, second, advice_bits, registries()).begin_epoch()
        if plans_only:
            epoch.plan_recording()
            yield epoch, None
        else:
            yield epoch, finish_epoch(epoch)


def finish_epoch(epoch: Any) -> str | None:
    """Emit the circuit. Only the existing unstated cases permit plan-only alignment."""
    from verity_vllm.errors import Refused

    try:
        epoch.end_epoch()
    except Refused as e:
        if e.reason not in UNSTATED:
            raise
        return str(e)
    return None


def launch_plan(epoch: Any) -> list[dict[str, Any]]:
    """Expected steps from the compiler, independent of which rows the second engine returned."""
    from verity_vllm import adapter as A

    return [{"replay_block": b, "step": s, "by_rank": list(counts)}
            for b, s, counts in A.planned_launches(epoch)]


class CloseReport:
    """Compile one epoch at a time. Publish its close before handing that same epoch to an optional replay."""

    def __init__(self, store: Path, out: Path, configuration: Any, advice_bits: int) -> None:
        self.store, self.out, self.configuration, self.advice_bits = store, out, configuration, advice_bits
        self.rows: list[dict[str, Any]] = []
        self.seconds = 0.0

    def publish(self, *, final: bool = False) -> None:
        result = {"configuration": self.configuration.name, "store": str(self.store), "epochs": self.rows,
                  "compile_s": self.seconds}
        write_json(self.out / "close.json", result)
        if final:
            write_json(self.store / "close.json", result)

    @contextlib.contextmanager
    def compile(self, n: int, name: str | None, checkpoint: Path, second: Callable[..., Any]
                ) -> Iterator[tuple[Any, str | None] | None]:
        """Keep the view open until the consumer finishes. Replay errors cannot change the close verdict."""
        from verity_vllm import adapter as A
        from verity_vllm.errors import Refused

        start = time.monotonic()
        with contextlib.ExitStack() as stack:
            schedule: dict[str, Any] = {}
            try:
                epoch, _ = stack.enter_context(closing(self.store, n, self.configuration, checkpoint, second,
                                                       self.advice_bits, plans_only=True))
                schedule = {"advice_sha256": epoch.advice_sha256, "padding": batching.padding(A.scheduled_positions(epoch))}
                refused = finish_epoch(epoch)
                more: dict[str, Any] = {**schedule, "circuit_refused": refused, "prechecked": prechecked(A.prechecked(epoch)),
                                        "launch_plan": launch_plan(epoch)}
                if refused is None:
                    nodes, size = A.size(epoch)
                    more["program"] = {"nodes": nodes, "bytes": size, "blocks": len(epoch.blocks),
                                       "applications": sum(isinstance(b, A.Application) for b in epoch.blocks)}
                note = refused and f"the circuit is refused ({refused}); the plans are measured"
                item = row(name or str(n), True, None, note, time.monotonic() - start, epoch=n, **more)
            except Refused as e:
                item = row(name or str(n), False, e.reason, e.detail, time.monotonic() - start, epoch=n, **schedule)
            except Exception as e:  # noqa: BLE001 -- record the failure and continue with the next epoch
                item = row(name or str(n), False, type(e).__name__, str(e)[:2000], time.monotonic() - start, epoch=n,
                           **schedule)
            self.seconds += time.monotonic() - start
            self.rows.append(item)
            self.publish()
            yield (epoch, refused) if item["pass"] else None


def close(a: argparse.Namespace) -> int:
    """Close each recorded epoch from its files alone, without a second engine or GPU."""
    configuration = named(configuration_of(a.store, a.configuration))
    report = CloseReport(a.store, a.out, configuration, a.advice_bits)
    for n, name in epochs(a.store):
        with report.compile(n, name, a.store, no_engine):
            pass
    report.publish(final=True)
    return verdict(report.rows, f"{a.store} holds no epoch serving closed")


NO_EVIDENCE = "no-evidence"
"""A replay that shows nothing: no epoch, no step, a rank absent from a step or a rank with no planned launch."""


def replay_error(error: Exception) -> tuple[str, str]:
    """Use a bounded public category. Keep exception text in the local detail field."""
    categories = {RuntimeError: "runtime-error", AssertionError: "assertion", KeyError: "key-error",
                  IndexError: "index-error", ValueError: "value-error", TypeError: "type-error",
                  OSError: "io-error", MemoryError: "memory-error"}
    code = next((name for kind, name in categories.items() if isinstance(error, kind)), "error")
    # Retain the deepest recognized subsystem, never an arbitrary module name or path.
    areas = {"verity_vllm.replay." + part: part for part in ("align", "engine", "observe", "stream", "values")}
    areas.update({"vllm": "vllm", "torch": "torch", "verity_vllm.compiler": "compiler"})
    area = ""
    frame = error.__traceback__
    while frame is not None:
        module = frame.tb_frame.f_globals.get("__name__", "")
        if isinstance(module, str):
            for prefix, label in areas.items():
                if module == prefix or module.startswith(prefix + "."):
                    area = label + "-"
                    break
        frame = frame.tb_next
    return f"replay-{area}{code}", f"{type(error).__name__}: {error}"[:2000]


def alignment(epoch: Any, world: int) -> tuple[dict[str, Any], tuple[str, str] | None]:
    """The epoch's `aligned` figure and its first failure: a divergence, else a step whose tokens differ, else what
    the replay leaves `unshown` on ``world`` ranks."""
    from verity_vllm import adapter as A
    from verity_vllm.errors import Refused

    plan = launch_plan(epoch)
    rows: list[A.Aligned] = []

    def incomplete() -> dict[str, Any]:
        got = aligned(rows)
        matching: dict[tuple[int, int], set[int]] = {}
        for r in rows:
            if r.tokens:
                matching.setdefault((r.replay_block, r.step), set()).add(r.rank)
        ranks = set(range(world))
        got.update(incomplete=True, ratio=None, aligned=got["aligned"] if rows else None,
                   planned=sum(sum(item["by_rank"]) for item in plan), steps=len(plan),
                   steps_tokens_equal=sum(matching.get((item["replay_block"], item["step"])) == ranks for item in plan))
        return got

    try:
        rows.extend(A.iter_aligned(epoch))
    except Refused:
        raise
    except Exception as e:  # noqa: BLE001 -- report the verified prefix without scoring an interrupted run
        return incomplete(), replay_error(e)
    got = aligned(rows)
    if (first := got["first_divergence"]) is not None:
        return got, (first["reason"], f"step {first['step']} rank {first['rank']}: {first['detail']}")
    if wrong := [r for r in rows if not r.tokens]:
        row = wrong[0]
        return got, (row.token_reason or NO_EVIDENCE, f"step {row.step} rank {row.rank}: {row.token_error}")
    if missing := replay_gap(rows, world, plan):
        return incomplete(), (NO_EVIDENCE, missing)
    return got, None


def verdict(rows: Sequence[Mapping[str, Any]], what: str) -> int:
    """A phase's exit over its epochs' rows: 0 where there is one and every one passed; none is a failure, said."""
    if not rows:
        print(f"{NO_EVIDENCE}: {what}", file=sys.stderr)
    return 0 if rows and all(r["pass"] for r in rows) else 1


def audit_recording(store: Path, configuration: str, names: dict[int, str | None]) -> dict[int, dict]:
    """Match the entire ordered recording to the measured epochs before starting a second engine."""
    recording = json.loads((store / "record.json").read_text())
    if plan_issue(recording) or configuration != recording["configuration"]:
        raise ValueError("audited replay needs a matching recording plan")
    records = dict(zip(names, recording["workloads"], strict=True))
    for n, record in records.items():
        if (record.get("pass") is not True or not names[n] or type(record.get("epoch")) is not int
                or record["epoch"] != n or record["name"] != names[n]):
            raise ValueError("unexpected failed or mismatched epoch in recording")
    return records


def audit_epochs(store: Path, path: Path, names: dict[int, str | None], *,
                 partial: bool) -> dict[int, tuple[dict, dict]]:
    """Require a complete ordered close report, including every epoch refused at the advice limit."""
    closed = json.loads(path.read_text())
    records = audit_recording(store, closed["configuration"], names)
    result = {}
    for n, item in zip(names, closed["epochs"], strict=True):
        if (type(item.get("epoch")) is not int or item["epoch"] != n or item["name"] != names[n]
                or not (item["pass"] is True and item["reason"] is None
                        or partial and item["pass"] is False and item["reason"] == "advice-too-long")):
            raise ValueError("unexpected failed or mismatched epoch in close report")
        result[n] = (records[n], item)
    if partial and len({item["pass"] for _, item in result.values()}) != 2:
        raise ValueError("partial replay needs both successful and refused epochs")
    return result


def second_pass(a: argparse.Namespace) -> int:
    """Each epoch of ``a.store`` (``a.epochs``, else every one serving closed) replayed on one second engine and
    aligned against its plans, each a row, writing the launch stream to ``OUT/launches/N.jsonl``; where its circuit
    is stated, each block of ``a.blocks`` materialized alone. Capture only runs the engine and archives the
    retained inputs for later alignment. Its output is separate from replay and never copied into the store."""
    from verity_vllm.adapter import capture_steps
    from verity_vllm.errors import Refused
    from verity_vllm.recorder.arming import REPLAY
    from verity_vllm.replay.stream import Recorded

    capture_only = a.command == "capture"
    report_path = a.out / f"{a.command}.json"
    launches = a.out / "launches"
    if capture_only and (report_path.exists() or launches.exists()):
        raise ValueError("capture needs a fresh output directory")
    if capture_only and a.out.resolve().is_relative_to(a.store.resolve()):
        raise ValueError("capture output must be outside the store")
    a.out.mkdir(parents=True, exist_ok=True)
    clean_environment()
    configuration = named(configuration_of(a.store, a.configuration))
    site = adapter_site(a.out)
    sys.path.insert(0, site)        # the second engine's processes, this one among them, load the plugin as they start
    os.environ["PYTHONPATH"] = on_path(os.environ, site)
    os.environ[REPLAY] = replaying(configuration.name)
    shared: list[Any] = []
    capture: Recorded | None = None

    def second(header: Any, conf: Any, checkpoint: Path, x: Any) -> Any:
        nonlocal capture
        if shared and isinstance(shared[0], Exception):     # built once: its refusal stands for every epoch
            raise shared[0]
        if not shared:
            begin = time.monotonic()
            try:
                shared.append(second_engine(header, conf, checkpoint, x))
            except Exception as e:
                shared.append(e)
                raise
            finally:
                timings["engine_init_s"] = time.monotonic() - begin
        capture = Recorded(shared[0], f, capture_kept=True)
        return capture

    rows: list[dict[str, Any]] = []
    result = {"configuration": configuration.name, "store": str(a.store), "epochs": rows}
    if capture_only:
        result["capture_only"] = True
    names = dict(epochs(a.store))
    audit = {}
    report = None
    if not capture_only and a.close_out is not None:
        if a.epochs is not None or a.partial_close is not None:
            raise ValueError("a fresh close needs the entire measured series and no prior close report")
        if (a.close_out / "close.json").exists() or report_path.exists() or launches.exists():
            raise ValueError("combined close and replay need fresh output directories")
        records = audit_recording(a.store, configuration.name, names)
        report = CloseReport(a.store, a.close_out, configuration, a.advice_bits)
    elif not capture_only and (a.partial_close is not None or a.resume_every is not None):
        if a.epochs is not None:
            raise ValueError("audited replay needs the entire measured series")
        audit = audit_epochs(a.store, a.partial_close or a.store / "close.json", names,
                             partial=a.partial_close is not None)
    if a.epochs is not None:
        if missing := sorted(set(a.epochs) - names.keys()):
            return verdict([], f"requested epochs absent from store: {missing}")
        if len(a.epochs) != len(set(a.epochs)):
            return verdict([], "requested an epoch twice")
    picked = [n for n in names if a.epochs is None or n in a.epochs]
    stop_replay = False
    launches.mkdir(exist_ok=not capture_only)
    try:
        for n in picked:
            if n in audit and audit[n][1]["pass"] is False:
                rows.append(row(str(names[n]), None, "advice-too-long", "close refused this epoch", epoch=n))
                write_json(report_path, result)
                continue
            timings: dict[str, float] = {}
            start, failed = time.monotonic(), None
            more: dict[str, Any] = {"timings": timings}
            with (launches / f"{n}.jsonl").open("w") as f:
                capture = None
                try:
                    opening = time.monotonic()
                    with contextlib.ExitStack() as stack:
                        if report is None:
                            epoch, refused = stack.enter_context(closing(a.store, n, configuration, a.checkpoint, second,
                                                                         a.advice_bits, plans_only=capture_only))
                            timings["planning_s" if capture_only else "reclose_s"] = time.monotonic() - opening
                        else:
                            compiled = stack.enter_context(report.compile(n, names[n], a.checkpoint, second))
                            item = report.rows[-1]
                            if compiled is None or stop_replay:
                                stop_replay |= item["reason"] != "advice-too-long"
                                rows.append(row(str(names[n]), None, item["reason"] or "not run", "close failed", epoch=n))
                                compiled = None
                                write_json(report_path, result)
                                continue
                            epoch, refused = compiled
                            compiled = None
                            audit[n] = records[n], item
                            start = time.monotonic()
                        more["advice_sha256"] = epoch.advice_sha256
                        checking = time.monotonic()
                        try:
                            if capture_only:
                                more["captured_steps"] = capture_steps(epoch)
                            else:
                                more["aligned"], failed = alignment(epoch, configuration.world)
                        finally:
                            if capture is not None:
                                capture.finish_capture()
                            # The first restore lazily constructs the shared second engine.
                            elapsed = time.monotonic() - checking - timings.get("engine_init_s", 0)
                            timings["capture_s" if capture_only else "replay_and_align_s"] = elapsed
                        if capture_only:
                            assert capture is not None
                            failed = capture.first_missing
                        elif refused is None and not more["aligned"].get("incomplete"):
                            reading = time.monotonic()
                            more["materialize"] = materialize(epoch, a.blocks)
                            timings["materialize_s"] = time.monotonic() - reading
                            failed = failed or next(((m["reason"], f"block {m['name']}: {m['detail']}")
                                                     for m in more["materialize"] if not m["pass"]), None)
                except Refused as e:
                    failed = (e.reason, e.detail)
                except Exception as e:  # noqa: BLE001 -- one epoch's crash is its row; the next is replayed
                    failed = replay_error(e)
                finally:
                    # Only the second engine is shared across epochs.
                    epoch = capture = None
            if not capture_only:
                (a.store / "launches").mkdir(exist_ok=True)
                shutil.copyfile(launches / f"{n}.jsonl", a.store / "launches" / f"{n}.jsonl")
            rows.append(timed_row(names.get(n) or str(n), start, failed, epoch=n,
                                  launches=str(launches / f"{n}.jsonl"), **more))
            if audit and failed is None:
                record, closed = audit[n]
                if issue := replay_evidence([record], [closed], [rows[-1]], configuration.world, store=a.store,
                                            resume_every=a.resume_every):
                    rows[-1].update({"pass": False, "reason": NO_EVIDENCE, "detail": issue})
            write_json(report_path, result)
    finally:
        if shared and not isinstance(shared[0], Exception):
            shared[0].close()
    if report is not None:
        report.publish(final=True)
    write_json(report_path, result)
    if not capture_only:
        write_json(a.store / "replay.json", result)
    return verdict(rows, f"{a.store} holds none of the epochs asked for")


def second_engine(*a: Any) -> Any:
    """The second engine `replay` builds once and replays every epoch on."""
    from verity_vllm.replay.engine import Engine

    return Engine(*a)


def materialize(epoch: Any, text: str) -> list[dict[str, Any]]:
    """Each block ``text`` names (`chosen`) materialized alone, each a row."""
    from verity_vllm.errors import Refused

    blocks = epoch.blocks
    out = []
    for i in chosen(text, len(blocks)):
        start = time.monotonic()
        try:
            epoch.materialize_io([blocks[i]])
            out.append(row(str(i), True, seconds=time.monotonic() - start))
        except Refused as e:
            out.append(row(str(i), False, e.reason, e.detail, time.monotonic() - start))
    return out


def align_again(a: argparse.Namespace) -> int:
    """Epoch ``a.epoch`` of ``a.store`` aligned against the launch stream ``a.launches`` that `replay` wrote, with no
    engine: what `replay` aligned, again from the files (`artifacts.posted`)."""
    from verity_vllm.errors import Refused
    from verity_vllm.replay.stream import Replayed

    configuration = named(configuration_of(a.store, a.configuration))
    n = a.epoch if a.epoch is not None else int(Path(a.launches.name.removesuffix(".gz")).stem)
    start, more, failed = time.monotonic(), {"plans_only": a.plans_only}, None
    try:
        with contextlib.closing(Replayed(a.launches)) as trace:
            with closing(a.store, n, configuration, a.store, lambda *x: trace, a.advice_bits,
                         plans_only=a.plans_only) as (epoch, _):
                more["advice_sha256"] = epoch.advice_sha256
                more["aligned"], failed = alignment(epoch, configuration.world)
    except Refused as e:
        failed = (e.reason, e.detail)
    out = timed_row(str(n), start, failed, epoch=n, **more)
    write_json(a.out / "align.json", {"configuration": configuration.name, "store": str(a.store), "epochs": [out]})
    print(json.dumps({k: out[k] for k in ("name", "pass", "reason", "detail")}))
    return 0 if out["pass"] else 1


SERVED = {"plain": "stock", "settings": "under the configuration's settings and pins, with no recorder",
          "record": "recording"}
"""The arms that serve, each what the one before it serves with and one thing more: between `plain` and `settings`
is what serving replayably costs, between `settings` and `record` what recording it costs."""


def figures_of(plain: Mapping[str, Any] | None, record: Mapping[str, Any] | None, closed_: Mapping[str, Any] | None,
               replayed: Mapping[str, Any] | None, settings: Mapping[str, Any] | None = None
               ) -> dict[str, dict[str, Any]]:
    """Keep per-trial output, alignment, precheck and program diagnostics for each workload.
    Publish throughput samples and medians together only for complete, validated warmed pairs.
    Raise Unmatched for incompatible provenance, requests or output counts.
    """
    docs = {"plain": plain, "settings": settings, "record": record}
    grouped = {k: trials(doc) for k, doc in docs.items()}
    arms = {"settings": grouped["settings"], "recording": grouped["record"]}
    for arm, doc in (("settings", settings), ("record", record)):
        if plain and doc and (plain.get("provenance") is None or plain.get("provenance") != doc.get("provenance")):
            raise Unmatched(f"plain's provenance {plain.get('provenance')} is not {arm}'s {doc.get('provenance')}")
    plains = grouped["plain"]
    by_epoch = {k: {r["epoch"]: r for r in (doc or {}).get("epochs", ())} for k, doc in (
        ("close", closed_), ("replay", replayed))}
    out: dict[str, dict[str, Any]] = {}
    for name in dict.fromkeys([*plains, *arms["settings"], *arms["recording"]]):
        ps, each = plains.get(name, []), []
        for i in range(max(len(ps), *(len(rows.get(name, [])) for rows in arms.values()))):
            p = ps[i] if i < len(ps) else None
            f: dict[str, Any] = {}
            for arm, rows in arms.items():
                r = rows.get(name, [])[i] if i < len(rows.get(name, [])) else None
                if not (p and r and p.get("pass") is True and r.get("pass") is True and p.get("served") and r.get("served")):
                    continue
                differs = paired(p, r, f"{name} trial {i}: plain and {arm}")
                prefix = "" if arm == "recording" else "settings_"
                f[f"{prefix}outputs_equal"], f[f"{prefix}first_output_mismatch"] = differs is None, differs
            r = arms["recording"].get(name, [])[i] if i < len(arms["recording"].get(name, [])) else None
            c, x = (by_epoch[k].get(r.get("epoch")) if r else None for k in ("close", "replay"))
            if x and x.get("aligned"):
                f["aligned_launches_ratio"] = x["aligned"]["ratio"]
            if c and c.get("prechecked"):
                f["prechecked_calls_ratio"] = c["prechecked"]["ratio"]
            if c and c.get("program"):
                f["program_bytes"] = c["program"]["bytes"]
            each.append(f)
        summary: dict[str, Any] = {"trials": each}
        for (base, target), label in COMPARISONS.items():
            reference, doc = docs[base], docs[target]
            if not reference or not doc:
                continue
            if reference.get("arm") != base or doc.get("arm") != target:
                summary[f"{label}_excluded"] = ["missing or incorrect arm identity"]
                continue
            result = compare(reference, doc, name, grouped[base].get(name, []), grouped[target].get(name, []))
            if "excluded" in result:
                summary[f"{label}_excluded"] = result["excluded"]
            else:
                summary[f"{label}_pairs"] = result["pairs"]
                for metric in ("throughput_ratio", "delivered_throughput_ratio"):
                    if metric in result["median"]:
                        key = f"{label}_{metric}"
                        summary[key] = result["median"][metric]
                        for i, sample in enumerate(result["samples"]):
                            each[i][key] = sample[metric]
        out[name] = summary
    return out


def require_paired(spec: str, reference: dict | None, result: dict[str, dict[str, Any]], rates: str = "",
                   prompt_profile: str = "original", *, base: str = "plain") -> None:
    """Bind the qualified comparisons to the requested series, even if both arms dropped a workload."""
    expected = [[w.name for w in group] for group in engine_groups(workloads(spec, rates, prompt_profile)).values()]
    label = COMPARISONS[base, "record"]
    plan = ((reference or {}).get("provenance") or {}).get("workload_plan")
    if reference is None or not expected or plan != expected:
        raise Unmatched(f"{base} workload plan differs from requested series")
    if rates and (reference["provenance"].get("traffic") or {}).get("rates") != list(rate_plan(spec, rates)):
        raise Unmatched(f"{base} rate plan differs from requested series")
    counts = Counter(name for group in expected for name in group)
    for name, repeats in counts.items():
        if result.get(name, {}).get(f"{label}_pairs") != repeats:
            raise Unmatched(f"{name} lacks a qualified {label} comparison")


def figures(a: argparse.Namespace) -> int:
    def read(path: Path | None) -> Any:
        return json.loads(path.read_text()) if path is not None and path.is_file() else None

    store = a.store

    def phase(name: str) -> Any:
        return read(store / f"{name}.json") if store else None

    try:
        plain, settings = read(a.plain), read(a.settings)
        got = figures_of(plain, phase("record"), phase("close"), phase("replay"), settings=settings)
        write_json(a.out / "result.json", got)
        if a.require_paired is not None:
            require_paired(a.require_paired, plain, got, a.rates, a.prompt_profile)
        if a.require_recorder_pairs is not None:
            require_paired(a.require_recorder_pairs, settings, got, a.rates, a.prompt_profile, base="settings")
    except Unmatched as e:
        print(f"figures: {e}", file=sys.stderr)
        return 1
    print(json.dumps(got, sort_keys=True))
    return 0


def parse(argv: Sequence[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    for arm, how in SERVED.items():
        s = sub.add_parser(arm, help=f"serve the workloads {how}")
        s.add_argument("--configuration", required=True, help="a name in adapters/vllm/supported.toml")
        s.add_argument("--checkpoint", type=Path, required=True, help="the configuration's checkpoint directory")
        s.add_argument("--workloads", default=WORKLOADS, help="DATASET[:SPLIT][@C][/E],...: an input dataset, or RxPxO, P or O a range LO-HI "
                       "(requests x prompt tokens x output tokens), @ concurrency, / steps between boundaries")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True,
                       help="serve each workload's shape once, with the next seed's requests, before its timed pass")
        traffic_arguments(s)
        s.add_argument("--port", type=int, default=0, help="0: a free one")
        s.add_argument("--startup-s", type=float, default=3600.0)
        if arm == "plain":
            s.add_argument("--probe-margins", action="store_true", help="untimed one-token top-two probe after stock trials")
            s.add_argument("--stock-topk", type=Path, default=None,
                           help="vLLM's own cooperative top-k built for the card (build_ext.py --stock --out DIR), "
                                "which the plain arm routes cooperative_topk to: the pin's wheel holds no image of it "
                                "for a B300")
        elif arm == "record":
            s.add_argument("--hook-control", action="store_true", help="run isolated controls before activating recording")
            s.add_argument("--store", type=Path, required=True, help="the store the epochs are recorded in")
    s = sub.add_parser("close", help="compile each closed epoch of a store from its files; no GPU")
    sub.add_parser("capture", help="archive second-engine observations for offline alignment without circuit emission")
    s = sub.add_parser("replay", help="replay and align each closed epoch of a store on a second engine")
    s.add_argument("--resume-every", type=int, help="check the block schedule and require each request to span blocks")
    s.add_argument("--close-out", type=Path, help="publish each close here and replay the same compiled epoch")
    s.add_argument("--partial-close", type=Path, help="mixed close report for diagnostic replay of successful epochs")
    s.add_argument("--blocks", default="0", help="each epoch's blocks to materialize, by index: I,J,... or all")
    for name in ("capture", "replay"):
        s = sub.choices[name]
        s.add_argument("--checkpoint", type=Path, required=True)
        s.add_argument("--epochs", type=lambda t: [int(x) for x in t.split(",")], default=None)
    s = sub.add_parser("align", help="align an epoch against the launch stream replay wrote; no GPU")
    s.add_argument("--launches", type=Path, required=True)
    s.add_argument("--plans-only", action="store_true", help="diagnose alignment without circuit emission or its advice check")
    s.add_argument("--epoch", type=int, default=None, help="default: the stream's file name")
    s = sub.add_parser("figures", help="each workload's figures from what the phases wrote")
    s.add_argument("--prompt-profile", default="original", help="input plan for strict comparisons")
    s.add_argument("--rates", default="", help="rate plan for strict comparisons")
    s.add_argument("--require-paired", metavar="WORKLOADS", help="require qualified stock and recording pairs for every workload")
    s.add_argument("--require-recorder-pairs", metavar="WORKLOADS",
                   help="require qualified settings and recording pairs for every workload")
    s.add_argument("--plain", type=Path, default=None, help="plain's plain.json")
    s.add_argument("--settings", type=Path, default=None, help="settings' settings.json")
    for name in ("close", "capture", "replay", "align", "figures"):
        s = sub.choices[name]
        s.add_argument("--store", type=Path, required=name != "figures")
        s.add_argument("--configuration", default=None, help="default: the one record.json names")
    for s in sub.choices.values():
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--advice-bits", type=int, default=1 << 32,
                       help="the registered bound on an epoch's advice, in bits")
    a = ap.parse_args(argv)
    if a.command in SERVED:
        try:
            rate_plan(a.workloads, a.rates, a.rate)
            listed = workloads(a.workloads, a.rates, a.prompt_profile)
            if a.command == "plain" and a.probe_margins:
                margins.validate(listed, a.prefix_policy, a.rate)
            if a.command == "record" and a.hook_control:
                hook_control.validate(listed, a.prefix_policy, a.warmup)
        except ValueError as e:
            ap.error(str(e))
    return a


def main(argv: Sequence[str] | None = None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    if argv is None:    # a phase ended from outside still stops the servers it launched, which have their own groups
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))
    if a.command in SERVED:
        return serve(a.command, a)
    if a.command in ("capture", "replay"):
        return second_pass(a)
    return {"close": close, "align": align_again, "figures": figures}[a.command](a)


ARMS = ("stock", "settings", "recording", "commitments", "pouw", "memory", "attester", "all")
"""Stock vLLM, the baseline, and each arm: `SERVED`'s two, then the baseline plus one more part of Verity, or all of
them."""
REFUSED = {
    "commitments": "a driver that commits each epoch's values crossing a block boundary under a verity.commitments "
                   "scheme while vLLM serves: the adapter records them and commits none",
    "pouw": "PoUW's kernels in the served engine under live coins: `verity bench pouw` times a scheme on one layer's "
            "linears alone",
    "memory": "PoUB's prover beside the served engine under its verifier's live coins, driven from this benchmark: "
              "`verity bench memory` runs PoUB's session harness on its own",
    "attester": "a network attester in front of the server stamping each request at ingress, and a driver that sends "
                "the requests through it",
    "all": "every arm driven: commitments, pouw, memory and attester are not",
}
"""Each arm nothing drives yet, and what it needs."""
PHASE = {"stock": "plain", "settings": "settings", "recording": "record"}
"""The phase that serves each driven arm."""


def samples(base: Sequence[Mapping[str, float]], arm: Sequence[Mapping[str, float]]) -> dict[str, list[float]]:
    """The two numbers, one sample a pass: the arm's pass over the stock pass of the same index."""
    return {"throughput_ratio": [a["tokens_per_s"] / b["tokens_per_s"] for b, a in zip(base, arm, strict=True)],
            "latency_p90_ratio": [a["latency_p90_s"] / b["latency_p90_s"] for b, a in zip(base, arm, strict=True)]}


def order(arm: str, passes: int) -> list[tuple[int, str]]:
    """Each pass's serves, (pass, run): stock, the arm and stock again as the control (stock's arm is its control),
    rotated by one a pass so that no run is always first."""
    runs = ["stock", "control"] if arm == "stock" else ["stock", arm, "control"]
    return [(i, runs[(i + k) % len(runs)]) for i in range(passes) for k in range(len(runs))]


def guard(served: Sequence[Mapping[str, Any]], closed_: Sequence[Mapping[str, Any]] | None,
          replayed: Sequence[Mapping[str, Any]], control: Mapping[str, Sequence[float]]) -> Guard:
    """Held where every pass was served by every run and, for the recording arm (``closed_`` not None), every recorded
    epoch closed and fully replayed with equal tokens and positive launch counts. The stock-against-stock
    control's ratios are stated."""
    if not served:
        return Guard(False, "no measured pass")
    if bad := next((r for r in served if not r["pass"]), None):
        return Guard(False, f"pass {bad['name']} was not served: {bad['reason']}: {bad['detail']}")
    said = "stock against stock: throughput ratio " + ", ".join(f"{x:.4g}" for x in control["throughput_ratio"]) + \
           "; latency p90 ratio " + ", ".join(f"{x:.4g}" for x in control["latency_p90_ratio"])
    if closed_ is None:
        return Guard(True, f"every pass served by every run; {said}")
    if not closed_:
        return Guard(False, "no recorded epoch closed")
    if bad := next((r for r in closed_ if not r["pass"]), None):
        return Guard(False, f"epoch {bad['epoch']} did not close: {bad['reason']}: {bad['detail']}")
    if bad := next((r for r in replayed if not r["pass"]), None):
        return Guard(False, f"epoch {bad['epoch']}'s replay failed: {bad['reason']}: {bad['detail']}")
    figures_ = []
    for replay in replayed:
        counts = replay_totals(replay.get("aligned"))
        if counts is None or not counts.planned:
            return Guard(False, "missing or invalid replay counts")
        figures_.append(counts)
    epochs = [r.get("epoch") for r in closed_]
    seen = [r.get("epoch") for r in replayed]
    if (any(type(n) is not int or n < 0 for n in epochs + seen)
            or len(set(epochs)) != len(epochs) or seen != epochs):
        return Guard(False, "replayed epochs differ from closed epochs")
    if any(f.aligned != f.planned or not f.steps or f.equal != f.steps for f in figures_):
        return Guard(False, "incomplete launch or token alignment")
    done, planned = sum(f.aligned for f in figures_), sum(f.planned for f in figures_)
    equal, steps = sum(f.equal for f in figures_), sum(f.steps for f in figures_)
    return Guard(True, f"{len(closed_)} recorded epochs closed and their replay aligned {done} of {planned} planned "
                       f"launches; {equal} of {steps} steps replayed the served tokens; {said}")


def binaries(directories: Sequence[str]) -> dict[str, str]:
    """The GPU binaries the served engines load: the installed vLLM's shared objects and the builds ``directories``."""
    import importlib.util

    spec = importlib.util.find_spec("vllm")
    roots = [Path(spec.origin).parent] if spec and spec.origin else []
    return digests(f for root in [*roots, *map(Path, filter(None, directories))] for f in root.rglob("*.so"))


PARAMETERS: dict[str, Parameter] = {
    "prompt_profile": "original", "server_metrics": "off", "stock_scheduler": "matched", "window": "",
    "response_mode": "full", "arm": "recording", "prefix_policy": "shared",
    "checkpoint": "", "selectors": "", "stock_topk": "", **W.PARAMETERS,
    "concurrency": 0,
    "every_steps": EVERY_STEPS, "passes": 3, "seed": 0, "advice_bits": 1 << 32, "blocks": "0", "startup_s": 3600.0}
"""``dataset`` is an input dataset's name or `W.SPELLED`, whose ids are generated from ``seed``; ``concurrency`` 0 sends
all of a pass's requests at once."""


def measure(configuration: str, p: Mapping[str, Parameter], out: Path) -> Measured:
    """``passes`` passes of the workload, each served by stock, the arm and stock again in `order`, one engine start a
    serve, each recorded pass its own epoch; then close and replay over the recorded epochs; outputs under ``out``."""
    if p["server_metrics"] not in DIAGNOSTICS:
        raise Refused("--server-metrics needs off or on")
    if p["stock_scheduler"] not in SCHEDULERS:
        raise Refused(f"--stock-scheduler needs one of {SCHEDULERS}")
    if p["response_mode"] not in RESPONSE_MODES:
        raise Refused("--response-mode needs full or stream")
    if p["prompt_profile"] not in PROFILES:
        raise Refused(f"--prompt-profile needs one of {PROFILES}")
    if p["prefix_policy"] not in PREFIX_POLICIES:
        raise Refused(f"--prefix-policy {p['prefix_policy']}: one of {', '.join(PREFIX_POLICIES)}")
    if p["arm"] not in ARMS:
        raise Refused(f"--arm {p['arm']}: one of {', '.join(ARMS)}")
    if p["arm"] in REFUSED:
        raise Refused(f"--arm {p['arm']} needs {REFUSED[str(p['arm'])]}")
    if not p["checkpoint"]:
        raise Refused("--checkpoint: the configuration's checkpoint directory")
    if bad := [k for k in ("passes", "every_steps", "advice_bits") if int(p[k]) < 1]:
        raise Refused(f"{', '.join('--' + k.replace('_', '-') for k in bad)}: a positive integer")
    rate = float(p["rate"])
    if not ((p["timing"] == "at-once" and rate == 0) or
            (p["timing"] == "rate" and math.isfinite(rate) and rate > 0)):
        raise Refused("--timing rate needs a finite positive --rate, at-once needs zero")
    one = f"{p['dataset']}{':' + str(p['split']) if p['split'] else ''}" \
          f"{'@' + str(p['concurrency']) if int(p['concurrency']) > 0 else ''}/{p['every_steps']}"
    try:
        measurement_window(str(p["window"]), rate, str(p["response_mode"]))
    except ValueError as e:
        raise Refused(str(e)) from e
    try:
        workloads(one, prompt_profile=str(p["prompt_profile"]))
    except ValueError as e:
        raise Refused(f"--dataset {p['dataset']} --split {p['split']!r}: {e}") from e
    if p["selectors"]:
        from verity_vllm.recorder.arming import SELECTORS

        os.environ[SELECTORS] = str(p["selectors"])
    arm, store, checkpoint = str(p["arm"]), out / "store", str(p["checkpoint"])
    bits = ["--advice-bits", str(p["advice_bits"])]
    trial = ServingTrial(configuration=configuration, checkpoint=Path(checkpoint), workloads=one, seed=int(p["seed"]),
                         window=str(p["window"]), response_mode=str(p["response_mode"]),
                         rate=rate, timing_seed=int(p["timing_seed"]),
                         prompt_profile=str(p["prompt_profile"]), prefix_policy=str(p["prefix_policy"]),
                         stock_scheduler=str(p["stock_scheduler"]),
                         server_metrics=str(p["server_metrics"]), startup_s=float(p["startup_s"]),
                         advice_bits=int(p["advice_bits"]))
    stock_kernel = Path(str(p["stock_topk"])) if p["stock_topk"] else None
    provenance_rows = []
    runs: dict[str, list[dict[str, Any]]] = {}
    warm: list[int] = []
    for i, run in order(arm, int(p["passes"])):
        phase = PHASE.get(run, "plain")
        main(trial.command(phase, out / f"{run}-{i}", stock=stock_kernel, store=store))
        path = out / f"{run}-{i}" / f"{phase}.json"
        doc = json.loads(path.read_text()) if path.is_file() else {}
        provenance_rows.append(doc.get("provenance"))
        got = doc.get("workloads", [])
        warm += doc.get("warmups", []) if phase == "record" else []
        runs.setdefault(run, []).append(got[0] if got else row(f"{run} {i}", False, "not served", "no row written"))
    recording = arm == "recording"
    if recording:
        recorded = json.loads((store / "record.json").read_text()) if (store / "record.json").is_file() else {}
        write_json(store / "record.json", {**recorded, "warmups": warm, "workloads": runs[arm]})
        main(["close", "--store", str(store), "--out", str(out / "close"), *bits])
        main(["replay", "--store", str(store), "--checkpoint", checkpoint, "--blocks", str(p["blocks"]), "--out",
              str(out / "replay"), *bits])

    def rows(phase: str) -> list[dict[str, Any]]:
        path = out / phase / f"{phase}.json"
        return json.loads(path.read_text())["epochs"] if path.is_file() else []

    every = [r for rs in runs.values() for r in rs]
    ok = all(r["pass"] for r in every)
    control = samples([r["served"] for r in runs["stock"]], [r["served"] for r in runs["control"]]) if ok else \
        {"throughput_ratio": [], "latency_p90_ratio": []}
    write_json(out / "parts.json", {run: [r.get("served") for r in rs] for run, rs in runs.items()})
    closed, replays = (rows("close"), rows("replay")) if recording else (None, [])
    held = guard(every, closed, replays, control)
    if held.held and (not provenance_rows[0] or any(r != provenance_rows[0] for r in provenance_rows)):
        held = Guard(False, "serving passes lack common provenance")
    measured = runs["control" if arm == "stock" else arm]
    if closed is not None and held.held:
        if issue := replay_evidence(measured, closed, replays, named(configuration).world, store=store):
            held = Guard(False, issue)
    if held.held:   # the pairing `figures_of` holds a trial's two arms to
        try:
            for run, series in runs.items():
                if not all(map(has_request_digests, series)):
                    raise Unmatched(f"{run} missing request digest")
                # Each pass gets a fresh engine. Even an isolated pass starts with repeat index zero.
                if issues := repeat_issues(series, isolated=False):
                    raise Unmatched(f"{run} {issues[0]}")
            if any(paired(b, c, f"pass {i}: stock and control") is not None
                   for i, (b, c) in enumerate(zip(runs["stock"], runs["control"], strict=True))):
                raise Unmatched("stock and control emitted different tokens")
            same = [paired(b, a, f"pass {i}: stock and {arm}") is None
                    for i, (b, a) in enumerate(zip(runs["stock"], measured, strict=True))]
            held = Guard(all(same), f"{held.checked}; {sum(same)} of {len(same)} passes' outputs are stock's")
        except Unmatched as e:
            held = Guard(False, str(e))
    numbers = samples([r["served"] for r in runs["stock"]], [r["served"] for r in measured]) if held.held else \
        {"throughput_ratio": [], "latency_p90_ratio": []}
    return Measured(numbers, held, binaries([str(p["selectors"]), str(p["stock_topk"])]),
                    next((r["dataset"] for r in every if r.get("dataset")), ""))


BENCHMARK = Benchmark(
    question="What does an arm of Verity cost vLLM's serving of a supported configuration?",
    numbers=(Number("throughput_ratio", "output tokens a second, the arm's over stock's", "higher"),
             Number("latency_p90_ratio", "a request's 90th-percentile latency, the arm's over stock's", "lower")),
    baseline="stock vLLM at the configuration's pinned build: the model's own engine arguments, the configuration's "
             "context length and KV pool, matched batch limits unless --stock-scheduler default, none of the adapter's "
             "environment, pins or plugin; the same requests and seed",
    guard="every pass is served by stock, the arm and stock again, interleaved, with the stock-against-stock ratios "
          "stated, the arm's requests and output token count stock's, and how many passes' outputs are stock's "
          "stated; for recording, each recorded epoch closes and its replay figure is produced over at least one "
          "planned launch",
    parameters=PARAMETERS,
    measure=measure,
)


if __name__ == "__main__":
    sys.exit(main())

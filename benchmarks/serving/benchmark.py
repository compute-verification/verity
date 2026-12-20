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
import urllib.request
from collections.abc import Callable, Collection, Iterator, Mapping, MutableMapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

from benchmarks import workload as W
from benchmarks.serving import emissions
from benchmarks.serving.protocol import PREFIX_POLICIES, ServingTrial, check_rate, isolate
from benchmarks.bench import Benchmark, Guard, Measured, Number, Parameter, Refused, digests

WORKLOAD = re.compile(r"([\w-]+)(?::(\w+))?(?:@(\d+))?(?:/(\d+))?")
WORKLOADS = "1x8x2,4x64x16,2x16x24/8,8x64x128@8"
"""The default list, smallest first: one request of 8 prompt tokens decoding 2; four of 64 decoding 16; two crossing
recorder boundaries every 8 steps; eight at once decoding 128."""
EVERY_STEPS = 256


class Workload(NamedTuple):
    """An input dataset's requests (``dataset``, its ``split`` or all of it; `W.SPELLED` ``RxPxO`` for R token requests
    of P prompt tokens decoding O), ``concurrency`` at a time, recorded with a boundary every ``every_steps`` steps;
    written ``DATASET[:SPLIT][@C][/E]``."""

    dataset: str
    split: str
    concurrency: int
    every_steps: int

    @property
    def name(self) -> str:
        return f"{self.dataset}{':' + self.split if self.split else ''}@{self.concurrency}/{self.every_steps}"

    def schedule(self, model: str, vocabulary: int, seed: int, rate: float, timing_seed: int) -> W.Workload:
        """Use the shared dataset clock. Arrival offsets are never sent to vLLM."""
        w = W.workload({**W.PARAMETERS, "dataset": self.dataset, "split": self.split,
                        "timing": "rate" if rate else "at-once", "rate": rate, "timing_seed": timing_seed},
                       vocabulary, seed)
        return W.Workload(w.identity, tuple((t, {**body, "model": model, "return_token_ids": True})
                                            for t, body in w.requests))

    def requests(self, model: str, vocabulary: int, seed: int) -> tuple[str, list[dict[str, Any]]]:
        w = self.schedule(model, vocabulary, seed, 0, 0)
        return w.identity, [body for _, body in w.requests]


def workloads(text: str) -> list[Workload]:
    """The comma-separated list ``text``, each entry's concurrency by default all its requests; ValueError naming an
    entry that is not ``DATASET[:SPLIT][@C][/E]`` of an input dataset or `W.SPELLED` and positive integers."""
    import input_datasets

    out = []
    for item in text.split(","):
        m = WORKLOAD.fullmatch(item.strip())
        if m is None or not all(int(g) > 0 for g in m.groups()[2:] if g is not None):
            raise ValueError(f"workload {item!r}: DATASET[:SPLIT][@CONCURRENCY][/EVERY_STEPS], a dataset's name or "
                             "REQUESTSxPROMPTxOUTPUT, and positive integers")
        name, split, c, e = m.groups()
        if (s := W.SPELLED.fullmatch(name)) is not None and split is None:
            count = int(s[1])
        elif "x" in name and name.replace("x", "").replace("-", "").isdigit():
            raise ValueError(f"workload {item!r}: REQUESTSxPROMPTxOUTPUT of positive integers, with no split")
        else:
            try:
                count = len(input_datasets.open(name, split))
            except input_datasets.Refused as err:
                raise ValueError(f"workload {item!r}: {err}") from err
        out.append(Workload(name, split or "", int(c or count), int(e or EVERY_STEPS)))
    return out


def write_json(path: Path, value: Any) -> None:
    """``value`` into ``path`` whole or not at all: a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(value, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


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


def free_port() -> int:
    """A port no process listens on now, so jobs side by side serve on their own."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """A served engine on ``port``: its process group, stopped by `stop`."""

    def __init__(self, process: subprocess.Popen, port: int) -> None:
        self.process, self.port = process, port

    def post(self, body: Mapping[str, Any]) -> dict:
        return post(self.port, body)

    def alive(self) -> bool:
        if self.process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=10) as r:
                return r.status == 200
        except OSError:
            return False

    def stop(self) -> None:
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


STOCK = ("model", "tensor_parallel_size", "kv_cache_dtype", "speculative_config", "seed",
         "max_model_len", "block_size", "num_gpu_blocks_override", "max_num_seqs", "max_num_batched_tokens")
"""The engine arguments the plain arm serves with: the model's own and the sizes the adapter's memory rule reads
(`verity_vllm.replay.engine.SIZES`), every other setting vLLM's default. With the sizes left to vLLM its memory profile
gives the KV pool the card and its warm-up's indexer logits find no room."""


def stock(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """The plain arm's engine arguments: what a developer serves without Verity on a card it fits, ``arguments``'
    `STOCK` alone."""
    return {k: arguments[k] for k in STOCK if k in arguments}


def provenance(configuration: Any, arguments: Mapping[str, Any], checkpoint: Path, seed: int, warmup: bool,
               prefix_policy: str) -> dict[str, Any]:
    """The shared launch contract and observations, collected before starting the server.

    Device inventory describes the host or lease. Worker placement is attested separately by the recorder.
    """
    from verity_measure.result import commit, gpus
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
    return {"commit": head, "dirty": dirty, "configuration": configuration.name, "seed": seed, "warmup": warmup,
            "prefix_policy": prefix_policy, "config_sha512": digest, "layers": json.loads(config)["num_hidden_layers"],
            "checkpoint_source": asdict(configuration.checkpoint.source), "installed": installed,
            "inventory": {"devices": list(devices), "driver": driver},
            "engine": {k: v for k, v in stock(arguments).items() if k != "model"}}


def request_digest(requests: Sequence[Mapping[str, Any]], arrivals: Sequence[float] | None = None) -> str:
    """Hash ordered wire bodies without the host-local model path. Never publish the prompt bodies."""
    digest = hashlib.sha256()
    if arrivals is not None:
        digest.update(json.dumps(arrivals, allow_nan=False).encode())
        digest.update(b"\n")
    for body in requests:
        normalized = {k: v for k, v in body.items() if k != "model"}
        digest.update(json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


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


def recording(configuration: str, store: Path, every_steps: int) -> str:
    """The recorder plugin's setting."""
    return json.dumps({"configuration": configuration, "store": str(store), "every_steps": every_steps,
                       "extensions": EXTENSIONS}, sort_keys=True)


def replaying(configuration: str) -> str:
    """The second engine's setting, which its processes arm their pins from as they start."""
    return json.dumps({"configuration": configuration, "extensions": EXTENSIONS}, sort_keys=True)


def quantile(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summary(served: Sequence[tuple[float, int]], wall_s: float) -> dict[str, float]:
    """An arm's figures from each request's (latency in seconds, output tokens) and the pass's wall time."""
    latencies = [s for s, _ in served]
    tokens = sum(n for _, n in served)
    return {"requests": len(served), "output_tokens": tokens, "wall_s": wall_s, "tokens_per_s": tokens / wall_s,
            "latency_p50_s": quantile(latencies, 0.5), "latency_p90_s": quantile(latencies, 0.9),
            "latency_max_s": max(latencies)}


def cost(plain: Mapping[str, float], recorded: Mapping[str, float]) -> dict[str, float]:
    """The recording arm over the plain one: its throughput and latencies as ratios, and the extra serving time a
    token in percent."""
    return {"throughput_ratio": recorded["tokens_per_s"] / plain["tokens_per_s"],
            "latency_p50_ratio": recorded["latency_p50_s"] / plain["latency_p50_s"],
            "latency_p90_ratio": recorded["latency_p90_s"] / plain["latency_p90_s"],
            "extra_percent": 100.0 * (plain["tokens_per_s"] / recorded["tokens_per_s"] - 1.0)}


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


def post(port: int, body: Mapping[str, Any]) -> dict:
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=3600) as r:  # noqa: S310
        return json.loads(r.read())


def drive(server: Server, requests: Sequence[Mapping[str, Any]], concurrency: int,
          arrivals: Sequence[float] | None = None) -> tuple[dict[str, float], list[str]]:
    """Under offered load, latency includes waiting for a free client. Never rebase a late request."""
    if not requests:
        raise ValueError("empty serving workload")
    if arrivals is not None and (len(arrivals) != len(requests) or
                                 any(not math.isfinite(t) or t < 0 or (i and t < arrivals[i - 1])
                                     for i, t in enumerate(arrivals))):
        raise ValueError("expected one finite ordered arrival per request")

    def one(i: int) -> tuple[float, float, dict]:
        due = None if arrivals is None else start + arrivals[i]
        sent = time.monotonic()
        got = server.post(requests[i])
        end = time.monotonic()
        return end - sent, 0.0 if due is None else sent - due, got

    with ThreadPoolExecutor(min(concurrency, len(requests))) as pool:
        start = time.monotonic()
        if arrivals is None:
            served = list(pool.map(one, range(len(requests))))
        else:
            # Only the producer sleeps. Future arrivals consume no worker threads.
            pending = []
            for i, offset in enumerate(arrivals):
                if (delay := start + offset - time.monotonic()) > 0:
                    time.sleep(delay)
                pending.append(pool.submit(one, i))
            served = [future.result() for future in pending]
        wall = time.monotonic() - start
    outputs = []
    for _, _, got in served:
        choices = got.get("choices", ())
        ids = [c.get("token_ids") for c in choices]
        if (not ids or any(not isinstance(row, list) or not row or any(type(t) is not int or t < 0 for t in row)
                           for row in ids) or sum(map(len, ids)) != got["usage"]["completion_tokens"]):
            raise ValueError("missing or inconsistent completion token IDs")
        outputs.append(emissions.token_digest(ids))
    figures = summary([(http + lag, got["usage"]["completion_tokens"]) for http, lag, got in served], wall)
    if arrivals is not None:
        lags = [lag for _, lag, _ in served]
        figures.update(last_arrival_s=arrivals[-1], dispatch_lag_p90_s=quantile(lags, 0.9),
                       dispatch_lag_max_s=max(lags), http_p90_s=quantile([http for http, _, _ in served], 0.9))
    return figures, outputs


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
    argv = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--port", str(port), *flags(arguments)]
    server = subprocess.Popen(argv, env=dict(env), stdout=log.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    deadline, unready, read = time.monotonic() + startup_s, "no answer", 0
    while time.monotonic() < deadline:
        dead, read = died(log, read)
        if server.poll() is not None or dead:
            how = f"exited {server.returncode}" if server.poll() is not None else "lost its engine core"
            stop(server, grace_s=10.0)
            raise RuntimeError(f"the server {how} before it was ready: {first_error(log) or 'no traceback'} ({log})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return Server(server, port)
                unready = f"status {r.status}"
        except OSError as e:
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
    check_rate(a.rate)
    clean_environment()
    configuration, served = setup(a.configuration, a.checkpoint)
    site = adapter_site(a.out)
    plain = stock_topk(a.out / "site-plain", a.stock_topk, os.environ) if arm == "plain" and a.stock_topk else None
    invariant = (BATCH_INVARIANT, "1" if configuration.mode is Mode.BATCH_INVARIANT else "0")
    listed = workloads(a.workloads)
    rows: list[dict[str, Any]] = []
    warmups: list[int] = []
    arguments = stock(served) if arm == "plain" else served
    overrides = {} if arm == "plain" else {**configuration.environment, invariant[0]: invariant[1]}
    result: dict[str, Any] = {"configuration": configuration.name, "arm": arm,
                              "provenance": provenance(configuration, served, a.checkpoint, a.seed, a.warmup,
                                                       a.prefix_policy),
                              "launch": {"arguments": {k: v for k, v in arguments.items() if k != "model"},
                                         "environment": overrides,
                                         "stock_topk_rebuilt": plain is not None},
                              "warmups": warmups, "workloads": rows}
    result["provenance"]["traffic"] = {"rate": a.rate, "timing_seed": a.timing_seed}

    def prepare(w: Workload, repeat: int, warmup: bool) -> tuple[str, list[dict], list[float] | None]:
        scheduled = w.schedule(served["model"], vocab_size, a.seed + int(warmup), a.rate, a.timing_seed)
        requests = [body for _, body in scheduled.requests]
        if a.prefix_policy == "isolated":
            requests = isolate(requests, w.name, repeat, warmup=warmup)
        arrivals = [t for t, _ in scheduled.requests] if a.rate else None
        return scheduled.identity, requests, arrivals

    store: Path | None = None
    if arm == "record":
        store = a.store
        store.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.checkpoint / "config.json", store / "config.json")
        result["store"] = str(store)
    groups: dict[int, list[Workload]] = {}
    for w in listed:
        groups.setdefault(w.every_steps, []).append(w)
    vocab_size = vocab(a.checkpoint)

    def save() -> None:
        write_json(a.out / f"{arm}.json", result)
        if store is not None:
            write_json(store / "record.json", result)
            posted(store, a.out / "store")

    ended: str | None = None
    occurrences: dict[str, int] = {}
    for k, (every, group) in enumerate(groups.items()):
        if ended is not None:
            rows += [row(w.name, None, "not run", ended, workload=w._asdict()) for w in group]
            continue
        log = a.out / f"{arm}-{k}.log"
        if arm == "settings":   # the pins armed as a second engine's processes arm them, and no recorder
            env = environment(os.environ, configuration.environment, invariant, REPLAY, replaying(configuration.name), site)
        else:
            record = None if store is None else recording(configuration.name, store, every)
            env = environment(os.environ, configuration.environment, invariant, ENV, record, site, plain)
        start = time.monotonic()
        try:
            server = launch(arguments, env, a.port or free_port(), log, a.startup_s)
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
            for w in group:
                if ended is not None:
                    rows.append(row(w.name, None, "not run", ended, workload=w._asdict()))
                    continue
                repeat = occurrences.get(w.name, 0)
                occurrences[w.name] = repeat + 1
                identity, requests, arrivals = prepare(w, repeat, False)
                at = log.stat().st_size if log.exists() else 0
                start, failed = time.monotonic(), None
                more: dict[str, Any] = {"dataset": identity, "startup_s": startup_s, "repeat": repeat,
                                        "requests_sha256": request_digest(requests, arrivals)}
                try:
                    if a.warmup:
                        _, warm, warm_arrivals = prepare(w, repeat, True)
                        more["warmup_sha256"] = request_digest(warm, warm_arrivals)
                        t = time.monotonic()
                        drive(server, warm, w.concurrency, warm_arrivals)
                        more["warmup_s"] = time.monotonic() - t
                        if store is not None and n is not None and Layout(store / str(n)).advice.exists():
                            t = time.monotonic()
                            poke = {**warm[0], "prompt": warm[0]["prompt"][:1], "max_tokens": 1}
                            boundary_tokens = served_close(server, Layout(store / str(n)), Layout(store / str(n + 1)),
                                                           poke)
                            more["warmup_close_s"] = time.monotonic() - t
                            warmups.append(n)
                            n += 1
                    more["served"], more["outputs"] = drive(server, requests, w.concurrency, arrivals)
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
                            failed = failed or (type(e).__name__, str(e)[:2000])
                            ended = f"serving did not close epoch {n}"
                        if failed is None:
                            try:
                                t = time.monotonic()
                                more["recorded_requests"] = emissions.bind(layout, requests, more["outputs"],
                                                                           more["boundary_tokens"])
                                more["verify_outputs_s"] = time.monotonic() - t
                            except Exception as e:  # noqa: BLE001 -- evidence failure leaves later epochs usable
                                failed = ("unmatched emissions", str(e)[:2000])
                    elif failed is None:
                        try:
                            recorded(layout.advice, log)
                        except RuntimeError as e:
                            failed, ended = ("no recorder", str(e)), "the engine ran no recorder"
                if ended is None and not server.alive():
                    ended = f"the engine died serving {w.name}"
                    failed = failed or ("engine died", refusal(log, 1, at)[1])
                rows.append(row(w.name, failed is None, *(failed or (None, None)), time.monotonic() - start,
                                workload=w._asdict(), engine=k, **more))
                save()
        finally:
            server.stop()
    save()
    return 0 if all(r["pass"] for r in rows) else 1


POSTED = re.compile(r"(config|record|close|replay)\.json|\d+/(advice|stop|emitted/\d+|boundaries/0/index\.json)"
                    r"|launches/\d+\.jsonl")
"""A store's files `close` and `align` read: its advice, the emitted tokens, each following boundary 0's index and
what the phases wrote. No KV state, prompts or weights."""


def posted(store: Path, out: Path) -> None:
    """The store's `POSTED` files copied into ``out``, where a run's output carries them off the node."""
    for p in sorted(store.rglob("*")):
        rel = p.relative_to(store).as_posix()
        if p.is_file() and POSTED.fullmatch(rel):
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, out / rel)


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
    from verity_vllm.errors import Refused

    with view(store, n) as root:
        epoch = Adapter(configuration, root, checkpoint, second, advice_bits, registries()).begin_epoch()
        if plans_only:
            epoch.plan_recording()
            yield epoch, None
            return
        refused = None
        try:
            epoch.end_epoch()
        except Refused as e:
            if e.reason not in UNSTATED:
                raise
            refused = str(e)
        yield epoch, refused


def close(a: argparse.Namespace) -> int:
    """Each epoch of ``a.store`` serving closed, compiled from its files alone (the advice and the following boundary
    0's index, `POSTED`): its plans, the precheck of each call's template, and the Program's size where its circuit
    is stated. Needs no GPU."""
    from verity_vllm import adapter as A
    from verity_vllm.errors import Refused

    configuration = named(configuration_of(a.store, a.configuration))
    rows: list[dict[str, Any]] = []
    result = {"configuration": configuration.name, "store": str(a.store), "epochs": rows}
    for n, name in epochs(a.store):
        start = time.monotonic()
        try:
            with closing(a.store, n, configuration, a.store, no_engine, a.advice_bits) as (epoch, refused):
                plan = [{"replay_block": b, "step": s, "by_rank": list(counts)}
                        for b, s, counts in A.planned_launches(epoch)]
                more: dict[str, Any] = {"circuit_refused": refused, "prechecked": prechecked(A.prechecked(epoch)),
                                        "launch_plan": plan, "advice_sha256": epoch.advice_sha256}
                if refused is None:
                    nodes, size = A.size(epoch)
                    more["program"] = {"nodes": nodes, "bytes": size, "blocks": len(epoch.blocks),
                                       "applications": sum(isinstance(b, A.Application) for b in epoch.blocks)}
            note = refused and f"the circuit is refused ({refused}); the plans are measured"
            rows.append(row(name or str(n), True, None, note, time.monotonic() - start, epoch=n, **more))
        except Refused as e:
            rows.append(row(name or str(n), False, e.reason, e.detail, time.monotonic() - start, epoch=n))
        except Exception as e:  # noqa: BLE001 -- one epoch's crash is its row; the next is closed all the same
            rows.append(row(name or str(n), False, type(e).__name__, str(e)[:2000], time.monotonic() - start, epoch=n))
        write_json(a.out / "close.json", result)
    write_json(a.out / "close.json", result)
    write_json(a.store / "close.json", result)
    return verdict(rows, f"{a.store} holds no epoch serving closed")


NO_EVIDENCE = "no-evidence"
"""A replay that shows nothing: no epoch, no step, a rank absent from a step or a rank with no planned launch."""


def unshown(rows: Sequence[Any], world: int) -> str | None:
    """What ``rows`` (`verity_vllm.adapter.Aligned`) leave unshown of a replay on ``world`` ranks, None where every
    step has each rank's row and each row a planned launch."""
    if not rows:
        return "the replay aligned no step"
    by: dict[tuple[int, int], set[int]] = {}
    for r in rows:
        ranks = by.setdefault((r.replay_block, r.step), set())
        if not 0 <= r.rank < world or r.rank in ranks:
            return f"block {r.replay_block} step {r.step} unexpected or repeated rank {r.rank}"
        ranks.add(r.rank)
        if r.aligned != r.planned:
            return f"block {r.replay_block} step {r.step} rank {r.rank} aligned {r.aligned} of {r.planned}"
        if r.planned < 1:
            return f"block {r.replay_block} step {r.step} rank {r.rank} planned no launch"
    for (block, step), ranks in by.items():
        if missing := sorted(set(range(world)) - ranks):
            return f"block {block} step {step} has no row of ranks {missing}"
    if {r.rank for r in rows if r.served_tokens > 0} != set(range(world)):
        return "the replay checked no emitted tokens on one or more ranks"
    return None


def alignment(epoch: Any, world: int) -> tuple[dict[str, Any], tuple[str, str] | None]:
    """The epoch's `aligned` figure and its first failure: a divergence, else a step whose tokens differ, else what
    the replay leaves `unshown` on ``world`` ranks."""
    from verity_vllm import adapter as A

    rows = A.aligned(epoch)
    got = aligned(rows)
    if (first := got["first_divergence"]) is not None:
        return got, (first["reason"], f"step {first['step']} rank {first['rank']}: {first['detail']}")
    if wrong := [r for r in rows if not r.tokens]:
        row = wrong[0]
        return got, (row.token_reason or NO_EVIDENCE, f"step {row.step} rank {row.rank}: {row.token_error}")
    if (missing := unshown(rows, world)) is not None:
        return got, (NO_EVIDENCE, missing)
    return got, None


def verdict(rows: Sequence[Mapping[str, Any]], what: str) -> int:
    """A phase's exit over its epochs' rows: 0 where there is one and every one passed; none is a failure, said."""
    if not rows:
        print(f"{NO_EVIDENCE}: {what}", file=sys.stderr)
    return 0 if rows and all(r["pass"] for r in rows) else 1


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
    if a.epochs is not None:
        if missing := sorted(set(a.epochs) - names.keys()):
            return verdict([], f"requested epochs absent from store: {missing}")
        if len(a.epochs) != len(set(a.epochs)):
            return verdict([], "requested an epoch twice")
    picked = [n for n in names if a.epochs is None or n in a.epochs]
    launches.mkdir(exist_ok=not capture_only)
    try:
        for n in picked:
            timings: dict[str, float] = {}
            start, more, failed = time.monotonic(), {"timings": timings}, None
            with (launches / f"{n}.jsonl").open("w") as f:
                capture = None
                try:
                    opening = time.monotonic()
                    with closing(a.store, n, configuration, a.checkpoint, second, a.advice_bits,
                                 plans_only=capture_only) as (epoch, refused):
                        more["advice_sha256"] = epoch.advice_sha256
                        checking = time.monotonic()
                        timings["planning_s" if capture_only else "reclose_s"] = checking - opening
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
                        elif refused is None:
                            reading = time.monotonic()
                            more["materialize"] = materialize(epoch, a.blocks)
                            timings["materialize_s"] = time.monotonic() - reading
                            failed = failed or next(((m["reason"], f"block {m['name']}: {m['detail']}")
                                                     for m in more["materialize"] if not m["pass"]), None)
                except Refused as e:
                    failed = (e.reason, e.detail)
                except Exception as e:  # noqa: BLE001 -- one epoch's crash is its row; the next is replayed
                    failed = (type(e).__name__, str(e)[:2000])
            if not capture_only:
                (a.store / "launches").mkdir(exist_ok=True)
                shutil.copyfile(launches / f"{n}.jsonl", a.store / "launches" / f"{n}.jsonl")
            rows.append(row(names.get(n) or str(n), failed is None, *(failed or (None, None)), time.monotonic() - start,
                            epoch=n, launches=str(launches / f"{n}.jsonl"), **more))
            write_json(report_path, result)
    finally:
        if shared and not isinstance(shared[0], Exception):
            shared[0].close()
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
    engine: what `replay` aligned, again from the files (`POSTED`)."""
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
    out = row(str(n), failed is None, *(failed or (None, None)), time.monotonic() - start, epoch=n, **more)
    write_json(a.out / "align.json", {"configuration": configuration.name, "store": str(a.store), "epochs": [out]})
    print(json.dumps({k: out[k] for k in ("name", "pass", "reason", "detail")}))
    return 0 if out["pass"] else 1


SERVED = {"plain": "stock", "settings": "under the configuration's settings and pins, with no recorder",
          "record": "recording"}
"""The arms that serve, each what the one before it serves with and one thing more: between `plain` and `settings`
is what serving replayably costs, between `settings` and `record` what recording it costs."""


class Unmatched(ValueError):
    """The two arms' files are not of one run's settings and requests, so no figure sets one against the other."""


def trials(doc: Mapping[str, Any] | None, key: str = "workloads") -> dict[str, list[dict[str, Any]]]:
    """A phase's rows by workload, each workload's repeats in the order served."""
    out: dict[str, list[dict[str, Any]]] = {}
    for r in (doc or {}).get(key, ()):
        out.setdefault(r["name"], []).append(r)
    return out


def paired(plain: Mapping[str, Any], other: Mapping[str, Any], what: str) -> int | None:
    """The first request whose output differs between two served rows of one trial, None where none does. `Unmatched`
    where the rows served other requests or another number of output tokens: ``what`` names them."""
    apart = [k for k in ("dataset", "requests_sha256", "warmup_sha256") if plain.get(k) != other.get(k)]
    if plain["served"]["output_tokens"] != other["served"]["output_tokens"]:
        apart.append("output_tokens")
    if apart:
        raise Unmatched(f"{what} differ in {', '.join(apart)}")
    for row in (plain, other):
        outputs = row.get("outputs")
        if (not outputs or len(outputs) != row["served"]["requests"] or
                any(not isinstance(x, str) or not re.fullmatch(r"tokens:[0-9a-f]{64}", x) for x in outputs)):
            raise Unmatched(f"{what} lack per-request token evidence")
    if len(plain["outputs"]) != len(other["outputs"]):
        raise Unmatched(f"{what} differ in request count")
    return next((k for k, (a, b) in enumerate(zip(plain["outputs"], other["outputs"], strict=True))
                 if a != b), None)


def figures_of(plain: Mapping[str, Any] | None, record: Mapping[str, Any] | None, closed_: Mapping[str, Any] | None,
               replayed: Mapping[str, Any] | None, settings: Mapping[str, Any] | None = None
               ) -> dict[str, dict[str, Any]]:
    """Each workload's figures from what the phases wrote, a trial each time it was served: an arm's cost against
    plain's where both served that trial (``settings_throughput_ratio``, ``recording_throughput_ratio``, each the
    trials' median at the workload), the replay's and the precheck's ratios and the Program's bytes of the trial's
    epoch. ``outputs_equal`` (``settings_outputs_equal``) says whether each request's output is the same in the arm
    and plain, ``first_output_mismatch`` the first request where it is not. `Unmatched` where an arm's provenance is
    not plain's, or a trial's two arms served other requests or another number of output tokens."""
    arms = {"settings": trials(settings), "recording": trials(record)}
    for arm, doc in (("settings", settings), ("record", record)):
        if plain and doc and (plain.get("provenance") is None or plain.get("provenance") != doc.get("provenance")):
            raise Unmatched(f"plain's provenance {plain.get('provenance')} is not {arm}'s {doc.get('provenance')}")
    plains = trials(plain)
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
                if not (p and r and p.get("served") and r.get("served")):
                    continue
                differs = paired(p, r, f"{name} trial {i}: plain and {arm}")
                if differs is None:
                    f[f"{arm}_throughput_ratio"] = cost(p["served"], r["served"])["throughput_ratio"]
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
        medians = {k: quantile([f[k] for f in each if k in f], 0.5)
                   for k in ("settings_throughput_ratio", "recording_throughput_ratio") if any(k in f for f in each)}
        out[name] = {**medians, "trials": each}
    return out


def figures(a: argparse.Namespace) -> int:
    def read(path: Path | None) -> Any:
        return json.loads(path.read_text()) if path is not None and path.is_file() else None

    store = a.store
    try:
        got = figures_of(read(a.plain), *(read(store / f"{k}.json") if store else None
                                          for k in ("record", "close", "replay")), settings=read(a.settings))
    except Unmatched as e:
        print(f"figures: {e}", file=sys.stderr)
        return 1
    write_json(a.out / "result.json", got)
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
        s.add_argument("--prefix-policy", choices=PREFIX_POLICIES, default="shared",
                       help="isolated gives warmup and each measured pass separate prefix-cache namespaces")
        s.add_argument("--rate", type=float, default=0.0, help="offered requests/s, zero for unpaced")
        s.add_argument("--timing-seed", type=int, default=0)
        s.add_argument("--port", type=int, default=0, help="0: a free one")
        s.add_argument("--startup-s", type=float, default=3600.0)
        if arm == "plain":
            s.add_argument("--stock-topk", type=Path, default=None,
                           help="vLLM's own cooperative top-k built for the card (build_ext.py --stock --out DIR), "
                                "which the plain arm routes cooperative_topk to: the pin's wheel holds no image of it "
                                "for a B300")
        elif arm == "record":
            s.add_argument("--store", type=Path, required=True, help="the store the epochs are recorded in")
    s = sub.add_parser("close", help="compile each closed epoch of a store from its files; no GPU")
    sub.add_parser("capture", help="archive second-engine observations for offline alignment without circuit emission")
    s = sub.add_parser("replay", help="replay and align each closed epoch of a store on a second engine")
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
            workloads(a.workloads)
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


def replay_evidence(records: Sequence[Mapping[str, Any]], closed: Sequence[Mapping[str, Any]],
                    replays: Sequence[Mapping[str, Any]], world: int, *, store: Path | None = None) -> str | None:
    """Recheck published rows against the measured epochs, rank count and HTTP output totals.

    The replay checks IDs against recorded emissions. This audit checks coverage
    independently of aggregate pass flags. Pass the store to check HTTP outputs against
    emitted sequences as well. Without it the result covers rank rows and counts only.
    Circuit precheck is a separate result.
    """
    if type(world) is not int or world < 1:
        return "missing tensor parallel size"
    epochs = [r.get("epoch") for r in records]
    if not epochs or any(type(n) is not int or n < 0 for n in epochs) or len(set(epochs)) != len(epochs):
        return "missing or duplicate measured epoch"
    if any([r.get("epoch") for r in rows] != epochs for rows in (closed, replays)):
        return "closed or replayed epochs differ from measured epochs"
    for record, close, replay in zip(records, closed, replays, strict=True):
        label = f"epoch {record['epoch']}"
        if any(r.get("pass") is not True for r in (record, close, replay)) or replay.get("plans_only"):
            return f"{label} needs successful recording, close and replay"
        total = (record.get("served") or {}).get("output_tokens")
        if type(total) is not int or total < 1:
            return f"{label} missing measured output count"
        figure = replay.get("aligned") or {}
        rows = []
        for item in figure.get("rows") or ():
            if (any(type(item.get(k)) is not int or item[k] < 0
                    for k in ("replay_block", "step", "rank", "planned", "aligned", "served_tokens"))
                    or item.get("tokens") is not True or item.get("reason") or item.get("token_reason")):
                return f"{label} missing or failed rank evidence"
            rows.append(SimpleNamespace(**item))
        if issue := unshown(rows, world):
            return f"{label} {issue}"
        steps = {r.step for r in rows}
        if steps != set(range(len(steps))) or len(rows) != world * len(steps):
            return f"{label} missing or repeated step"
        plan = close.get("launch_plan")
        if not isinstance(plan, list) or len(plan) != len(steps):
            return f"{label} missing close plan or different number of planned steps"
        for step, expected in enumerate(plan):
            if (not isinstance(expected, dict) or type(expected.get("step")) is not int or expected["step"] != step
                    or type(expected.get("replay_block")) is not int or not isinstance(expected.get("by_rank"), list)
                    or len(expected["by_rank"]) != world or any(type(n) is not int or n < 1 for n in expected["by_rank"])):
                return f"{label} invalid close plan for step {step}"
        counts = {}
        for r in rows:
            expected = plan[r.step]
            if r.replay_block != expected["replay_block"] or r.planned != expected["by_rank"][r.rank]:
                return f"{label} step {r.step} rank {r.rank} differs from close plan"
            if counts.setdefault(r.step, r.served_tokens) != r.served_tokens:
                return f"{label} emitted token count differs across ranks"
        controls = record.get("boundary_tokens", 0)
        if type(controls) is not int or controls < 0 or any(counts.get(i) != 1 for i in range(controls)):
            return f"{label} invalid boundary token evidence"
        if sum(counts.values()) != total + controls:
            return f"{label} emitted token count differs from serving"
        if store is not None:
            try:
                directory = store / str(record["epoch"])
                with (directory / "advice").open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                if close.get("advice_sha256") != digest or replay.get("advice_sha256") != digest:
                    return f"{label} close or replay does not match posted advice"
                emissions.verify(directory, record, counts)
            except (OSError, ValueError) as e:
                return f"{label} {e}"
        launches = sum(r.planned for r in rows)
        if (figure.get("planned"), figure.get("aligned"), figure.get("steps"), figure.get("steps_tokens_equal")) != (
                launches, launches, len(steps), len(steps)):
            return f"{label} aggregate differs from rank evidence"
    return None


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
    if not closed_ or (bad := next((r for r in closed_ if not r["pass"]), None)):
        return Guard(False, "no recorded epoch closed" if not closed_ else
                     f"epoch {bad['epoch']} did not close: {bad['reason']}: {bad['detail']}")
    if bad := next((r for r in replayed if not r["pass"]), None):
        return Guard(False, f"epoch {bad['epoch']}'s replay failed: {bad['reason']}: {bad['detail']}")
    figures_ = [r.get("aligned") for r in replayed]
    if len(figures_) != len(closed_) or not all(f and f["planned"] > 0 for f in figures_):
        return Guard(False, "a closed epoch's replay planned no launch")
    epochs = [r["epoch"] for r in closed_]
    if len(set(epochs)) != len(epochs) or [r.get("epoch") for r in replayed] != epochs:
        return Guard(False, "replayed epochs differ from closed epochs")
    if any(f["aligned"] != f["planned"] or f["steps"] < 1 or f["steps_tokens_equal"] != f["steps"] for f in figures_):
        return Guard(False, "incomplete launch or token alignment")
    done, planned = sum(f["aligned"] for f in figures_), sum(f["planned"] for f in figures_)
    equal, steps = sum(f["steps_tokens_equal"] for f in figures_), sum(f["steps"] for f in figures_)
    return Guard(True, f"{len(closed_)} recorded epochs closed and their replay aligned {done} of {planned} planned "
                       f"launches; {equal} of {steps} steps replayed the served tokens; {said}")


def binaries(directories: Sequence[str]) -> dict[str, str]:
    """The GPU binaries the served engines load: the installed vLLM's shared objects and the builds ``directories``."""
    import importlib.util

    spec = importlib.util.find_spec("vllm")
    roots = [Path(spec.origin).parent] if spec and spec.origin else []
    return digests(f for root in [*roots, *map(Path, filter(None, directories))] for f in root.rglob("*.so"))


PARAMETERS: dict[str, Parameter] = {
    "arm": "recording", "prefix_policy": "shared", "checkpoint": "", "selectors": "", "stock_topk": "", **W.PARAMETERS,
    "concurrency": 0,
    "every_steps": EVERY_STEPS, "passes": 3, "seed": 0, "advice_bits": 1 << 32, "blocks": "0", "startup_s": 3600.0}
"""``dataset`` is an input dataset's name or `W.SPELLED`, whose ids are generated from ``seed``; ``concurrency`` 0 sends
all of a pass's requests at once."""


def measure(configuration: str, p: Mapping[str, Parameter], out: Path) -> Measured:
    """``passes`` passes of the workload, each served by stock, the arm and stock again in `order`, one engine start a
    serve, each recorded pass its own epoch; then close and replay over the recorded epochs; outputs under ``out``."""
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
        workloads(one)
    except ValueError as e:
        raise Refused(f"--dataset {p['dataset']} --split {p['split']!r}: {e}") from e
    if p["selectors"]:
        from verity_vllm.recorder.arming import SELECTORS

        os.environ[SELECTORS] = str(p["selectors"])
    arm, store, checkpoint = str(p["arm"]), out / "store", str(p["checkpoint"])
    bits = ["--advice-bits", str(p["advice_bits"])]
    trial = ServingTrial(configuration=configuration, checkpoint=Path(checkpoint), workloads=one, seed=int(p["seed"]),
                         rate=rate, timing_seed=int(p["timing_seed"]), prefix_policy=str(p["prefix_policy"]),
                         startup_s=float(p["startup_s"]),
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
             "context length, KV pool and step sizes and vLLM's defaults for the rest, none of the adapter's "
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

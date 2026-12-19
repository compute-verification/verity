"""What an arm of Verity costs vLLM's serving: one supported configuration served by vLLM's OpenAI server as stock and
with the arm, on the same requests and seed; then, for the recording arm, the recorded epoch closed and every replay
block replayed and aligned against its plans."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import tomllib
import urllib.request
from collections.abc import Callable, Collection, Mapping, MutableMapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..bench import Benchmark, Guard, Measured, Number, Parameter, Refused, digests

ARMS = ("recording", "commitment", "pouw", "poub", "attester")
"""The arms serving is measured with; each but recording is refused until its driver exists."""
DRIVEN = ("recording",)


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


STOCK = ("model", "tensor_parallel_size", "kv_cache_dtype", "speculative_config", "seed")
"""The engine arguments stock vLLM serves with: the model's own, every other setting vLLM's default."""


def stock(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """The stock arm's engine arguments: what a developer serves without Verity, ``arguments``' `STOCK` alone."""
    return {k: arguments[k] for k in STOCK if k in arguments}


def on_path(environ: Mapping[str, str], site: str) -> str:
    """``environ``'s PYTHONPATH with ``site`` first."""
    return os.pathsep.join(p for p in (site, environ.get("PYTHONPATH")) if p)


def environment(base: Mapping[str, str], configured: Mapping[str, str], invariant: tuple[str, str], plugin: str,
                record: str | None, site: str) -> dict[str, str]:
    """An arm's server environment. The stock arm's (``record`` None) is ``base``, with no plugin; the recording
    arm's adds the configuration's variables, its batch-invariance setting, the recorder plugin's variable ``plugin``
    set to ``record`` and ``site``, which declares the plugin, first on PYTHONPATH."""
    env = {k: v for k, v in base.items() if k != plugin}
    if record is None:
        return env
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


def unset(environ: MutableMapping[str, str], variables: Collection[str]) -> None:
    """Remove ``variables`` from ``environ``: the stock arm serves without them, and the recording arm and the second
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


def bodies(model: str, count: int, prompt_tokens: int, output_tokens: int, vocab: int, seed: int) -> list[dict]:
    """The workload: ``count`` completion requests of ``prompt_tokens`` token ids generated from ``seed``, each
    decoding exactly ``output_tokens`` greedily under its own seed."""
    rng = random.Random(seed)
    return [{"model": model, "prompt": [rng.randrange(vocab) for _ in range(prompt_tokens)],
             "max_tokens": output_tokens, "ignore_eos": True, "temperature": 0.0,
             "seed": seed + i} for i in range(count)]


def quantile(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summary(served: Sequence[tuple[float, int]], wall_s: float) -> dict[str, float]:
    """One pass's figures from each request's (latency in seconds, output tokens) and the pass's wall time."""
    latencies = [s for s, _ in served]
    tokens = sum(n for _, n in served)
    return {"requests": len(served), "output_tokens": tokens, "wall_s": wall_s, "tokens_per_s": tokens / wall_s,
            "latency_p50_s": quantile(latencies, 0.5), "latency_p90_s": quantile(latencies, 0.9),
            "latency_max_s": max(latencies)}


def samples(base: Sequence[Mapping[str, float]], arm: Sequence[Mapping[str, float]]) -> dict[str, list[float]]:
    """The two numbers, one sample a pass: the arm's pass over the stock pass of the same index."""
    return {"throughput_ratio": [a["tokens_per_s"] / b["tokens_per_s"] for b, a in zip(base, arm, strict=True)],
            "latency_p90_ratio": [a["latency_p90_s"] / b["latency_p90_s"] for b, a in zip(base, arm, strict=True)]}


def aligned(rows: Sequence[Any]) -> dict[str, Any]:
    """Launches aligned before each (replay block, step, rank)'s first divergence over those planned, with every row
    (`verity_vllm.adapter.Aligned`) and the first that diverged."""
    planned, done = sum(r.planned for r in rows), sum(r.aligned for r in rows)
    first = next((dict(vars(r)) for r in rows if r.reason is not None), None)
    return {"ratio": done / planned if planned else 1.0, "aligned": done, "planned": planned,
            "steps": len({(r.replay_block, r.step) for r in rows}),
            "steps_tokens_equal": len({(r.replay_block, r.step) for r in rows if r.tokens}),
            "first_divergence": first, "rows": [dict(vars(r)) for r in rows]}


def prechecked(share: Any) -> dict[str, Any]:
    """Calls whose template the precheck accepts over calls, with the calls refused by each condition and each refused
    template's message (`verity_vllm.compiler.circuit.Prechecked`)."""
    return {"ratio": share.accepted / share.calls if share.calls else 1.0, "accepted": share.accepted,
            "calls": share.calls, "refused": dict(share.refused), "messages": dict(share.messages)}


def guard(closed: str | None, replay: Mapping[str, Any] | None) -> Guard:
    """Held where the recorded epoch closed (``closed`` None, else why not) and its replay figure was produced over
    at least one planned launch."""
    if closed is not None:
        return Guard(False, f"the recorded epoch did not close: {closed}")
    if replay is None or not replay["planned"]:
        return Guard(False, "the recorded epoch closed, but its replay planned no launch")
    return Guard(True, f"the recorded epoch closed and its replay aligned {replay['aligned']} of {replay['planned']} "
                       f"planned launches; {replay['steps_tokens_equal']} of {replay['steps']} steps replayed the "
                       "served tokens")


def vocab(checkpoint: Path) -> int:
    return int(json.loads((checkpoint / "config.json").read_text())["vocab_size"])


def post(port: int, body: Mapping[str, Any]) -> dict:
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=3600) as r:  # noqa: S310
        return json.loads(r.read())


def drive(port: int, requests: Sequence[Mapping[str, Any]], concurrency: int) -> dict[str, float]:
    def one(body: Mapping[str, Any]) -> tuple[float, int]:
        start = time.monotonic()
        tokens = post(port, body)["usage"]["completion_tokens"]
        return time.monotonic() - start, tokens

    start = time.monotonic()
    with ThreadPoolExecutor(concurrency) as pool:
        served = list(pool.map(one, requests))
    return summary(served, time.monotonic() - start)


def launch(arguments: Mapping[str, Any], env: Mapping[str, str], port: int, log: Path, startup_s: float) -> subprocess.Popen:
    argv = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--port", str(port), *flags(arguments)]
    server = subprocess.Popen(argv, env=dict(env), stdout=log.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    deadline, unready = time.monotonic() + startup_s, "no answer"
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"the server exited {server.returncode} before it was ready ({log})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return server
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
"""The refusals of an epoch's circuit after its plans are made."""


def close(end_epoch: Callable[[], None], step: Callable[[], object], tries: int = 30) -> str | None:
    """End the epoch: serving closes it at its next step, so one request is sent each time it is still open. The
    refusal of its circuit, None where it is stated; a refusal of the wiring leaves the plans measurable."""
    from verity_vllm.errors import Refused as AdapterRefused

    for _ in range(tries):
        try:
            end_epoch()
            return None
        except AdapterRefused as e:
            if e.reason in UNSTATED:
                return str(e)
            if e.reason != "epoch-open":
                raise
        step()
    raise RuntimeError(f"serving did not close the epoch in {tries} steps")


def binaries(selectors: str) -> dict[str, str]:
    """The GPU binaries the served engines load: the installed vLLM's shared objects and the selectors' build."""
    spec = importlib.util.find_spec("vllm")
    roots = [Path(spec.origin).parent] if spec and spec.origin else []
    return digests(f for root in [*roots, *([Path(selectors)] if selectors else [])] for f in root.rglob("*.so"))


PARAMETERS: dict[str, Parameter] = {
    "arm": "recording", "checkpoint": "", "selectors": "", "requests": 64, "concurrency": 16, "prompt_tokens": 512,
    "output_tokens": 128, "seed": 0, "passes": 3, "every_steps": 256, "advice_bits": 1 << 32, "port": 8000,
    "startup_s": 3600.0}


def measure(configuration: str, p: Mapping[str, Parameter], out: Path) -> Measured:
    """Each arm's server launched once and driven ``passes`` times with the same requests; the arm's parts (each pass,
    the replay's rows, the precheck) in ``out``/parts.json and the servers' logs beside it."""
    if p["arm"] not in ARMS:
        raise Refused(f"--arm {p['arm']}: one of {', '.join(ARMS)}")
    if p["arm"] not in DRIVEN:
        raise Refused(f"--arm {p['arm']}: its driver does not exist yet; serving measures {', '.join(DRIVEN)}")
    if not p["checkpoint"]:
        raise Refused("--checkpoint: the configuration's checkpoint directory")
    if bad := [k for k in ("requests", "concurrency", "prompt_tokens", "output_tokens", "passes", "every_steps",
                           "advice_bits") if int(p[k]) < 1]:
        raise Refused(f"{', '.join('--' + k.replace('_', '-') for k in bad)}: a positive integer")
    import verity_vllm
    from verity_vllm import Adapter
    from verity_vllm import adapter as A
    from verity_vllm.configuration import Mode, load
    from verity_vllm.errors import Refused as AdapterRefused
    from verity_vllm.extensions import DEFAULT
    from verity_vllm.pins import PINS
    from verity_vllm.recorder.arming import BATCH_INVARIANT, REPLAY, SELECTORS, VARIABLES
    from verity_vllm.recorder.plugin import ENV
    from verity_vllm.replay.engine import Engine, arguments

    checkpoint, port = Path(str(p["checkpoint"])), int(p["port"])
    site = str(plugin_site(out / "site", Path(verity_vllm.__file__).resolve().parents[1] / "pyproject.toml"))
    unset(os.environ, {*VARIABLES, *(k for pin in PINS for k, _ in pin.environment), BATCH_INVARIANT, ENV, REPLAY})
    if p["selectors"]:
        os.environ[SELECTORS] = str(p["selectors"])
    c = load(configuration)
    served = serving(arguments(c, DEFAULT.serving(c.build.vllm).api, checkpoint), c.capture_sizes)
    invariant = (BATCH_INVARIANT, "1" if c.mode is Mode.BATCH_INVARIANT else "0")
    requests = bodies(served["model"], int(p["requests"]), int(p["prompt_tokens"]), int(p["output_tokens"]),
                      vocab(checkpoint), int(p["seed"]))
    store = out / "store"
    epoch = Adapter(c, store, checkpoint, Engine, int(p["advice_bits"]), DEFAULT).begin_epoch()
    parts: dict[str, Any] = {}
    closed: str | None = "the epoch was not ended"
    refused: str | None = None
    for arm in ("stock", p["arm"]):
        record = None if arm == "stock" else recording(c.name, store, int(p["every_steps"]))
        env = environment(os.environ, c.environment, invariant, ENV, record, site)
        server = launch(stock(served) if arm == "stock" else served, env, port, out / f"{arm}.log", float(p["startup_s"]))
        try:
            parts[arm] = [drive(port, requests, int(p["concurrency"])) for _ in range(int(p["passes"]))]
            if arm == "recording":
                recorded(epoch.layout.advice, out / f"{arm}.log")
                start = time.monotonic()
                try:
                    refused = close(epoch.end_epoch, lambda: post(port, {**requests[0], "max_tokens": 1}))
                    closed = None
                except (AdapterRefused, RuntimeError) as e:
                    closed = str(e)
                parts["end_epoch_s"] = time.monotonic() - start
        finally:
            stop(server)
    replay = None
    if closed is None:
        sys.path.insert(0, site)        # the second engine's processes, this one among them, load the plugin as they start
        os.environ["PYTHONPATH"] = on_path(os.environ, site)
        os.environ[REPLAY] = replaying(c.name)
        try:
            replay = parts["aligned"] = aligned(A.aligned(epoch))
        except AdapterRefused as e:
            closed = f"its replay was refused: {e}"
        parts["prechecked"] = prechecked(A.prechecked(epoch))
        parts["circuit_refused"] = refused
        if refused is None:
            nodes, size = A.size(epoch)
            parts["program"] = {"nodes": nodes, "bytes": size,
                                "applications": sum(isinstance(b, A.Application) for b in epoch.blocks)}
            epoch.release_values()
    (out / "parts.json").write_text(json.dumps(parts, indent=1, sort_keys=True) + "\n")
    return Measured(samples(parts["stock"], parts[p["arm"]]), guard(closed, replay),
                    binaries(str(p["selectors"])))


BENCHMARK = Benchmark(
    question="What does an arm of Verity cost vLLM's serving of a supported configuration?",
    numbers=(Number("throughput_ratio", "output tokens a second, the arm's over stock's", "higher"),
             Number("latency_p90_ratio", "a request's 90th-percentile latency, the arm's over stock's", "lower")),
    baseline="stock vLLM at the configuration's pinned build: the model's own engine arguments and vLLM's defaults "
             "for the rest, none of the adapter's environment, pins or plugin; the same requests and seed",
    guard="the recorded epoch closes and its replay figure is produced over at least one planned launch",
    parameters=PARAMETERS,
    measure=measure,
)

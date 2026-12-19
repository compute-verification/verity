"""What recording costs, how much of the replay aligns with the plan, and how many calls the proof backend's precheck
accepts: one supported configuration served by vLLM's OpenAI server plain and with the adapter recording, on the same
requests and seed; then the recorded epoch closed, every replay block replayed and aligned against its plans, each
call's template prechecked, the Program's size and the blocks asked for materialized where the circuit is stated, and the
values released."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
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

ARMS = ("plain", "recording")


def parse(argv: Sequence[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configuration", required=True, help="a name in adapters/vllm/supported.toml")
    ap.add_argument("--checkpoint", type=Path, required=True, help="the configuration's checkpoint directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--output-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every-steps", type=int, default=256, help="the recorder's steps between two boundaries")
    ap.add_argument("--advice-bits", type=int, default=1 << 32, help="the registered cap on an epoch's advice")
    ap.add_argument("--blocks", default="0", help="the epoch's blocks to materialize, by index: I,J,... or all")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--startup-s", type=float, default=3600.0)
    ap.add_argument("--stock-topk", type=Path, default=None,
                    help="vLLM's own cooperative top-k built for the card (build_ext.py --stock --out DIR), which the "
                         "plain arm routes cooperative_topk to: the pin's wheel holds no image of it for a B300")
    a = ap.parse_args(argv)
    for name in ("requests", "concurrency", "prompt_tokens", "output_tokens", "every_steps", "advice_bits"):
        if getattr(a, name) < 1:
            ap.error(f"--{name.replace('_', '-')} is a positive integer")
    return a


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
"""The engine arguments the plain arm serves with: the model's own, every other setting vLLM's default."""


def stock(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """The plain arm's engine arguments: what a developer serves without Verity, ``arguments``' `STOCK` alone."""
    return {k: arguments[k] for k in STOCK if k in arguments}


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


def bodies(model: str, count: int, prompt_tokens: int, output_tokens: int, vocab: int, seed: int) -> list[dict]:
    """The workload: ``count`` completion requests of ``prompt_tokens`` token ids drawn from ``seed``, each decoding
    exactly ``output_tokens`` greedily under its own seed."""
    draw = random.Random(seed)
    return [{"model": model, "prompt": [draw.randrange(vocab) for _ in range(prompt_tokens)],
             "max_tokens": output_tokens, "ignore_eos": True, "temperature": 0.0,
             "seed": seed + i} for i in range(count)]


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
    return {"ratio": done / planned if planned else 1.0, "aligned": done, "planned": planned,
            "steps": len({(r.replay_block, r.step) for r in rows}),
            "steps_tokens_equal": len({(r.replay_block, r.step) for r in rows if r.tokens}),
            "first_divergence": first, "rows": [dict(vars(r)) for r in rows]}


def prechecked(share: Any) -> dict[str, Any]:
    """Calls whose template the precheck accepts over calls, with the calls refused by each condition and each refused
    template's message (`verity_vllm.compiler.circuit.Prechecked`)."""
    return {"ratio": share.accepted / share.calls if share.calls else 1.0, "accepted": share.accepted,
            "calls": share.calls, "refused": dict(share.refused), "messages": dict(share.messages)}


def figures(result: Mapping[str, Any]) -> dict[str, float]:
    """The figures a run is tracked by; the Program's bytes where the circuit is stated."""
    return {"recording_throughput_ratio": result["cost"]["throughput_ratio"],
            "aligned_launches_ratio": result["aligned"]["ratio"],
            "prechecked_calls_ratio": result["prechecked"]["ratio"],
            **({"program_bytes": result["program"]["bytes"]} if "program" in result else {})}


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


def drive(port: int, requests: Sequence[Mapping[str, Any]], concurrency: int) -> dict[str, float]:
    def one(body: Mapping[str, Any]) -> tuple[float, int]:
        start = time.monotonic()
        tokens = post(port, body)["usage"]["completion_tokens"]
        return time.monotonic() - start, tokens

    start = time.monotonic()
    with ThreadPoolExecutor(concurrency) as pool:
        served = list(pool.map(one, requests))
    return summary(served, time.monotonic() - start)


#: what vLLM's engine core logs as it dies starting (vllm/v1/engine/core.py run_engine_core)
ENGINE_DIED = "EngineCore failed to start"
_PREFIX = re.compile(r"^(\([A-Za-z]+ pid=\d+\)\s*)?([A-Z]+ \S+ \S+ \[[^]]+\]\s?)?")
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


def launch(arguments: Mapping[str, Any], env: Mapping[str, str], port: int, log: Path, startup_s: float) -> subprocess.Popen:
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
    from verity_vllm.errors import Refused

    for _ in range(tries):
        try:
            end_epoch()
            return None
        except Refused as e:
            if e.reason in UNSTATED:
                return str(e)
            if e.reason != "epoch-open":
                raise
        step()
    raise RuntimeError(f"serving did not close the epoch in {tries} steps")


def main(argv: Sequence[str] | None = None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    import verity_vllm
    from verity_vllm import Adapter
    from verity_vllm import adapter as A
    from verity_vllm.configuration import Mode, load
    from verity_vllm.extensions import DEFAULT
    from verity_vllm.pins import PINS
    from verity_vllm.recorder.arming import BATCH_INVARIANT, REPLAY, VARIABLES, serving_kernel
    from verity_vllm.recorder.plugin import ENV
    from verity_vllm.replay.engine import Engine, arguments

    a.out.mkdir(parents=True, exist_ok=True)
    site = str(plugin_site(a.out / "site", Path(verity_vllm.__file__).resolve().parents[1] / "pyproject.toml"))
    topk = serving_kernel("dsa_topk")
    unset(os.environ, {*VARIABLES, *(k for p in PINS for k, _ in p.environment), BATCH_INVARIANT, ENV, REPLAY,
                       topk.ENV, topk.LOG_ENV, topk.EXT_ENV, topk.STEPS_ENV})
    plain = stock_topk(a.out / "site-plain", a.stock_topk, os.environ) if a.stock_topk else None
    configuration = load(a.configuration)
    served = serving(arguments(configuration, DEFAULT.serving(configuration.build.vllm).api, a.checkpoint),
                     configuration.capture_sizes)
    invariant = (BATCH_INVARIANT, "1" if configuration.mode is Mode.BATCH_INVARIANT else "0")
    requests = bodies(served["model"], a.requests, a.prompt_tokens, a.output_tokens, vocab(a.checkpoint), a.seed)
    store = a.out / "store"
    adapter = Adapter(configuration, store, a.checkpoint, Engine, a.advice_bits,
                      DEFAULT)
    epoch = adapter.begin_epoch()
    result: dict[str, Any] = {"configuration": configuration.name, "workload": {
        k: getattr(a, k) for k in ("requests", "concurrency", "prompt_tokens", "output_tokens", "seed")}}
    refused: str | None = "the epoch was not ended"
    for arm in ARMS:
        record = None if arm == "plain" else recording(configuration.name, store, a.every_steps)
        env = environment(os.environ, configuration.environment, invariant, ENV, record, site, plain)
        server = launch(stock(served) if arm == "plain" else served, env, a.port, a.out / f"{arm}.log", a.startup_s)
        try:
            result[arm] = drive(a.port, requests, a.concurrency)
            if arm == "recording":
                recorded(epoch.layout.advice, a.out / f"{arm}.log")
                start = time.monotonic()
                refused = close(epoch.end_epoch, lambda: post(a.port, {**requests[0], "max_tokens": 1}))
                result["end_epoch_s"] = time.monotonic() - start
        finally:
            stop(server)
    result["cost"] = cost(result["plain"], result["recording"])
    sys.path.insert(0, site)        # the second engine's processes, this one among them, load the plugin as they start
    os.environ["PYTHONPATH"] = on_path(os.environ, site)
    os.environ[REPLAY] = replaying(configuration.name)
    result["aligned"] = aligned(A.aligned(epoch))
    result["prechecked"] = prechecked(A.prechecked(epoch))
    result["circuit_refused"] = refused
    if refused is None:
        nodes, size = A.size(epoch)
        blocks = epoch.blocks
        result["program"] = {"nodes": nodes, "bytes": size, "applications": sum(isinstance(b, A.Application)
                                                                                for b in blocks)}
        picked = [blocks[i] for i in chosen(a.blocks, len(blocks))]
        start = time.monotonic()
        epoch.materialize_io(picked)
        result["materialize"] = {"blocks": len(blocks), "materialized": len(picked), "seconds": time.monotonic() - start}
        epoch.release_values()
    result["figures"] = figures(result)
    (a.out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps(result["figures"], sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

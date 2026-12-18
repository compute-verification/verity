"""Every Call of a stand-in capture evaluated on its captured operands and held to the capture: the Match of one card.

    verity-vllm call-match capture --out DIR --plugin-site SITE [--arm triton|served|served-mtp] [--target JSON] [--dry-run]   # one GPU
    verity-vllm call-match check --capture DIR/log --out OUT [--shard I/K] [--jobs J]                        # CPU
    verity-vllm call-match merge --out OUT SHARD_OUT...

The stand-in is GLM-5.3 cut to one card: a TP8 rank's shapes at TP1 (8 heads, the dense and expert intermediates divided by
8, all 256 experts), four layers (three dense, one MoE with its own indexer), random weights, served at class G's limits
under the DSA top-k plugin (``SITE``, as ``benchmarks/dsa_topk/dsa_topk.py site SITE`` writes it; its mode is
``VERITY_DSA_TOPK``'s, else the class's), eager, on the V1 model runner, ``--requests`` requests (one by default) arriving
together, each of ``--prompt`` tokens and ``--decode`` more, every step snapshotted. The arm picks the experts and the KV cache
(``triton``: the Triton experts on the auto cache; ``served``: vLLM's own choice on an FP8 cache, with the served plugins;
``served-mtp``: that with the served recipe's MTP drafter, five draft tokens a step, its propose recorded as each step's draft
phase), and ``--target`` adds target fields; the device is the card's. ``--dry-run`` writes the files and prints the capture's
command without the tokenizer or the run.

``check`` folds the log with the stand-in's derived profile and evaluates the Calls whose index is I modulo K, up to
``--batch`` Calls of one Definition in a child under ``--call-s`` and ``--call-gb``, ``--jobs`` at a time, on their operands
stacked into one `evaluate_batch` (`call_eval.operands`; an
Embedding on its token's row, `call_eval.embedding_operands`; a batch whose child dies is evaluated again in halves) and holds its returns to the capture (`call_eval.call_twin`).
``OUT/table.json`` has, per step, layer and launch and per role (the binding pattern), the Calls exact, mismatched and
not evaluated (each reason counted) and the launches refused by name with the reason; ``merge`` sums shards' tables.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from verity_vllm import settings
from verity_vllm.options import UsageError, option
from verity_vllm.log import init_logger, write

logger = init_logger(__name__)

__all__ = ["COMMANDS", "CaptureOptions", "CheckOptions", "MergeOptions", "config", "main"]

REPO, REVISION, ROLE = "zai-org/GLM-5.3", "aca966e4e02791568aa6a4ced368624b3d897f42", "GLM53STANDIN"
LAYER = re.compile(r"layers\.(\d+)[./]")
#: a served arm's vLLM general plugins beside the DSA top-k's, as serving loads them
SERVED_PLUGINS = {"verity_captured_kv_writes": "verity_vllm.engine.captured_kv_writes:register"}
ARMS = {"triton": {"target": {"moe_backend": "triton"}, "engine": (), "plugins": {}, "capture": ()},
        "served": {"target": {}, "engine": ('kv_cache_dtype="fp8"',), "plugins": SERVED_PLUGINS, "capture": ()},
        "served-mtp": {"target": {}, "plugins": SERVED_PLUGINS, "capture": ("--draft",),
                       "engine": ('kv_cache_dtype="fp8"', 'speculative_config={"method": "mtp", "num_speculative_tokens": 5}')}}
COUNTS = ("exact", "mismatched", "not_evaluated", "refused")


@dataclass(frozen=True, kw_only=True)
class CaptureOptions:
    """Capture the stand-in's observation log and every step's snapshots on this card."""
    out: str = option("--out")
    plugin_site: str = option("--plugin-site", help="the DSA top-k plugin's site directory (benchmarks/dsa_topk/dsa_topk.py site DIR)")
    tokenizer_from: str | None = option("--tokenizer-from", default=None, help="a checkpoint directory to copy the tokenizer from")
    arm: str = option("--arm", choices=sorted(ARMS), default="triton")
    target: str = option("--target", default="{}", help="target fields over the arm's, as JSON")
    prompt: int = option("--prompt", type=int, default=32)
    decode: int = option("--decode", type=int, default=3)
    requests: int = option("--requests", type=int, default=1, help="requests of --prompt tokens each, arriving together")
    dry_run: bool = option("--dry-run", default=False, action="store_true", help="write the files and print the command; fetch and run nothing")


@dataclass(frozen=True, kw_only=True)
class CheckOptions:
    """Fold a capture and evaluate its Calls of one shard, each held to the capture."""
    capture: str = option("--capture")
    out: str = option("--out")
    shard: str = option("--shard", default="0/1", help="I/K: the Calls whose index is I modulo K")
    jobs: int = option("--jobs", type=int, default=1, help="children evaluating at a time")
    batch: int = option("--batch", type=int, default=64,
                        help="Calls of one Definition a child evaluates, together in one `evaluate_batch` (it packs 64 to a word)")
    batch_mb: int = option("--batch-mb", type=int, default=1024,
                           help="operand bytes one `evaluate_batch` of a child holds (it takes about 11 bytes per operand byte)")
    call_s: int = option("--call-s", type=int, default=600, help="a child's time for each `evaluate_batch`")
    call_gb: int = option("--call-gb", type=int, default=64,
                          help="address space a child may take past the fold's, at most its share of the job's cgroup room")
    budget_s: int = option("--budget-s", type=int, default=0, help="stop starting Calls after this many seconds (0: none)")
    rows_over: int = option("--rows-over", type=int, default=16384,
                            help="a one-row GEMM of more output rows is evaluated on sampled rows (`call_eval.gemm_rows_twin`)")
    rows: int = option("--rows", type=int, default=256, help="the output rows sampled, beside the argmax row")
    rows_seed: int = option("--rows-seed", type=int, default=0)


@dataclass(frozen=True, kw_only=True)
class MergeOptions:
    """Sum shards' tables into one."""
    out: str = option("--out")
    shards: list[str] = option("shards", nargs="+", help="each shard's check --out")


def config() -> dict:
    """The stand-in's HF config: GLM-5.3's cut to four layers, 256 experts and 8 heads, its intermediates divided by 8."""
    from verity_vllm.engine.profiles.stand_in import GLM53, cut
    cfg = cut(json.loads(GLM53.read_text()), layers=4, experts=256, heads=8)
    cfg["intermediate_size"] //= 8
    cfg["moe_intermediate_size"] //= 8
    return cfg


def capture(a: CaptureOptions) -> int:
    from verity_vllm.engine.profiles.engine_classes import CLASS_G_SERVED, DSA_TOPK_ENV
    from verity_vllm.engine.profiles.stand_in import COPIED
    out, site = Path(a.out), Path(a.plugin_site)
    if not (site / "dsa_topk.py").is_file():
        raise UsageError(f"--plugin-site {site}: no dsa_topk.py there (benchmarks/dsa_topk/dsa_topk.py site {site})")
    for name, ep in ARMS[a.arm]["plugins"].items():
        info = site / f"{name}-0.0.dist-info"
        info.mkdir(exist_ok=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name.replace('_', '-')}\nVersion: 0.0\n")
        (info / "entry_points.txt").write_text(f"[vllm.general_plugins]\n{name} = {ep}\n")
    ck = out / "checkpoint"
    ck.mkdir(parents=True, exist_ok=True)
    (ck / "config.json").write_text(json.dumps(config(), indent=1) + "\n")
    src = Path(a.tokenizer_from) if a.tokenizer_from else None
    for name in () if a.dry_run else COPIED:
        if src is not None and (src / name).is_file():
            (ck / name).write_bytes((src / name).read_bytes())
        else:
            from huggingface_hub import hf_hub_download
            try:
                (ck / name).write_bytes(Path(hf_hub_download(REPO, name, revision=REVISION)).read_bytes())
            except (OSError, ValueError) as e:
                logger.warning("%s: %s: %s", name, type(e).__name__, e)
    if not a.dry_run and not (ck / "tokenizer.json").is_file():
        raise UsageError("no tokenizer.json: give --tokenizer-from, or a Hugging Face cache that holds it")
    manifest = {"hf_home": settings.HF_HOME or "",
                "checkpoints": [{"repo": REPO, "role": ROLE, "revision": REVISION, "downloaded": True, "local_path": str(ck),
                                 "safetensors_sha256": {},
                                 "config_sha256": hashlib.sha256((ck / "config.json").read_bytes()).hexdigest()}]}
    (out / "checkpoints.json").write_text(json.dumps(manifest, indent=1) + "\n")
    wl = {"requests": [{"request_id": f"r{r}", "prompt_token_ids": [(7919 * i + 1009 * (r + 1)) % 150000 + 100 for i in range(a.prompt)],
                        "max_tokens": a.decode + 1} for r in range(a.requests)],
          "sampling": {"variant": "greedy", "ignore_eos": True}, "case": ROLE, "execution": "eager",
          "engine": {"revision": REVISION}}
    (out / "workload.json").write_text(json.dumps(wl, indent=1) + "\n")
    chunks = -(-a.prompt // CLASS_G_SERVED["long_prefill_token_threshold"])
    env = {**DSA_TOPK_ENV, **settings.environ(), "VLLM_USE_V2_MODEL_RUNNER": "0",
           "PYTHONPATH": os.pathsep.join([str(site), settings.PYTHONPATH or ""])}
    target = {**ARMS[a.arm]["target"], "batch_invariant": False, **json.loads(a.target)}
    args = [sys.executable, "-m", "verity_vllm.pipeline.cli", "m1-capture", "--workload", str(out / "workload.json"),
            "--out", str(out / "log"), "--checkpoints", str(out / "checkpoints.json"), "--case", ROLE,
            "--snapshot-steps", ",".join(str(s) for s in range(chunks + a.decode)),
            "--snapshot-max-bytes", str(8 << 30), "--snapshot-max-bytes-op", str(8 << 30), "--snapshot-roots",
            "--target", json.dumps(target), *ARMS[a.arm]["capture"],
            *(x for kv in ARMS[a.arm]["engine"] for x in ("--engine-arg", kv)),
            "--engine-arg", 'load_format="dummy"', "--engine-arg", "max_model_len=4096",
            *(x for k, v in CLASS_G_SERVED.items() for x in ("--engine-arg", f"{k}={v}"))]
    logger.info("%s", " ".join(args))
    if a.dry_run:
        print(json.dumps({"args": args, "env": {k: env[k] for k in ("VLLM_USE_V2_MODEL_RUNNER", "PYTHONPATH")}}))
        return 0
    return subprocess.call(args, env=env)


class _CosSin:
    """The weights parameter's ``cos_sin`` field from the capture's ``cos_sin_cache.npy``, which no snapshot holds; every other
    weight is read from its snapshot."""

    def __init__(self, wtype: Any, path: Path) -> None:
        from verity_vllm.program.frontend.rules.family import _field_intervals
        self.path, self.intervals, self.w = path, _field_intervals(wtype, ""), None

    def available(self) -> bool:
        return self.path.exists()

    def words(self, lo: int, hi: int) -> np.ndarray:
        out = []
        for flo, fhi, name in self.intervals:
            if fhi <= lo or flo >= hi:
                continue
            if name != "cos_sin":
                raise LookupError(f"weights field {name}: read from its snapshot only")
            if self.w is None:
                self.w = np.ascontiguousarray(np.load(self.path)).reshape(-1)
            out.append(self.w[max(lo, flo) - flo:min(hi, fhi) - flo].astype(np.uint64))
        w = np.concatenate(out) if out else np.zeros(0, np.uint64)
        if w.size != hi - lo:
            raise LookupError(f"weights leaves [{lo}, {hi}) not covered")
        return w


def _vm_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmSize:"):
            return int(line.split()[1]) << 10
    return 0


def _room(proc: Path = Path("/proc/self/cgroup"), root: Path = Path("/sys/fs/cgroup")) -> int | None:
    """The bytes this process's cgroup (v2) and its ancestors may still take, the least of them; None under no limit."""
    text = proc.read_text() if proc.is_file() else ""
    if "::" not in text:
        return None
    rel = text.split("::", 1)[1].strip().strip("/")
    room = None
    for d in [root / rel, *(root / rel).parents]:
        if not d.is_relative_to(root):
            break
        limit, used = d / "memory.max", d / "memory.current"
        if limit.is_file() and used.is_file() and (top := limit.read_text().strip()) != "max":
            r = int(top) - int(used.read_text())
            room = r if room is None else min(room, r)
    return room


#: what a Call's evaluation raises on operands or a Definition it can't evaluate, counted as that Call's reason
EVAL_ERRORS = (ArithmeticError, AssertionError, AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError)


def _alarm(*_: Any) -> None:
    raise TimeoutError("over the Call's time")


def _reason(why: str) -> str:
    """A reason with its numbers and views elided, so equal reasons count together."""
    return re.sub(r"ViewDesc\([^)]*\)", "VIEW", re.sub(r"\d+", "N", why))[:160]


class _Children:
    """Calls evaluated in forked children, ``jobs`` at a time, each under ``seconds`` and ``extra_bytes`` of address space past
    the parent's, so one Call too large to evaluate is reported and frees what it took."""

    def __init__(self, jobs: int, seconds: int, extra_bytes: int) -> None:
        self.jobs, self.seconds, self.extra = jobs, seconds, extra_bytes
        self.dir = Path(tempfile.mkdtemp(prefix="call-match-"))
        self.running: dict[int, tuple[Path, Any]] = {}

    def start(self, fn: Any, tag: Any) -> None:
        import resource
        path = self.dir / f"{len(self.running)}-{time.monotonic_ns()}.json"
        limit = _vm_bytes() + self.extra
        pid = os.fork()
        if pid == 0:
            out: dict = {"error": "an exception outside EVAL_ERRORS"}
            try:
                resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
                signal.signal(signal.SIGALRM, _alarm)
                signal.alarm(self.seconds)
                out = {"ok": fn()}
            except MemoryError:
                out = {"error": f"over {self.extra >> 30} GiB"}
            except EVAL_ERRORS as e:
                out = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            finally:
                try:
                    path.write_text(json.dumps(out, default=str))
                finally:
                    os._exit(0)
        self.running[pid] = (path, tag)

    def wait(self) -> tuple[dict, Any]:
        pid, status = os.wait()
        path, tag = self.running.pop(pid)
        if not path.exists():
            how = f"signal {os.WTERMSIG(status)}" if os.WIFSIGNALED(status) else f"exit {os.WEXITSTATUS(status)}"
            return {"error": f"died ({how})"}, tag
        got = json.loads(path.read_text())
        path.unlink()
        return got, tag


def _row() -> dict:
    return {**dict.fromkeys(COUNTS, 0), "words": 0, "words_off": 0, "reasons": Counter(), "specs": set()}


def check(a: CheckOptions) -> int:
    from verity.circuits.evaluation import evaluate_batch

    from verity_vllm.check import fold_compare
    from verity_vllm.check.fold_compare import SnapshotStore, Values, _attach_specs
    from verity_vllm.check.match import call_eval
    from verity_vllm.observe.events import DispatchEnter, RunHeader, TritonLaunch
    from verity_vllm.observe.fold.fold import fold
    from verity_vllm.observe.fold.profiles.generic import build_profile
    from verity_vllm.observe.log import read_log

    m_ = re.fullmatch(r"(\d+)/(\d+)", a.shard)
    if not m_ or not 0 <= int(m_[1]) < int(m_[2]):
        raise UsageError(f"--shard {a.shard!r}: I/K with 0 <= I < K")
    shard, of = int(m_[1]), int(m_[2])
    for dt in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu"):
        fold_compare._NP.setdefault(dt, np.uint8)
    log, out = Path(a.capture), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    events = list(read_log(log / "log.jsonl.gz"))
    where = {e.id: (e.step, e.module, e.op if isinstance(e, DispatchEnter) else e.fn)
             for e in events if isinstance(e, (DispatchEnter, TritonLaunch))}

    def layer_of(module: str | None) -> int | None:
        m = LAYER.search(module or "")
        return int(m[1]) if m else None

    kv = next(e for e in events if isinstance(e, RunHeader)).profile["cache"]["kv_cache_dtype"]
    profile = build_profile(ROLE, 1, hf_config=config(), repo=REPO, revision=REVISION, kv_cache_dtype=kv)
    t0 = time.time()
    res = fold(events, profile, strict=False, with_program=False, check_widths=False)
    _attach_specs(res)
    fold_s = round(time.time() - t0)
    every = calls(res)
    logger.info("fold %ds: %d Calls, %d constants, %d refused launches, %d errors", fold_s, len(every),
                len(res.instances) - len(every), res.report.unsupported, len(res.errors))
    store = SnapshotStore(log)
    vals = Values(res, store, _CosSin(res.params[-1][1], log / "cos_sin_cache.npy"))
    writes = call_eval.write_events(res)

    def evaluate_one(m: dict) -> dict:
        spec = m["_spec"]
        if call_eval.gemm_rows(spec) and spec.bindings["N"] > a.rows_over:
            x = call_eval.operands(res, store, vals, m, upto=1)[0]
            return call_eval.gemm_rows_twin(store, m, x, a.rows, a.rows_seed)
        args = call_eval.operands(res, store, vals, m) if spec.name != "Embedding" else None
        if args is None:
            tok = call_eval.operands(res, store, vals, m, upto=1)[0]
            spec, args = call_eval.embedding_operands(store, m, tok)
        got = np.asarray(evaluate_batch(spec, *[w.reshape(1, -1) for w in args])).reshape(-1)
        return call_eval.call_twin(store, m, [int(x) for x in got], writes)

    def alone(m: dict) -> bool:
        spec = m["_spec"]
        return spec.name == "Embedding" or bool(call_eval.gemm_rows(spec) and spec.bindings["N"] > a.rows_over)

    def run(ms: list[dict], args: list[list[np.ndarray]]) -> list[dict]:
        # a child ends by one evaluation past the shard's budget, so the shard writes its table inside its job's time
        left = a.call_s if deadline is None else min(a.call_s, int(deadline + a.call_s - time.time()))
        if left <= 0:
            raise TimeoutError("past the shard's budget")
        signal.alarm(left)
        stacked = [np.stack([x[j].reshape(-1) for x in args]) for j in range(len(args[0]))]
        got = np.asarray(evaluate_batch(ms[0]["_spec"], *stacked)).reshape(len(ms), -1)
        return [call_eval.call_twin(store, m, [int(x) for x in g], writes) for m, g in zip(ms, got)]

    def evaluate_unit(ms: list[dict]) -> list[dict]:
        if len(ms) == 1 and alone(ms[0]):
            return [{"ok": evaluate_one(ms[0])}]
        return evaluate_many(ms, lambda m: call_eval.operands(res, store, vals, m), run, a.batch_mb << 20)

    by_launch: dict = defaultdict(_row)
    by_role: dict = defaultdict(_row)

    def note(m: dict, kind: str, why: str | None = None, tw: dict | None = None) -> None:
        step, module, op = where.get(m["event"], (m.get("step"), None, None))
        for r in (by_launch[(m.get("step", step), layer_of(module or m.get("name")), op or m.get("name"))],
                  by_role[m.get("pattern") or "?"]):
            r[kind] += 1
            r["specs"].add(m["_spec"].id.split("{")[0])
            if why:
                r["reasons"][_reason(why)] += 1
            if tw:
                r["words"] += int(tw.get("compared") or 0)
                r["words_off"] += len(tw.get("first_diff", ()))

    mine = [m for i, m in enumerate(every) if i % of == shard]
    deadline = time.time() + a.budget_s if a.budget_s else None
    room = _room()
    # a child over its share of the job's memory raises MemoryError, which `halves` takes, where the cgroup would kill the job
    extra = a.call_gb << 30 if room is None else max(1 << 30, min(a.call_gb << 30, room // max(1, a.jobs)))
    kids = _Children(max(1, a.jobs), a.call_s, extra)
    sampled: list[dict] = []

    queue = deque(units(mine, a.batch, alone))
    largest: dict[str, int] = {}

    def settle() -> None:
        got, ms = kids.wait()
        again = halves(ms, got, largest)
        if again:
            queue.extendleft(reversed(again))
            return
        for m, one in zip(ms, got["ok"] if "ok" in got else [got] * len(ms)):
            settle_one(m, one)

    def settle_one(m: dict, got: dict) -> None:
        if "error" in got:
            note(m, "not_evaluated", got["error"])
            return
        tw = got["ok"]
        if "rows" in tw:
            sampled.append({"step": m.get("step"), "event": m["event"], "spec": m["_spec"].id, "argmax": tw["argmax"],
                            "rows": tw["rows"]})
        kind = {True: "exact", False: "mismatched"}.get(tw.get("agree"), "not_evaluated")
        note(m, kind, None if kind == "exact" else (tw.get("why") or json.dumps(
            {k: v for k, v in tw.items() if k != "first_diff"})), tw)
        if kind == "mismatched":
            logger.info("mismatched %s event %s: %s", m["_spec"].id, m["event"], tw)

    while queue or kids.running:
        if not queue or len(kids.running) >= kids.jobs:
            settle()
            continue
        ms, *rest = pieces(queue.popleft(), largest)
        queue.extendleft(reversed(rest))
        if deadline is not None and time.time() > deadline:
            for m in ms:
                note(m, "not_evaluated", "past the shard's budget")
            continue
        kids.start(lambda ms=ms: evaluate_unit(ms), ms)
    if shard == 0:
        for event, op_, reason in res.report.refusals:
            step, module, op = where.get(event, (None, None, op_))
            for r in (by_launch[(step, layer_of(module), op or op_)], by_role[f"refused: {op_}"]):
                r["refused"] += 1
                r["reasons"][reason[:200]] += 1
    fold_doc = {"calls": len(every), "constants": len(res.instances) - len(every), "refused": res.report.unsupported,
                "errors": len(res.errors), "fold_s": fold_s}
    doc = {"capture": str(Path(a.capture)), "shard": [shard, of], "fold": fold_doc, "evaluated": len(mine),
           "by_launch": [{"step": k[0], "layer": k[1], "launch": k[2], **_plain(v)} for k, v in by_launch.items()],
           "by_role": {k: _plain(v) for k, v in by_role.items()}, "sampled_rows": sampled}
    (out / "table.json").write_text(json.dumps(_sorted(doc), indent=1, default=str) + "\n")
    _print(doc)
    return 0


def units(ms: list[dict], batch: int, alone: Any) -> list[list[dict]]:
    """The Calls as a child takes them: one a Call ``alone`` says is evaluated on its own, the rest gathered by Definition,
    ``batch`` at most, a unit leaving as it fills and the unfilled ones last."""
    out: list[list[dict]] = []
    gathering: dict[str, list[dict]] = {}
    for m in ms:
        if alone(m):
            out.append([m])
            continue
        u = gathering.setdefault(m["_spec"].id, [])
        u.append(m)
        if len(u) >= batch:
            out.append(gathering.pop(m["_spec"].id))
    return out + list(gathering.values())


def halves(ms: list[dict], got: dict, largest: dict[str, int]) -> list[list[dict]]:
    """A unit of several Calls whose child died or ran out of memory, as its two halves to evaluate again, its Definition's
    ``largest`` lowered to the half so its later units go no larger; nothing for any other outcome."""
    if len(ms) < 2 or not str(got.get("error", "")).startswith(("died", "over ")):
        return []
    h = len(ms) // 2
    key = ms[0]["_spec"].id
    largest[key] = min(largest.get(key, h), h)
    return [ms[:h], ms[h:]]


def pieces(ms: list[dict], largest: dict[str, int]) -> list[list[dict]]:
    """A unit cut into pieces no larger than ``largest`` holds for its Definition."""
    c = largest.get(ms[0]["_spec"].id, len(ms))
    return [ms[i:i + c] for i in range(0, len(ms), c)]


def evaluate_many(ms: list[dict], operands: Any, run: Any, batch_bytes: int) -> list[dict]:
    """Calls of one Definition evaluated together: ``run(calls, their operands)`` gives their twins from one stacked
    `evaluate_batch`, over groups whose ``operands`` hold at least ``batch_bytes`` or the last. Each Call's ``{"ok": twin}``,
    or ``{"error"}`` for operands that raised; a group whose evaluation raises is evaluated a Call at a time, so an error
    is its own Call's."""
    out: list[dict] = [{} for _ in ms]
    held: list[tuple[int, list]] = []

    def flush() -> None:
        try:
            got = [{"ok": tw} for tw in run([ms[i] for i, _ in held], [x for _, x in held])]
        except EVAL_ERRORS:
            got = []
            for i, x in held:
                try:
                    got += [{"ok": tw} for tw in run([ms[i]], [x])]
                except EVAL_ERRORS as e:
                    got.append({"error": f"{type(e).__name__}: {str(e)[:200]}"})
        for (i, _), one in zip(held, got):
            out[i] = one
        held.clear()
    for i, m in enumerate(ms):
        try:
            held.append((i, operands(m)))
        except EVAL_ERRORS as e:
            out[i] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        if held and sum(x.nbytes for _, args in held for x in args) >= batch_bytes:
            flush()
    if held:
        flush()
    return out


def calls(res: Any) -> list[dict]:
    """The fold's instances that are Calls: a constant gate (a Compute's `Const` operand) writes no capture value."""
    return [m for m in res.instances if "const" not in m]


def _plain(r: dict) -> dict:
    return {**{k: r[k] for k in (*COUNTS, "words", "words_off")}, "specs": sorted(r["specs"]), "reasons": dict(r["reasons"])}


def _launch_key(t: dict) -> tuple[int, int, str]:
    return (-1 if t["step"] is None else t["step"], -1 if t["layer"] is None else t["layer"], str(t["launch"]))


def _sorted(doc: dict) -> dict:
    return {**doc, "by_launch": sorted(doc["by_launch"], key=_launch_key), "by_role": dict(sorted(doc["by_role"].items()))}


def _add(into: dict, r: dict) -> None:
    for k in (*COUNTS, "words", "words_off"):
        into[k] = into.get(k, 0) + r[k]
    into["specs"] = sorted(set(into.get("specs", [])) | set(r["specs"]))
    reasons = Counter(into.get("reasons", {}))
    reasons.update(r["reasons"])
    into["reasons"] = dict(reasons)


def _print(doc: dict) -> None:
    total = dict.fromkeys(COUNTS, 0)
    for role, r in doc["by_role"].items():
        for k in COUNTS:
            total[k] += r[k]
        write(f"{role:40s} exact {r['exact']:6d} mismatched {r['mismatched']:4d} not evaluated {r['not_evaluated']:5d} "
              f"refused {r['refused']:4d}  {sorted(r['reasons'].items(), key=lambda kv: -kv[1])[:2]}")
    write(f"{'total':40s} " + " ".join(f"{k} {v}" for k, v in total.items()))


def merge(a: MergeOptions) -> int:
    docs = [json.loads((Path(s) / "table.json").read_text()) for s in a.shards]
    shards = sorted(d["shard"][0] for d in docs)
    of = {d["shard"][1] for d in docs}
    if len(of) != 1 or shards != list(range(next(iter(of)))):
        raise UsageError(f"shards {shards} of {sorted(of)}: give every shard of one K once")
    if len({d["fold"]["calls"] for d in docs}) != 1:
        raise UsageError("the shards folded different Calls: check one capture with one tree")
    by_launch: dict = {}
    by_role: dict = {}
    for d in docs:
        for t in d["by_launch"]:
            _add(by_launch.setdefault((t["step"], t["layer"], t["launch"]), {}), t)
        for role, r in d["by_role"].items():
            _add(by_role.setdefault(role, {}), r)
    doc = {"capture": docs[0]["capture"], "shards": len(docs), "fold": docs[0]["fold"],
           "evaluated": sum(d["evaluated"] for d in docs),
           "by_launch": [{"step": k[0], "layer": k[1], "launch": k[2], **v} for k, v in by_launch.items()],
           "by_role": by_role, "sampled_rows": sorted((r for d in docs for r in d.get("sampled_rows", ())), key=lambda r: r["event"])}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.json").write_text(json.dumps(_sorted(doc), indent=1, default=str) + "\n")
    _print(doc)
    return 0


COMMANDS = {"capture": CaptureOptions, "check": CheckOptions, "merge": MergeOptions}


def main(a: CaptureOptions | CheckOptions | MergeOptions) -> int:
    if isinstance(a, CaptureOptions):
        return capture(a)
    return check(a) if isinstance(a, CheckOptions) else merge(a)

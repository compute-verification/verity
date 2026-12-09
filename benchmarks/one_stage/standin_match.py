"""GLM-5.3's stand-in on one card through the Match capture, folded, each bound Call evaluated on its captured operands.

    python standin_match.py capture --out CAP [--arm triton|served] [--tokenizer-from CKPT]   # the node's vLLM environment, one GPU
    python standin_match.py check --capture CAP --out OUT                 # the workspace's, CPU

The stand-in keeps a TP8 rank's shapes at TP1: 8 heads, the dense and expert intermediates divided by 8, all 256 experts, four
layers (three dense, one MoE with its own indexer), random weights. It is served at class G's limits, experts and top-k
(`engine_classes`, the top-k through `benchmarks/dsa_topk`'s plugin, in the mode ``VERITY_DSA_TOPK`` names, else the class's),
eager and not batch invariant (vLLM has no sparse MLA backend for batch invariance on a cc 10.x card), one request of ``--prompt`` tokens and ``--decode`` more, the last prefill chunk
and the decode steps snapshotted (a prompt past the top-k's 2,048 keys reaches the MQA logits). ``--arm triton`` declares
the Triton experts on the auto KV cache; ``--arm served`` leaves the experts to vLLM's selection on an FP8 KV cache, as the served
engine runs. The stand-in runs the V1 model runner, whose ``_sample`` the capture hooks. ``check`` folds the log with the stand-in's
derived profile at TP1 (`generic.build_profile`), evaluates each bound Call of the snapshotted steps (`evaluate_batch`, in a
child of its own under ``--call-s`` and ``--call-gb``) on its operands as `a11.operands` reads them and holds its returns to the capture (`a11.call_twin`); ``OUT/table.json`` has, per step, layer and launch, the Calls
bound and exact, bound and mismatched (words), bound and not evaluated, and the launches no pattern binds with the reason, or
the fold's refusal; ``OUT/launches.json`` has every top-level launch per step, layer and module, and the first layers' weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO, REVISION, ROLE = "zai-org/GLM-5.3", "aca966e4e02791568aa6a4ced368624b3d897f42", "GLM53STANDIN"
LAYER = re.compile(r"layers\.(\d+)[./]")
ARMS = {"triton": {"target": {"moe_backend": "triton"}, "engine": ()},
        "served": {"target": {}, "engine": ('kv_cache_dtype="fp8"',)}}


def config() -> dict:
    from verity_vllm.engine.profiles.stand_in import GLM53, cut
    cfg = cut(json.loads(GLM53.read_text()), layers=4, experts=256, heads=8)
    cfg["intermediate_size"] //= 8
    cfg["moe_intermediate_size"] //= 8
    return cfg


def capture(a) -> int:
    from verity_vllm.engine.profiles.stand_in import COPIED
    from verity_vllm.engine.profiles.engine_classes import CLASS_G_SERVED, DSA_TOPK_ENV
    out = Path(a.out)
    ck = out / "checkpoint"
    ck.mkdir(parents=True, exist_ok=True)
    (ck / "config.json").write_text(json.dumps(config(), indent=1) + "\n")
    src = Path(a.tokenizer_from) if a.tokenizer_from else None
    for name in COPIED:
        if src is not None and (src / name).is_file():
            (ck / name).write_bytes((src / name).read_bytes())
        else:
            from huggingface_hub import hf_hub_download
            try:
                (ck / name).write_bytes(Path(hf_hub_download(REPO, name, revision=REVISION)).read_bytes())
            except Exception as e:  # noqa: BLE001
                print(f"[standin] {name}: {type(e).__name__}: {e}", flush=True)
    if not (ck / "tokenizer.json").is_file():
        raise SystemExit("no tokenizer.json")
    manifest = {"schema": "verity-vllm/checkpoints/v1", "hf_home": os.environ.get("HF_HOME", ""),
                "checkpoints": [{"repo": REPO, "role": ROLE, "revision": REVISION, "downloaded": True, "local_path": str(ck),
                                 "safetensors_sha256": {},
                                 "config_sha256": hashlib.sha256((ck / "config.json").read_bytes()).hexdigest()}]}
    (out / "checkpoints.json").write_text(json.dumps(manifest, indent=1) + "\n")
    prompt = [(7919 * i + 1009) % 150000 + 100 for i in range(a.prompt)]
    wl = {"requests": [{"request_id": "r0", "prompt_token_ids": prompt, "max_tokens": a.decode + 1}],
          "sampling": {"variant": "greedy", "ignore_eos": True}, "case": ROLE, "execution": "eager",
          "engine": {"revision": REVISION}}
    (out / "workload.json").write_text(json.dumps(wl, indent=1) + "\n")
    sys.path.insert(0, str(HERE.parent / "dsa_topk"))
    import dsa_topk
    site = dsa_topk.site(out / "site")
    chunks = -(-a.prompt // CLASS_G_SERVED["long_prefill_token_threshold"])
    env = {**DSA_TOPK_ENV, **os.environ, "VLLM_USE_V2_MODEL_RUNNER": "0",
           "PYTHONPATH": os.pathsep.join([str(site), os.environ.get("PYTHONPATH", "")])}
    args = [sys.executable, "-m", "verity_vllm.pipeline.cli", "m1-capture", "--workload", str(out / "workload.json"),
            "--out", str(out / "cap"), "--checkpoints", str(out / "checkpoints.json"), "--case", ROLE,
            "--snapshot-steps", ",".join(str(s) for s in range(chunks - 1, chunks + a.decode)),
            "--snapshot-max-bytes", str(8 << 30), "--snapshot-max-bytes-op", str(8 << 30), "--snapshot-roots",
            "--target", json.dumps({**ARMS[a.arm]["target"], "batch_invariant": False}),
            *(x for kv in ARMS[a.arm]["engine"] for x in ("--engine-arg", kv)),
            "--engine-arg", 'load_format="dummy"', "--engine-arg", "max_model_len=4096",
            *(x for k, v in CLASS_G_SERVED.items() for x in ("--engine-arg", f"{k}={v}"))]
    print("[standin]", " ".join(args), flush=True)
    return subprocess.call(args, env=env)


class _CosSin:
    """The weights parameter's ``cos_sin`` field from the capture's ``cos_sin_cache.npy``, which no snapshot holds; every other
    weight is read from its snapshot."""

    def __init__(self, wtype, path: Path) -> None:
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


def _isolated(fn, seconds: int, extra_bytes: int) -> dict:
    """``fn()``'s dict, computed in a forked child under ``seconds`` of time and ``extra_bytes`` of address space past the
    parent's, so one Call too large to evaluate is reported and frees what it took."""
    import resource
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            limit = _vm_bytes() + extra_bytes
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
            signal.alarm(seconds)
            out = {"ok": fn()}
        except MemoryError:
            out = {"error": f"over {extra_bytes >> 30} GiB"}
        except BaseException as e:  # noqa: BLE001
            out = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        try:
            os.write(w, json.dumps(out, default=str).encode())
        finally:
            os._exit(0)
    os.close(w)
    with os.fdopen(r, "rb") as f:
        data = f.read()
    _, status = os.waitpid(pid, 0)
    if not data:
        return {"error": f"died ({'signal ' + str(os.WTERMSIG(status)) if os.WIFSIGNALED(status) else 'exit ' + str(os.WEXITSTATUS(status))})"}
    return json.loads(data)


def _alarm(*_):
    raise TimeoutError("over the Call's time")


def check(a) -> int:
    sys.path.insert(0, str(HERE))
    import a11
    from verity.circuits.evaluation import evaluate_batch
    from verity_vllm.check.fold_compare import SnapshotStore, Values, _attach_specs
    from verity_vllm.check import fold_compare
    from verity_vllm.observe.events import DispatchEnter, Root, RunHeader, TritonLaunch
    from verity_vllm.observe.fold import resolver
    from verity_vllm.observe.fold.fold import FoldError, fold
    from verity_vllm.observe.fold.profiles.generic import build_profile
    from verity_vllm.observe.log import read_log

    for dt in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu"):
        fold_compare._NP.setdefault(dt, np.uint8)
    cap, out = Path(a.capture) / "cap", Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    unbound: list = []
    add = resolver.ResolutionReport.add

    def keep(self, r):
        if isinstance(r, resolver.Unsupported):
            unbound.append({"event": r.event_id, "op": r.op, "reason": r.reason, "detail": str(r.detail)[:300]})
        return add(self, r)
    resolver.ResolutionReport.add = keep

    events = list(read_log(cap / "log.jsonl.gz"))
    where = {e.id: (e.step, e.module, e.op if isinstance(e, DispatchEnter) else e.fn)
             for e in events if isinstance(e, (DispatchEnter, TritonLaunch))}

    def layer_of(module):
        m = LAYER.search(module or "")
        return int(m[1]) if m else None

    launches: dict = defaultdict(int)
    for e in events:
        if isinstance(e, (DispatchEnter, TritonLaunch)) and e.parent is None:
            launches[(e.step, layer_of(e.module), re.sub(r"^.*layers\.\d+\.", "", e.module or ""), where[e.id][2])] += 1
    roots = [{"name": e.name, "dtype": e.view.dtype, "shape": list(e.view.shape)} for e in events
             if isinstance(e, Root) and e.role == "weight" and (layer_of(e.name) or 0) <= 3]
    (out / "launches.json").write_text(json.dumps(
        {"launches": [{"step": k[0], "layer": k[1], "module": k[2], "launch": k[3], "count": v}
                      for k, v in sorted(launches.items(), key=lambda kv: str(kv[0]))], "weights": roots}, indent=1) + "\n")
    kv = next(e for e in events if isinstance(e, RunHeader)).profile["cache"]["kv_cache_dtype"]
    profile = build_profile(ROLE, 1, hf_config=config(), repo=REPO, revision=REVISION, kv_cache_dtype=kv)
    t0 = time.time()
    try:
        res = fold(events, profile, strict=False, with_program=False)
    except FoldError as e:
        (out / "table.json").write_text(json.dumps({"fold_error": str(e)}, indent=1) + "\n")
        raise
    _attach_specs(res)
    print(f"[check] fold {time.time() - t0:.0f}s: {len(res.instances)} Calls, {res.report.unsupported} unbound launches, "
          f"{len(res.errors)} errors", flush=True)
    fold_doc = {"calls": len(res.instances), "unbound": res.report.unsupported, "unbound_ops": res.report.unsupported_ops,
                "by_pattern": res.report.by_pattern, "by_spec": res.report.by_spec,
                "errors": [{k: str(v)[:400] for k, v in e.items()} for e in res.errors[:50]]}
    (out / "table.json").write_text(json.dumps({"fold": fold_doc, "table": None}, indent=1, default=str) + "\n")
    store = SnapshotStore(cap)
    vals = Values(res, store, _CosSin(res.params[-1][1], cap / "cos_sin_cache.npy"))
    writes = a11.write_events(res)

    rows: dict = defaultdict(lambda: {"exact": 0, "mismatched": 0, "words": 0, "words_off": 0, "not_evaluated": 0,
                                      "unbound": 0, "why": [], "specs": set()})
    seen: set = set()
    signal.signal(signal.SIGALRM, _alarm)
    deadline = time.time() + a.budget_s
    snapped = set(store.steps)

    def evaluate_one(spec, m):
        args = [w.reshape(1, -1) for w in a11.operands(res, store, vals, m)]
        got = np.asarray(evaluate_batch(spec, *args)).reshape(-1)
        return a11.call_twin(store, m, [int(x) for x in got], writes)

    for m in res.instances:
        step, module, op = where.get(m["event"], (m.get("step"), None, None))
        spec = m["_spec"]
        key = (m.get("step", step), layer_of(module or m.get("name")), op or m.get("name"))
        r = rows[key]
        r["specs"].add(spec.id)
        once = (key, spec.id)
        if once in seen or key[0] not in snapped or time.time() > deadline:
            r["not_evaluated"] += 1
            continue
        seen.add(once)
        got = _isolated(lambda: evaluate_one(spec, m), a.call_s, a.call_gb << 30)
        if "error" in got:
            r["not_evaluated"] += 1
            r["why"].append(f"{spec.id}: {got['error']}")
            print(f"[check] step {key[0]} layer {key[1]} {key[2]} {spec.id}: {got['error']}", flush=True)
            continue
        tw = got["ok"]
        print(f"[check] step {key[0]} layer {key[1]} {key[2]} {spec.id}: agree {tw.get('agree')}", flush=True)
        if tw.get("agree") is True:
            r["exact"] += 1
        elif tw.get("agree") is False:
            r["mismatched"] += 1
            r["why"].append(f"{spec.id}: {json.dumps({k: v for k, v in tw.items() if k != 'first_diff'})[:300]}")
        else:
            r["not_evaluated"] += 1
            r["why"].append(f"{spec.id}: {tw.get('why')}")
        r["words"] += int(tw.get("compared") or 0)
        r["words_off"] += len(tw.get("first_diff") or [])
    for u in unbound:
        step, module, op = where.get(u["event"], (None, None, u["op"]))
        r = rows[(step, layer_of(module), op or u["op"])]
        r["unbound"] += 1
        if len(r["why"]) < 3:
            r["why"].append(f"{u['reason']}: {u['detail']}")
    table = [{"step": k[0], "layer": k[1], "launch": k[2], **{**v, "specs": sorted(v["specs"])}}
             for k, v in sorted(rows.items(), key=lambda kv: (kv[0][0] if kv[0][0] is not None else -1,
                                                              kv[0][1] if kv[0][1] is not None else -1, str(kv[0][2])))]
    doc = {"fold": fold_doc, "tokens": {k: v for k, v in res.sampled.items()}, "table": table}
    (out / "table.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    for t in table:
        print(f"step {t['step']} layer {t['layer']} {t['launch']}: exact {t['exact']} mismatched {t['mismatched']} "
              f"not evaluated {t['not_evaluated']} unbound {t['unbound']} {t['specs'][:3]} {t['why'][:1]}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--out", required=True)
    c.add_argument("--tokenizer-from", default=None)
    c.add_argument("--arm", choices=sorted(ARMS), default="triton")
    c.add_argument("--prompt", type=int, default=32)
    c.add_argument("--decode", type=int, default=3)
    k = sub.add_parser("check")
    k.add_argument("--capture", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--call-s", type=int, default=120)
    k.add_argument("--budget-s", type=int, default=3600)
    k.add_argument("--call-gb", type=int, default=64, help="address space a Call's evaluation may take past the fold's")
    a = ap.parse_args()
    try:
        return capture(a) if a.cmd == "capture" else check(a)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

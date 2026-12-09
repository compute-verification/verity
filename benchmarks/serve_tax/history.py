"""Which engine state a request's served tokens depend on: one engine, built as a replay's (`replay.engine`, on the
served tactics), serves the first request of a served window, with the requests that arrived before it finished at
their served arrival steps (`mates`), under one history after another (`ARMS`), and each arm is compared with the
first, on a fresh engine.

    history.py --arm-dir OUT/ARM --load PASS [--rep 1] [--checkpoint DIR] [--tp N] --private DIR --out DIR

Each arm keeps the request's tokens, the tokens each engine step emitted, the top-``TOP`` logprobs of every position,
and after each of its first ``POINTS`` engine steps and at its finish, every KV layer's digest over the slots the
request's accepted tokens wrote (`slot_digests`: a slot past them may hold a rejected draft's or an earlier request's
bytes), in ``--private``/history_arms.json. history.json has, for each arm, whether its tokens are the served ones and
where it first differs from the first: its first differing token (position and engine step), logprob position, step
whose count of emitted tokens differs (a draft the target accepted or not: the same tokens can differ there), and
per digest point the first differing layer and block.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay as R  # noqa: E402 (beside this file)
import serve_tax as S  # noqa: E402
import tp_state as T  # noqa: E402

#: the logprobs kept per position
TOP = 5
#: the engine steps of an arm after each of which its KV is digested
POINTS = 4
#: prompt tokens above which the indexer selects among more keys than its top-k (GLM-5.3's ``index_topk``)
LONG = 2048
#: each arm: the request's history on the engine before it, in order. ``reset``: the prefix cache emptied, as the server
#: empties it between passes; ``other``: another request (the request's prompt rotated by one) served alone;
#: ``long``: the window's first request of more than ``LONG`` prompt tokens served alone, its tokens and logprobs kept;
#: ``zero_free``, ``nan_free``: every block but the null block set to 0, or to NaN (`tp_state.FILL`);
#: ``zero_on_alloc``: from then on every newly allocated block zeroed before the step that uses it, as vLLM does for
#: Mamba and mixed-precision caches (`enable_zeroing`); ``nan_null``: the null block set to NaN
ARMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fresh", ()),
    ("after_itself", ("reset",)),
    ("after_long_reset", ("reset", "long", "reset")),
    ("after_long_same_pass", ("reset", "long")),
    ("prefix_hit", ()),
    ("after_other", ("reset", "other", "reset")),
    ("zero_free", ("reset", "zero_free")),
    ("nan_free", ("reset", "nan_free")),
    ("zero_on_alloc", ("reset", "nan_free", "zero_on_alloc")),
    ("nan_null", ("reset", "nan_null")),
)


def _group_of(runner: Any, name: str) -> int:
    for g, group in enumerate(runner.kv_cache_config.kv_cache_groups):
        if name in group.layer_names:
            return g
    raise ValueError(f"history.slot_digests: layer {name} is in no KV cache group")


def slot_digests(worker: Any, ids: Sequence[Sequence[int]], n_tokens: int, block_size: int) -> dict[str, Any]:
    """This rank's digest of each KV layer over the first ``n_tokens`` slots of a request's blocks (``ids``, one list a
    KV cache group): per layer its SHA-512 and per block its BLAKE2b (`tp_state.BLOCK_DIGEST` bytes, hex). A layer whose
    second axis is not the block's slots is digested over its whole blocks the slots fill (``slots`` false)."""
    import torch

    runner = T.runner_of(worker)
    T._sync()
    out = []
    for name, t in T.kv_layers(runner):
        mine = list(ids[_group_of(runner, name)])
        slots = t.ndim >= 2 and t.shape[1] == block_size
        n_blocks = -(-n_tokens // block_size) if slots else n_tokens // block_size
        sel = mine[:n_blocks]
        rows = t.index_select(0, torch.as_tensor(sel, dtype=torch.long, device=t.device)).contiguous()
        if slots:
            rows = rows.view(torch.uint8).reshape(len(sel) * block_size, -1)[:n_tokens]
            per = [rows[i * block_size:(i + 1) * block_size] for i in range(len(sel))]
        else:
            per = list(rows.view(torch.uint8).reshape(len(sel), -1))
        host = [p.cpu().numpy().tobytes() for p in per]
        out.append({"name": name, "slots": slots, "digest": hashlib.sha512(b"".join(host)).hexdigest(),
                    "blocks": [hashlib.blake2b(h, digest_size=T.BLOCK_DIGEST).hexdigest() for h in host]})
    return {"rank": T.rank_record(worker)["rank"], "n_tokens": n_tokens, "layers": out}


def fill_pool(worker: Any, byte: int, null: bool) -> int:
    """Every KV layer's null block (``null``) or every other block set to ``byte``; the engine is idle."""
    n = T.runner_of(worker).kv_cache_config.num_blocks
    return T.fill_blocks(worker, [0] if null else range(1, n), byte)


def enable_zeroing_worker(worker: Any) -> bool:
    runner = T.runner_of(worker)
    if not hasattr(runner, "_kv_block_zeroer"):
        runner._init_kv_zero_meta()
        runner._kv_block_zeroer.warmup(runner.kv_cache_config.num_blocks)
    return True


def enable_zeroing(eng: Any, sched: Any) -> None:
    """vLLM's zeroing of newly allocated KV blocks turned on in a running engine: the scheduler hands each step's new
    block ids to the workers (``needs_kv_cache_zeroing``, each attention manager recording them), which zero them
    before the step's forward (`KVBlockZeroer`)."""
    from vllm.v1.kv_cache_interface import AttentionSpec

    eng.collective_rpc(enable_zeroing_worker)
    sched.needs_kv_cache_zeroing = True
    for mgr in sched.kv_cache_manager.coordinator.single_type_managers:
        mgr._record_new_block_ids = isinstance(mgr.kv_cache_spec, AttentionSpec)


def rows(logprobs: Any) -> list[list[list[float]]]:
    """Each position's (token, logprob) pairs, highest first."""
    return [sorted(([int(t), float(lp.logprob)] for t, lp in row.items()), key=lambda x: -x[1]) for row in (logprobs or [])]


def serve(eng: Any, sched: Any, batch: list[dict], prefix: str, block_size: int, digests: bool) -> dict:
    """``batch``'s requests (each ``prompt_ids``, ``params``, ``at``: the engine step it is added before), the first the
    one followed, under ids starting ``prefix``, until all finish, then every step the engine has in flight taken."""
    pending = sorted(batch[1:], key=lambda r: r["at"])
    rid, prompt = f"{prefix}-0", batch[0]["prompt_ids"]
    eng.add_request(rid, {"prompt_token_ids": prompt}, batch[0]["params"])
    out: dict[str, Any] = {"emitted": [], "points": [], "mates": {}}
    ids, n_out, k = None, 0, 0
    while eng.has_unfinished_requests() or pending:
        while pending and pending[0]["at"] <= k:
            r = pending.pop(0)
            eng.add_request(f"{prefix}-{1 + batch[1:].index(r)}", {"prompt_token_ids": r["prompt_ids"]}, r["params"])
        k += 1
        for o in eng.step():
            if o.finished and o.request_id != rid:
                out["mates"][o.request_id[len(prefix) + 1:]] = {"tokens": [int(t) for t in o.outputs[0].token_ids],
                                                                "logprobs": rows(o.outputs[0].logprobs)}
            if o.request_id != rid:
                continue
            c = o.outputs[0]
            out["emitted"].append({"step": k, "ids": [int(t) for t in c.token_ids[n_out:]]})
            n_out = len(c.token_ids)
            if o.finished:
                out["tokens"] = [int(t) for t in c.token_ids]
                out["logprobs"] = rows(c.logprobs)
        if rid in sched.requests:
            ids = [list(g) for g in sched.kv_cache_manager.get_block_ids(rid)]
        if digests and k <= POINTS and n_out:
            out["points"].append({"after_step": k, **point(eng, ids, len(prompt) + n_out - 1, block_size)})
    ec = eng.engine_core.engine_core
    while getattr(ec, "batch_queue", None):
        eng.step()
    if digests:
        out["points"].append({"after_step": "finish", **point(eng, ids, len(prompt) + n_out - 1, block_size)})
    out["block_ids"] = ids
    return out


def point(eng: Any, ids: list[list[int]], n_tokens: int, block_size: int) -> dict:
    ranks = eng.collective_rpc(slot_digests, args=(ids, n_tokens, block_size))
    r0 = next(r for r in ranks if r["rank"] == 0)
    return {"n_tokens": n_tokens, "layers": r0["layers"],
            "ranks_equal": all(r["layers"] == r0["layers"] for r in ranks)}


def mates(w: dict) -> list[dict]:
    """The window's first request and every request that arrived before the step it finished in, in arrival order."""
    first = w["requests"][0]["engine_id"]
    end = next((s["step"] for s in w["steps"] if first in (s.get("finished") or ())), w["steps"][-1]["step"])
    return [r for r in w["requests"] if r["before_step"] <= end]


def first_layer(a: dict, b: dict) -> dict | None:
    """The first layer, in layer order, whose digests at two points differ, with its first differing block."""
    for x, y in zip(a["layers"], b["layers"]):
        if x["digest"] != y["digest"]:
            blk = next((i for i, (p, q) in enumerate(zip(x["blocks"], y["blocks"])) if p != q), None)
            return {"layer": x["name"], "block": blk}
    return None


def versus(base: dict, arm: dict) -> dict:
    a, b = base.get("tokens", []), arm.get("tokens", [])
    pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
    step = None
    if pos is not None:
        seen = 0
        for e in arm["emitted"]:
            seen += len(e["ids"])
            if seen > pos:
                step = e["step"]
                break
    lp = next((i for i, (x, y) in enumerate(zip(base.get("logprobs", []), arm.get("logprobs", []))) if x != y), None)
    counts = [[len(e["ids"]) for e in r["emitted"]] for r in (base, arm)]
    i = next((i for i, (x, y) in enumerate(zip(*counts)) if x != y),
             None if len(counts[0]) == len(counts[1]) else min(map(len, counts)))
    accept = None if i is None else (base if i < len(base["emitted"]) else arm)["emitted"][i]["step"]
    points = [{"after_step": p["after_step"], "n_tokens": p["n_tokens"], "first": first_layer(q, p)}
              for p, q in zip(arm["points"], base["points"]) if p["n_tokens"] == q["n_tokens"]]
    return {"tokens_equal": pos is None, "first_position": pos, "first_step": step, "first_logprob_position": lp,
            "first_emitted_count_step": accept,
            "mates_differing": sorted(i for i, m in base.get("mates", {}).items()
                                      if m["tokens"] != (arm.get("mates", {}).get(i) or {}).get("tokens")),
            "mates_logprobs_differing": sorted(i for i, m in base.get("mates", {}).items()
                                               if m["logprobs"] != (arm.get("mates", {}).get(i) or {}).get("logprobs")),
            "points": points}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--load", required=True)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--private", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if sys.flags.hash_randomization:
        raise SystemExit("run with PYTHONHASHSEED=0, as the served engine did: the scheduler iterates sets of request ids")
    meta = json.loads((a.arm_dir / "meta.json").read_text())
    tactics = a.arm_dir / "server" / S.AUTOTUNE_FILE
    tactics = tactics if tactics.is_file() else None
    under = R.served_under(meta.get("arm"), a.out / ".site", a.private, tactics)
    if under:
        os.environ.clear()
        os.environ.update(under)
        sys.path[:0] = [p for p in under["PYTHONPATH"].split(os.pathsep) if p and p not in sys.path]
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([str(HERE), str(R.ROOT), *os.environ.get("PYTHONPATH", "").split(os.pathsep)]))
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_DISABLE_REQUEST_ID_RANDOMIZATION="1")
    os.environ.setdefault(S.AUTOTUNE_ENV, str(a.out / ".site" / "autotune"))
    w = R.window(a.arm_dir, a.load, a.rep)
    req = w["requests"][0]
    eng = R.engine(meta["server_argv"], a.checkpoint or Path(meta["checkpoint"]), w["header"], False, a.tp)
    R.refuse_tactics(tactics, under, meta.get("autotune"))
    sched = eng.engine_core.engine_core.scheduler
    block_size = sched.cache_config.block_size
    prompt = req["prompt_ids"]
    def entry(r: dict) -> dict:
        p = R.params(r, True)
        p.logprobs = TOP
        return {"prompt_ids": r["prompt_ids"], "params": p, "at": r["before_step"]}

    batch = [entry(r) for r in mates(w)]
    long = next((entry(r) for r in w["requests"] if len(r["prompt_ids"]) > LONG), None)
    arms: dict[str, dict] = {}
    for name, before in ARMS:
        if "long" in before and long is None:
            continue
        done, longs = [], []
        for act in before:
            if act == "reset":
                done.append(bool(sched.reset_prefix_cache()))
            elif act == "long":
                got = serve(eng, sched, [{**long, "at": 0}], f"{name}-long", block_size, False)
                longs.append({"tokens": got.get("tokens"), "logprobs": got.get("logprobs")})
            elif act == "other":
                serve(eng, sched, [{**b, "prompt_ids": b["prompt_ids"][1:] + b["prompt_ids"][:1]} for b in batch],
                      f"{name}-other", block_size, False)
            elif act in ("zero_free", "nan_free", "nan_null"):
                eng.collective_rpc(fill_pool, args=(0 if act == "zero_free" else T.FILL, act == "nan_null"))
            elif act == "zero_on_alloc":
                enable_zeroing(eng, sched)
        arms[name] = {"before": list(before), "resets_done": done, "long": longs,
                      **serve(eng, sched, batch, name, block_size, True)}
        print(json.dumps({"arm": name, "tokens": len(arms[name].get("tokens", []))}), flush=True)
    base = arms[ARMS[0][0]]
    out = {"schema": "verity-bench/serve-tax/history/v0", "arm_dir": str(a.arm_dir), "load": a.load, "rep": a.rep,
           "request": req["engine_id"], "prompt_tokens": len(prompt), "block_size": block_size,
           "tactics": R.tactics_ran(tactics, under), "private": str(a.private.resolve()),
           "arms": {n: {"before": x["before"], "resets_done": x["resets_done"], "tokens": len(x.get("tokens", [])),
                        "as_served": x.get("tokens") == req["served"],
                        "ranks_equal": all(p["ranks_equal"] for p in x["points"])} for n, x in arms.items()},
           "versus_fresh": {n: versus(base, x) for n, x in arms.items() if x is not base},
           "long_prompt_tokens": len(long["prompt_ids"]) if long else None,
           "long_as_first_long": {n: {"tokens_equal": x["long"][0]["tokens"] == longs0["tokens"],
                                      "logprobs_equal": x["long"][0]["logprobs"] == longs0["logprobs"]}
                                  for longs0 in [next((y["long"][0] for y in arms.values() if y["long"]), None)]
                                  for n, x in arms.items() if longs0 and x["long"]}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "history.json").write_text(json.dumps(out, indent=1))
    a.private.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(R._kept(a.private, "history_arms.json"), "w") as f:
        json.dump({"served": req["served"], "arms": arms}, f)
    print(json.dumps({n: {k: v[k] for k in ("tokens_equal", "first_position", "first_step")}
                      for n, v in out["versus_fresh"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

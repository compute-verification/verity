"""Rerun the window a kept edge opens (`serve_tax`'s ``prod-carried``) from the carried pool the edge kept, and say how
close the rerun came.

    rerun.py --arm-dir OUT/prod-carried --edge K [--checkpoint DIR] [--tp N] [--fresh-tactics] --private DIR --out DIR

The served arm cut every running request at each window edge and kept the carried pool there
(`verity_vllm.pipeline.carried_pool`: under its private directory, ``pool/edge-K``). The window edge K opens ends at edge
K+1. This builds the served engine again in this process, as `replay` does (the served line, the arm's plugins and
environment, the served FlashInfer tactics), starts it from edge K (`carried_pool.load`: the pool's index and rows at the
same block ids, each held request with its outputs so far), and adds each request that arrived in the window right
before the scheduled step it arrived before, emptying the prefix cache where the server's was emptied between two
passes. The rerun's own cut falls due once it has scheduled the last step the served trace has before edge K+1
(`carried_pool.close`), and its engine keeps its carried pool there as serving's did.

rerun.json has what each edge the server kept cost and carried (`edges`), written before the rerun starts, and then
compares, from edge to edge: the schedule step by step, each request's tokens sampled in the window (a
request's served ids from its count at edge K to its count at edge K+1, or to its end where it finished between them),
and the closing edge: the step of the trace it falls before, the requests held with their counts, their generators,
the pool's index, and every rank's rows byte for byte (`rows_diff`). It holds no request value: the rerun's tokens and
step records are kept in ``--private``, where its engine keeps its own edge too.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "config"))
sys.path.append(str(ROOT))
from verity_config.settings import SHARED  # noqa: E402 (from the tree's tools/config, put on sys.path above)
import replay as R  # noqa: E402 (beside this file)
import serve_tax as S  # noqa: E402

#: the differing blocks `rows_diff` names for each rank
BLOCKS_MAX = 16
#: the most bytes `rows_diff` reads from each file at once
CHUNK = 1 << 26


def edge(arm_dir: Path, k: int) -> tuple[Path, dict[str, Any]]:
    """Edge ``k`` as the arm's server kept it: its directory and its index."""
    private = S.private_of(arm_dir)
    if private is None:
        raise SystemExit(f"{arm_dir} names no private directory, where its edges are kept")
    d = private / S.POOL_DIR / f"edge-{k}"
    if not (d / "index.json").is_file():
        kept = sorted(int(p.parent.name.split("-")[1]) for p in (private / S.POOL_DIR).glob("edge-*/index.json"))
        raise SystemExit(f"{arm_dir} kept no edge {k}: its edges are {kept}")
    return d, json.loads((d / "index.json").read_text())


def window(arm_dir: Path, k: int) -> dict[str, Any]:
    """The window edge ``k`` opens: the two edges, the requests edge ``k`` held (each with its prompt ids, its sampling
    and its served ids), the requests that arrived before edge ``k + 1`` was taken (each with the step it arrived
    before), the served steps between the edges, and the tokens each request sampled between them (``want``). Steps
    carry the served trace's indices."""
    d0, opening = edge(arm_dir, k)
    d1, closing = edge(arm_dir, k + 1)
    if opening["at"] is None or closing["at"] is None:
        raise SystemExit(f"{arm_dir}'s edges name no place in a step trace: a rerun reads the trace of an arm that records")
    lo, hi = opening["at"]["before_step"], closing["at"]["before_step"]
    (trace,) = S.step_traces(arm_dir)
    recs = S.trace_records(trace)
    kept = R.served_ids(arm_dir, None)
    order = R.passes(arm_dir)
    held, held_far = ({h["id"]: h for h in e["held"]} for e in (opening, closing))
    arrived = [r for r in recs if r["kind"] == "arrive"]
    sampling = {r["request"]: r["sampling"] for r in arrived}

    def request(rid: str) -> dict[str, Any]:
        if rid not in kept:
            raise SystemExit(f"{rid} is in the window of edge {k} and the server kept no ids for it: it did not finish, "
                             "so rerun an earlier edge")
        if off := R.unapplied(sampling[rid]):
            raise SystemExit(f"{rid} was served with {off}, which the rerun does not give its engine (replay.params)")
        return {"engine_id": rid, "prompt_ids": kept[rid]["prompt_ids"], "max_tokens": sampling[rid].get("max_tokens"),
                "sampling": sampling[rid], "served": kept[rid]["output_ids"]}

    new, prev = [], None
    for a in arrived:
        rid, at = a["request"], a["before_step"]
        tag = next((t for t in order if f"-{t}-" in rid), None)
        if rid not in held and (lo <= at < hi or (at == hi and rid in held_far)):
            new.append(request(rid) | {"before_step": at, "after_empty": a.get("after_empty", 0),
                                       "reset_before": prev is not None and tag != prev})
        prev = tag
    reqs = [request(h["id"]) for h in opening["held"]]
    want = {}
    for r in (*reqs, *new):
        rid = r["engine_id"]
        n0 = held[rid]["n"] if rid in held else 0
        want[rid] = r["served"][n0:held_far[rid]["n"] if rid in held_far else len(r["served"])]
    steps = {r["step"]: r for r in recs if r["kind"] == "step" and lo <= r["step"] < hi}
    t0, t1 = steps.get(lo, {}).get("t"), steps.get(hi - 1, {}).get("t")
    return {"header": recs[0], "edge": k, "dir": d0, "opening": {x: v for x, v in opening.items() if x != "pool"},
            "closing_dir": d1, "closing": closing, "lo": lo, "hi": hi, "empty": opening["at"]["after_empty"],
            "held": reqs, "requests": new, "steps": steps, "want": want,
            "served_s": None if t0 is None or t1 is None else t1 - t0}


def rerun(w: dict, server_argv: list[str], checkpoint: Path, tp: int = 1, up: Callable[[], None] | None = None) -> dict:
    """``w`` (`window`) rerun on the served engine again (`replay.engine`) from its opening edge; ``up`` is called once
    the engine is up, before the edge is loaded (`replay.refuse_tactics`). The rerun's steps and tokens in the window,
    and the closing edge its engine took: its record and the directory it is kept in."""
    sys.path.insert(0, str(ROOT / "adapters/vllm"))
    from verity_vllm.engine import handle
    from verity_vllm.engine.core_gate import SEAM
    from verity_vllm.engine.hooks import Hooks
    from verity_vllm.engine.step_trace import StepTrace
    from verity_vllm.pipeline import carried_pool

    t0 = time.monotonic()
    eng = R.engine(server_argv, checkpoint, w["header"], False, tp)
    if up:
        up()
    ready = time.monotonic() - t0
    trace = StepTrace().install(eng)
    limit, served = trace.records[0]["config"].get("max_model_len"), w["header"]["config"].get("max_model_len")
    if limit != served:
        raise SystemExit(f"the rerun's engine has a context limit of {limit}, the served engine's was {served}: not the "
                         f"engine that served this window")
    trace.scheduled, trace.empty = w["lo"], w["empty"]
    t = time.monotonic()
    loaded = carried_pool.load(eng, w["dir"], {r["engine_id"]: (r["prompt_ids"], R.params(r), r["served"])
                                               for r in w["held"]})
    load_s = time.monotonic() - t
    sched, boundary = handle.scheduler(eng), SEAM.made(handle.core(eng), "boundary")
    pending = sorted(w["requests"], key=lambda r: r["before_step"])
    tokens: dict[str, list[int]] = {}

    def add(r: dict) -> None:
        if r["reset_before"] and not sched.reset_prefix_cache():
            raise SystemExit(f"the prefix cache could not be emptied before {r['engine_id']}, its pass's first request, "
                             "as the server's was: a block was still held")
        eng.add_request(r["engine_id"], {"prompt_token_ids": r["prompt_ids"]}, R.params(r))

    def add_due(scheduling: bool = False) -> None:      # as `replay.replay` puts a request back
        while (pending and pending[0]["before_step"] == trace.scheduled
               and (not scheduling or pending[0]["after_empty"] == trace.empty)):
            add(pending.pop(0))
        if pending and pending[0]["before_step"] < trace.scheduled:
            raise SystemExit(f"the rerun passed step {pending[0]['before_step']} before {pending[0]['engine_id']} arrived")

    def schedule(orig):
        def wrapped(*a, **kw):
            add_due(scheduling=True)
            return orig(*a, **kw)
        return wrapped

    hooks = Hooks(tag="serve-tax-rerun")
    hooks.wrap(trace.sched, "schedule", schedule)
    start = time.monotonic()
    closed = False
    while not boundary.edges:
        if not closed and trace.scheduled >= w["hi"]:
            # the window's last step is scheduled: what arrived while serving drained for the edge is held there, so it
            # goes in before the cut
            while pending:
                add(pending.pop(0))
            carried_pool.close(eng)
            closed = True
        elif not closed and not eng.has_unfinished_requests():
            add_due()
            if not eng.has_unfinished_requests():
                raise SystemExit(f"the rerun is idle at step {trace.scheduled}, short of the closing edge at {w['hi']}")
        for o in eng.step():
            tokens[o.request_id] = [int(x) for x in o.outputs[0].token_ids]
    wall = time.monotonic() - start
    handle.executor(eng).collective_rpc(carried_pool.settle)
    hooks.uninstall()
    trace.uninstall()
    (closing,) = boundary.edges
    # the engine goes on into the next window in the step that takes the edge: a token past the edge is not the window's
    before = {h["id"]: h["n"] for h in w["opening"]["held"]}
    for h in closing["held"]:
        if h["id"] in tokens:
            tokens[h["id"]] = tokens[h["id"]][:h["n"] - before.get(h["id"], 0)]
    steps = {r["step"]: r for r in trace.records if r["kind"] == "step" and w["lo"] <= r["step"] < w["hi"]}
    return {"ready_s": ready, "load_s": load_s, "wall_s": wall, "loaded": loaded, "steps": steps, "tokens": tokens,
            "closing": closing, "closing_dir": boundary.dir / f"edge-{closing['edge']}"}


def step_diff(want: dict[int, dict], got: dict[int, dict]) -> dict[str, Any]:
    """The steps whose rows (request, first position, tokens) differ, the first of them with each of its fields that
    does (`replay.STEP_FIELDS`), and the steps whose rows agree while another field differs."""
    def differs(s: int, f: str) -> bool:
        return want.get(s, {}).get(f) != got.get(s, {}).get(f)

    steps = sorted(set(want) | set(got))
    bad = [s for s in steps if differs(s, "rows")]
    other = [s for s in steps if not differs(s, "rows") and any(differs(s, f) for f in R.STEP_FIELDS)]
    first = None
    if bad:
        first = {"step": bad[0], **{f: {"served": want.get(bad[0], {}).get(f), "rerun": got.get(bad[0], {}).get(f)}
                                    for f in R.STEP_FIELDS if differs(bad[0], f)}}
    return {"steps_served": len(want), "steps_rerun": len(got), "steps_differing": len(bad), "first": first,
            "rows_served": sum(len(r.get("rows", ())) for r in want.values()),
            "steps_differing_in_another_field": len(other), "first_in_another_field": other[0] if other else None}


def rows_diff(served: Path, mine: Path) -> dict[str, Any]:
    """Two kept edges' rows, rank by rank and byte for byte: for each rank whether it kept the same blocks, how many of
    them differ and the first few of those; ``equal`` where every rank's rows are the same."""
    ranks = []
    for meta in sorted(served.glob("rows-*.json")):
        a = json.loads(meta.read_text())
        other = mine / meta.name
        if not other.is_file():
            ranks.append({"rank": a["rank"], "blocks": len(a["blocks"]), "kept_by_the_rerun": False})
            continue
        b = json.loads(other.read_text())
        rec = {"rank": a["rank"], "blocks": len(a["blocks"]), "same_blocks": a == b}
        if rec["same_blocks"]:
            differing: set[int] = set()
            parts = []
            with open(meta.with_suffix(".bin"), "rb") as fa, open(other.with_suffix(".bin"), "rb") as fb:
                for part, width in enumerate(a["parts"]):
                    per = max(1, CHUNK // width)
                    for at in range(0, len(a["blocks"]), per):
                        ids = a["blocks"][at:at + per]
                        x, y = fa.read(len(ids) * width), fb.read(len(ids) * width)
                        if x != y:
                            differing |= {b for i, b in enumerate(ids) if x[i * width:(i + 1) * width] != y[i * width:(i + 1) * width]}
                            parts.append(part)
            rec |= {"blocks_differing": len(differing), "first": sorted(differing)[:BLOCKS_MAX],
                    "parts": len(a["parts"]), "parts_differing": sorted(set(parts))[:BLOCKS_MAX]}
        ranks.append(rec)
    return {"equal": bool(ranks) and all(r.get("same_blocks") and not r["blocks_differing"] for r in ranks), "ranks": ranks}


def compare(w: dict, got: dict) -> dict[str, Any]:
    """`rerun`'s result against serving's: the schedule, the tokens, and the closing edge."""
    served, closing = w["closing"], json.loads((got["closing_dir"] / "index.json").read_text())
    tok = R.token_diff(w["want"], got["tokens"])
    pool = {part: served["pool"][part] == closing["pool"].get(part) for part in served["pool"]}
    edge = {"at": served["at"]["before_step"] == closing["at"]["before_step"],
            "held": served["held"] == closing["held"], "generators": served["generators"] == closing["generators"],
            "pool": pool, "blocks": served["rows"]["blocks"], "rows": rows_diff(w["closing_dir"], got["closing_dir"])}
    edge["equal"] = (all(edge[x] for x in ("at", "held", "generators")) and all(pool.values())
                     and edge["rows"]["equal"])
    schedule = step_diff(w["steps"], got["steps"])
    return {"schedule": schedule, "requests": len(w["want"]), "requests_tokens_differing": len(tok),
            "tokens_served": sum(map(len, w["want"].values())),
            "token_positions_differing": sum(d["positions"] for d in tok), "requests_differing": tok[:R.DIFFERING_MAX],
            "closing_edge": edge, "bit_exact": not schedule["steps_differing"] and not tok and edge["equal"]}


def copied(rows: dict[str, Any]) -> dict[str, Any]:
    """An edge's copy (`carried_pool`'s ``rows``: the blocks, the bytes, the seconds, each rank's) without the ranks'
    hashes of K/V bytes, which are of request values."""
    return {**rows, "ranks": [{x: v for x, v in r.items() if x != "sample"} for r in rows["ranks"]]}


def edges(arm_dir: Path) -> list[dict[str, Any]]:
    """What each edge the arm's server kept cost and carried, in order: its number, its scheduler step, the requests it
    held, and its copy (`copied`)."""
    private = S.private_of(arm_dir)
    found = sorted((private / S.POOL_DIR).glob("edge-*/index.json"), key=lambda p: int(p.parent.name.split("-")[1])) \
        if private else []
    out = []
    for p in found:
        e = json.loads(p.read_text())
        out.append({"edge": e["edge"], "step": e["step"], "at": e["at"], "held": len(e["held"]),
                    "resumed": sum(h["status"] == "PREEMPTED" for h in e["held"]), "rows": copied(e["rows"])})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--edge", type=int, required=True, help="the edge whose window is rerun, to the edge after it")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--tp", type=int, default=1, help="the tensor-parallel width the window was served at")
    ap.add_argument("--fresh-tactics", action="store_true",
                    help="the engine times FlashInfer's autotune tactics itself instead of running the served engine's")
    ap.add_argument("--private", type=Path, required=True,
                    help="a directory outside every run's, for what holds request values: the rerun's tokens and step "
                         "records, and the edge its engine keeps")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.private = S.outside(a.private.resolve(), a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    if sys.flags.hash_randomization:
        raise SystemExit("run with PYTHONHASHSEED=0, as the served engine did: the scheduler iterates sets of request ids")
    meta = json.loads((a.arm_dir / "meta.json").read_text())
    tactics = a.arm_dir / "server" / S.AUTOTUNE_FILE
    tactics = tactics if tactics.is_file() and not a.fresh_tactics else None
    under = R.served_under(meta.get("arm"), a.out / ".site", a.private, tactics)
    R.use_env(under, a.out / ".site")
    settings = S.value_settings()
    w = window(a.arm_dir, a.edge)
    R.refuse_tactics(tactics, under, meta.get("autotune"))
    out = {"schema": "verity-bench/serve-tax/rerun/v0", "arm_dir": str(a.arm_dir), "run_id": SHARED.RESEARCH_RUN_ID,
           "served_run_id": meta.get("run_id"), "edges": edges(a.arm_dir), "edge": a.edge, "from_step": w["lo"],
           "to_step": w["hi"], "held": len(w["held"]), "arrivals": len(w["requests"]), "settings": settings,
           "gpus": a.tp, "private": str(a.private), "served_window_s": w["served_s"], "finished": False}
    # what serving's edges cost is the record's whether or not the rerun reaches its closing edge
    (a.out / "rerun.json").write_text(json.dumps(out, indent=1))
    got = rerun(w, meta["server_argv"], a.checkpoint or Path(meta["checkpoint"]), a.tp,
                lambda: R.refuse_tactics(tactics, under, meta.get("autotune")))
    out |= {"finished": True, "resumed": got["loaded"]["resumed"], "loaded": got["loaded"]["loaded"],
            "tactics": R.tactics_ran(tactics, under), "engine_ready_s": got["ready_s"], "load_s": got["load_s"], "rerun_wall_s": got["wall_s"],
            "closing_copy": copied(got["closing"]["rows"]), **compare(w, got)}
    (a.out / "rerun.json").write_text(json.dumps(out, indent=1))
    R.write_tokens(a.private, got["tokens"])
    with open(R._kept(a.private, "replay_steps.jsonl"), "w") as f:
        for s in sorted(got["steps"]):
            f.write(json.dumps(got["steps"][s], separators=(",", ":")) + "\n")
    print(json.dumps({"edge": a.edge, "bit_exact": out["bit_exact"], "steps_served": out["schedule"]["steps_served"],
                      "steps_differing": out["schedule"]["steps_differing"], "requests": out["requests"],
                      "requests_tokens_differing": out["requests_tokens_differing"],
                      "closing_edge_equal": out["closing_edge"]["equal"], "load_s": out["load_s"],
                      "rerun_wall_s": out["rerun_wall_s"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

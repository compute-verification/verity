"""Rerun the window a kept edge opens (`serve_tax`'s ``prod-carried``) from the carried pool the edge kept, and say how
close the rerun came.

    rerun.py --arm-dir OUT/prod-carried --edge K [K ...] [--checkpoint DIR] [--tp N] [--eager [--own-sizes]] [--record I [I ...]]
             [--fresh-tactics] --private DIR --out DIR

(a negative K counts back from the edges the server kept: -2 is its last window)

The served arm cut every running request at each window edge and kept there what the window before it wrote of the
carried pool (`verity_vllm.pipeline.carried_pool`: under its private directory, ``pool/edge-K``). The window edge K opens
ends at edge K+1. This builds the served engine again in this process, as `replay` does (the served line, the arm's plugins and
environment, the served FlashInfer tactics; under ``--eager`` with eager execution, whatever the served engine ran:
the engine an observer can read every kernel's operands in, each batch padded as the served engine's CUDA graphs were
or, with ``--own-sizes``, left at its own size), once, and hands it each window in turn (`verity_vllm.pipeline.window_rerun`):
the engine starts from edge K (`carried_pool.load`: the pool's index, and each carried block's rows at the same block
id from the edge that copied them, each held request with its outputs so far), takes each request that arrived in the
window right before the scheduled step it arrived before, the prefix cache emptied where the server's was emptied
between two passes, and cuts once it has scheduled the last step the served trace has before edge K+1
(`carried_pool.end_window`), keeping there what it wrote of its carried pool as serving did.

rerun.json has what each edge the server kept cost and carried (`edges`) and what the edges cost of the time the server
held a request (`edge_cost`), written before the engine starts, and then for each window (``windows``) compares, from
edge to edge: the schedule step by step, each request's tokens sampled in the window (a request's served ids from its
count at edge K to its count at edge K+1, or to its end where it finished between them), and the closing edge: the step
of the trace it falls before, the requests held with their counts, their generators, the pool's index, which edge holds
each carried block's rows, and on every rank the rows of every block serving's pool carries there, those the window
wrote and those it did not, against the K/V the rerun's engine holds (`carried_pool.differing`). ``--record`` names
steps of each window, its first step 0, that the engine's observer records on every rank
(`window_rerun.observe`: each kernel the step ran, with its operands and results), and ``recorded`` then says what each
rank kept, whether those steps are the served ones, and whether the ids each rank's log says they sampled are the
tokens the server sent. rerun.json holds no request value: the rerun's tokens and step
records are kept in ``--private`` under ``edge-K``, the recorded steps in ``recorded`` there, and its engine keeps its
own edges there too.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "config"))
sys.path.append(str(ROOT))
from verity_config.settings import SHARED  # noqa: E402 (from the tree's tools/config, put on sys.path above)
import replay as R  # noqa: E402 (beside this file)
import serve_tax as S  # noqa: E402


def edge(arm_dir: Path, k: int) -> tuple[Path, dict[str, Any]]:
    """Edge ``k`` as the arm's server kept it, a negative ``k`` counted back from the edges it kept: its directory and
    its index."""
    private = S.private_of(arm_dir)
    if private is None:
        raise SystemExit(f"{arm_dir} names no private directory, where its edges are kept")
    kept = sorted(int(p.parent.name.split("-")[1]) for p in (private / S.POOL_DIR).glob("edge-*/index.json"))
    if k < 0:
        k += len(kept)
    d = private / S.POOL_DIR / f"edge-{k}"
    if k not in kept:
        raise SystemExit(f"{arm_dir} kept no edge {k}: its edges are {kept}")
    return d, json.loads((d / "index.json").read_text())


def window(arm_dir: Path, k: int) -> dict[str, Any]:
    """The window edge ``k`` opens: the two edges, the requests edge ``k`` held (each with its prompt ids, its sampling
    and its served ids), the requests that arrived before edge ``k + 1`` was taken (each with the step it arrived
    before), the served steps between the edges, and the tokens each request sampled between them (``want``). Steps
    carry the served trace's indices."""
    d0, opening = edge(arm_dir, k)
    k = opening["edge"]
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


def second_engine(header: dict, server_argv: list[str], checkpoint: Path, tp: int = 1,
                  up: Callable[[], None] | None = None, eager: bool = False, own_sizes: bool = False) -> tuple[Any, float]:
    """The served engine built again (`replay.engine`) for reruns of its windows (`window_rerun.Rerun`), and the seconds
    it took to be up; ``header`` is the served step trace's, ``up`` is called once the engine is up, before any
    edge is loaded (`replay.refuse_tactics`), and ``eager`` builds it with eager execution, each batch sized as the
    served engine's CUDA graphs were where it served compiled (`window_rerun.size_as_compiled`; what each rank
    resolved is the engine's ``sized``), or with ``own_sizes`` at the batch's own size, as an eager engine sizes it."""
    sys.path.insert(0, str(ROOT / "adapters/vllm"))
    from verity_vllm.pipeline.window_rerun import Rerun

    t0 = time.monotonic()
    eng = R.engine(server_argv, checkpoint, header, eager, tp)
    sized = size_as_served(eng, server_argv, checkpoint, header, tp) if eager and not own_sizes else None
    if up:
        up()
    ready = time.monotonic() - t0
    second = Rerun(eng)
    second.sized = sized
    limit, served = second.trace.records[0]["config"].get("max_model_len"), header["config"].get("max_model_len")
    if limit != served:
        raise SystemExit(f"the rerun's engine has a context limit of {limit}, the served engine's was {served}: not the "
                         f"engine that served this window")
    return second, ready


def size_as_served(eng: Any, server_argv: list[str], checkpoint: Path, header: dict, tp: int = 1) -> list[dict] | None:
    """An engine that executes eagerly sizes each batch from here on as the served engine's CUDA graphs were
    (`window_rerun.size_as_compiled`, on every rank, under the compilation configuration vLLM makes of the served
    line): what each rank resolved, None where the served engine executed eagerly too."""
    from verity_vllm.pipeline.window_rerun import size_as_compiled
    from vllm.usage.usage_lib import UsageContext

    served = R.engine_args(server_argv, checkpoint, header, False, tp)
    if served.enforce_eager:
        return None
    cc = served.create_engine_config(UsageContext.OPENAI_API_SERVER).compilation_config
    return eng.collective_rpc(size_as_compiled, args=({
        "mode": cc.mode.name, "cudagraph_mode": cc.cudagraph_mode.name,
        "cudagraph_capture_sizes": list(cc.cudagraph_capture_sizes or []),
        "max_cudagraph_capture_size": cc.max_cudagraph_capture_size, "splitting_ops": cc.splitting_ops,
        "use_inductor_graph_partition": cc.use_inductor_graph_partition},))


def rerun(second: Any, w: dict, record: Sequence[int] = (), into: Path | None = None) -> dict:
    """``w`` (`window`) rerun on ``second`` (`second_engine`) from its opening edge: the rerun's steps and tokens in the
    window, and the closing edge its engine took, with its record and the directory it is kept in. ``record`` names
    steps of the window, its first step 0, whose kernels' operands and results the engine's observer keeps in ``into``
    (`window_rerun.observe`)."""
    from verity_vllm.pipeline.window_rerun import Arrival, Window

    try:
        return second.window(Window(
            opening=w["dir"], lo=w["lo"], hi=w["hi"], empty=w["empty"],
            held={r["engine_id"]: (r["prompt_ids"], R.params(r), r["served"]) for r in w["held"]},
            arrivals=[Arrival(r["engine_id"], r["prompt_ids"], R.params(r), r["before_step"], r["after_empty"],
                              r["reset_before"]) for r in w["requests"]],
            closing=w["closing_dir"], record=[w["lo"] + i for i in record], into=into))
    except RuntimeError as e:
        raise SystemExit(f"edge {w['edge']}: {e}") from e


#: the lines of a rank's observation log `observed_samples` reads, by the event each opens with
OBSERVED = re.compile(r'^\{"\$e":\s*"(StepStart|SampleEnd|Note)"')
#: the id the observer leaves in a logits row past a request's first rejected draft (`observe.events.REJECTED`)
REJECTED = -1


def observed_samples(log: Path) -> tuple[list[tuple[str, int, int]], dict[str, int]]:
    """A rank's observation log (`verity_vllm.observe.log`) as far as a rerun checks it: the id the observer has each
    logits row of each step sample, with the row's request and position, and its notes counted by their text."""
    rows: dict[int, list] = {}
    ids: dict[int, list[int]] = {}
    notes: dict[str, int] = {}
    if not log.is_file():
        return [], notes
    with gzip.open(log, "rt") as f:
        for line in f:
            if m := OBSERVED.match(line):
                d = json.loads(line)
                if m.group(1) == "Note":
                    notes[d["text"]] = notes.get(d["text"], 0) + 1
                else:
                    (rows if m.group(1) == "StepStart" else ids)[int(d["step"])] = d["logits_rows" if m.group(1) == "StepStart"
                                                                                    else "sampled_token_ids"]
    return [(r, int(p), int(t)) for s in sorted(rows) for (r, p), t in zip(rows[s], ids.get(s, ()))], notes


def recorded(w: dict, got: dict, into: Path) -> dict[str, Any] | None:
    """What a rerun's observers kept in ``into`` of the steps it recorded (`rerun`'s ``recorded``), against serving:

    - of each rank, its counts, its notes by text, and of the ids its log says the steps it observed sampled, how many
      are tokens of the window (``checked``: past the request's prompt and its outputs at the opening edge) and how
      many of those are not the token the server sent at that position (``differing``);
    - of each recorded step, what every rank kept beside what serving's trace says of it.

    The record is ``as_served`` where every rank observed each recorded step with the served step's requests and
    tokens, by number, and its log has a token of the window and none that differs."""
    kept = got["recorded"]
    if kept is None:
        return None
    before = {h["id"]: h["n"] for h in w["opening"]["held"]}
    sent = {r["engine_id"]: (len(r["prompt_ids"]) + before.get(r["engine_id"], 0), [*r["prompt_ids"], *r["served"]])
            for r in (*w["held"], *w["requests"])}
    ranks = []
    for r in kept["ranks"]:
        samples, notes = observed_samples(into / f"rank{r['rank']}" / "log.jsonl.gz")
        of_window = [(ids[p + 1], t) for req, p, t in samples if t != REJECTED
                     for first, ids in [sent.get(req, (0, []))] if first <= p + 1 < len(ids)]
        ranks.append({**{k: v for k, v in r.items() if k != "steps"}, "notes": notes, "sampled": {
            "rows": len(samples), "rejected": sum(t == REJECTED for _, _, t in samples), "checked": len(of_window),
            "differing": sum(a != b for a, b in of_window)}})
    steps = []
    for s in kept["steps"]:
        served = w["steps"].get(s)
        served = served and {"num_reqs": len(served["rows"]), "num_tokens": sum(r[2] for r in served["rows"])}
        seen = [{"rank": r["rank"], **{k: v for k, v in t.items() if k != "step"}}
                for r in kept["ranks"] for t in r["steps"] if t["step"] == s - kept["steps"][0]]
        steps.append({"step": s, "served": served, "ranks": seen,
                      "as_served": bool(served) and 0 < len(kept["ranks"]) == len(seen) and all(
                          (t["num_reqs"], t["num_tokens"]) == (served["num_reqs"], served["num_tokens"]) for t in seen)})
    return {"ranks": ranks, "steps": steps,
            "as_served": all(s["as_served"] for s in steps) and all(
                r["sampled"]["checked"] and not r["sampled"]["differing"] for r in ranks)}


def step_diff(want: dict[int, dict], got: dict[int, dict]) -> dict[str, Any]:
    """The steps whose rows (request, first position, tokens) differ, the first of them with each of its fields that
    does (`replay.STEP_FIELDS`), and the steps whose rows agree while another field differs, with the first of them
    and the names of its fields that do."""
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
            "steps_differing_in_another_field": len(other), "first_in_another_field": other[0] if other else None,
            "its_fields": [f for f in R.STEP_FIELDS if other and differs(other[0], f)]}


def compare(w: dict, got: dict) -> dict[str, Any]:
    """`rerun`'s result against serving's: the schedule, the tokens, and the closing edge."""
    served, closing = w["closing"], json.loads((got["closing_dir"] / "index.json").read_text())
    tok = R.token_diff(w["want"], got["tokens"])
    pool = {part: served["pool"][part] == closing["pool"].get(part) for part in served["pool"]}
    ranks = got["closing"]["against"]["ranks"]
    edge = {"at": served["at"]["before_step"] == closing["at"]["before_step"],
            "held": served["held"] == closing["held"], "generators": served["generators"] == closing["generators"],
            "pool": pool, "from": served["from"] == closing["from"], "blocks": served["rows"]["blocks"],
            "blocks_written": served["rows"]["copied"],
            "rows": {"equal": bool(ranks) and not any(r["differing"] for r in ranks), "ranks": ranks}}
    edge["equal"] = (all(edge[x] for x in ("at", "held", "generators", "from")) and all(pool.values())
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


#: what the cut's log says an edge took, in seconds: the engine draining the steps in flight, the wait for the open
#: requests' outputs to be released, and the cut itself
CUT_SECONDS = ("drain_s", "wait_s", "cut_s")


def edges(arm_dir: Path) -> list[dict[str, Any]]:
    """What each edge the arm's server kept cost and carried, in order: its number, its scheduler step, the requests it
    held, its copy (`copied`), what the cut's log says the cut took before it (``cut``: `CUT_SECONDS`), the engine's
    stop at the edge (``stop_s``: those, the pool's index and the copy), None where the cut kept no log of it, and
    what the edge cost the requests it held (``cost_s``): the seconds from the output of the last step before it to the
    output of the first step after it by the step trace's clock, which hold the stop and the step that computes each
    cut request's unfinished block again, and are an upper bound, that step advancing its requests too. An edge that
    cut no request (it held none, or only requests that had not run), or that no step followed, cost its stop: the
    engine may have held nothing since the step before it."""
    private = S.private_of(arm_dir)
    if private is None:
        return []
    return edges_in(private / S.POOL_DIR, private / S.CUT_DIR,
                    [r for trace in S.step_traces(arm_dir) for r in S.trace_records(trace)])


def edges_in(pool: Path, log: Path, recs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """`edges`, of the edges kept in ``pool`` with the cut's log in ``log`` and the step trace's records ``recs``."""
    found = sorted(pool.glob("edge-*/index.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    cuts = {c["edge"]: {k: c[k] for k in CUT_SECONDS} for f in sorted(log.glob("cut.*.jsonl"))
            for c in map(json.loads, f.read_text().splitlines())}
    t = {r["step"]: r.get("t") for r in recs if r["kind"] == "step"}
    out = []
    for p in found:
        e = json.loads(p.read_text())
        cut = cuts.get(e["edge"])
        stop = cut and sum(cut.values()) + e["rows"]["index_s"] + e["rows"]["copy_s"]
        b = e["at"] and e["at"]["before_step"]
        resumed = sum(h["status"] == "PREEMPTED" for h in e["held"])
        gap = t[b] - t[b - 1] if resumed and b and t.get(b) is not None and t.get(b - 1) is not None else None
        out.append({"edge": e["edge"], "step": e["step"], "at": e["at"], "held": len(e["held"]), "resumed": resumed,
                    "rows": copied(e["rows"]), "cut": cut, "stop_s": stop, "cost_s": stop if gap is None else gap})
    return out


def serving_seconds(recs: list[dict[str, Any]]) -> float:
    """The seconds a step trace's engine held a request, by the trace's clock: from each arrival that found it holding
    none to the step whose output finished the last it held."""
    held: set[str] = set()
    since, last, total = None, None, 0.0
    for r in recs:
        if r["kind"] == "arrive":
            if not held:
                since = r["t"]
            held.add(r["request"])
        elif r["kind"] in ("step", "finish"):
            last = r.get("t", last)
            held -= set(r["finished"]) if r["kind"] == "step" else {r["request"]}
            if not held and since is not None and last is not None:
                total, since = total + last - since, None
    return total + (last - since if held and since is not None and last is not None else 0.0)


def edge_cost(arm_dir: Path, found: list[dict[str, Any]]) -> dict[str, Any]:
    """What the arm's edges (`edges`) cost of its serving: their costs' sum over the seconds its engine held a request
    (`serving_seconds`), at the spacing the arm ran them at; None where an edge's cost or the trace's clock is unknown."""
    return cost_of(found, [r for trace in S.step_traces(arm_dir) for r in S.trace_records(trace)])


def cost_of(found: list[dict[str, Any]], recs: list[dict[str, Any]]) -> dict[str, Any]:
    """`edge_cost`, of the edges ``found`` (`edges_in`) of the step trace's records ``recs``."""
    costs = [e["cost_s"] for e in found]
    if not costs or None in costs or any("t" not in r for r in recs if r["kind"] in ("arrive", "step")):
        return {"edges": len(found), "cost_s": None, "serving_s": None, "share": None}
    serving = serving_seconds(recs)
    return {"edges": len(found), "cost_s": sum(costs), "serving_s": serving, "share": sum(costs) / serving if serving else None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--edge", type=int, nargs="+", required=True,
                    help="each edge whose window is rerun, to the edge after it, one after another on one engine; a "
                         "negative one counts back from the edges the server kept (-2: its last window)")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--tp", type=int, default=1, help="the tensor-parallel width the window was served at")
    ap.add_argument("--eager", action="store_true", help="the rerun's engine executes eagerly")
    ap.add_argument("--own-sizes", action="store_true",
                    help="with --eager: each batch at its own size, not padded as the served engine's CUDA graphs were")
    ap.add_argument("--record", type=int, nargs="+", default=[],
                    help="steps of each window, its first step 0, whose kernels the engine's observer records with "
                         "their operands and results, under --private; the engine then executes eagerly")
    ap.add_argument("--fresh-tactics", action="store_true",
                    help="the engine times FlashInfer's autotune tactics itself instead of running the served engine's")
    ap.add_argument("--private", type=Path, required=True,
                    help="a directory outside every run's, for what holds request values: the rerun's tokens and step "
                         "records, and the edges its engine keeps")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.eager = a.eager or bool(a.record)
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
    windows = [window(a.arm_dir, k) for k in a.edge]
    R.refuse_tactics(tactics, under, meta.get("autotune"))
    out = {"schema": "verity-bench/serve-tax/rerun/v1", "arm_dir": str(a.arm_dir), "run_id": SHARED.RESEARCH_RUN_ID,
           "served_run_id": meta.get("run_id"), "edges": (found := edges(a.arm_dir)),
           "edge_cost": edge_cost(a.arm_dir, found), "settings": settings, "gpus": a.tp,
           "mode": "eager" if a.eager else "compiled",
           "served_mode": "eager" if "--enforce-eager" in meta["server_argv"] else "compiled",
           "private": str(a.private), "finished": False, "windows": []}
    # what serving's edges cost is the record's whether or not a rerun reaches its closing edge
    (a.out / "rerun.json").write_text(json.dumps(out, indent=1))
    second, ready = second_engine(windows[0]["header"], meta["server_argv"], a.checkpoint or Path(meta["checkpoint"]),
                                  a.tp, lambda: R.refuse_tactics(tactics, under, meta.get("autotune")), a.eager, a.own_sizes)
    out |= {"tactics": R.tactics_ran(tactics, under), "engine_ready_s": ready, "sized": second.sized}
    for w in windows:
        kept = a.private / f"edge-{w['edge']}"
        got = rerun(second, w, a.record, kept / "recorded")
        out["windows"].append({
            "edge": w["edge"], "from_step": w["lo"], "to_step": w["hi"], "held": len(w["held"]),
            "arrivals": len(w["requests"]), "resumed": got["loaded"]["resumed"], "loaded": got["loaded"]["loaded"],
            "served_window_s": w["served_s"], "load_s": got["load_s"], "rerun_wall_s": got["wall_s"],
            "compare_s": got["compare_s"], "recorded": recorded(w, got, kept / "recorded"),
            "closing_copy": copied(got["closing"]["rows"]), **compare(w, got)})
        (a.out / "rerun.json").write_text(json.dumps(out, indent=1))
        kept.mkdir(parents=True, exist_ok=True)
        R.write_tokens(kept, got["tokens"])
        with open(R._kept(kept, "replay_steps.jsonl"), "w") as f:
            for s in sorted(got["steps"]):
                f.write(json.dumps(got["steps"][s], separators=(",", ":")) + "\n")
    second.uninstall()
    out |= {"finished": True, "bit_exact": all(x["bit_exact"] for x in out["windows"])}
    (a.out / "rerun.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"bit_exact": out["bit_exact"], "edge_cost": out["edge_cost"], "windows": [
        {"edge": x["edge"], "bit_exact": x["bit_exact"], "steps_served": x["schedule"]["steps_served"],
         "steps_differing": x["schedule"]["steps_differing"], "requests": x["requests"],
         "requests_tokens_differing": x["requests_tokens_differing"], "closing_edge_equal": x["closing_edge"]["equal"],
         "blocks_written": x["closing_edge"]["blocks_written"],
         "load_s": x["load_s"], "rerun_wall_s": x["rerun_wall_s"],
         **({"recorded_as_served": x["recorded"]["as_served"],
             "recorded_bytes": sum(r["snapshot_bytes"] for r in x["recorded"]["ranks"]),
             "recorded_errors": sum(len(r["errors"]) for r in x["recorded"]["ranks"])} if x["recorded"] else {})}
        for x in out["windows"]]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

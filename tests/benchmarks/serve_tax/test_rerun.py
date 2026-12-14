"""The rerun of a window from a kept edge: the window cut from a synthetic arm's edges, step trace and served ids, the
rerun's loop over a stand-in engine, its comparison with serving, and what the edges cost of the serving."""
from __future__ import annotations

import gzip
import json
import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import rerun as RR
import servetax_plugin as P


def rid(tag: str, user: int) -> str:
    return f"cmpl-{tag}-u{user}-0-0-0123abcd"


W, A, B, C, D, E = rid("warm", 0), rid("p1", 0), rid("p1", 1), rid("p1", 2), rid("p2", 0), rid("p2", 1)
#: every request's served ids, each its own letter's
SERVED = {W: [1, 1], A: [10, 11, 12, 13, 14], B: [20, 21, 22], C: [30, 31, 32, 33, 34], D: [40, 41], E: [50, 51, 52]}


def priv(d: Path) -> Path:
    return d.parent / f"{d.name}.private"


def index(k: int, step: int, at: int, held: list[tuple[str, int, str]], empty: int = 0, blocks: tuple[int, ...] = (1, 2),
          wrote: tuple[int, ...] | None = None) -> dict:
    """Edge ``k``'s index: the carried ``blocks``, of which its window wrote ``wrote`` (all of them unless given) and
    the edge before it holds the rest."""
    wrote = blocks if wrote is None else wrote
    source = {str(k): list(wrote)} | ({str(k - 1): [b for b in blocks if b not in wrote]} if len(wrote) < len(blocks) else {})
    return {"edge": k, "step": step, "at": {"before_step": at, "after_empty": empty},
            "held": [{"id": r, "n": n, "status": s, "preemptions": int(s == "PREEMPTED")} for r, n, s in held],
            "generators": {r: [7, 4 * n] for r, n, s in held if s == "PREEMPTED"},
            "rows": {"shard": False, "agree": True, "blocks": len(blocks), "copied": len(wrote), "bytes": 4 * len(wrote),
                     "index_s": 0.0, "copy_s": 0.5, "ranks": [{"rank": 0, "blocks": len(wrote), "bytes": 4 * len(wrote),
                                                               "parts": 1, "wait_s": 0.0, "copy_s": 0.5, "sample": "ab"}]},
            "from": source,
            "pool": {"blocks": 8, "null": 0, "hash": {str(b): ["aa", 4] for b in blocks}, "cache": [["aa", list(blocks)]],
                     "more": {}, "free": [3, 4]}}


def keep(d: Path, idx: dict) -> Path:
    d.mkdir(parents=True)
    (d / "index.json").write_text(json.dumps(idx))
    return d


def arm(tmp_path: Path, finished: tuple[str, ...] = tuple(SERVED)) -> Path:
    """An arm that served a warm-up, then pass ``p1`` (A, B, C), then ``p2`` (D, E), and cut before steps 3 and 6 and
    before step 8: at edge 0 it holds A (run, one token), B (arrived, not run); C arrives in the window, at step 4; at
    edge 1 it holds A (three tokens) and C (one), and D, which arrived while it drained. B finished between them. Its
    first window wrote blocks 2 and 5 of the three edge 1 carries. Its trace's clock reads a step's index at the step's
    output and half a second less at an arrival before it; the warm-up ends at step 1 and the rest at step 7."""
    d = tmp_path / "prod-carried"
    for name, tag, t0 in (("warm", "warm", 1.0), ("x@1/rep-1", "p1", 2.0), ("x@1/rep-2", "p2", 3.0)):
        (d / name).mkdir(parents=True)
        (d / name / "meta.json").write_text(json.dumps({"tag": tag, "t0_unix": t0}))
    (d / "meta.json").write_text(json.dumps({"private": str(priv(d)), "arm": "prod-carried", "checkpoint": "ck"}))
    ids = P.ServedIds(P._lines(priv(d) / "server" / "ids.9.jsonl"))
    for r, out in SERVED.items():
        ids.prompt(NS(request_id=r, prompt_token_ids=[out[0], 0]))
        ids.sampled({0: NS(outputs=[NS(request_id=r, new_token_ids=out, finish_reason=1 if r in finished else None)])})
    arrive = lambda r, at, **more: {"kind": "arrive", "request": r, "before_step": at, "sampling": {"max_tokens": 9},  # noqa: E731
                                    "t": at - 0.5, **more}
    step = lambda s, *rows, done=(): {"kind": "step", "step": s, "rows": [list(r) for r in rows], "t": float(s),  # noqa: E731
                                      "finished": dict.fromkeys(done, {})}
    recs = [{"kind": "header", "config": {}}, arrive(W, 0), step(0, (W, 0, 2)), step(1, (W, 2, 1), done=(W,)),
            arrive(A, 2), step(2, (A, 0, 2)), arrive(B, 3),
            step(3, (A, 0, 3), (B, 0, 2)), arrive(C, 4), step(4, (A, 3, 1), (B, 2, 1), (C, 0, 2)),
            step(5, (B, 3, 1), (C, 2, 1), done=(B,)), arrive(D, 6), step(6, (A, 0, 5), (C, 0, 3), (D, 0, 2)),
            arrive(E, 6, after_empty=1), step(7, (E, 0, 2), done=(A, C, D, E))]
    (priv(d) / "server" / "step_trace.9.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    pool = priv(d) / RR.S.POOL_DIR
    keep(pool / "edge-0", index(0, 5, 3, [(A, 1, "PREEMPTED"), (B, 0, "WAITING")]))
    keep(pool / "edge-1", index(1, 9, 6, [(A, 3, "PREEMPTED"), (C, 1, "PREEMPTED"), (D, 0, "WAITING")], blocks=(1, 2, 5),
                                wrote=(2, 5)))
    keep(pool / "edge-2", index(2, 12, 8, []))
    return d


def test_a_window_is_the_edges_held_requests_the_arrivals_to_the_next_edge_and_each_ones_tokens_between_them(tmp_path: Path):
    d = arm(tmp_path)
    w = RR.window(d, 0)
    assert (w["lo"], w["hi"], w["empty"]) == (3, 6, 0) and sorted(w["steps"]) == [3, 4, 5]
    assert [(r["engine_id"], r["prompt_ids"], r["served"], r["max_tokens"]) for r in w["held"]] == [
        (A, [10, 0], SERVED[A], 9), (B, [20, 0], SERVED[B], 9)]
    # C arrived inside; D arrived at the closing edge's step and is held there; E arrived there after the edge
    assert [(r["engine_id"], r["before_step"], r["after_empty"], r["reset_before"]) for r in w["requests"]] == [
        (C, 4, 0, False), (D, 6, 0, True)]
    # A from its count at the opening edge to its count at the closing one, B to its end, C to the closing edge
    assert w["want"] == {A: [11, 12], B: [20, 21, 22], C: [30], D: []}
    assert w["served_s"] == 2.0 and "pool" not in w["opening"] and w["dir"].name == "edge-0"
    later = RR.window(d, 1)
    assert RR.window(d, -2) == later and later["edge"] == 1          # the last window: three edges were kept
    assert [r["engine_id"] for r in later["held"]] == [A, C, D] and later["empty"] == 0
    assert [(r["engine_id"], r["after_empty"]) for r in later["requests"]] == [(E, 1)]
    assert later["want"] == {A: [13, 14], C: [31, 32, 33, 34], D: [40, 41], E: [50, 51, 52]}


def test_a_window_is_refused_without_its_edges_or_a_requests_ids(tmp_path: Path):
    d = arm(tmp_path)
    with pytest.raises(SystemExit, match=r"kept no edge 3: its edges are \[0, 1, 2\]"):
        RR.window(d, 2)
    with pytest.raises(SystemExit, match=r"kept no edge 3: its edges are \[0, 1, 2\]"):
        RR.window(d, -1)
    with pytest.raises(SystemExit, match=r"kept no edge -1: its edges are \[0, 1, 2\]"):
        RR.window(d, -4)
    with pytest.raises(SystemExit, match="kept no ids for it: it did not finish"):
        RR.window(arm(tmp_path / "unfinished", finished=(W, A, B, D, E)), 0)
    (d / "meta.json").write_text(json.dumps({"arm": "prod-carried"}))
    with pytest.raises(SystemExit, match="names no private directory"):
        RR.window(d, 0)


def test_edges_says_what_each_kept_edges_copy_took_and_no_hash_of_its_rows(tmp_path: Path):
    d = arm(tmp_path)
    got = RR.edges(d)
    assert [(e["edge"], e["step"], e["held"], e["resumed"], e["rows"]["blocks"], e["rows"]["copied"]) for e in got] == [
        (0, 5, 2, 1, 2, 2), (1, 9, 3, 2, 3, 2), (2, 12, 0, 0, 2, 2)]
    assert "sample" not in json.dumps(got) and got[0]["rows"]["copy_s"] == 0.5
    assert [(e["cut"], e["stop_s"]) for e in got] == [(None, None)] * 3


def test_an_edges_stop_is_the_cuts_drain_wait_and_cut_with_the_pools_index_and_copy(tmp_path: Path):
    d = arm(tmp_path)
    log = priv(d) / RR.S.CUT_DIR
    log.mkdir()
    (log / "cut.9.jsonl").write_text("".join(
        json.dumps({"edge": k, "drain_s": 0.25, "wait_s": 1.0, "cut_s": 0.125, "cut": [{"id": A}]}) + "\n" for k in (0, 1)))
    got = RR.edges(d)
    assert got[0]["cut"] == {"drain_s": 0.25, "wait_s": 1.0, "cut_s": 0.125} and A not in json.dumps(got)
    assert [e["stop_s"] for e in got] == [1.875, 1.875, None]


def cut_log(d: Path, edges=(0, 1, 2)) -> None:
    (priv(d) / RR.S.CUT_DIR).mkdir()
    (priv(d) / RR.S.CUT_DIR / "cut.9.jsonl").write_text("".join(
        json.dumps({"edge": k, "drain_s": 0.25, "wait_s": 1.0, "cut_s": 0.125}) + "\n" for k in edges))


def test_an_edge_costs_its_requests_the_trace_clocks_seconds_across_it_and_an_edge_that_cut_none_its_stop(tmp_path: Path):
    """Edges 0 and 1 fall before steps 3 and 6, whose outputs the trace's clock has a second after the step before's;
    edge 2 held no request, so it cost its stop. So did an edge before step 2 that held only A, which had not run: the
    engine held nothing for half of the second since step 1's output."""
    d = arm(tmp_path)
    assert [e["cost_s"] for e in RR.edges(d)] == [1.0, 1.0, None]
    cut_log(d)
    assert [e["cost_s"] for e in RR.edges(d)] == [1.0, 1.0, 1.875]
    (priv(d) / RR.S.POOL_DIR / "edge-0" / "index.json").write_text(json.dumps(index(0, 4, 2, [(A, 0, "WAITING")])))
    assert [(e["held"], e["resumed"], e["cost_s"]) for e in RR.edges(d)][0] == (1, 0, 1.875)


def test_the_edges_cost_is_a_share_of_the_seconds_the_engine_held_a_request(tmp_path: Path):
    """The engine held the warm-up from its arrival to step 1's output and the two passes from A's arrival to step 7's:
    1.5 and 5.5 seconds, the idle half second between them no serving."""
    d = arm(tmp_path)
    recs = RR.S.trace_records(RR.S.step_traces(d)[0])
    assert RR.serving_seconds(recs) == 7.0
    assert RR.serving_seconds(recs[:8]) == 1.5 + 1.5                 # A and B still held where the trace ends, at step 3's output
    outside = [*recs[:3], {"kind": "finish", "request": W, "after_step": 0}]
    assert RR.serving_seconds(outside) == 0.5                       # aborted after step 0: held to that step's output
    assert RR.edge_cost(d, RR.edges(d)) == {"edges": 3, "cost_s": None, "serving_s": None, "share": None}
    cut_log(d)
    assert RR.edge_cost(d, RR.edges(d)) == {"edges": 3, "cost_s": 3.875, "serving_s": 7.0, "share": 3.875 / 7.0}
    assert RR.edge_cost(d, []) == {"edges": 0, "cost_s": None, "serving_s": None, "share": None}


class Sched:
    """A stand-in for the engine core's scheduler: every request it holds runs a row a step, sampling its next served
    id, until it has sampled them all."""

    def __init__(self) -> None:
        self.requests: dict[str, list[int]] = {}
        self.current_step = 0
        self.resets: list[int] = []

    def add_request(self, request):
        self.requests[request.request_id] = list(SERVED[request.request_id])

    def schedule(self):
        self.current_step += 1
        return NS(total_num_scheduled_tokens=len(self.requests), num_scheduled_tokens=dict.fromkeys(self.requests, 1))

    def update_from_output(self, so, mro):
        outs = []
        for r in so.num_scheduled_tokens:
            token = self.requests[r].pop(0)
            outs.append(NS(request_id=r, new_token_ids=[token], finish_reason=None if self.requests[r] else 1, stop_reason=None))
            if not self.requests[r]:
                del self.requests[r]
        return {0: NS(outputs=outs)}

    def finish_requests(self, request_ids, finished_status):
        return []

    def reset_prefix_cache(self) -> bool:
        self.resets.append(self.current_step)
        return True


class Engine:
    """The engine `rerun.rerun` drives: `Sched` under the seam's two edges as one, which once ``closed`` keeps the
    closing edge in ``pool`` (``closing``, with ``differing`` the blocks of serving's pool its one rank holds other
    rows of) and goes on into the next step."""

    def __init__(self, pool: Path, closing: dict, differing: tuple[int, ...] = ()) -> None:
        self.engine_core = NS(scheduler=Sched(), model_executor=NS(collective_rpc=lambda fn, args=(): []))
        self.boundary = NS(edges=[], dir=pool)
        self.closing, self.differing, self.closed, self.cleared, self.against = closing, differing, False, 0, None
        self.sampled: dict[str, list[int]] = {}

    def add_request(self, r, prompt, params):
        self.engine_core.scheduler.add_request(NS(request_id=r, prompt_token_ids=prompt["prompt_token_ids"], sampling_params=params))

    def has_unfinished_requests(self):
        return bool(self.engine_core.scheduler.requests)

    def step(self):
        sched = self.engine_core.scheduler
        if self.closed:
            self.closed = False
            held = [{"id": r, "n": len(SERVED[r]) - len(left), "status": "PREEMPTED" if len(left) < len(SERVED[r]) else "WAITING",
                     "preemptions": int(len(left) < len(SERVED[r]))} for r, left in sched.requests.items()]
            idx = {**self.closing, "held": held, "step": sched.current_step, "against": {"compare_s": 0.25, "ranks": [
                {"rank": 0, "blocks": self.closing["rows"]["blocks"], "differing": len(self.differing),
                 "first": list(self.differing)}]}}
            keep(self.boundary.dir / f"edge-{idx['edge']}", idx)
            self.boundary.edges.append({k: v for k, v in idx.items() if k != "pool"})
        so = sched.schedule()
        out = []
        for o in sched.update_from_output(so, None)[0].outputs:
            self.sampled.setdefault(o.request_id, []).append(o.new_token_ids[0])
            out.append(NS(request_id=o.request_id, finished=o.finish_reason is not None,
                          outputs=[NS(token_ids=list(self.sampled[o.request_id]))]))
        return out


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`rerun.rerun`'s engine as a stand-in (`Engine`), started from an edge as `carried_pool.load` starts one: each
    held request added in order, its outputs so far taken as sampled."""
    from verity_vllm.engine import core_gate, handle
    from verity_vllm.pipeline import carried_pool

    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = lambda **kw: NS(**kw)
    monkeypatch.setitem(sys.modules, "vllm", vllm)

    def made(w: dict, differing: tuple[int, ...] = ()) -> Engine:
        eng = Engine(tmp_path / "rerun-pool", w["closing"], differing)

        def load(e, directory, requests, seam=None):
            assert not e.engine_core.scheduler.requests, "an edge is loaded into an empty engine"
            idx = json.loads((Path(directory) / "index.json").read_text())
            for h in idx["held"]:
                e.add_request(h["id"], {"prompt_token_ids": requests[h["id"]][0]}, requests[h["id"]][1])
                del e.engine_core.scheduler.requests[h["id"]][:h["n"]]
            e.engine_core.scheduler.current_step = idx["step"]
            shutil.rmtree(e.boundary.dir / f"edge-{idx['edge'] + 1}", ignore_errors=True)
            return {"held": idx["held"], "preempted": [], "resumed": sum(h["status"] == "PREEMPTED" for h in idx["held"]),
                    "loaded": [{"rank": 0, "blocks": 2}]}

        def clear(e, seam=None):
            e.engine_core.scheduler.requests.clear()
            e.sampled.clear()
            e.closed = False
            e.cleared += 1

        monkeypatch.setattr(RR.R, "engine", lambda *a, **kw: eng)
        monkeypatch.setattr(carried_pool, "load", load)
        monkeypatch.setattr(carried_pool, "clear", clear)
        def end_window(e, against=None, seam=None):
            e.closed, e.against = True, against

        monkeypatch.setattr(carried_pool, "end_window", end_window)
        monkeypatch.setattr(handle, "core", lambda e: e.engine_core)
        monkeypatch.setattr(core_gate.SEAM, "named", lambda core, name: eng.boundary)
        return eng
    return made


def served_window(tmp_path: Path, k: int = 0) -> dict:
    """The synthetic arm's window, its steps as the stand-in engine runs them: a row a request it holds."""
    w = RR.window(arm(tmp_path), k)
    w["steps"] = {3: {"step": 3, "rows": [[A, None, 1], [B, None, 1]]}, 4: {"step": 4, "rows": [[A, None, 1], [B, None, 1], [C, None, 1]]},
                  5: {"step": 5, "rows": [[A, None, 1], [B, None, 1], [C, None, 1]]}}
    w["closing"]["held"] = [{"id": A, "n": 4, "status": "PREEMPTED", "preemptions": 1},
                            {"id": C, "n": 2, "status": "PREEMPTED", "preemptions": 1},
                            {"id": D, "n": 0, "status": "WAITING", "preemptions": 0}]
    w["want"] = {A: [11, 12, 13], B: [20, 21, 22], C: [30, 31], D: []}
    return w


def test_a_rerun_adds_each_arrival_at_its_step_holds_what_arrived_at_the_closing_edge_and_stops_at_it(tmp_path: Path, engine):
    w = served_window(tmp_path)
    eng = engine(w)
    second, _ = RR.second_engine(w["header"], [], tmp_path)
    got = RR.rerun(second, w)
    assert eng.against == w["closing_dir"] and got["compare_s"] == 0.25
    assert sorted(got["steps"]) == [3, 4, 5] and got["closing_dir"] == tmp_path / "rerun-pool" / "edge-1"
    # the step that took the edge went on to sample a token of the next window, which is not this one's
    assert eng.sampled[C] == [30, 31, 32] and got["tokens"] == {A: [11, 12, 13], B: [20, 21, 22], C: [30, 31], D: []}
    assert [h["id"] for h in got["closing"]["held"]] == [A, C, D] and got["loaded"]["resumed"] == 1
    # D, its pass's first request, arrived while serving drained for the closing edge: it goes in once the window's
    # last step is scheduled, three schedules after the opening edge, and is held at the edge
    assert eng.engine_core.scheduler.resets == [w["opening"]["step"] + 3] and len(eng.boundary.edges) == 1
    out = RR.compare(w, got)
    assert out["bit_exact"] and out["schedule"]["steps_served"] == 3 and out["tokens_served"] == 8
    # the closing edge carries three blocks, of which the window wrote two, and the engine holds serving's rows of all
    assert out["closing_edge"]["equal"] and out["closing_edge"]["from"] and out["closing_edge"]["rows"] == {
        "equal": True, "ranks": [{"rank": 0, "blocks": 3, "differing": 0, "first": []}]}
    assert (out["closing_edge"]["blocks"], out["closing_edge"]["blocks_written"]) == (3, 2)


def observers(eng: Engine, second, into: Path, steps: dict[int, tuple[int, int]],
              sampled: dict[int, list[tuple[str, int, int]]], ranks: int = 2) -> list[tuple[str, int, tuple]]:
    """Give ``eng``'s executor ``ranks`` workers whose observers kept, of the step numbered k from where they were put
    on, ``steps[k]`` requests and tokens, and whose logs in ``into`` say step k sampled ``sampled[k]``, a (request,
    position, id) a logits row; the calls the executor then takes, each with the step the trace would schedule next."""
    calls: list[tuple[str, int, tuple]] = []

    def rpc(fn, args=()):
        calls.append((fn.__name__, second.trace.scheduled, args))
        if fn.__name__ != "observed":
            return list(range(ranks))
        for r in range(ranks):
            (into / f"rank{r}").mkdir(parents=True, exist_ok=True)
            with gzip.open(into / f"rank{r}" / "log.jsonl.gz", "wt") as f:
                f.write(json.dumps({"$e": "Note", "text": "decode row without a known source step", "data": {"request_id": A}}) + "\n")
                for k, rows in sampled.items():
                    f.write(json.dumps({"$e": "StepStart", "step": k, "rows": [], "logits_rows": [[q, p] for q, p, _ in rows]}) + "\n")
                    f.write(json.dumps({"$e": "DispatchEnter", "step": k, "op": "aten.mm.default"}) + "\n")
                    f.write(json.dumps({"$e": "SampleEnd", "step": k, "sampled_token_ids": [t for _, _, t in rows]}) + "\n")
        return [{"rank": r, "observed": 1 + max(steps), "events": 9, "snapshot_files": 2, "snapshot_bytes": 64, "errors": [],
                 "steps": [{"step": k, "num_reqs": n, "num_tokens": t, "events": 4, "snapshots": 2} for k, (n, t) in steps.items()]}
                for r in range(ranks)]

    eng.engine_core.model_executor.collective_rpc = rpc
    return calls


#: each rank's own generators restart where the window opens, at its first step
SEEDED = ("restart_generators", 3, (0,))


def test_a_rerun_records_the_named_steps_under_an_observer_put_on_before_the_first_and_taken_off_after_the_last(tmp_path: Path, engine):
    """A's prompt is two tokens and it had one output at the opening edge, so the row at its position 3 samples its
    third output; C arrived in the window, and the row at its position 1 samples its first. A row of C's prompt is no
    token of the window, and a row past a rejected draft holds none."""
    w = served_window(tmp_path)
    eng = engine(w)
    second, _ = RR.second_engine(w["header"], [], tmp_path)
    into = tmp_path / "recorded"
    calls = observers(eng, second, into, {0: (3, 3), 1: (3, 3)},
                      {0: [(A, 3, 12), (B, 2, 21), (C, 0, 7)], 1: [(A, 4, 13), (A, 5, RR.REJECTED), (B, 3, 22), (C, 1, 30)]})
    got = RR.rerun(second, w, [1, 2], into)
    # the window is steps 3 to 5: its steps 1 and 2 are 4 and 5, and the observer is off before the engine's next step,
    # which takes the closing edge and goes on into step 6
    assert calls == [SEEDED, ("observe", 4, (str(into), [0, 1], False, None, False, None)), ("observed", 6, ()), ("flush", 7, ())]
    assert got["recorded"]["steps"] == [4, 5] and RR.compare(w, got)["bit_exact"]
    out = RR.recorded(w, got, into)
    assert out["as_served"] and out["ranks"] == [
        {"rank": r, "observed": 2, "events": 9, "snapshot_files": 2, "snapshot_bytes": 64, "errors": [],
         "notes": {"decode row without a known source step": 1},
         "sampled": {"rows": 7, "rejected": 1, "checked": 5, "differing": 0}} for r in (0, 1)]
    assert out["steps"][0] == {"step": 4, "served": {"num_reqs": 3, "num_tokens": 3}, "as_served": True, "ranks": [
        {"rank": r, "num_reqs": 3, "num_tokens": 3, "events": 4, "snapshots": 2} for r in (0, 1)]}
    assert A not in json.dumps(out)
    assert RR.recorded(w, RR.rerun(second, w), into) is None and [c[0] for c in calls[4:]] == ["restart_generators", "flush"]


def test_a_window_observed_whole_has_its_observer_on_from_its_first_step_to_its_last(tmp_path: Path, engine):
    """The window is steps 3 to 5: the observer counts from step 3, whichever steps it logs, hashes or keeps views of."""
    import dataclasses

    w = served_window(tmp_path)
    eng = engine(w)
    second, _ = RR.second_engine(w["header"], [], tmp_path)
    into = tmp_path / "recorded"
    calls = observers(eng, second, into, {0: (3, 3)}, {0: [(A, 3, 12), (B, 2, 21), (C, 0, 7)]})
    window = second.window
    second.window = lambda asked: window(dataclasses.replace(asked, record=[4], log=[4, 5], digest=True, wanted={0: {}}))
    got = RR.rerun(second, w, [], into)
    assert calls == [SEEDED, ("observe", 3, (str(into), [1], False, [1, 2], True, {0: {}})), ("observed", 6, ()), ("flush", 7, ())]
    assert got["recorded"]["steps"] == [4] and RR.compare(w, got)["bit_exact"]
    second.window = lambda asked: window(dataclasses.replace(asked, log=[], digest=[3, 5]))
    assert RR.rerun(second, w, [], into)["recorded"]["steps"] == [] and calls[4:6] == [SEEDED, ("observe", 3, (str(into), [], False, [], [0, 2], None))]
    second.window = lambda asked: window(dataclasses.replace(asked, digest=True))
    with pytest.raises(SystemExit, match="hashes them where it is observed whole"):
        RR.rerun(second, w, [], into)


def test_a_record_whose_log_has_another_token_than_the_server_sent_or_none_of_the_window_is_not_as_served(tmp_path: Path, engine):
    w = served_window(tmp_path)
    eng = engine(w)
    second, _ = RR.second_engine(w["header"], [], tmp_path)
    observers(eng, second, tmp_path / "other", {0: (3, 3)}, {0: [(A, 3, 12), (B, 2, 99)]})
    out = RR.recorded(w, RR.rerun(second, w, [1], tmp_path / "other"), tmp_path / "other")
    assert out["steps"][0]["as_served"] and not out["as_served"]
    assert [r["sampled"] for r in out["ranks"]] == [{"rows": 2, "rejected": 0, "checked": 2, "differing": 1}] * 2
    observers(eng, second, tmp_path / "none", {0: (3, 3)}, {0: [(C, 0, 7)]})
    out = RR.recorded(w, RR.rerun(second, w, [1], tmp_path / "none"), tmp_path / "none")
    assert not out["as_served"] and out["ranks"][0]["sampled"] == {"rows": 1, "rejected": 0, "checked": 0, "differing": 0}
    # a rank whose observer left no log sampled nothing the record can be held to
    assert RR.observed_samples(tmp_path / "absent" / "log.jsonl.gz") == ([], {})


def test_a_recorded_step_the_observer_saw_other_rows_of_or_did_not_keep_is_not_as_served(tmp_path: Path, engine):
    w = served_window(tmp_path)
    eng = engine(w)
    second, _ = RR.second_engine(w["header"], [], tmp_path)
    into = tmp_path / "recorded"
    observers(eng, second, into, {0: (2, 3)}, {0: [(A, 2, 11)]})   # step 3 with three rows where serving ran two; step 5 not kept
    out = RR.recorded(w, RR.rerun(second, w, [0, 2], into), into)
    assert [(s["step"], s["as_served"], len(s["ranks"])) for s in out["steps"]] == [(3, False, 2), (5, False, 0)]
    assert not out["as_served"] and out["ranks"][0]["sampled"]["differing"] == 0


def test_a_window_records_only_its_own_steps_and_into_a_directory(tmp_path: Path, engine):
    w = served_window(tmp_path)
    engine(w)
    second, _ = RR.second_engine(w["header"], [], tmp_path)
    with pytest.raises(SystemExit, match=r"edge 0: steps 3 to 6 are recorded.*steps of its own, 3 up to 6"):
        RR.rerun(second, w, [0, 3], tmp_path / "recorded")
    with pytest.raises(SystemExit, match="recorded into None"):
        RR.rerun(second, w, [0])


def test_a_rerun_that_differs_says_where(tmp_path: Path, engine):
    w = served_window(tmp_path)
    engine(w, (1,))                    # the rerun's engine holds other rows of block 1, which the window did not write
    got = RR.rerun(RR.second_engine(w["header"], [], tmp_path)[0], w)
    w["want"][B] = [20, 21, 99]
    w["steps"][4]["rows"] = [[A, None, 1], [B, None, 1]]
    w["closing"] = {**w["closing"], "generators": {A: [7, 1]}, "pool": {**w["closing"]["pool"], "free": [4, 3]}}
    out = RR.compare(w, got)
    assert not out["bit_exact"] and out["requests_tokens_differing"] == 1 and out["requests_differing"][0]["first_position"] == 2
    assert out["schedule"]["steps_differing"] == 1 and out["schedule"]["first"]["step"] == 4
    assert out["schedule"]["first"]["rows"]["rerun"] == [[A, None, 1], [B, None, 1], [C, None, 1]]
    edge = out["closing_edge"]
    assert (edge["at"], edge["held"], edge["generators"], edge["pool"]["free"], edge["pool"]["hash"]) == (
        True, True, False, False, True)
    assert not edge["equal"] and edge["from"] and edge["rows"] == {
        "equal": False, "ranks": [{"rank": 0, "blocks": 3, "differing": 1, "first": [1]}]}


def test_a_rerun_whose_window_wrote_other_blocks_differs(tmp_path: Path, engine):
    w = served_window(tmp_path)
    engine(w)
    got = RR.rerun(RR.second_engine(w["header"], [], tmp_path)[0], w)
    assert RR.compare(w, got)["bit_exact"]
    w["closing"] = {**w["closing"], "from": {"0": [1, 2], "1": [5]}}
    edge = RR.compare(w, got)["closing_edge"]
    assert not edge["from"] and not edge["equal"] and edge["rows"]["equal"]


def test_a_rerun_that_runs_dry_short_of_the_closing_edge_is_refused(tmp_path: Path, engine):
    w = served_window(tmp_path)
    w["hi"] += 40
    engine(w)
    with pytest.raises(SystemExit, match="edge 0: the rerun is idle at step .* short of the closing edge"):
        RR.rerun(RR.second_engine(w["header"], [], tmp_path)[0], w)


def test_one_engine_reruns_window_after_window_emptied_between_two(tmp_path: Path, engine):
    w = served_window(tmp_path)
    eng = engine(w)
    second, _ = RR.second_engine(w["header"], [], tmp_path)
    first = RR.rerun(second, w)
    again = RR.rerun(second, w)                                         # the same window, from the same edge
    assert eng.cleared == 1 and second.windows == 2
    assert again["tokens"] == first["tokens"] and again["steps"] == first["steps"]
    assert RR.compare(w, again)["bit_exact"]
    second.uninstall()


def test_the_second_engine_executes_eagerly_only_where_asked(tmp_path: Path, engine, monkeypatch):
    w = served_window(tmp_path)
    eng, built = engine(w), []
    monkeypatch.setattr(RR.R, "engine", lambda argv, checkpoint, header, eager, tp: built.append(eager) or eng)
    monkeypatch.setattr(RR, "size_as_served", lambda e, argv, checkpoint, header, tp: built.append("sized") or [{"rank": 0}])
    assert RR.second_engine(w["header"], [], tmp_path)[0].sized is None
    assert RR.second_engine(w["header"], [], tmp_path, eager=True)[0].sized == [{"rank": 0}]
    assert RR.second_engine(w["header"], [], tmp_path, eager=True, own_sizes=True)[0].sized is None
    assert built == [False, True, "sized", True]


def test_an_engine_of_another_context_limit_is_refused(tmp_path: Path, engine):
    w = served_window(tmp_path)
    engine(w)
    with pytest.raises(SystemExit, match="context limit of .*, the served engine's was 9"):
        RR.second_engine({**w["header"], "config": {**w["header"]["config"], "max_model_len": 9}}, [], tmp_path)


def test_step_diff_counts_a_step_whose_rows_agree_and_another_field_differs_apart():
    want = {3: {"rows": [["a", 0, 1]], "resumed": ["a"]}, 4: {"rows": [["a", 1, 1]]}}
    got = {3: {"rows": [["a", 0, 1]], "resumed": []}, 4: {"rows": [["a", 1, 1]]}}
    d = RR.step_diff(want, got)
    assert (d["steps_differing"], d["first"], d["steps_differing_in_another_field"], d["first_in_another_field"]) == (0, None, 1, 3)
    assert d["its_fields"] == ["resumed"] and RR.step_diff(want, want)["its_fields"] == []
    d = RR.step_diff(want, {3: got[3]})
    assert d["steps_differing"] == 1 and d["first"] == {"step": 4, "rows": {"served": [["a", 1, 1]], "rerun": None}}

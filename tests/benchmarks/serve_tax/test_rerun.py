"""The rerun of a window from a kept edge: the window cut from a synthetic arm's edges, step trace and served ids, the
rerun's loop over a stand-in engine, and its comparison with serving."""
from __future__ import annotations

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


def index(k: int, step: int, at: int, held: list[tuple[str, int, str]], empty: int = 0, blocks: tuple[int, ...] = (1, 2)) -> dict:
    return {"edge": k, "step": step, "at": {"before_step": at, "after_empty": empty},
            "held": [{"id": r, "n": n, "status": s, "preemptions": int(s == "PREEMPTED")} for r, n, s in held],
            "generators": {r: [7, 4 * n] for r, n, s in held if s == "PREEMPTED"},
            "rows": {"shard": False, "agree": True, "blocks": len(blocks), "bytes": 4 * len(blocks), "index_s": 0.0,
                     "copy_s": 0.5, "ranks": [{"rank": 0, "blocks": len(blocks), "bytes": 4 * len(blocks), "parts": 1,
                                               "wait_s": 0.0, "copy_s": 0.5, "sample": "ab"}]},
            "pool": {"blocks": 8, "null": 0, "hash": {str(b): ["aa", 4] for b in blocks}, "cache": [["aa", list(blocks)]],
                     "more": {}, "free": [3, 4]}}


def keep(d: Path, idx: dict, rows: bytes = b"", parts: tuple[int, ...] = (4,)) -> Path:
    d.mkdir(parents=True)
    (d / "index.json").write_text(json.dumps(idx))
    blocks = sorted(map(int, idx["pool"]["hash"]))
    (d / "rows-0.json").write_text(json.dumps({"rank": 0, "blocks": blocks, "parts": list(parts)}))
    (d / "rows-0.bin").write_bytes(rows or bytes(range(4 * len(blocks))))
    return d


def arm(tmp_path: Path, finished: tuple[str, ...] = tuple(SERVED)) -> Path:
    """An arm that served a warm-up, then pass ``p1`` (A, B, C), then ``p2`` (D, E), and cut before steps 3 and 6 and
    before step 8: at edge 0 it holds A (run, one token), B (arrived, not run); C arrives in the window, at step 4; at
    edge 1 it holds A (three tokens) and C (one), and D, which arrived while it drained. B finished between them."""
    d = tmp_path / "prod-carried"
    for name, tag, t0 in (("warm", "warm", 1.0), ("x@1/rep-1", "p1", 2.0), ("x@1/rep-2", "p2", 3.0)):
        (d / name).mkdir(parents=True)
        (d / name / "meta.json").write_text(json.dumps({"tag": tag, "t0_unix": t0}))
    (d / "meta.json").write_text(json.dumps({"private": str(priv(d)), "arm": "prod-carried", "checkpoint": "ck"}))
    ids = P.ServedIds(P._lines(priv(d) / "server" / "ids.9.jsonl"))
    for r, out in SERVED.items():
        ids.prompt(NS(request_id=r, prompt_token_ids=[out[0], 0]))
        ids.sampled({0: NS(outputs=[NS(request_id=r, new_token_ids=out, finish_reason=1 if r in finished else None)])})
    arrive = lambda r, at, **more: {"kind": "arrive", "request": r, "before_step": at, "sampling": {"max_tokens": 9}, **more}  # noqa: E731
    step = lambda s, *rows: {"kind": "step", "step": s, "rows": [list(r) for r in rows], "t": float(s)}  # noqa: E731
    recs = [{"kind": "header", "config": {}}, arrive(W, 0), step(0, (W, 0, 2)), step(1, (W, 2, 1)),
            arrive(A, 2), step(2, (A, 0, 2)), arrive(B, 3),
            step(3, (A, 0, 3), (B, 0, 2)), arrive(C, 4), step(4, (A, 3, 1), (B, 2, 1), (C, 0, 2)), step(5, (B, 3, 1), (C, 2, 1)),
            arrive(D, 6), step(6, (A, 0, 5), (C, 0, 3), (D, 0, 2)), arrive(E, 6, after_empty=1), step(7, (E, 0, 2))]
    (priv(d) / "server" / "step_trace.9.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    pool = priv(d) / RR.S.POOL_DIR
    keep(pool / "edge-0", index(0, 5, 3, [(A, 1, "PREEMPTED"), (B, 0, "WAITING")]))
    keep(pool / "edge-1", index(1, 9, 6, [(A, 3, "PREEMPTED"), (C, 1, "PREEMPTED"), (D, 0, "WAITING")], blocks=(1, 2, 5)))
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
    assert [r["engine_id"] for r in later["held"]] == [A, C, D] and later["empty"] == 0
    assert [(r["engine_id"], r["after_empty"]) for r in later["requests"]] == [(E, 1)]
    assert later["want"] == {A: [13, 14], C: [31, 32, 33, 34], D: [40, 41], E: [50, 51, 52]}


def test_a_window_is_refused_without_its_edges_or_a_requests_ids(tmp_path: Path):
    d = arm(tmp_path)
    with pytest.raises(SystemExit, match=r"kept no edge 3: its edges are \[0, 1, 2\]"):
        RR.window(d, 2)
    with pytest.raises(SystemExit, match="kept no ids for it: it did not finish"):
        RR.window(arm(tmp_path / "unfinished", finished=(W, A, B, D, E)), 0)
    (d / "meta.json").write_text(json.dumps({"arm": "prod-carried"}))
    with pytest.raises(SystemExit, match="names no private directory"):
        RR.window(d, 0)
    d = arm(tmp_path / "unkept")
    unkept = index(1, 9, 6, [])
    unkept["rows"]["kept"] = False
    (priv(d) / RR.S.POOL_DIR / "edge-1" / "index.json").write_text(json.dumps(unkept))
    with pytest.raises(SystemExit, match=r"kept no rows of edge 1 \(POOL_KEEP\)"):
        RR.window(d, 0)


def test_edges_says_what_each_kept_edges_copy_took_and_no_hash_of_its_rows(tmp_path: Path):
    d = arm(tmp_path)
    got = RR.edges(d)
    assert [(e["edge"], e["step"], e["held"], e["resumed"], e["rows"]["blocks"]) for e in got] == [
        (0, 5, 2, 1, 2), (1, 9, 3, 2, 3), (2, 12, 0, 0, 2)]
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
    closing edge in ``pool`` (``closing``, its rows ``rows``) and goes on into the next step."""

    def __init__(self, pool: Path, closing: dict, rows: bytes = b"") -> None:
        self.engine_core = NS(scheduler=Sched(), model_executor=NS(collective_rpc=lambda fn, args=(): []))
        self.boundary = NS(edges=[], dir=pool)
        self.closing, self.rows, self.closed, self.cleared = closing, rows, False, 0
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
            idx = {**self.closing, "held": held, "step": sched.current_step}
            keep(self.boundary.dir / f"edge-{idx['edge']}", idx, self.rows)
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

    def made(w: dict, rows: bytes = b"") -> Engine:
        eng = Engine(tmp_path / "rerun-pool", w["closing"], rows)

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
        monkeypatch.setattr(carried_pool, "close", lambda e, seam=None: setattr(e, "closed", True))
        monkeypatch.setattr(handle, "core", lambda e: e.engine_core)
        monkeypatch.setattr(core_gate.SEAM, "made", lambda core, name: eng.boundary)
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
    eng = engine(w, bytes(range(12)))
    second, _ = RR.second_engine(w["header"], [], tmp_path)
    got = RR.rerun(second, w)
    assert sorted(got["steps"]) == [3, 4, 5] and got["closing_dir"] == tmp_path / "rerun-pool" / "edge-1"
    # the step that took the edge went on to sample a token of the next window, which is not this one's
    assert eng.sampled[C] == [30, 31, 32] and got["tokens"] == {A: [11, 12, 13], B: [20, 21, 22], C: [30, 31], D: []}
    assert [h["id"] for h in got["closing"]["held"]] == [A, C, D] and got["loaded"]["resumed"] == 1
    # D, its pass's first request, arrived while serving drained for the closing edge: it goes in once the window's
    # last step is scheduled, three schedules after the opening edge, and is held at the edge
    assert eng.engine_core.scheduler.resets == [w["opening"]["step"] + 3] and len(eng.boundary.edges) == 1
    out = RR.compare(w, got)
    assert out["bit_exact"] and out["schedule"]["steps_served"] == 3 and out["tokens_served"] == 8
    assert out["closing_edge"]["equal"] and out["closing_edge"]["rows"] == {
        "equal": True, "ranks": [{"rank": 0, "blocks": 3, "same_blocks": True, "blocks_differing": 0, "first": [],
                                  "parts": 1, "parts_differing": []}]}


def test_a_rerun_that_differs_says_where(tmp_path: Path, engine):
    w = served_window(tmp_path)
    engine(w, bytes(4) + bytes(range(4, 8)) + bytes(4))                # blocks 1 and 5 of the rerun's rows are other bytes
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
    assert not edge["equal"] and edge["rows"]["ranks"][0] == {
        "rank": 0, "blocks": 3, "same_blocks": True, "blocks_differing": 2, "first": [1, 5], "parts": 1,
        "parts_differing": [0]}


def test_a_rerun_that_runs_dry_short_of_the_closing_edge_is_refused(tmp_path: Path, engine):
    w = served_window(tmp_path)
    w["hi"] += 40
    engine(w)
    with pytest.raises(SystemExit, match="edge 0: the rerun is idle at step .* short of the closing edge"):
        RR.rerun(RR.second_engine(w["header"], [], tmp_path)[0], w)


def test_one_engine_reruns_window_after_window_emptied_between_two(tmp_path: Path, engine):
    w = served_window(tmp_path)
    eng = engine(w, bytes(range(12)))
    second, _ = RR.second_engine(w["header"], [], tmp_path)
    first = RR.rerun(second, w)
    again = RR.rerun(second, w)                                         # the same window, from the same edge
    assert eng.cleared == 1 and second.windows == 2
    assert again["tokens"] == first["tokens"] and again["steps"] == first["steps"]
    assert RR.compare(w, again)["bit_exact"]
    second.close()


def test_the_second_engine_executes_eagerly_only_where_asked(tmp_path: Path, engine, monkeypatch):
    w = served_window(tmp_path)
    eng, built = engine(w), []
    monkeypatch.setattr(RR.R, "engine", lambda argv, checkpoint, header, eager, tp: built.append(eager) or eng)
    RR.second_engine(w["header"], [], tmp_path)
    RR.second_engine(w["header"], [], tmp_path, eager=True)
    assert built == [False, True]


def test_an_engine_of_another_context_limit_is_refused(tmp_path: Path, engine):
    w = served_window(tmp_path)
    engine(w)
    with pytest.raises(SystemExit, match="context limit of .*, the served engine's was 9"):
        RR.second_engine({**w["header"], "config": {**w["header"]["config"], "max_model_len": 9}}, [], tmp_path)


def test_rows_differ_where_a_rank_kept_other_blocks_or_none(tmp_path: Path):
    a = keep(tmp_path / "a", index(1, 9, 6, [], blocks=(1, 2)))
    b = keep(tmp_path / "b", index(1, 9, 6, [], blocks=(1, 3)))
    assert RR.rows_diff(a, b) == {"equal": False, "ranks": [{"rank": 0, "blocks": 2, "same_blocks": False}]}
    (b / "rows-0.json").unlink()
    assert RR.rows_diff(a, b) == {"equal": False, "ranks": [{"rank": 0, "blocks": 2, "kept_by_the_rerun": False}]}
    assert RR.rows_diff(a, a)["equal"] and not RR.rows_diff(tmp_path, a)["equal"]


def test_rows_in_parts_are_compared_part_by_part(tmp_path: Path):
    """A layer-major pool's file holds each part's bytes of every block, part after part."""
    idx = index(1, 9, 6, [], blocks=(1, 2, 6))
    a = keep(tmp_path / "a", idx, bytes(range(12)), parts=(3, 1))
    b = keep(tmp_path / "b", idx, bytes(range(10)) + b"\xff" + bytes([11]), parts=(3, 1))    # block 2's byte of part 1
    assert RR.rows_diff(a, b)["ranks"] == [{"rank": 0, "blocks": 3, "same_blocks": True, "blocks_differing": 1,
                                            "first": [2], "parts": 2, "parts_differing": [1]}]
    c = keep(tmp_path / "c", idx, bytes(range(12)), parts=(4,))
    assert RR.rows_diff(a, c)["ranks"] == [{"rank": 0, "blocks": 3, "same_blocks": False}]


def test_step_diff_counts_a_step_whose_rows_agree_and_another_field_differs_apart():
    want = {3: {"rows": [["a", 0, 1]], "resumed": ["a"]}, 4: {"rows": [["a", 1, 1]]}}
    got = {3: {"rows": [["a", 0, 1]], "resumed": []}, 4: {"rows": [["a", 1, 1]]}}
    d = RR.step_diff(want, got)
    assert (d["steps_differing"], d["first"], d["steps_differing_in_another_field"], d["first_in_another_field"]) == (0, None, 1, 3)
    assert d["its_fields"] == ["resumed"] and RR.step_diff(want, want)["its_fields"] == []
    d = RR.step_diff(want, {3: got[3]})
    assert d["steps_differing"] == 1 and d["first"] == {"step": 4, "rows": {"served": [["a", 1, 1]], "rerun": None}}

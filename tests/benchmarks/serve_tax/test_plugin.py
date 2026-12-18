"""The plugin's changes on a stand-in for vLLM's V1 scheduler (the methods and attributes they wrap and read, as vLLM
d9105ea80 has them)."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import servetax_plugin as P


class Request:
    def __init__(self, rid: str, prompt: list[int]):
        self.request_id, self.prompt_token_ids, self.num_prompt_tokens = rid, prompt, len(prompt)
        self.sampling_params = NS(temperature=0.0, max_tokens=4, ignore_eos=True)
        self.eos_token_id = None


class Scheduler:
    def __init__(self):
        self.requests: dict[str, Request] = {}
        self.order: list[str] = []
        self.finished: list[str] = []
        self.scheduler_config = NS(max_num_seqs=8, max_num_batched_tokens=64, policy="fcfs", async_scheduling=False)
        self.cache_config = NS(block_size=16, enable_prefix_caching=True, num_gpu_blocks=100)

    def add_request(self, request):
        self.requests[request.request_id] = request
        self.order.append(request.request_id)

    def schedule(self):
        return NS(total_num_scheduled_tokens=0)

    def update_from_output(self, so, mro):
        return {}

    def finish_requests(self, request_ids, finished_status):
        ids = [request_ids] if isinstance(request_ids, str) else list(request_ids or ())
        self.finished += ids
        return [self.requests.pop(r) for r in ids if r in self.requests]


def eid(run: str, n: int) -> str:
    return f"cmpl-{run}-{n:05d}-0-0123abcd"


def test_release_key_reads_the_client_number_inside_the_engine_id():
    assert P.release_key(eid("saturated2", 17)) == ("saturated2", 17)
    assert P.release_key("warm-00003") == ("warm", 3)
    assert P.release_key("cmpl-noid-0-0123abcd") is None


def test_an_edges_period_counts_a_loads_passes_and_users_as_one_load():
    """vLLM's client names each pass and each session user in a request's id: the edges' count of a load's serving runs
    on through them, and restarts only at another load (else no edge falls while users take turns)."""
    keys = [P.release_key(eid(t, 0)) for t in ("agentic@4-r1-u1", "agentic@4-r2-u3", "chat@8-r1", "saturated2")]
    assert [P.edge_load(k) for k in keys] == ["agentic@4", "agentic@4", "chat@8", "saturated2"]
    assert P.edge_load(P.release_key("warm-00003")) == "warm" and P.edge_load(None) is None


def stops(request: Request) -> str | None:
    """Why vLLM's scheduler stops a request at its last output id (its ``check_stop``): the parameters'
    end-of-sequence id, one of their stop ids, or the request's length."""
    params, out = request.sampling_params, request.output_token_ids
    if out[-1] == params.eos_token_id:
        return "eos"
    if out[-1] in (params.stop_token_ids or ()):
        return "stop"
    return "length" if len(out) >= params.max_tokens else None


class Params(NS):
    """vLLM's sampling parameters as far as its stop rule reads them: the end-of-sequence id is a property of a
    private field."""

    @property
    def eos_token_id(self):
        return self._eos_token_id


def test_to_length_holds_a_request_sent_without_ignore_eos_to_its_max_tokens_as_one_sent_with_it(tmp_path):
    """A request as vLLM's front end makes one sent without ``ignore_eos`` (the tokenizer's end-of-sequence id, and
    the generation config's as stop ids) stops at either; under ``to_length`` the scheduler gets it with the
    parameters of the same request sent with ``ignore_eos``, and it stops at its length alone. A request with no
    sampling parameters passes untouched, and an arm without the change leaves every request as it came."""
    def request(ignore_eos: bool) -> Request:
        r = Request("r", [1, 2])
        r.sampling_params = Params(temperature=0.0, max_tokens=4, ignore_eos=ignore_eos, _eos_token_id=None if ignore_eos
                                   else 7, stop_token_ids=[] if ignore_eos else [8, 9], _all_stop_token_ids={7, 8, 9})
        return r

    def run(r: Request, ids: list[int]) -> tuple[int, str]:
        for n in range(1, len(ids) + 1):
            r.output_token_ids = ids[:n]
            if why := stops(r):
                return n, why
        raise AssertionError("never stopped")

    ids = [5, 7, 8, 9, 6]
    assert run(request(False), ids) == (2, "eos") and run(request(False), [5, 8, 7]) == (2, "stop")
    assert run(request(True), ids) == (4, "length")
    sched = Scheduler()
    (hooks,) = P.install(sched, {"out": str(tmp_path), "to_length": True})
    came, pooled = request(False), Request("p", [3])
    pooled.sampling_params = None
    sched.add_request(came)
    sched.add_request(pooled)
    assert sched.order == ["r", "p"] and run(came, ids) == (4, "length") and pooled.sampling_params is None
    assert vars(came.sampling_params) == vars(request(True).sampling_params)
    hooks.uninstall()
    plain, same = Scheduler(), request(False)
    (hooks,) = P.install(plain, {"out": str(tmp_path)})
    plain.add_request(same)
    assert run(same, ids) == (2, "eos")
    hooks.uninstall()


def test_idle_reset_empties_the_prefix_cache_for_a_request_that_finds_the_scheduler_long_empty(tmp_path):
    """A pass's first request, which arrives after the scheduler has held nothing for the idle time (or ever), finds
    the prefix cache reset; a request that arrives while another is in the scheduler, or sooner after the last step
    than the idle time, does not, so nothing inside a pass resets it. Each reset is recorded with its idle time and
    the scheduler's answer."""
    class Cached(Scheduler):
        resets = 0

        def has_requests(self):
            return bool(self.requests)

        def reset_prefix_cache(self):
            self.resets += 1
            return True

    sched, now, lines = Cached(), [100.0], []
    idle = P.IdleReset(sched, lines.append, idle_s=5.0, clock=lambda: now[0], now=lambda: 1000.0 + now[0])

    def add(rid: str, at: float) -> int:
        now[0] = at
        idle.arrive()
        sched.add_request(Request(rid, [1]))
        return sched.resets

    def finish(rid: str, at: float) -> None:
        now[0] = at
        sched.finish_requests(rid, "done")
        idle.step()

    assert add("a", 100.0) == 1                       # the first request ever
    assert add("b", 130.0) == 1                       # another is in the scheduler
    finish("a", 131.0)
    finish("b", 140.0)
    assert add("c", 144.9) == 1                       # empty, but for less than the idle time
    finish("c", 150.0)
    assert add("d", 155.0) == 2                       # the next pass's first
    assert lines == [{"t": 1100.0, "idle_s": None, "reset": True}, {"t": 1155.0, "idle_s": 5.0, "reset": True}]
    wired = Cached()
    done = P.install(wired, {"out": str(tmp_path), "idle_reset": True})
    wired.add_request(Request("x", [1]))
    wired.add_request(Request("y", [2]))
    wired.update_from_output(None, None)
    (resets,) = tmp_path.glob("prefix_resets.*.jsonl")
    assert wired.resets == 1 and wired.order == ["x", "y"] and len(resets.read_text().splitlines()) == 1
    assert isinstance(done[0], P.IdleReset) and done[0].busy_at is not None
    done[-1].uninstall()


class Rows:
    def __init__(self, n: int, k: int):
        self.shape = (n, k)

    def __getitem__(self, s: slice) -> "Rows":
        return Rows(len(range(*s.indices(self.shape[0]))), self.shape[1])


def test_served_ids_keeps_each_finished_requests_prompt_ids_and_served_ids(tmp_path, monkeypatch):
    class Serving(Scheduler):
        def update_from_output(self, so, mro):
            return {0: NS(outputs=mro)}

    got: list = []
    monkeypatch.setattr(P, "_lines_behind", lambda path: (got.append(path.name), got.append)[1])
    sched = Serving()
    done = P.install(sched, {"out": str(tmp_path), "private": str(tmp_path / "p"), "ids": True})
    assert got == [f"ids.{P.os.getpid()}.jsonl"] and not list(tmp_path.iterdir())
    a, b, c = eid("agentic@2-r1-u0", 0), eid("agentic@2-r1-u1", 0), eid("agentic@2-r1-u1", 1)
    for rid, prompt in ((a, [5, 6, 7]), (b, [8]), (c, [9, 9])):
        sched.add_request(Request(rid, prompt))
    out = lambda rid, ids, reason=None: NS(request_id=rid, new_token_ids=ids, finish_reason=reason)   # noqa: E731
    sched.update_from_output(None, [out(a, [1, 2]), out(b, [3])])                # a step's tokens, drafts kept among them
    sched.update_from_output(None, [out(b, [], 1), out(a, [4]), out("other", [0], 1)])
    assert got[1:] == [{"id": b, "prompt_ids": [8], "output_ids": [3]}]
    assert sched.finish_requests([c], "aborted") and c not in done[0].open       # an aborted request leaves no line
    sched.update_from_output(None, [out(a, [5, 6], 0)])
    assert got[2:] == [{"id": a, "prompt_ids": [5, 6, 7], "output_ids": [1, 2, 4, 5, 6]}] and not done[0].open
    assert list(got[2]) == ["id", "prompt_ids", "output_ids"]                    # a line opens with its request's id
    done[-1].uninstall()
    sched.add_request(Request(eid("agentic@2-r2-u0", 0), [1]))
    assert not done[0].open


class Stepping(Scheduler):
    """Each step schedules one token of every request it holds, and its output is the step's ``mro``."""

    def schedule(self):
        return NS(total_num_scheduled_tokens=len(self.requests), num_scheduled_tokens=dict.fromkeys(self.requests, 1),
                  scheduled_new_reqs=[], scheduled_cached_reqs=None, preempted_req_ids=())

    def update_from_output(self, so, mro):
        return {0: NS(outputs=mro)}


def test_record_modes_switch_the_record_between_passes_and_tally_each_mode_left(tmp_path, monkeypatch):
    """`RecordModes`: under ``full`` the trace keeps its records and writes them, under ``off`` the trace and the served
    ids record nothing, and under ``lean`` (the server's trace) the trace writes them and keeps none. A change tells the
    sink the mode left, with its steps and the engine thread's seconds in the record."""
    ids_lines: list = []
    monkeypatch.setattr(P, "_lines_behind", lambda path: ids_lines.append)
    sched = Stepping()
    trace, ids, hooks = P.install(sched, {"out": str(tmp_path), "private": str(tmp_path / "p"), "record": True, "ids": True})
    assert not trace.keep
    mode, left, now = tmp_path / "record_mode", [], [0.0]
    mode.write_text("full")

    def tick() -> float:
        now[0] += 1.0
        return now[0]
    modes = P.RecordModes(mode, left.append, clock=tick, poll=False)
    modes.trace(trace)
    modes.ids(ids, tmp_path / "ids.jsonl")
    out = lambda rid, done=None: NS(request_id=rid, new_token_ids=[1], finish_reason=done, stop_reason=None)   # noqa: E731

    def serve(rid: str) -> None:
        sched.add_request(Request(rid, [5, 6]))
        for done in (None, 1):
            sched.update_from_output(sched.schedule(), [out(rid, done)])
            sched.finish_requests([rid], "done") if done else None

    serve("a")
    mode.write_text("off")
    modes.check()
    serve("b")
    mode.write_text("lean")
    modes.check()
    serve("c")
    trace.drain()
    steps = [json.loads(x) for x in trace.path.read_text().splitlines() if '"step"' in x]
    assert [s["rows"][0][0] for s in steps if s["kind"] == "step"] == ["a", "a", "c", "c"]
    assert [(r["kind"], r.get("request") or r["rows"][0][0]) for r in trace.records] == [
        ("arrive", "a"), ("step", "a"), ("step", "a"), ("finish", "a")]
    assert [x["id"] for x in ids_lines] == ["a", "c"]
    assert [(x["mode"], x["next"], x["steps"]) for x in left] == [("full", "off", 2), ("off", "lean", 0)]
    assert (left[0]["record_s"], left[0]["emit_s"]) == (6.0, 4.0)   # a step record's seconds hold its emit's clock reads
    assert left[0]["ids_s"] > 0 and left[1]["record_s"] == left[1]["ids_s"] == 0
    hooks.uninstall()
    trace.uninstall()


class RankExecutor:
    """A stand-in tensor-parallel executor: three ranks answering `boundary.rank_pool`, `boundary.rank_salted` and
    `boundary.rank_take`, rank 2's root different."""

    def __init__(self):
        self.calls: list = []

    def collective_rpc(self, fn, args=()):
        import boundary as B

        self.calls.append((fn.__name__, args))
        if fn is B.rank_pool:
            return [{"rank": r, "bytes": 10, "salt_rows": {"kv.0": 2}} for r in (1, 0)]
        if fn is B.rank_salted:
            return [{"rank": r, "build_s": 0.5 + r} for r in (1, 0)]
        return [{"rank": r, "root": "aa" if r < 2 else "bb", "hash_kernel_ms": 4.0 + r, "copy_ms": 9.0 if r == 0 else None,
                 "copied_bytes": 10 if r == 0 else 0, "kv_s": 0.5, "runner_s": 0.1 * r} for r in (2, 0, 1)]


def test_a_tensor_parallel_engine_takes_an_edge_each_period_of_each_loads_serving(tmp_path, monkeypatch):
    import boundary as B

    sched = Scheduler()
    sched._verity_servetax = P.install(sched, {"out": str(tmp_path), "private": str(tmp_path / "p"), "record": True})
    sched.running, sched.waiting = [], []
    sched.kv_cache_manager = NS(block_pool=NS(blocks=[0] * 4))
    recs: list = []
    monkeypatch.setattr(P, "_lines_behind", lambda path: recs.append)
    monkeypatch.setattr(B, "capture", lambda core, runner=True: {"requests": b""})
    core = NS(scheduler=sched, model_executor=RankExecutor(), batch_queue=[])
    now, steps = [0.0], []
    edges = P.edges_of(core, {"out": str(tmp_path), "private": str(tmp_path / "p"), "every_s": 30.0, "kv_copy": "first"},
                       lambda: now[0])

    def step(t: float) -> None:
        now[0] = t
        edges.step(lambda c: steps.append(t))

    step(5.0)
    sched.add_request(Request(eid("light1", 0), [1]))
    step(34.0)
    step(35.0)
    now[0] = 40.0
    sched.add_request(Request(eid("medium1", 0), [1]))
    step(69.0)
    step(70.0)
    assert [(r["edge"], r["load"], r["drain_s"]) for r in recs if "edge" in r] == [(0, "light1", 0.0), (1, "medium1", 0.0)]
    assert steps == [5.0, 34.0, 35.0, 69.0, 70.0]


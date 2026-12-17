"""`engine.step_trace` on a stand-in scheduler (`fake_scheduler`): what it records of each step, and that it leaves the scheduler as
it found it."""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from tests.engine.fake_scheduler import FakeRequest, FakeScheduler, drive
from verity_vllm.compiler import replay_step as RS
from verity_vllm.engine import step_trace as ST
from verity_vllm.records import schema_ids as IDS


def _req(rid: str, prompt: int, outputs: list[int], max_tokens: int, **kw) -> FakeRequest:
    return FakeRequest(rid, list(range(10, 10 + prompt)), outputs, max_tokens,
                       sampling_params=SimpleNamespace(temperature=0.0, max_tokens=max_tokens, ignore_eos=False, seed=None), **kw)


class _Held:
    """A trace file whose writes wait for ``gate`` (then raise ``fail``, if given), refused on the thread that made it: the
    engine's, which must never write."""

    def __init__(self, fh, gate: threading.Event, fail: OSError | None = None) -> None:
        self.fh, self.gate, self.fail, self.engine = fh, gate, fail, threading.current_thread()

    def _wait(self) -> None:
        assert threading.current_thread() is not self.engine, "the engine thread wrote the step trace's file"
        self.gate.wait()
        if self.fail is not None:
            raise self.fail

    def write(self, s: str) -> int:
        self._wait()
        return self.fh.write(s)

    def flush(self) -> None:
        self._wait()
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


class _HeldPath:
    def __init__(self, path, gate: threading.Event, fail: OSError | None = None) -> None:
        self.path, self.parent, self.gate, self.fail = path, path.parent, gate, fail

    def open(self, mode: str) -> _Held:
        return _Held(self.path.open(mode), self.gate, self.fail)


def _served(path, **kw) -> tuple[FakeScheduler, ST.StepTrace]:
    held = isinstance(path, _HeldPath)
    values = kw.pop("values", None)
    trace = ST.StepTrace(path.path if held else path, values=values.path if isinstance(values, _HeldPath) else values, **kw)
    if held:
        trace.path = path
    if isinstance(values, _HeldPath):
        trace.values = values
    sched = FakeScheduler(budget=8, max_seqs=4)
    return sched, trace.install(sched)


def _plan() -> dict[int, list[FakeRequest]]:
    return {0: [_req("a", 3, [5, 6, 2], 8)], 2: [_req("b", 12, [7, 7, 7], 3)]}


def test_with_a_writer_thread_the_engine_never_writes_the_file_and_it_holds_the_same_bytes(tmp_path):
    """serve-openai's trace (`serve_loop.advice_trace`): while a seal writes its store, an append to the serve dir's disk can
    wait hundreds of ms, and the engine thread made it every step."""
    sched, plain = _served(tmp_path / "plain.jsonl")
    drive(sched, _plan())
    plain.window(0, "close")
    plain.uninstall()
    gate = threading.Event()
    sched, trace = _served(_HeldPath(tmp_path / "written.jsonl", gate), writer=True)
    drive(sched, _plan())                       # the writer is held at the header's write: every record still returns
    trace.window(0, "close")
    assert (tmp_path / "written.jsonl").read_bytes() == b"" and trace.records == plain.records
    gate.set()
    trace.drain()
    assert (tmp_path / "written.jsonl").read_bytes() == (tmp_path / "plain.jsonl").read_bytes()
    trace.uninstall()
    assert ST.steps(ST.load(tmp_path / "written.jsonl")) == ST.steps(plain.records)


def test_a_trace_that_keeps_nothing_writes_the_same_bytes(tmp_path):
    """A server's trace (``keep=False``): its garbage collector would otherwise walk every record of the server's life."""
    sched, kept = _served(tmp_path / "kept.jsonl", writer=True)
    drive(sched, _plan())
    kept.uninstall()
    sched, lean = _served(tmp_path / "lean.jsonl", writer=True, keep=False)
    drive(sched, _plan())
    lean.uninstall()
    assert kept.records and lean.records == []
    assert (tmp_path / "lean.jsonl").read_bytes() == (tmp_path / "kept.jsonl").read_bytes()


def _scribble(so, mro, outs) -> None:
    """What vLLM may do to what a step's update was handed once the update has returned: reuse and refill every list and
    dict of it."""
    so.num_scheduled_tokens.clear()
    so.scheduled_new_reqs.clear()
    so.scheduled_cached_reqs.req_ids.clear()
    so.scheduled_cached_reqs.num_computed_tokens.clear()
    getattr(so.scheduled_cached_reqs, "resumed_req_ids", set()).clear()
    so.preempted_req_ids.clear()
    mro.req_ids.reverse()
    for tokens in mro.sampled_token_ids:
        tokens.append(99)
    for o in outs[0].outputs:
        o.new_token_ids.append(99)
        o.request_id = "z"
    outs[0].outputs.clear()


def _scribbled(sched: FakeScheduler) -> None:
    for r in (_req("a", 9, [5, 6, 7, 8], 4), _req("b", 4, [5, 6, 7, 2], 4)):
        sched.add_request(r)
    while sched.has_requests():
        if sched.step == 1:
            sched.add_request(_req("c", 9, [5] * 9, 9))
        so = sched.schedule()
        mro = sched.execute(so)
        _scribble(so, mro, sched.update_from_output(so, mro))


def test_a_step_record_holds_what_the_engine_handed_it_at_the_call_though_the_engine_changes_it_after(tmp_path):
    """A server's trace (a writer, ``keep=False``) makes a step's record on its writer thread, after the update has returned;
    what it reads of the scheduler output, the runner output and the outputs is copied at the call. The writer here encodes
    every step after the engine has scribbled over it, and the file holds what a trace that made each record at the call
    wrote."""
    ticks = iter(range(1000))
    plain = ST.StepTrace(tmp_path / "plain.jsonl", ids=True, clock=lambda: 1.5 + next(ticks)).install(
        sched := FakeScheduler(budget=16, max_seqs=4, preempt_at={2: "a"}, prefix_block=4))
    _scribbled(sched)
    plain.uninstall()
    gate, ticks = threading.Event(), iter(range(1000))
    sched = FakeScheduler(budget=16, max_seqs=4, preempt_at={2: "a"}, prefix_block=4)
    trace = ST.StepTrace(tmp_path / "held.jsonl", ids=True, writer=True, keep=False, clock=lambda: 1.5 + next(ticks))
    trace.path = _HeldPath(tmp_path / "held.jsonl", gate)
    trace.install(sched)
    _scribbled(sched)
    gate.set()
    trace.drain()
    trace.uninstall()
    steps = ST.steps(plain.records)
    assert any(s["resumed"] for s in steps) and any(s["cache_hit"] for s in steps) and any(s["preempted"] for s in steps)
    assert (tmp_path / "held.jsonl").read_bytes() == (tmp_path / "plain.jsonl").read_bytes()


def test_a_request_two_outputs_name_is_recorded_as_a_trace_that_makes_its_record_at_the_call_records_it():
    """Each output's emitted count and ids, the last output's for a request two name, at the first one's place."""
    so = SimpleNamespace(num_scheduled_tokens={"a": 2, "b": 2}, total_num_scheduled_tokens=4,
                         scheduled_cached_reqs=SimpleNamespace(req_ids=["a", "b"], num_computed_tokens=[4, 6]))
    mro = SimpleNamespace(req_ids=["a", "b"], sampled_token_ids=[[1, 2], [3]])

    def out(rid: str, ids: list[int]) -> SimpleNamespace:
        return SimpleNamespace(request_id=rid, new_token_ids=ids, finish_reason=None, stop_reason=None)

    outs = {0: SimpleNamespace(outputs=[out("a", [1]), out("b", [3])]), 1: SimpleNamespace(outputs=[out("a", [1, 2])])}
    made = ST.StepTrace(None, ids=True)
    made._record_step(0, so, mro, outs, [2, 1])
    assert made.records[-1]["emitted"] == {"a": 2, "b": 1} and made.records[-1]["tokens"] == {"a": [1, 2], "b": [3]}
    assert "kept" not in made.records[-1]


def test_a_step_record_the_writer_cannot_encode_is_raised_on_the_engine_thread_at_its_next_record(tmp_path):
    """As a failed write is: the writer goes on setting each drain's event, so a drain still returns."""
    sched, trace = _served(tmp_path / "t.jsonl", writer=True, keep=False, ids=True)
    so = SimpleNamespace(num_scheduled_tokens={"a": 1}, total_num_scheduled_tokens=1)
    outs = {0: SimpleNamespace(outputs=[SimpleNamespace(request_id="a", new_token_ids=[None], finish_reason=None, stop_reason=None)])}
    trace._record_step(0, so, SimpleNamespace(req_ids=["a"]), outs, [1])
    trace.drain()
    with pytest.raises(TypeError):
        trace.window(0, "open")
    trace.uninstall()


def test_a_failed_trace_write_is_raised_on_the_engine_thread_at_its_next_record(tmp_path):
    gate = threading.Event()
    gate.set()
    _, trace = _served(_HeldPath(tmp_path / "t.jsonl", gate, fail=OSError(28, "No space left on device")), writer=True)
    trace.drain()                               # the header's write failed: the writer still drains
    with pytest.raises(OSError, match="No space left on device"):
        trace.window(0, "open")
    trace.uninstall()


def test_a_chunked_prefill_beside_decodes_is_recorded_row_by_row_in_the_runners_order(tmp_path):
    sched = FakeScheduler(budget=8, max_seqs=4)
    trace = ST.StepTrace(tmp_path / "step_trace.jsonl").install(sched)
    drive(sched, {0: [_req("a", 3, [5, 6, 2], 8)], 2: [_req("b", 12, [7, 7, 7], 3)]})
    trace.uninstall()
    recs = ST.load(tmp_path / "step_trace.jsonl")
    assert recs[0]["config"]["max_num_batched_tokens"] == 8 and recs[0]["config"]["scheduler"] == "FakeScheduler"
    steps = ST.steps(recs)
    assert [s["rows"] for s in steps[:5]] == [
        [["a", 0, 3]],                          # a's prompt
        [["a", 3, 1]],                          # a decodes
        [["a", 4, 1], ["b", 0, 7]],             # b arrived during a's decode: its prompt is chunked by the budget left
        [["b", 7, 5]],                          # a sampled its EOS at step 2; b's last chunk
        [["b", 12, 1]],
    ]
    assert all(s["order"] == "runner" for s in steps)
    assert steps[2]["new"] == ["b"] and steps[2]["finished"] == {"a": {"reason": "stop", "stop_reason": None}}
    assert steps[-1]["finished"] == {"b": {"reason": "length", "stop_reason": None}}
    arrive = {r["request"]: r for r in recs if r["kind"] == "arrive"}
    assert (arrive["a"]["before_step"], arrive["b"]["before_step"], arrive["b"]["prompt_len"]) == (0, 2, 12)
    assert arrive["b"]["sampling"] == {"temperature": 0.0, "max_tokens": 3, "ignore_eos": False, "seed": None}
    assert sum(sum(s["emitted"].values()) for s in steps) == 3 + 3


@pytest.mark.parametrize("resend_resumed", [False, True])
def test_a_preemption_and_its_resume_are_recorded(tmp_path, resend_resumed):
    """The same record from a scheduler that names a resumed request among its cached requests (the pin) and from one
    that sends it again among the new ones and names none as resumed (vLLM 0.34): there it is no second first schedule."""
    sched = FakeScheduler(budget=16, max_seqs=4, preempt_at={1: "a"}, resend_resumed=resend_resumed)
    trace = ST.StepTrace().install(sched)
    drive(sched, {0: [_req("a", 4, [5, 6, 7, 8], 4), _req("b", 4, [5, 6, 2], 4)]})
    steps = ST.steps(trace.records)
    assert steps[0]["new"] == ["a", "b"] and steps[0]["resumed"] == []
    assert steps[1]["preempted"] == ["a"] and steps[1]["rows"] == [["b", 4, 1]]
    assert steps[2]["resumed"] == ["a"] and steps[2]["rows"] == [["b", 5, 1], ["a", 0, 5]]
    assert [s["new"] for s in steps[1:]] == [[]] * (len(steps) - 1) and [s["resumed"] for s in steps[3:]] == [[]] * (len(steps) - 3)


def test_a_resumed_request_sent_again_in_full_is_no_cache_hit_of_a_new_one_and_an_aborted_one_is_forgotten(tmp_path):
    """Under vLLM 0.34's scheduler: a resumed request that starts from cached blocks is recorded by its row's start, as the
    pin's is, and never under ``cache_hit``, which is a new request's; and a preempted request that is aborted before it
    runs again does not make a later request of its id a resume."""
    sched = FakeScheduler(budget=16, max_seqs=4, preempt_at={2: "a"}, prefix_block=4, resend_resumed=True)
    trace = ST.StepTrace().install(sched)
    drive(sched, {0: [_req("a", 9, [5, 6, 7, 8], 4), _req("b", 4, [5, 6, 7, 2], 4)]})
    steps = ST.steps(trace.records)
    back = next(s for s in steps if s["resumed"])
    assert back["resumed"] == ["a"] and back["new"] == [] and back["cache_hit"] == {}
    assert [row for row in back["rows"] if row[0] == "a"][0][1] > 0, "the resumed request starts from its cached blocks"

    assert ST.step_geometry(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="x", num_computed_tokens=8)]),
                            preempted={"x"}) == ({"x": 8}, [], ["x"], {})
    sched = FakeScheduler(budget=16, max_seqs=4, preempt_at={1: "a"}, resend_resumed=True)
    trace = ST.StepTrace().install(sched)
    sched.add_request(_req("a", 4, [5, 6, 7, 8], 4))
    sched.add_request(_req("b", 4, [5, 6, 2], 4))
    for _ in range(2):
        so = sched.schedule()
        sched.update_from_output(so, sched.execute(so))
    assert ST.steps(trace.records)[1]["preempted"] == ["a"] and trace._preempted == {"a"}
    sched.finish_requests("a", "aborted")
    assert trace._preempted == set()


def test_a_trace_placed_where_another_engines_was_numbers_its_steps_from_there():
    """An engine started from another's state: its trace numbers the next step as the other's would have, and names a
    request the other had preempted as resumed where its scheduler sends it again among the new ones."""
    sched = FakeScheduler(budget=16, max_seqs=4)
    trace = ST.StepTrace().install(sched)
    trace.place(40, 2, preempted={"a"})
    assert (trace.scheduled, trace.empty, trace._preempted) == (40, 2, {"a"})
    drive(sched, {0: [_req("a", 4, [5, 6], 2)]})
    assert [r["step"] for r in trace.records if r["kind"] == "step"] == [40, 41] and trace.scheduled == 42
    assert ST.step_geometry(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="a", num_computed_tokens=0)]),
                            preempted={"a"})[2] == ["a"]


def test_an_abort_from_outside_the_scheduler_is_recorded_as_a_finish(tmp_path):
    sched = FakeScheduler(budget=16)
    trace = ST.StepTrace().install(sched)
    drive(sched, {0: [_req("a", 4, [5] * 9, 9)]}, abort_at={3: "a"})
    fin = [r for r in trace.records if r["kind"] == "finish"]
    assert fin == [{"kind": "finish", "request": "a", "after_step": 2, "reason": "abort", "stop_reason": None, "outside": True}]


def _three(a: str, b: str, c: str, **kw) -> list[dict]:
    """The records of one plan of three requests: ``c`` starts from ``a``'s cached blocks, ``a`` is preempted and resumed, ``b`` and
    ``a`` finish in a step, and ``c`` is aborted from outside the scheduler."""
    sched = FakeScheduler(budget=16, max_seqs=4, preempt_at={2: a}, prefix_block=4)
    trace = ST.StepTrace(**kw).install(sched)
    drive(sched, {0: [_req(a, 9, [5, 6, 7, 8], 4), _req(b, 4, [5, 6, 7, 2], 4)], 1: [_req(c, 9, [5] * 9, 9)]}, abort_at={5: c})
    return trace.records


def test_every_request_a_record_names_is_named_by_the_traces_request_id():
    """serve-openai's trace is given a ``request_id`` that takes vLLM's suffix off an id (`serve_loop.advice_trace`): its records
    are those of a scheduler whose ids carry no suffix, in every place a record names a request."""
    plain = _three("a", "b", "c")
    fields = ("rows", "new", "resumed", "cache_hit", "preempted", "emitted", "finished")
    assert {k for s in ST.steps(plain) for k in fields if s[k]} == set(fields), "the plan names a request in each field of a step"
    assert {r["kind"] for r in plain} == {"header", "arrive", "step", "finish"}
    assert _three("a-0", "b-1", "c-2", request_id=lambda rid: rid.split("-")[0]) == plain


def test_uninstall_leaves_the_scheduler_as_it_was():
    sched = FakeScheduler()
    before = {n: getattr(sched, n) for n in ("add_request", "schedule", "update_from_output", "finish_requests")}
    ST.StepTrace().install(sched).uninstall()
    assert {n: getattr(sched, n) for n in before} == before
    assert not any(n in vars(sched) for n in before)


def test_a_multiprocess_engine_core_is_refused_by_name():
    with pytest.raises(RuntimeError, match="VLLM_ENABLE_V1_MULTIPROCESSING=0"):
        ST.StepTrace().install(SimpleNamespace(llm_engine=SimpleNamespace(engine_core=SimpleNamespace())))


def test_a_trace_without_its_header_is_refused(tmp_path):
    (tmp_path / "t.jsonl").write_text('{"kind": "step", "step": 0}\n')
    with pytest.raises(ValueError, match="not a verity-vllm/step-trace/v1 step trace"):
        ST.load(tmp_path / "t.jsonl")


def test_max_model_len_is_the_schedulers_where_its_scheduler_config_no_longer_holds_it():
    """vLLM 0.11 moved ``max_model_len`` off the scheduler config; the served workloads' statics read it."""
    sched = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=4),
                            cache_config=SimpleNamespace(block_size=16, num_gpu_blocks=100), max_model_len=512)
    assert ST.scheduler_config(sched)["max_model_len"] == 512
    sched.scheduler_config.max_model_len = 256
    assert ST.scheduler_config(sched)["max_model_len"] == 256
    del sched.max_model_len
    sched.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=1024))
    del sched.scheduler_config.max_model_len
    assert ST.scheduler_config(sched)["max_model_len"] == 1024


def test_an_arrival_after_an_empty_schedule_says_how_many():
    """A replay puts such a request back after an empty schedule or into an idle engine, so the step in flight has finished its
    requests and cached their blocks first; an arrival right after a step, or before any, says nothing more than its step."""
    class Sched:
        def __init__(self):
            self.requests, self.tokens = {}, 0

        def add_request(self, request):
            self.requests[request.request_id] = request

        def schedule(self):
            return SimpleNamespace(total_num_scheduled_tokens=self.tokens)

        def update_from_output(self, so, mro):
            return {}

        def finish_requests(self, request_ids, finished_status):
            return []

    sched = Sched()
    trace = ST.StepTrace().install(sched)

    def arrive(rid: str, schedules: tuple[int, ...] = ()) -> None:
        for sched.tokens in schedules:
            sched.schedule()
        sched.add_request(SimpleNamespace(request_id=rid, prompt_token_ids=[1, 2], sampling_params=None))

    arrive("a")
    arrive("b", (3, 0, 0))                      # a step, then two schedules that held every request back
    arrive("c", (2,))
    sched.requests.clear()
    arrive("d", (0,))                           # the engine drained: the schedule that held its last request back still counts
    assert [(r["request"], r["before_step"], r.get("after_empty")) for r in trace.records if r["kind"] == "arrive"] == [
        ("a", 0, None), ("b", 1, 2), ("c", 2, None), ("d", 2, 1)]


def test_a_request_added_again_under_an_id_the_scheduler_holds_is_one_arrival():
    sched = FakeScheduler()
    trace = ST.StepTrace().install(sched)
    sched.add_request(_req("a", 3, [5, 2], 4))
    sched.add_request(_req("a", 3, [5, 2], 4))                  # held: no second record
    sched.add_request(_req("b", 2, [2], 1))
    del sched.requests["a"]
    sched.add_request(_req("a", 3, [5, 2], 4))                  # no longer held: it arrives again
    assert [r["request"] for r in trace.records if r["kind"] == "arrive"] == ["a", "b", "a"]
    trace.uninstall()


def test_the_header_says_where_the_launch_left_the_context_limit_to_vllm():
    """vLLM keeps the launch's -1 beside the limit it fitted to the KV pool (its model config's ``original_max_model_len``).
    A replay's engine is then launched at -1 on the header's block count, so its model is built at the length the served one
    was; a launch that stated a length, and a vLLM without the entry, write a header as before."""
    sched = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=4),
                            cache_config=SimpleNamespace(block_size=16, num_gpu_blocks=64, cache_dtype="auto"), max_model_len=1008,
                            vllm_config=SimpleNamespace(speculative_config=None, model_config=SimpleNamespace(
                                max_model_len=1008, original_max_model_len=-1)))
    stated = {"scheduler": "SimpleNamespace", "max_num_batched_tokens": 2048, "max_num_seqs": 4, "block_size": 16,
              "num_gpu_blocks": 64, "max_model_len": 1008}
    assert ST.scheduler_config(sched) == {**stated, "max_model_len_auto": True}
    for launch in (None, 1008, 1048576):
        sched.vllm_config.model_config.original_max_model_len = launch
        assert ST.scheduler_config(sched) == stated
    del sched.vllm_config.model_config.original_max_model_len
    assert ST.scheduler_config(sched) == stated


class _Every(SimpleNamespace):
    """A stand-in that has every attribute: the ones it is given, and 1 for any other name."""

    def __getattr__(self, name):
        return 1


def test_every_key_the_header_can_hold_is_on_one_of_the_replay_steps_lists():
    """The replay step's binding refuses an engine key it does not know (`replay_step.statics`), and a committing serve
    hands it this header's config at start. So a key the recorder starts to write has to be placed on one of the
    binding's four lists in the same change, or that serve stops at start. The stand-in has every attribute, so a name
    the recorder starts to pick is in its dict; a key written on a condition needs the condition met here."""
    sched = _Every(scheduler_config=_Every(), cache_config=_Every(cache_dtype="fp8"), vllm_config=_Every(
        model_config=_Every(original_max_model_len=-1), speculative_config=_Every()))
    widest = ST.scheduler_config(sched)
    assert {"scheduler", "max_model_len", "max_model_len_auto", "kv_cache_dtype", "speculative", "policy"} <= set(widest)
    assert set(widest["speculative"]) == set(ST.SPECULATIVE)
    placed = {*RS.ENGINE_READ, *RS.ENGINE_DRAFT, *RS.ENGINE_HELD, *RS.ENGINE_INERT}
    assert sorted(set(widest) - placed) == [], (
        "step_trace.scheduler_config writes a key replay_step.statics refuses. Put it on one of replay_step's lists: "
        "ENGINE_READ with a static if a scheduler step depends on it, ENGINE_INERT with why if none does")


def test_the_header_holds_the_cache_format_and_speculative_settings_an_engine_was_built_with():
    """A replay's engine takes them as its ``kv_cache_dtype`` and ``speculative_config``; an engine with vLLM's default cache
    format and no draft writes neither entry, so its header is what it was."""
    sched = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=4),
                            cache_config=SimpleNamespace(block_size=16, num_gpu_blocks=100, cache_dtype="auto"),
                            max_model_len=512, vllm_config=SimpleNamespace(speculative_config=None))
    assert ST.scheduler_config(sched) == {"scheduler": "SimpleNamespace", "max_num_batched_tokens": 2048, "max_num_seqs": 4,
                                          "block_size": 16, "num_gpu_blocks": 100, "max_model_len": 512}
    sched.cache_config.cache_dtype = "fp8_ds_mla"
    assert ST.scheduler_config(sched)["kv_cache_dtype"] == "fp8_ds_mla"
    sched.vllm_config.speculative_config = SimpleNamespace(
        method="mtp", num_speculative_tokens=3, model="/a/checkpoint", draft_sample_method="greedy",
        rejection_sample_method="synthetic", synthetic_acceptance_rates=[0.8, 0.6, 0.4], synthetic_acceptance_length=None,
        index_share_for_mtp_iteration=None, num_speculative_tokens_per_batch_size=[(1, 8, 3)], disable_eagle_block_drop=False,
        draft_model_config=object())
    assert ST.scheduler_config(sched)["speculative"] == {
        "method": "mtp", "num_speculative_tokens": 3, "num_speculative_tokens_per_batch_size": [[1, 8, 3]],
        "draft_sample_method": "greedy", "rejection_sample_method": "synthetic", "synthetic_acceptance_rates": [0.8, 0.6, 0.4],
        "disable_eagle_block_drop": False}


def test_a_trace_with_ids_holds_each_prompt_and_each_steps_tokens_and_one_without_holds_neither(tmp_path):
    sched, plain = _served(tmp_path / "plain.jsonl")
    drive(sched, _plan())
    plain.uninstall()
    sched, trace = _served(tmp_path / "ids.jsonl", ids=True)
    drive(sched, _plan())
    trace.uninstall()
    recs = ST.load(tmp_path / "ids.jsonl")
    assert {r["request"]: r["prompt"] for r in recs if r["kind"] == "arrive"} == {
        "a": list(range(10, 13)), "b": list(range(10, 22))}
    emitted: dict[str, list[int]] = {}
    for r in recs:
        if r["kind"] == "step":
            assert {rid: len(t) for rid, t in r["tokens"].items()} == r["emitted"]
            for rid, t in r["tokens"].items():
                emitted.setdefault(rid, []).extend(t)
    assert emitted == {"a": [5, 6, 2], "b": [7, 7, 7]}
    stripped = [{k: v for k, v in r.items() if k not in ("prompt", "tokens")} for r in recs]
    assert stripped == plain.records and not any("prompt" in r or "tokens" in r for r in plain.records)


def _sampled_plan() -> dict[int, list[FakeRequest]]:
    seeded = FakeRequest("c", list(range(30, 35)), [8, 9, 9, 9], 4,
                         sampling_params=SimpleNamespace(temperature=0.7, top_p=0.9, seed=3, max_tokens=4), stop_reason=9)
    return {**_plan(), 1: [seeded]}


VALUE_FIELDS = ("prompt", "tokens", "sampling", "eos_token_id", "stop_reason")


def _fields(rec) -> set[str]:
    out = set(rec)
    for v in rec.values():
        if isinstance(v, dict):
            for x in v.values():
                if isinstance(x, dict):
                    out |= set(x)
    return out


def test_a_trace_written_as_two_files_holds_the_request_values_apart_from_the_advice_and_joins_to_the_one_file(tmp_path):
    """The epoch's advice is charged at its length and its request values enter through ports: the advice file holds no
    value (an arrival's sampling as the kinds the compiler reads), and the two files join to the trace written as one."""
    sched, one = _served(tmp_path / "one.jsonl", ids=True)
    drive(sched, _sampled_plan(), abort_at={3: "b"})
    one.uninstall()
    sched, two = _served(tmp_path / "advice.jsonl", ids=True, values=tmp_path / "values.jsonl")
    drive(sched, _sampled_plan(), abort_at={3: "b"})
    two.uninstall()
    whole, advice = ST.load(tmp_path / "one.jsonl"), ST.load(tmp_path / "advice.jsonl")
    values = [json.loads(line) for line in (tmp_path / "values.jsonl").read_text().splitlines()]
    assert {r["kind"] for r in whole} >= {"arrive", "step", "finish"} and two.records == one.records
    assert not any(_fields(r) & set(VALUE_FIELDS) for r in advice)
    assert advice[0]["advice"] == IDS.EPOCH_ADVICE_SCHEMA and values[0] == {"kind": "header", "schema": IDS.EPOCH_VALUES_SCHEMA}
    assert {r["request"]: r["kinds"] for r in advice if r["kind"] == "arrive"} == {
        "a": ["greedy"], "b": ["greedy"], "c": ["seeded", "top_p"]}
    assert any(r["stop_reason"] == {"c": 9} for r in values if r["kind"] == "step")
    joined = list(ST.joined(advice, values))
    assert [{k: v for k, v in r.items() if k != "advice"} for r in joined] == whole
    with pytest.raises(LookupError, match="not written yet"):
        list(ST.joined(advice, values[:-1]))
    with pytest.raises(LookupError, match="they are absent"):
        list(ST.joined(advice, None))
    with pytest.raises(ValueError, match="not one trace's"):
        list(ST.joined(advice, [values[0], *values[2:]]))


def test_a_trace_written_as_two_files_by_a_writer_holds_the_same_bytes_and_the_engine_never_writes_either(tmp_path):
    sched, plain = _served(tmp_path / "plain.jsonl", ids=True, values=tmp_path / "plain-values.jsonl")
    drive(sched, _sampled_plan())
    plain.window(0, "close")
    plain.uninstall()
    gate = threading.Event()
    sched, trace = _served(_HeldPath(tmp_path / "written.jsonl", gate), writer=True, keep=False, ids=True,
                           values=_HeldPath(tmp_path / "values.jsonl", gate))
    drive(sched, _sampled_plan())
    trace.window(0, "close")
    assert (tmp_path / "written.jsonl").read_bytes() == b"" == (tmp_path / "values.jsonl").read_bytes()
    gate.set()
    trace.drain()
    trace.uninstall()
    assert (tmp_path / "written.jsonl").read_bytes() == (tmp_path / "plain.jsonl").read_bytes()
    assert (tmp_path / "values.jsonl").read_bytes() == (tmp_path / "plain-values.jsonl").read_bytes()


def test_a_record_split_and_joined_is_the_record():
    for rec in ({"kind": "arrive", "request": "a", "before_step": 3, "after_empty": 1, "prompt_len": 2, "eos_token_id": [2, 3],
                 "sampling": {"temperature": 1.0, "top_k": 5, "repetition_penalty": 1.1}, "prompt": [4, 5], "t": 1.5},
                {"kind": "step", "step": 4, "rows": [["a", 0, 2]], "emitted": {"a": 1}, "tokens": {"a": [6]},
                 "finished": {"a": {"reason": "stop", "stop_reason": "</s>"}}},
                {"kind": "finish", "request": "a", "after_step": 4, "reason": "abort", "stop_reason": None, "outside": True}):
        advice, values = ST.split(rec)
        assert ST.join(advice, values) == rec and not _fields(advice) & set(VALUE_FIELDS)
    assert ST.split({"kind": "arrive", "request": "a", "sampling": {"temperature": 1.0, "top_k": 5, "repetition_penalty": 1.1}})[
        0]["kinds"] == ["random", "top_k", "penalties"]
    for rec in ({"kind": "boundary", "boundary": 1, "before_step": 4}, {"kind": "reset", "before_step": 4}):
        assert ST.split(rec) == (rec, None)


def test_a_step_states_the_tokens_its_sample_kept_where_a_request_finishes_or_emitted_other_than_them():
    """A step that verifies drafts keeps the tokens its sample accepts.  A request that finishes inside them emits only up to
    its finish, and one that finished at the step before emits none of the rows async scheduling still ran: the record states
    what the sample kept for each and for a request that finishes on the last of them, and for no other that emitted them
    all."""
    trace = ST.StepTrace(None)
    so = SimpleNamespace(num_scheduled_tokens={"a": 6, "b": 6, "c": 6, "d": 6}, total_num_scheduled_tokens=24,
                         scheduled_cached_reqs=SimpleNamespace(req_ids=["a", "b", "c", "d"], num_computed_tokens=[40, 50, 60, 70]))
    mro = SimpleNamespace(req_ids=["a", "b", "c", "d"], sampled_token_ids=[[1, 2, 3], [4, 5, 6, 7, 8, 9], [1, 2], [7, 8]])
    outs = {0: SimpleNamespace(outputs=[
        SimpleNamespace(request_id="a", new_token_ids=[1, 2, 3], finish_reason=None, stop_reason=None),
        SimpleNamespace(request_id="b", new_token_ids=[4, 5], finish_reason=0, stop_reason=None),
        SimpleNamespace(request_id="d", new_token_ids=[7, 8], finish_reason=1, stop_reason=None)])}
    trace._record_step(0, so, mro, outs, ST.sampled_counts(mro))
    step = trace.records[-1]
    assert step["emitted"] == {"a": 3, "b": 2, "d": 2} and step["kept"] == {"b": 6, "c": 2, "d": 2}
    assert list(step["finished"]) == ["b", "d"]
    outs = {0: SimpleNamespace(outputs=[SimpleNamespace(request_id="a", new_token_ids=[1], finish_reason=None, stop_reason=None)])}
    trace._record_step(1, SimpleNamespace(num_scheduled_tokens={"a": 6}, total_num_scheduled_tokens=6),
                       SimpleNamespace(req_ids=["a"]), outs, [1])
    assert "kept" not in trace.records[-1]
    # the runner's own index of its requests is read where it gives one, and a runner that sampled nothing states nothing
    trace._record_step(2, SimpleNamespace(num_scheduled_tokens={"a": 6, "b": 6}, total_num_scheduled_tokens=12),
                       SimpleNamespace(req_ids=["a", "b"], req_id_to_index={"a": 1, "b": 0}), outs, [3, 1])
    assert trace.records[-1]["kept"] == {"b": 3}
    trace._record_step(3, SimpleNamespace(num_scheduled_tokens={"a": 6}, total_num_scheduled_tokens=6),
                       SimpleNamespace(req_ids=["a"]), {}, ST.sampled_counts(SimpleNamespace(sampled_token_ids=[])))
    assert "kept" not in trace.records[-1]


def test_a_finishing_requests_kept_tokens_are_counted_before_the_update_cuts_them_at_its_finish():
    """vLLM's update cuts a finishing request's tokens at its finish in the runner's own list, so a count taken after it is
    the tokens emitted: the trace counts before it, and states what the sample kept."""
    so = SimpleNamespace(num_scheduled_tokens={"a": 6, "b": 6}, total_num_scheduled_tokens=12,
                         scheduled_cached_reqs=SimpleNamespace(req_ids=["a", "b"], num_computed_tokens=[40, 50]))

    class Cuts(FakeScheduler):
        def schedule(self):
            return so

        def update_from_output(self, scheduler_output, mro):
            del mro.sampled_token_ids[1][2:]
            return {0: SimpleNamespace(outputs=[
                SimpleNamespace(request_id=rid, new_token_ids=tokens, finish_reason=1 if rid == "b" else None, stop_reason=None)
                for rid, tokens in zip(mro.req_ids, mro.sampled_token_ids)])}

    sched = Cuts()
    trace = ST.StepTrace(None).install(sched)
    sched.update_from_output(sched.schedule(), SimpleNamespace(req_ids=["a", "b"], sampled_token_ids=[[1, 2, 3], [4, 5, 6, 7]]))
    trace.uninstall()
    step = trace.records[-1]
    assert step["emitted"] == {"a": 3, "b": 2} and step["kept"] == {"b": 4} and list(step["finished"]) == ["b"]


def test_a_boundary_a_reset_and_the_close_are_records_at_the_step_they_fall_before_and_nothing_follows_the_close(tmp_path):
    sched, trace = _served(tmp_path / "t.jsonl", writer=True, keep=False)
    trace.boundary(0)
    sched.add_request(_req("a", 3, [5, 6, 2], 8))
    for _ in range(2):
        so = sched.schedule()
        sched.update_from_output(so, sched.execute(so))
    trace.reset()
    trace.boundary(1)
    trace.close()
    so = sched.schedule()
    sched.update_from_output(so, sched.execute(so))
    trace.boundary(2)
    trace.uninstall()
    recs = ST.load(tmp_path / "t.jsonl")
    assert [(r["kind"], r.get("boundary"), r.get("before_step")) for r in recs if r["kind"] != "step"][1:] == [
        ("boundary", 0, 0), ("arrive", None, 0), ("reset", None, 2), ("boundary", 1, 2), ("close", None, 2)]
    assert [r["step"] for r in recs if r["kind"] == "step"] == [0, 1] and recs[-1]["kind"] == "close"


def test_a_timed_trace_adds_up_the_seconds_its_arrive_and_step_records_took_and_its_close_holds_them(tmp_path):
    ticks = iter(range(100))
    sched, trace = _served(tmp_path / "t.jsonl", timer=lambda: next(ticks))
    sched.add_request(_req("a", 3, [5, 6, 2], 8))
    for _ in range(2):
        so = sched.schedule()
        sched.update_from_output(so, sched.execute(so))
    trace.close()
    trace.uninstall()
    # the arrive, and of each step the count of its sample's tokens before the update and its record after it
    assert trace.spent == 5 and ST.load(tmp_path / "t.jsonl")[-1] == {"kind": "close", "before_step": 2, "recorded_s": 5}


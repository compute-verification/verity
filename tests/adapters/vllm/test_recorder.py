"""The recorder on stand-ins for vLLM's objects: the hooks install, refuse and restore by name; a stand-in scheduler's
calls become advice records that read back, with rows in the model runner's order or a refusal; the header states the
device, pins and settings; and a boundary's index and rows read back as they were copied out."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import struct
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from typing import Any

import pytest
import torch

from verity_vllm import advice as A
from verity_vllm import configuration as C
from verity_vllm import pins as R
from verity_vllm.errors import Refused
from verity_vllm.extensions import DEFAULT
from verity_vllm.recorder import boundary as B
from verity_vllm.recorder.api import StepFacts
from verity_vllm.recorder import hooks as H
from verity_vllm.recorder import arming as P
from verity_vllm.recorder import plugin
from verity_vllm.recorder import trace as T
from verity_vllm.recorder.builds.v2_runner import UNRECORDED, V2Runner
from verity_vllm.store import Layout

CONFIGURATION = C.load(next(iter(tomllib.loads(C.SUPPORTED.read_text()))))
BUILD = "stand-in"
API = V2Runner()


def wrappers(trace_of: Any) -> Any:
    return API.wrappers(NS(trace_of=trace_of))  # type: ignore[arg-type]


@pytest.fixture
def sites(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[ModuleType]:
    """A stand-in module imported now and one on the path imported later, each with sites at `BUILD`."""
    now = ModuleType("standin_now")
    now.Thing = type("Thing", (), {"run": lambda self, x: x + 1, "fixed": staticmethod(lambda x: x * 2)})
    (tmp_path / "standin_later.py").write_text("def entry(x):\n    return x - 1\n")
    (tmp_path / "standin_pin.py").write_text("def wrappers(configuration):\n"
                                             "    return {'toy': lambda original: lambda self, x: 3 * original(self, x)}\n")
    monkeypatch.setitem(sys.modules, "standin_now", now)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield now
    sys.modules.pop("standin_later", None)


STANDIN = (
    H.HookSite(build=BUILD, role="run", module="standin_now", attribute="Thing.run", kind="around"),
    H.HookSite(build=BUILD, role="fixed", module="standin_now", attribute="Thing.fixed", kind="around"),
    H.HookSite(build=BUILD, role="gone", module="standin_now", attribute="Thing.gone", kind="around"),
    H.HookSite(build=BUILD, role="later", module="standin_later", attribute="entry", kind="pin"))


def double(original: Any) -> Any:
    return lambda *a: 2 * original(*a)


def test_install_wraps_each_site_and_restores_it(sites: ModuleType) -> None:
    restore = H.install(STANDIN, {"run": double, "fixed": double})
    assert sites.Thing().run(1) == 4 and sites.Thing.fixed(3) == 12
    assert H.in_force(STANDIN, ("run", "fixed"))
    restore()
    assert sites.Thing().run(1) == 2 and sites.Thing.fixed(3) == 6 and not H.in_force(STANDIN, ("run",))


def test_a_missing_site_is_refused_by_name_before_anything_is_wrapped(sites: ModuleType) -> None:
    run = sites.Thing.run
    with pytest.raises(Refused) as e:
        H.install(STANDIN, {"run": double, "gone": double})
    assert e.value.reason == "hook-site-missing" and "standin_now.Thing.gone" in e.value.detail
    assert sites.Thing.run is run
    with pytest.raises(Refused, match="hook-site-missing"):
        H.install(STANDIN, {"unlisted": double})


def test_a_site_imported_later_is_wrapped_at_its_import(sites: ModuleType) -> None:
    restore = H.install(STANDIN, {"later": double})
    assert "standin_later" not in sys.modules and H.in_force(STANDIN, ("later",))
    import standin_later  # type: ignore[import-not-found]

    assert standin_later.entry(5) == 8
    restore()
    assert standin_later.entry(5) == 4


def test_a_pin_and_its_site_from_outside_arm_through_the_extensions(sites: ModuleType) -> None:
    """A pin at a site the package does not list, both entered through `Extensions`, is served, covered and armed;
    one whose role has no site, or whose wrappers name nothing, is refused ``pin-missing``."""
    toy = R.Pin(name="toy", roles=("toy",), environment=(), wrappers="standin_pin:wrappers", why="a stand-in")
    x = DEFAULT.with_(pins=(toy,), builds={BUILD: API}, sites=(H.HookSite(build=BUILD, role="toy", module="standin_now",
                                                                         attribute="Thing.run", kind="pin"),))
    serving = x.serving(BUILD)
    assert serving.pins == (toy,)
    P.cover(serving, {toy})
    disarm = P.arm(AT_BUILD, serving)
    assert sites.Thing().run(1) == 6 and P.armed(serving) == ("toy",)
    disarm()
    assert sites.Thing().run(1) == 2 and P.armed(serving) == ()
    unsited = dataclasses.replace(toy, name="unsited", roles=("nowhere",))
    with pytest.raises(Refused, match="pin-missing: kernels name unsited;"):
        P.cover(x.with_(pins=(unsited,)).serving(BUILD), {unsited})
    with pytest.raises(Refused, match="pin-missing: toy: no wrapper factory standin_pin:gone"):
        P.arm(AT_BUILD, x.with_(pins=(dataclasses.replace(toy, wrappers="standin_pin:gone"),)).serving(BUILD))


def test_every_pin_and_recorder_role_has_one_site_at_the_supported_build() -> None:
    keys = [(s.build, s.role) for s in H.SITES]
    assert len(keys) == len(set(keys))
    assert DEFAULT.serving(CONFIGURATION.build.vllm).pins == R.PINS
    for role in wrappers(None):
        assert H.site(DEFAULT.serving(CONFIGURATION.build.vllm).sites, role).kind == "around"


def first(capture_sizes: tuple[int, ...] = (8, 16), drafting: C.Drafting | None = None) -> A.Header:
    c = CONFIGURATION
    return A.Header(configuration=c.name, vllm=c.build.vllm, libraries={}, devices=(), mode=c.mode,
                    kv_cache_dtype=c.kv_cache_dtype, drafting=drafting, capture_sizes=capture_sizes, engine={},
                    environment={}, pins=())


class Scheduler:
    """vLLM's scheduler as the trace's wraps see it: the four calls, each run through the wraps."""

    def __init__(self, trace: T.Trace | None) -> None:
        self.requests: dict[str, Any] = {}
        self.trace = trace
        wraps = wrappers(lambda s: self.trace if s is self else None)
        self.add = wraps["scheduler-add-request"](lambda s, r: s.requests.__setitem__(r.request_id, r))
        self.schedule = wraps["scheduler-schedule"](lambda s, out: out)
        self.update = wraps["scheduler-update-from-output"](lambda s, out, runner, outs: outs)
        self.finish = wraps["scheduler-finish-requests"](lambda s, ids, status, done: done)


def request(rid: str, prompt: list[int], temperature: float = 0.0, seed: int | None = None, **unrecorded: Any) -> NS:
    return NS(request_id=rid, all_token_ids=prompt, sampling_params=NS(
        temperature=temperature, seed=seed, top_k=0, top_p=1.0, min_p=0.0, **{**UNRECORDED, **unrecorded}))


def output(new: dict[str, int], cached: dict[str, int], scheduled: dict[str, int],
           drafts: dict[str, list[int]] | None = None) -> NS:
    return NS(num_scheduled_tokens=scheduled, total_num_scheduled_tokens=sum(scheduled.values()),
              scheduled_new_reqs=[NS(req_id=r, num_computed_tokens=n) for r, n in new.items()],
              scheduled_cached_reqs=NS(req_ids=list(cached), num_computed_tokens=list(cached.values()),
                                       resumed_req_ids=set()),
              preempted_req_ids=None, scheduled_spec_decode_tokens=drafts or {})


def ran(req_ids: list[str], sampled: list[list[int]], padded: int = 8, mode: str = "CUDAGraphMode.PIECEWISE") -> NS:
    return NS(req_ids=req_ids, sampled_token_ids=sampled,
              cudagraph_stats=NS(num_padded_tokens=padded, runtime_mode=mode))


def emitted(*outs: tuple[str, list[int], int | None]) -> dict[int, NS]:
    return {0: NS(outputs=[NS(request_id=r, new_token_ids=t, finish_reason=f) for r, t, f in outs])}


def epoch(tmp_path: Path, drafting: C.Drafting | None = None) -> tuple[Layout, Any, T.Trace]:
    layout = Layout(tmp_path / "0")
    layout.directory.mkdir()
    out = open(layout.advice, "xb")
    return layout, out, T.Trace(None, layout, out, first(drafting=drafting))  # type: ignore[arg-type]


def test_scheduler_calls_become_advice_that_reads_back(tmp_path: Path) -> None:
    """Choices only: arrivals, spans in the model runner's order, cache hits, padding to a capture size, finishes;
    the prompt and the emitted tokens go to the store's value files as 32-bit words."""
    layout, out, trace = epoch(tmp_path)
    s = Scheduler(trace)
    trace.scheduler = s
    s.add(s, request("a", [5, 6, 7]))
    s.add(s, request("b", [8, 9], temperature=0.7, seed=3))
    o = s.schedule(s, output({"a": 0, "b": 1}, {}, {"a": 3, "b": 1}))
    s.update(s, o, ran(["b", "a"], [[1], [2]]), emitted(("a", [11], None), ("b", [12], 0)))
    o = s.schedule(s, output({}, {"a": 3}, {"a": 1}))
    s.update(s, o, ran(["a"], [[3]], padded=1), emitted(("a", [13], None)))
    s.finish(s, ["a"], None, [NS(request_id="a", get_finished_reason=lambda: 2)])
    trace.close()
    out.close()
    records = [A.parse(line + b"\n") for line in layout.advice.read_bytes().splitlines()]
    assert records[1:] == [
        A.Arrive(request=0, before_step=0, prompt_tokens=3, sampling=A.Sampling.GREEDY, seed=None),
        A.Arrive(request=1, before_step=0, prompt_tokens=2, sampling=A.Sampling.RANDOM, seed=3),
        A.Step(step=0, spans=(A.Span(request=1, start=1, length=1), A.Span(request=0, start=0, length=3)),
               cached={1: 1}, preempted=(), launch_tokens=8, accepted={}),
        A.Finish(request=1, after_step=0, reason="stop"),
        A.Step(step=1, spans=(A.Span(request=0, start=3, length=1),), cached={}, preempted=(), launch_tokens=1,
               accepted={}),
        A.Finish(request=0, after_step=1, reason="abort"),
        A.Close(before_step=2)]
    assert layout.prompt(0).read_bytes() == struct.pack("<3I", 5, 6, 7)
    assert layout.emitted(0).read_bytes() == struct.pack("<4I", 0, 11, 1, 13)
    assert layout.sampling(1).read_bytes() == struct.pack("<fiff", 0.7, 0, 1.0, 0.0)


def test_a_request_that_sets_an_unrecorded_sampling_parameter_is_refused(tmp_path: Path) -> None:
    _, _, trace = epoch(tmp_path)
    s = Scheduler(trace)
    with pytest.raises(Refused, match="sampling-unrecorded: request a sets repetition_penalty"):
        s.add(s, request("a", [1], repetition_penalty=1.1))


def test_a_request_with_no_bad_words_is_recorded_as_vllm_normalises_it(tmp_path: Path) -> None:
    """vLLM's `SamplingParams.__post_init__` turns an unset ``bad_words`` into ``[]``, so every request the engine core
    is given has a list there."""
    _, _, trace = epoch(tmp_path)
    s = Scheduler(trace)
    s.add(s, request("a", [1], bad_words=[]))
    with pytest.raises(Refused, match="sampling-unrecorded: request b sets bad_words"):
        s.add(s, request("b", [1], bad_words=["x"]))


def test_rows_outside_the_model_runners_order_are_refused(tmp_path: Path) -> None:
    _, _, trace = epoch(tmp_path)
    s = Scheduler(trace)
    trace.scheduler = s
    s.add(s, request("a", [1]))
    s.add(s, request("b", [2]))
    o = s.schedule(s, output({"a": 0, "b": 0}, {}, {"a": 1, "b": 1}))
    with pytest.raises(Refused, match="advice-malformed: step 0"):
        s.update(s, o, ran(["a"], [[1]]), emitted())


def test_a_step_scheduled_before_drafts_were_checked_starts_at_the_accepted_count(tmp_path: Path) -> None:
    """Under async scheduling the scheduler counts every draft token of the step in flight as accepted; a span
    scheduled with drafts verifies them, and accepted all it sampled but one."""
    layout, out, trace = epoch(tmp_path, C.Drafting(method="mtp", tokens=3))
    s = Scheduler(trace)
    trace.scheduler = s
    s.add(s, request("a", [1, 2]))
    o0 = s.schedule(s, output({"a": 0}, {}, {"a": 2}))
    o1 = s.schedule(s, output({}, {"a": 2}, {"a": 4}, drafts={"a": [0, 0, 0]}))
    o2 = s.schedule(s, output({}, {"a": 6}, {"a": 4}, drafts={"a": [0, 0, 0]}))
    s.update(s, o0, ran(["a"], [[1]]), emitted(("a", [1], None)))
    s.update(s, o1, ran(["a"], [[1, 2]]), emitted(("a", [1, 2], None)))
    s.update(s, o2, ran(["a"], [[1]]), emitted(("a", [3], None)))
    trace.close()
    out.close()
    steps = [r for r in map(lambda x: A.parse(x + b"\n"), layout.advice.read_bytes().splitlines()) if isinstance(r, A.Step)]
    assert [s.spans[0].start for s in steps] == [0, 2, 4]
    assert [dict(s.accepted) for s in steps] == [{}, {0: 1}, {0: 0}]


def test_the_header_states_the_devices_pins_and_settings() -> None:
    """The real configuration, as a stand-in engine core serving it reports itself, is served."""
    c = CONFIGURATION
    major, minor = int(c.card.arch[3:-2]), int(c.card.arch[-2])
    serving = DEFAULT.serving(c.build.vllm)
    pins = tuple(p.name for p in serving.pins)
    device = A.Device(name=c.card.drivers[0], capability=(major, minor), sms=c.card.sms)
    facts = [(r, device, pins) for r in reversed(range(c.world))]
    e, mode = c.engine, NS(name=c.engine["compilation_config"]["mode"])  # type: ignore[index]
    core = NS(scheduler=None, collective_rpc=lambda f, args: facts, vllm_config=NS(
        speculative_config=NS(method="mtp", num_speculative_tokens=c.drafting.tokens) if c.drafting else None,
        compilation_config=NS(mode=mode, cudagraph_mode=NS(name=e["compilation_config"]["cudagraph_mode"]),  # type: ignore[index]
                              cudagraph_capture_sizes=list(reversed(c.capture_sizes))),
        scheduler_config=NS(max_num_seqs=e["max_num_seqs"], max_num_batched_tokens=e["max_num_batched_tokens"],
                            max_num_scheduled_tokens=e["max_num_scheduled_tokens"],
                            async_scheduling=e["async_scheduling"]),
        cache_config=NS(block_size=e["block_size"], enable_prefix_caching=e["enable_prefix_caching"],
                        num_gpu_blocks_override=e["num_gpu_blocks_override"], cache_dtype="fp8"),
        observability_config=NS(cudagraph_metrics=e["cudagraph_metrics"]), model_config=NS(dtype="torch.bfloat16", max_model_len=e["max_model_len"])))
    environ = {**c.environment, "HOME": "/root"}
    built = {"vllm": c.build.vllm, **c.build.libraries}
    got = T.header(c, core, environ, built, serving)  # type: ignore[arg-type]
    assert got.pins == pins and "HOME" not in got.environment and len(got.devices) == c.world
    A.check_served(A.parse(A.write(got)), c, pins)  # type: ignore[arg-type]
    with pytest.raises(Refused, match="setting-mismatch"):
        A.check_served(T.header(c, core, {**environ, "NCCL_P2P_DISABLE": "1"}, built, serving), c, ())  # type: ignore[arg-type]
    for dtype in ("fp8_e5m2", "fp8_ds_mla"):
        core.vllm_config.cache_config.cache_dtype = dtype
        with pytest.raises(Refused, match=f"setting-mismatch: KV cache {dtype}"):
            T.header(c, core, environ, built, serving)  # type: ignore[arg-type]
    with pytest.raises(Refused, match="setting-mismatch: VLLM_BATCH_INVARIANT='01'"):
        T._mode({"VLLM_BATCH_INVARIANT": "01"})


def test_records_made_while_a_step_is_in_flight_follow_its_record(tmp_path: Path) -> None:
    """Under async scheduling an arrival or an abort while a step runs is written after that step's record, in the
    order the compiler reads them; a finish inside the update is the update's."""
    layout, out, trace = epoch(tmp_path)
    s = Scheduler(trace)
    trace.scheduler = s
    s.add(s, request("a", [1]))
    o0 = s.schedule(s, output({"a": 0}, {}, {"a": 1}))
    s.add(s, request("b", [2]))
    s.finish(s, ["a"], None, [NS(request_id="a", get_finished_reason=lambda: 2)])
    with pytest.raises(Refused, match="advice-malformed: a boundary while step 0 is in flight"):
        trace.boundary(0)
    s.update(s, o0, ran(["a"], [[7]]), emitted())  # vLLM emits nothing for a request it no longer holds
    trace.close()
    out.close()
    kinds = [(type(r).__name__, getattr(r, "request", None))
             for r in map(lambda x: A.parse(x + b"\n"), layout.advice.read_bytes().splitlines())]
    assert kinds[1:] == [("Arrive", 0), ("Step", None), ("Arrive", 1), ("Finish", 0), ("Close", None)]


def test_a_step_without_its_launch_size_or_under_a_full_graph_is_refused(tmp_path: Path) -> None:
    _, _, trace = epoch(tmp_path)
    s = Scheduler(trace)
    trace.scheduler = s
    s.add(s, request("a", [1]))
    o = s.schedule(s, output({"a": 0}, {}, {"a": 1}))
    with pytest.raises(Refused, match="setting-mismatch: step 0 ran a CUDAGraphMode.FULL CUDA graph"):
        s.update(s, o, ran(["a"], [[1]], mode="CUDAGraphMode.FULL"), emitted())
    o = s.schedule(s, output({"a": 0}, {}, {"a": 1}))
    with pytest.raises(Refused, match="no launch size"):
        s.update(s, o, NS(req_ids=["a"], sampled_token_ids=[[1]], cudagraph_stats=None), emitted())


def test_a_step_or_finish_the_advice_cannot_state_is_refused(tmp_path: Path) -> None:
    _, _, trace = epoch(tmp_path)
    facts = StepFacts(rows=("a",), scheduled={"a": 1}, start={}, first=(), preempted=(), drafts={}, sampled={},
                        launch_tokens=1, full_graph=None)
    with pytest.raises(Refused, match="advice-malformed: step 0: no first position for request a"):
        trace.step(0, facts, {})
    with pytest.raises(Refused, match="advice-malformed: request a finished for reason None after step 0"):
        trace.finish("a", 0, None)


def test_a_boundary_reads_back_as_it_was_copied_out(tmp_path: Path) -> None:
    """Both KV layouts vLLM allocates: one part of whole blocks (block-major) and one part a layer (layer-major)."""
    blocks = 6
    buffer = torch.arange(blocks * 2 * 8, dtype=torch.uint8)
    block_major = [buffer.view(blocks, 2, 8)[:, i] for i in range(2)]
    layer_major = list(buffer.view(2, blocks, 8))
    layout = Layout(tmp_path / "0")
    for caches, parts in ((block_major, (16,)), (layer_major, (8, 8))):
        where = layout.boundary(0)
        where.mkdir(parents=True, exist_ok=True)
        assert B.copy_out(caches, blocks, [1, 4], where / "rank-0") == parts
        state = B.KvState(boundary=0, before_step=0, waiting=(B.WaitingRequest(request=0, outputs=2, preempted=True),),
                          pool=B.PoolIndex(blocks=blocks, null=0, hashes={1: ("ab", 16)}, cache=(("ab", 1), ("cd", (4,))),
                                      more={}, free=(2, 3)), preempted=(0,), rows={1: 0, 4: 0}, parts=parts)
        (where / B.INDEX).write_text(B._index(state))
        assert B.read_boundary(layout, 0) == state
        rows = {(ids, part): data for ids, part, data in B.read_rows(layout, state, 0)}
        for part, view in enumerate(B.buffer_parts(caches, blocks)):
            assert rows[((1, 4), part)] == bytes(view[[1, 4]].numpy().tobytes())


def test_a_kv_buffer_a_boundary_cannot_copy_out_is_refused() -> None:
    blocks = 6
    buffer = torch.arange(blocks * 2 * 8, dtype=torch.uint8)
    halves = [buffer.view(blocks, 2, 8)[:, i] for i in range(2)]
    for caches, refusal in (([], "the model runner holds no KV"),
                            ([halves[0], torch.zeros(blocks, 8, dtype=torch.uint8)], "views of several allocations"),
                            (halves[:1], "the layers' KV cover 8 bytes a block of a 96-byte buffer of 6 blocks")):
        with pytest.raises(Refused, match=f"boundary-unrecordable: .*{refusal}"):
            B.buffer_parts(caches, blocks)


def test_a_boundary_the_store_does_not_hold_whole_is_refused(tmp_path: Path) -> None:
    layout = Layout(tmp_path / "0")
    with pytest.raises(Refused, match="values-unavailable: .*index.json"):
        B.read_boundary(layout, 0)
    state = B.KvState(boundary=0, before_step=0, waiting=(), pool=B.PoolIndex(blocks=2, null=0, hashes={}, cache=(), more={},
                                                                         free=()), preempted=(), rows={1: 0}, parts=(8,))
    with pytest.raises(Refused, match="values-unavailable: .*rank-0"):
        list(B.read_rows(layout, state, 0))
    layout.boundary(0).mkdir(parents=True)
    (layout.boundary(0) / "rank-0.json").write_text(json.dumps({"blocks": [1], "parts": [4, 4]}))
    (layout.boundary(0) / "rank-0.bin").write_bytes(bytes(8))
    with pytest.raises(Refused, match=r"values-unavailable: .*rank-0: not the rows of blocks \[1\] in parts of \(8,\) bytes"):
        list(B.read_rows(layout, state, 0))


def boundaries(cache: tuple[tuple[str, int], ...], parts: list[list[int]]) -> B.Boundaries:
    pool = object()
    api = NS(block_pool=lambda core: pool, index=lambda p: B.PoolIndex(blocks=8, null=0, hashes={}, cache=cache, more={},
                                                                  free=()),
             ranks=lambda core, run, *args: parts)
    return B.Boundaries(None, api)  # type: ignore[arg-type]


def test_a_boundary_whose_cache_or_ranks_it_cannot_account_for_is_refused(tmp_path: Path) -> None:
    with pytest.raises(Refused, match="boundary-unrecordable: boundary 0: cached block 5 was never handed out"):
        boundaries((("ab", 5),), [[16]]).take(Layout(tmp_path / "a"), NS(requests=()), 0)  # type: ignore[arg-type]
    b = boundaries((("ab", 5),), [[16], [8, 8]])
    b.handed_out(b.pool, [5])
    with pytest.raises(Refused, match=r"boundary-unrecordable: boundary 0: the ranks' KV buffers differ in layout"):
        b.take(Layout(tmp_path / "b"), NS(requests=()), 0)  # type: ignore[arg-type]


def stub(monkeypatch: pytest.MonkeyPatch, name: str, **attributes: Any) -> None:
    """vLLM's module ``name`` holding ``attributes``, its parents empty where not already stubbed."""
    parts = name.split(".")
    for i in range(1, len(parts)):
        if ".".join(parts[:i]) not in sys.modules:
            monkeypatch.setitem(sys.modules, ".".join(parts[:i]), ModuleType(".".join(parts[:i])))
    module = ModuleType(name)
    vars(module).update(attributes)
    monkeypatch.setitem(sys.modules, name, module)


def test_a_vllm_whose_build_or_engine_the_runner_cannot_state_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    stub(monkeypatch, "vllm", __version__="0.11.0")
    with pytest.raises(Refused, match="build-mismatch: vLLM 0.11.0 names no commit"):
        API.commit()

    @dataclasses.dataclass
    class EngineArgs:
        model: str = ""
    stub(monkeypatch, "vllm.engine.arg_utils", EngineArgs=EngineArgs)
    with pytest.raises(Refused, match="configuration-malformed: .*engine: .*: no vLLM engine argument"):
        API.arguments(CONFIGURATION, Path("checkpoint"))
    with pytest.raises(Refused, match="setting-mismatch: request a has no sampling parameters"):
        API.arrival(NS(request_id="a", sampling_params=None))
    sched = NS(scheduler_config=NS(policy="priority"), connector=None, skipped_waiting=[NS()])
    core = NS(scheduler=sched, vllm_config=NS(parallel_config=NS(data_parallel_size=1)))
    with pytest.raises(Refused, match="setting-mismatch: a boundary requeues .* the FCFS policy"):
        API.block_pool(core)
    with pytest.raises(Refused, match="boundary-unrecordable: requests outside the waiting queue"):
        API.stop(core)


def test_a_replay_unlike_its_serving_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    stub(monkeypatch, "vllm.v1.core.block_pool", BlockHashToBlockMap=dict)
    stub(monkeypatch, "vllm.v1.core.kv_cache_utils", FreeKVCacheBlockQueue=list)
    pool = NS(blocks=[NS(), NS()], null_block=NS(block_id=0), get_num_free_blocks=lambda: 1)
    with pytest.raises(Refused, match=r"values-unavailable: the replay's block pool \(2 blocks\) is not the served one \(3"):
        API.restore(pool, B.PoolIndex(blocks=3, null=0, hashes={}, cache=(), more={}, free=()))
    stub(monkeypatch, "vllm.config", CUDAGraphMode=NS(NONE="NONE"))
    stub(monkeypatch, "vllm.v1.worker.gpu.cudagraph_utils", BatchExecutionDescriptor=NS)
    worker = NS(rank=1, model_runner=NS(cudagraph_manager=NS()))
    API.pad(worker, 8)
    assert worker.model_runner.cudagraph_manager.dispatch(1, 8, None, 0).num_tokens == 8
    with pytest.raises(Refused, match="launch-diverged: rank 1: 9 tokens, served at 8"):
        worker.model_runner.cudagraph_manager.dispatch(1, 9, None, 0)


@pytest.mark.parametrize("role", ["dsa-forward", "dsa-draft-topk"])
def test_a_dsa_site_without_the_code_its_wrapper_stands_in_for_is_refused(role: str) -> None:
    with pytest.raises(Refused, match="hook-site-missing: the (DSA attention's forward|drafter's compact_topk_indices)"):
        P.captured_kv_writes(CONFIGURATION)[role](double)


def test_the_plugins_setting_is_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(plugin.ENV, '{"configuration": "x", "store": "/s"}')
    with pytest.raises(Refused, match="configuration-malformed"):
        plugin.register()


GLM = Path(__file__).resolve().parent / "fixtures" / "configs" / "GLM53.config.json"


def test_the_supported_configuration_is_covered_exactly_when_every_pin_it_needs_is_registered_and_armable() -> None:
    c = CONFIGURATION
    needed, build = DEFAULT.resolve(c, GLM.read_bytes()).pins, c.build.vllm
    assert {R.NCCL_ALGORITHM, R.CANONICAL_DSA_TOPK} <= needed <= set(R.PINS)
    P.cover(DEFAULT.serving(build), needed)
    with pytest.raises(Refused, match="pin-missing: kernels name canonical-dsa-topk;"):
        P.cover(DEFAULT.serving(build),
                needed - {R.CANONICAL_DSA_TOPK} | {dataclasses.replace(R.CANONICAL_DSA_TOPK, why="another")})
    sites = tuple(s for s in H.SITES if s.role != "dsa-topk-cooperative")
    with pytest.raises(Refused, match="pin-missing: kernels name canonical-dsa-topk;"):
        P.cover(P.Serving.at(build, DEFAULT.builds, R.PINS, sites), needed)
    with pytest.raises(Refused, match="pin-missing: kernels name canonical-dsa-topk, nccl-algorithm;"):
        P.cover(P.Serving.at(build, DEFAULT.builds, tuple(p for p in R.PINS if p is not R.NCCL_ALGORITHM), sites), needed)


TOPK = ("top_k_per_row_prefill", "top_k_per_row_decode", "persistent_topk", "cooperative_topk")


class Op:
    """One of vLLM's `_C` ops as the pin sees it: called, and holding its overload."""

    def __init__(self, name: str, calls: list[tuple[str, str, tuple[Any, ...]]]) -> None:
        self.name, self.calls, self.default = name, calls, object()

    def __call__(self, *args: Any) -> None:
        self.calls.append(("vllm", self.name, args[-2:]))

    def overloads(self) -> list[str]:
        return ["default"]


@pytest.fixture
def topk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[NS, list[tuple[str, str, tuple[Any, ...]]], Path]:
    """vLLM's `_C` top-k ops on a stand-in of the module the DSA pin's sites are in, a selector build of the supported
    configuration's sources for its card in a directory `P.SELECTORS` names, and the build's ops standing in for the
    library: their calls, and the build's directory."""
    calls: list[tuple[str, str, tuple[Any, ...]]] = []
    ops = NS(**{name: Op(name, calls) for name in TOPK})
    cuda = ModuleType("vllm.platforms.cuda")
    cuda.torch = NS(ops=NS(_C=ops))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, cuda.__name__, cuda)
    for k, _ in R.NCCL:
        monkeypatch.delenv(k, raising=False)
    major, minor = CONFIGURATION.card.capability
    library = tmp_path / f"cc{major}.{minor}" / "verity_dsa_topk.so"
    library.parent.mkdir()
    library.write_bytes(b"the canonical selectors")
    (tmp_path / "manifest.json").write_text(json.dumps({"builds": {f"cc{major}.{minor}": {
        "library": f"cc{major}.{minor}/verity_dsa_topk.so", "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "digest": CONFIGURATION.build.extensions["canonical-dsa-topk"]}}}))
    monkeypatch.setenv(P.SELECTORS, str(tmp_path))
    built = NS(**{name: (lambda name: lambda *args: calls.append(("built", name, args[-2:])))(name)
                  for name in ("top_k_per_row_prefill", "persistent_topk")})
    monkeypatch.setattr(P.serving_kernel("dsa_topk"), "extension",
                        lambda d: lambda device: built if device.type == "cuda" else None)
    return ops, calls, tmp_path


def arm_supported() -> Any:
    return P.arm(CONFIGURATION, DEFAULT.serving(CONFIGURATION.build.vllm))


def test_the_dsa_pin_serves_every_top_k_op_by_the_configurations_selector_build(topk: tuple[NS, list[Any], Path]) -> None:
    ops, calls, _ = topk
    vllms = dict(vars(ops))
    disarm = arm_supported()
    assert hooks_in_force()
    logits = NS(device=NS(type="cuda"), shape=(2, 5000))
    ops.top_k_per_row_prefill(logits, None, None, None, 2, 5000, 1, 2048)
    ops.persistent_topk(logits, None, None, None, 2048, 4000)
    ops.cooperative_topk(logits, None, None, None, 2048, 4000)
    ops.top_k_per_row_decode(NS(device=NS(type="cuda"), shape=(1, 8)), 1, None, None, 1, 8, 1, 2048)
    assert calls == [("built", "top_k_per_row_prefill", (1, 2048)), ("built", "persistent_topk", (2048, 4000)),
                     ("built", "persistent_topk", (2048, 5000)), ("vllm", "top_k_per_row_decode", (1, 2048))]
    assert all(getattr(ops, name).default is vllms[name].default for name in TOPK)
    with pytest.raises(Refused, match="pin-missing: canonical-dsa-topk: .* no selector build for"):
        ops.persistent_topk(NS(device=NS(type="cpu"), shape=(2, 5000)), None, None, None, 2048, 4000)
    disarm()
    assert dict(vars(ops)) == vllms and not hooks_in_force()


def hooks_in_force() -> bool:
    return H.in_force(DEFAULT.serving(CONFIGURATION.build.vllm).sites, R.CANONICAL_DSA_TOPK.roles)


@pytest.mark.parametrize(("change", "refusal"), [
    ("unset", "pin-missing: canonical-dsa-topk: VERITY_VLLM_SELECTORS names no selector build"),
    ("no build for the card", "pin-missing: canonical-dsa-topk: .* enters no selector build for cc10.3"),
    ("other sources", "build-mismatch: canonical-dsa-topk: .* build is of sources 00"),
    ("another library", "build-mismatch: canonical-dsa-topk: .* is not the library"),
])
def test_a_missing_or_other_selector_build_is_refused_before_anything_is_armed(
        topk: tuple[NS, list[Any], Path], monkeypatch: pytest.MonkeyPatch, change: str, refusal: str) -> None:
    ops, _, directory = topk
    manifest = json.loads((directory / "manifest.json").read_text())
    if change == "unset":
        monkeypatch.delenv(P.SELECTORS)
    elif change == "no build for the card":
        manifest["builds"] = {"cc9.0": manifest["builds"]["cc10.3"]}
    elif change == "other sources":
        manifest["builds"]["cc10.3"]["digest"] = "0" * 128
    else:
        (directory / "cc10.3" / "verity_dsa_topk.so").write_bytes(b"another library")
    (directory / "manifest.json").write_text(json.dumps(manifest))
    vllms = dict(vars(ops))
    with pytest.raises(Refused, match=refusal):
        arm_supported()
    assert dict(vars(ops)) == vllms and not any(k in os.environ for k, _ in R.NCCL)


AT_BUILD = dataclasses.replace(CONFIGURATION, build=dataclasses.replace(CONFIGURATION.build, vllm=BUILD))
NCCL_SITES = (
    H.HookSite(build=BUILD, role="nccl-communicator", module="standin_nccl", attribute="PyNcclCommunicator.__init__",
               kind="pin"),
    H.HookSite(build=BUILD, role="nccl-all-reduce", module="standin_nccl", attribute="CudaCommunicator.all_reduce",
               kind="pin"))


NCCL_SERVING = P.Serving.at(BUILD, {BUILD: API}, R.PINS, NCCL_SITES)


def arm_at() -> Any:
    return P.arm(AT_BUILD, NCCL_SERVING)


class Nccl:
    def __init__(self) -> None:
        self.disabled = False

    def all_reduce(self, x: int) -> tuple[str, int]:
        return ("nccl", x)


class Group:
    def __init__(self, nccl: Nccl) -> None:
        self.pynccl_comm, self.unique_name = nccl, "tp:0"

    def all_reduce(self, x: int) -> tuple[str, int]:
        return ("custom", x)


@pytest.fixture
def nccl(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Stand-ins for vLLM's NCCL communicator and its group's communicator, with the NCCL pin's sites at `BUILD`."""
    module = ModuleType("standin_nccl")
    module.PyNcclCommunicator, module.CudaCommunicator = Nccl, Group
    monkeypatch.setitem(sys.modules, "standin_nccl", module)
    for k, _ in R.NCCL:
        monkeypatch.delenv(k, raising=False)
    return module


def test_the_nccl_pin_sends_every_all_reduce_to_a_communicator_built_under_its_settings(nccl: ModuleType) -> None:
    before = Group(Nccl())
    disarm = arm_at()
    assert P.armed(NCCL_SERVING) == ("nccl-algorithm",) and all(os.environ[k] == v for k, v in R.NCCL)
    assert Group(Nccl()).all_reduce(3) == ("nccl", 3)
    with pytest.raises(Refused, match="pin-missing: nccl-algorithm: group tp:0"):
        before.all_reduce(3)
    disarm()
    assert P.armed(NCCL_SERVING) == () and not any(k in os.environ for k, _ in R.NCCL)
    assert Group(Nccl()).all_reduce(3) == ("custom", 3)


def test_a_variable_the_nccl_pin_sets_set_otherwise_is_refused_before_anything_is_armed(
        nccl: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NCCL_ALGO", "Ring")
    with pytest.raises(Refused, match="setting-mismatch: NCCL_ALGO='Ring'"):
        arm_at()
    assert P.armed(NCCL_SERVING) == () and os.environ.get("NCCL_PROTO") is None


def test_a_finish_inside_the_update_is_written_once(tmp_path: Path) -> None:
    layout, out, trace = epoch(tmp_path)
    s = Scheduler(trace)
    trace.scheduler = s
    s.update = wrappers(lambda _: trace)["scheduler-update-from-output"](
        lambda sched, o, runner, outs: (s.finish(s, ["a"], None, [NS(request_id="a", get_finished_reason=lambda: 1)]),
                                        outs)[1])
    s.add(s, request("a", [1]))
    o = s.schedule(s, output({"a": 0}, {}, {"a": 1}))
    s.update(s, o, ran(["a"], [[7]]), emitted(("a", [7], 1)))
    trace.close()
    out.close()
    records = [A.parse(x + b"\n") for x in layout.advice.read_bytes().splitlines()]
    assert [r for r in records if isinstance(r, A.Finish)] == [A.Finish(request=0, after_step=0, reason="length")]


def test_a_boundary_with_a_block_held_is_refused() -> None:
    held = NS(block_id=3, ref_cnt=1, is_null=False)
    with pytest.raises(Refused, match="boundary-unrecordable: 1 blocks are held"):
        API.index(NS(blocks=[NS(block_id=0, ref_cnt=0, is_null=True), held]))


BUFFERS = '''
import torch


class UvaBuffer:
    def __init__(self, size, dtype):
        self.cpu = torch.zeros(size, dtype=dtype)
        self.np = self.cpu.numpy()
        self.uva = self.cpu


class UvaBufferPool:
    def __init__(self, size, dtype, max_concurrency=2):
        self.max_concurrency = max_concurrency
        self._uva_bufs = [UvaBuffer(size, dtype) for _ in range(max_concurrency)]
        self._curr = 0

    def copy_to_uva(self, x):
        self._curr = (self._curr + 1) % self.max_concurrency
        buf = self._uva_bufs[self._curr]
        dst = buf.cpu if isinstance(x, torch.Tensor) else buf.np
        n = len(x)
        dst[:n] = x
        return buf.uva[:n]
'''
STAGING_SITES = (
    H.HookSite(build=BUILD, role="uva-buffer", module="standin_buffers", attribute="UvaBuffer.__init__", kind="pin"),
    H.HookSite(build=BUILD, role="uva-buffer-pool", module="standin_buffers", attribute="UvaBufferPool.copy_to_uva",
               kind="pin"))
STAGING_SERVING = P.Serving.at(BUILD, {BUILD: API}, R.PINS, STAGING_SITES)


@pytest.fixture
def buffers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """vLLM's staging buffers, in which the device reads the pinned buffer itself (here the buffer is the CPU tensor
    ``uva`` aliases), on the path as a module imported later, with the staging pin's sites at `BUILD`."""
    (tmp_path / "standin_buffers.py").write_text(BUFFERS)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(P, "STAGING_DEVICE", "cpu")
    yield tmp_path
    sys.modules.pop("standin_buffers", None)


def test_the_staging_pin_hands_the_device_a_copy_of_what_vllm_staged(buffers: Path) -> None:
    disarm = P.arm(AT_BUILD, STAGING_SERVING)
    try:
        assert P.armed(STAGING_SERVING) == ("device-staged-inputs",)
        import standin_buffers  # type: ignore[import-not-found]

        pool = standin_buffers.UvaBufferPool(4, torch.int32, max_concurrency=1)
        staged = pool.copy_to_uva([5, 6, 7])
        buf = pool._uva_bufs[0]
        assert staged.tolist() == [5, 6, 7] and staged.untyped_storage().data_ptr() != buf.cpu.untyped_storage().data_ptr()
        buf.cpu[:3] = 0
        assert staged.tolist() == [5, 6, 7]
        assert pool.copy_to_uva(torch.tensor([9], dtype=torch.int32)).tolist() == [9]
    finally:
        disarm()
    assert P.armed(STAGING_SERVING) == ()


def test_a_staging_that_returns_other_than_the_buffers_rows_is_refused(buffers: Path) -> None:
    (buffers / "standin_buffers.py").write_text(BUFFERS.replace("return buf.uva[:n]", "return buf.cpu[:n]"))
    import standin_buffers

    with pytest.raises(Refused, match="hook-site-missing: UvaBufferPool.copy_to_uva does not `return buf.uva"):
        P.arm(AT_BUILD, STAGING_SERVING)
    assert not hasattr(standin_buffers.UvaBuffer.__init__, "verity_role")


def test_salted_arrival_keeps_the_namespace_private_and_rebuilds_the_token_prompt(tmp_path, monkeypatch):
    layout, out, trace = epoch(tmp_path)
    scheduler = Scheduler(trace)
    trace.scheduler = scheduler
    req = request("tenant", [4, 5])
    req.cache_salt = "private-tenant-α"
    scheduler.add(scheduler, req)
    trace.close()
    out.close()
    line = layout.advice.read_bytes().splitlines(keepends=True)[1]
    arrival = A.parse(line)
    assert isinstance(arrival, A.Arrive) and arrival.salted
    assert b"private-tenant" not in line and A.write(arrival) == line
    assert layout.cache_salt(0).parent in layout.values
    assert layout.read_cache_salt(0) == req.cache_salt
    assert layout.read_sampling(0).size == 4

    # Exercise the pinned build's conversion to TokensPrompt without importing a GPU runtime.
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    prompts = []
    engine = NS(vllm_config=NS(model_config=NS(max_model_len=100)),
                add_request=lambda rid, prompt, params: prompts.append(prompt) or rid)
    for salt in (layout.read_cache_salt(0), None):
        API.add(NS(llm_engine=engine), "0", [4, 5], (0., 0, 1., 0.), None, [], cache_salt=salt)
    assert prompts == [{"prompt_token_ids": [4, 5], "cache_salt": req.cache_salt}, {"prompt_token_ids": [4, 5]}]


def test_salt_marker_has_one_canonical_spelling():
    arrival = A.Arrive(request=0, before_step=0, prompt_tokens=1, sampling=A.Sampling.GREEDY, seed=None)
    legacy = b'{"before_step":0,"kind":"arrive","prompt_tokens":1,"request":0,"sampling":"greedy","seed":null}\n'
    assert A.write(arrival) == legacy and A.parse(legacy) == arrival
    for invalid in (b"false", b"1", b"null"):
        with pytest.raises(Refused, match="advice-malformed"):
            A.parse(legacy.replace(b'"sampling"', b'"salted":' + invalid + b',"sampling"'))


def test_finish_waits_only_for_steps_that_already_scheduled_the_request(tmp_path: Path) -> None:
    """Async speculative acceptance can hit the length limit with one more verification in flight."""
    layout, out, trace = epoch(tmp_path, C.Drafting(method="mtp", tokens=3))
    s = Scheduler(trace)
    trace.scheduler = s
    trace.boundary(0)
    for r in ("a", "b"):
        s.add(s, request(r, [1, 2]))
    both = {"a": 2, "b": 2}
    prefill = s.schedule(s, output({"a": 0, "b": 0}, {}, both))
    verify = s.schedule(s, output({}, both, {"a": 4, "b": 4}, drafts={"a": [0] * 3, "b": [0] * 3}))
    s.update(s, prefill, ran(["a", "b"], [[3], [4]]), emitted(("a", [3], None), ("b", [4], None)))
    extra = s.schedule(s, output({}, {"a": 6}, {"a": 4}, drafts={"a": [0] * 3}))
    s.update(s, verify, ran(["a", "b"], [[5, 6, 7], [8]]), emitted(("a", [5, 6, 7], 1), ("b", [8], 1)))
    # The scheduler discards the output, but the runner still executed the step.
    s.update(s, extra, ran(["a"], [[9]]), emitted())
    trace.close()
    out.close()
    records = [A.parse(line) for line in layout.advice.read_bytes().splitlines(keepends=True)]
    assert [(r.request, r.after_step) for r in records if isinstance(r, A.Finish)] == [(1, 1), (0, 2)]
    assert isinstance(records[-3], A.Step) and records[-3].spans == (A.Span(request=0, start=5, length=4),)
    assert layout.read_emitted(0).tolist() == [[0, 3], [1, 5], [1, 6], [1, 7]]

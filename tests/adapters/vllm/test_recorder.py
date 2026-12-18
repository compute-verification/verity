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
from verity_vllm.kernels.dispatch import Dispatch
from verity_vllm.model.describe import describe
from verity_vllm.recorder import boundary as B
from verity_vllm.recorder import hooks as H
from verity_vllm.recorder import pins as P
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
    restore = H.install(STANDIN, BUILD, {"run": double, "fixed": double})
    assert sites.Thing().run(1) == 4 and sites.Thing.fixed(3) == 12
    assert H.in_force(STANDIN, BUILD, ("run", "fixed"))
    restore()
    assert sites.Thing().run(1) == 2 and sites.Thing.fixed(3) == 6 and not H.in_force(STANDIN, BUILD, ("run",))


def test_a_missing_site_is_refused_by_name_before_anything_is_wrapped(sites: ModuleType) -> None:
    run = sites.Thing.run
    with pytest.raises(Refused) as e:
        H.install(STANDIN, BUILD, {"run": double, "gone": double})
    assert e.value.reason == "hook-site-missing" and "standin_now.Thing.gone" in e.value.detail
    assert sites.Thing.run is run
    with pytest.raises(Refused, match="hook-site-missing"):
        H.install(STANDIN, BUILD, {"unlisted": double})


def test_a_site_imported_later_is_wrapped_at_its_import(sites: ModuleType) -> None:
    restore = H.install(STANDIN, BUILD, {"later": double})
    assert "standin_later" not in sys.modules and H.in_force(STANDIN, BUILD, ("later",))
    import standin_later  # type: ignore[import-not-found]

    assert standin_later.entry(5) == 8
    restore()
    assert standin_later.entry(5) == 4


def test_a_pin_and_its_site_from_outside_arm_through_the_extensions(sites: ModuleType) -> None:
    """A pin at a site the package does not list, both entered through `Extensions`, is required, covered and armed;
    one whose role has no site, or whose wrappers name nothing, is refused ``pin-missing``."""
    toy = R.Pin(name="toy", roles=("toy",), environment=(), wrappers="standin_pin:wrappers", why="a stand-in")
    x = DEFAULT.with_(pins=(toy,), sites=(H.HookSite(build=BUILD, role="toy", module="standin_now",
                                                     attribute="Thing.run", kind="pin"),))
    assert P.required(BUILD, x.pins, x.sites) == ("toy",)
    P.cover(BUILD, {toy}, x.pins, x.sites)
    disarm = P.arm(AT_BUILD, x.pins, x.sites)
    assert sites.Thing().run(1) == 6 and P.armed(BUILD, x.pins, x.sites) == ("toy",)
    disarm()
    assert sites.Thing().run(1) == 2 and P.armed(BUILD, x.pins, x.sites) == ()
    unsited = dataclasses.replace(toy, name="unsited", roles=("nowhere",))
    with pytest.raises(Refused, match="pin-missing: kernels name unsited;"):
        P.cover(BUILD, {unsited}, x.with_(pins=(unsited,)).pins, x.sites)
    with pytest.raises(Refused, match="pin-missing: toy: no wrapper factory standin_pin:gone"):
        P.arm(AT_BUILD, x.with_(pins=(dataclasses.replace(toy, wrappers="standin_pin:gone"),)).pins, x.sites)


def test_every_pin_and_recorder_role_has_one_site_at_the_supported_build() -> None:
    keys = [(s.build, s.role) for s in H.SITES]
    assert len(keys) == len(set(keys))
    assert set(P.required(CONFIGURATION.build.vllm, R.PINS, H.SITES)) == {p.name for p in R.PINS}
    for role in wrappers(None):
        assert H.site(H.SITES, CONFIGURATION.build.vllm, role).kind == "around"


def first(capture_sizes: tuple[int, ...] = (8, 16), drafting: C.Drafting | None = None) -> A.Header:
    c = CONFIGURATION
    return A.Header(configuration=c.name, vllm=c.build.vllm, libraries={}, devices=(), mode=c.mode,
                    kv_cache_dtype=c.kv_cache_dtype, drafting=drafting, capture_sizes=capture_sizes, engine={},
                    environment={}, pins=(), selectors=None)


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
    with pytest.raises(Refused, match="unrecorded-sampling: request a sets repetition_penalty"):
        s.add(s, request("a", [1], repetition_penalty=1.1))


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
    pins = P.required(c.build.vllm, R.PINS, H.SITES)
    facts = [(r, c.card.drivers[0], major, minor, c.card.sms, pins, c.build.selectors) for r in reversed(range(c.world))]
    e, mode = c.engine, NS(name=c.engine["compilation_config"]["mode"])  # type: ignore[index]
    core = NS(scheduler=None, collective_rpc=lambda f, args: facts, vllm_config=NS(
        speculative_config=NS(method="mtp", num_speculative_tokens=c.drafting.tokens) if c.drafting else None,
        compilation_config=NS(mode=mode, cudagraph_mode=NS(name=e["compilation_config"]["cudagraph_mode"]),  # type: ignore[index]
                              cudagraph_capture_sizes=list(reversed(c.capture_sizes))),
        scheduler_config=NS(max_num_seqs=e["max_num_seqs"], max_num_batched_tokens=e["max_num_batched_tokens"],
                            max_num_scheduled_tokens=e["max_num_scheduled_tokens"],
                            async_scheduling=e["async_scheduling"]),
        cache_config=NS(block_size=e["block_size"], enable_prefix_caching=e["enable_prefix_caching"], cache_dtype="fp8"),
        observability_config=NS(cudagraph_metrics=e["cudagraph_metrics"]), model_config=NS(dtype="torch.bfloat16")))
    environ = {**c.environment, "HOME": "/root"}
    built = {"vllm": c.build.vllm, **c.build.libraries}
    got = T.header(c, core, environ, built, API, R.PINS, H.SITES)  # type: ignore[arg-type]
    assert got.pins == pins and "HOME" not in got.environment and len(got.devices) == c.world
    A.served(A.parse(A.write(got)), c, pins)  # type: ignore[arg-type]
    facts[3] = (*facts[3][:6], None)
    with pytest.raises(Refused, match="build-mismatch: the ranks armed the canonical top-k selectors of sources "):
        T.header(c, core, environ, built, API, R.PINS, H.SITES)  # type: ignore[arg-type]
    facts[3] = (*facts[3][:6], c.build.selectors)
    with pytest.raises(Refused, match="setting-mismatch"):
        A.served(T.header(c, core, {**environ, "NCCL_P2P_DISABLE": "1"}, built, API, R.PINS, H.SITES), c, ())  # type: ignore[arg-type]
    for dtype in ("fp8_e5m2", "fp8_ds_mla"):
        core.vllm_config.cache_config.cache_dtype = dtype
        with pytest.raises(Refused, match=f"setting-mismatch: KV cache {dtype}"):
            T.header(c, core, environ, built, API, R.PINS, H.SITES)  # type: ignore[arg-type]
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
        state = B.KvState(boundary=0, before_step=0, waiting=(B.Held(request=0, outputs=2, preempted=True),),
                          pool=B.Pool(blocks=blocks, null=0, hashes={1: ("ab", 16)}, cache=(("ab", 1), ("cd", (4,))),
                                      more={}, free=(2, 3)), preempted=(0,), rows={1: 0, 4: 0}, parts=parts)
        (where / B.INDEX).write_text(B._index(state))
        assert B.read_boundary(layout, 0) == state
        rows = {(ids, part): data for ids, part, data in B.read_rows(layout, state, 0)}
        for part, view in enumerate(B.buffer_parts(caches, blocks)):
            assert rows[((1, 4), part)] == bytes(view[[1, 4]].numpy().tobytes())


def test_the_plugins_setting_is_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(plugin.ENV, '{"configuration": "x", "store": "/s"}')
    with pytest.raises(Refused, match="configuration-malformed"):
        plugin.register()


GLM = Path(__file__).resolve().parent / "fixtures" / "configs" / "GLM53.config.json"


def test_the_supported_configuration_is_covered_exactly_when_every_pin_it_needs_is_registered_and_armable() -> None:
    data, c = GLM.read_bytes(), CONFIGURATION
    c = dataclasses.replace(c, checkpoint=dataclasses.replace(c.checkpoint, config_sha512=hashlib.sha512(data).hexdigest()))
    needed, build = Dispatch.of(c, describe(data, c.checkpoint, c.world, 0)).pins, c.build.vllm
    assert {R.NCCL_ALGORITHM, R.CANONICAL_DSA_TOPK} <= needed <= set(R.PINS)
    P.cover(build, needed, R.PINS, H.SITES)
    with pytest.raises(Refused, match="pin-missing: kernels name canonical-dsa-topk;"):
        P.cover(build, needed - {R.CANONICAL_DSA_TOPK} | {dataclasses.replace(R.CANONICAL_DSA_TOPK, why="another")},
                R.PINS, H.SITES)
    sites = tuple(s for s in H.SITES if s.role != "dsa-topk-cooperative")
    with pytest.raises(Refused, match="pin-missing: kernels name canonical-dsa-topk;"):
        P.cover(build, needed, R.PINS, sites)
    with pytest.raises(Refused, match="pin-missing: kernels name canonical-dsa-topk, nccl-algorithm;"):
        P.cover(build, needed, tuple(p for p in R.PINS if p is not R.NCCL_ALGORITHM), sites)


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
        "digest": CONFIGURATION.build.selectors}}}))
    monkeypatch.setenv(P.SELECTORS, str(tmp_path))
    built = NS(**{name: (lambda name: lambda *args: calls.append(("built", name, args[-2:])))(name)
                  for name in ("top_k_per_row_prefill", "persistent_topk")})
    monkeypatch.setattr(P._serving_kernel("dsa_topk"), "extension",
                        lambda d: lambda device: built if device.type == "cuda" else None)
    return ops, calls, tmp_path


def arm_supported() -> Any:
    return P.arm(CONFIGURATION, R.PINS, H.SITES)


def test_the_dsa_pin_serves_every_top_k_op_by_the_configurations_selector_build(topk: tuple[NS, list[Any], Path]) -> None:
    ops, calls, _ = topk
    vllms = dict(vars(ops))
    disarm = arm_supported()
    assert hooks_in_force() and P.selectors() == CONFIGURATION.build.selectors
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
    assert dict(vars(ops)) == vllms and P.selectors() is None and not hooks_in_force()


def hooks_in_force() -> bool:
    return H.in_force(H.SITES, CONFIGURATION.build.vllm, R.CANONICAL_DSA_TOPK.roles)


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
    assert dict(vars(ops)) == vllms and P.selectors() is None and not any(k in os.environ for k, _ in R.NCCL)


AT_BUILD = dataclasses.replace(CONFIGURATION, build=dataclasses.replace(CONFIGURATION.build, vllm=BUILD))
NCCL_SITES = (
    H.HookSite(build=BUILD, role="nccl-communicator", module="standin_nccl", attribute="PyNcclCommunicator.__init__",
               kind="pin"),
    H.HookSite(build=BUILD, role="nccl-all-reduce", module="standin_nccl", attribute="CudaCommunicator.all_reduce",
               kind="pin"))


def arm_at() -> Any:
    return P.arm(AT_BUILD, R.PINS, NCCL_SITES)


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
    assert P.armed(BUILD, R.PINS, NCCL_SITES) == ("nccl-algorithm",) and all(os.environ[k] == v for k, v in R.NCCL)
    assert Group(Nccl()).all_reduce(3) == ("nccl", 3)
    with pytest.raises(Refused, match="pin-missing: nccl-algorithm: group tp:0"):
        before.all_reduce(3)
    disarm()
    assert P.armed(BUILD, R.PINS, NCCL_SITES) == () and not any(k in os.environ for k, _ in R.NCCL)
    assert Group(Nccl()).all_reduce(3) == ("custom", 3)


def test_a_variable_the_nccl_pin_sets_set_otherwise_is_refused_before_anything_is_armed(
        nccl: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NCCL_ALGO", "Ring")
    with pytest.raises(Refused, match="setting-mismatch: NCCL_ALGO='Ring'"):
        arm_at()
    assert P.armed(BUILD, R.PINS, NCCL_SITES) == () and os.environ.get("NCCL_PROTO") is None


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
    with pytest.raises(Refused, match="unrecordable-boundary: 1 blocks are held"):
        API.index(NS(blocks=[NS(block_id=0, ref_cnt=0, is_null=True), held]))

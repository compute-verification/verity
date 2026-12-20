"""vLLM with the V2 GPU model runner (`vllm.v1.worker.gpu`): how the recorder and the second engine read and drive it."""

from __future__ import annotations

import dataclasses
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ...advice import Device, Sampling
from ...configuration import Configuration, Drafting, KvFormat, Setting
from ...errors import Refused
from ..api import Arrival, Recording, ServingSettings, StepFacts, Waiting
from ..boundary import PoolIndex

if TYPE_CHECKING:
    import torch

# vLLM's `FinishReason` by value; its other reasons are refused
FINISH: Mapping[int, Literal["stop", "length", "abort"]] = {0: "stop", 1: "length", 2: "abort"}
# vLLM samples greedily below this temperature (`_SAMPLING_EPS`)
GREEDY_BELOW = 1e-5
# vLLM's `SamplingParams` fields that change what a step computes, beside the four the store holds, at their defaults
UNRECORDED: Mapping[str, Any] = {
    "n": 1, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "min_tokens": 0,
    "logprobs": None, "prompt_logprobs": None, "logprob_token_ids": None, "structured_outputs": None,
    "logit_bias": None, "allowed_token_ids": None, "extra_args": None, "thinking_token_budget": None,
    "bad_words": []}  # `SamplingParams.__post_init__` makes an unset bad_words []
KV_CACHE_DTYPE: Mapping[KvFormat, str] = {"bf16": "bfloat16", "fp8": "fp8"}


class V2Runner:
    triton = ("triton.runtime.jit", "JITFunction.run")

    def commit(self) -> str:
        import vllm

        short = re.search(r"\+g([0-9a-f]{7,40})", str(vllm.__version__))
        if short is None:
            raise Refused("build-mismatch", f"vLLM {vllm.__version__} names no commit")
        return short[1]

    def device(self, worker: Any) -> Device:
        import torch

        props = torch.cuda.get_device_properties(worker.device)
        return Device(name=str(props.name), capability=(int(props.major), int(props.minor)),
                      sms=int(props.multi_processor_count))

    def rank(self, worker: Any) -> int:
        return int(worker.rank)

    def ranks(self, core: Any, run: Callable[..., Any], *args: Any) -> list[Any]:
        return list(core.collective_rpc(run, args=args))

    def serving_settings(self, core: Any) -> ServingSettings:
        vc = core.vllm_config
        spec, sc, cc = vc.speculative_config, vc.scheduler_config, vc.compilation_config
        return ServingSettings(
            kv_format=_kv_format(vc),
            drafting=None if spec is None else Drafting(method=str(spec.method), tokens=int(spec.num_speculative_tokens)),
            capture_sizes=() if cc.cudagraph_mode is None or cc.cudagraph_mode.name == "NONE"
            else tuple(sorted(cc.cudagraph_capture_sizes)),
            engine={"async_scheduling": bool(sc.async_scheduling), "max_num_seqs": int(sc.max_num_seqs),
                    "max_num_batched_tokens": int(sc.max_num_batched_tokens),
                    "max_num_scheduled_tokens": int(sc.max_num_scheduled_tokens),
                    "max_model_len": int(vc.model_config.max_model_len),
                    "num_gpu_blocks_override": vc.cache_config.num_gpu_blocks_override,
                    "block_size": int(vc.cache_config.block_size),
                    "enable_prefix_caching": bool(vc.cache_config.enable_prefix_caching),
                    "cudagraph_metrics": bool(vc.observability_config.cudagraph_metrics),
                    "compilation_config": {"mode": str(cc.mode.name), "cudagraph_mode": str(cc.cudagraph_mode.name)}})

    def arrival(self, request: Any) -> Arrival:
        sp = request.sampling_params
        if sp is None:
            raise Refused("setting-mismatch", f"request {request.request_id} has no sampling parameters")
        if moved := [k for k, v in UNRECORDED.items() if getattr(sp, k) != v]:
            raise Refused("sampling-unrecorded", f"request {request.request_id} sets {', '.join(moved)}")
        return Arrival(request_id=request.request_id, tokens=tuple(map(int, request.all_token_ids)),
                       sampling=Sampling.GREEDY if float(sp.temperature) < GREEDY_BELOW else Sampling.RANDOM,
                       temperature=float(sp.temperature), top_k=int(sp.top_k), top_p=float(sp.top_p),
                       min_p=float(sp.min_p), seed=sp.seed, cache_salt=getattr(request, "cache_salt", None))

    def wrappers(self, recording: Recording) -> Mapping[str, Callable[[Any], Any]]:
        def core_add(original: Any) -> Any:
            def add_request(core: Any, *a: Any, **kw: Any) -> Any:
                recording.adopt(core)
                return original(core, *a, **kw)
            return add_request

        def core_step(original: Any) -> Any:
            def step(core: Any) -> Any:
                if not recording.due(core):
                    return original(core)
                if core.batch_queue:                # drain what is in flight, scheduling nothing
                    core.scheduler.has_requests = lambda: False
                    try:
                        return original(core)
                    finally:
                        del core.scheduler.has_requests
                recording.boundary()
                return original(core)
            return step

        def new_blocks(original: Any) -> Any:
            def get_new_blocks(pool: Any, *a: Any, **kw: Any) -> Any:
                blocks = original(pool, *a, **kw)
                recording.handed_out(pool, [b.block_id for b in blocks])
                return blocks
            return get_new_blocks

        def add(original: Any) -> Any:
            def add_request(scheduler: Any, request: Any, *a: Any, **kw: Any) -> Any:
                if (trace := recording.trace_of(scheduler)) is not None and request.request_id not in scheduler.requests:
                    trace.arrive(self.arrival(request))
                return original(scheduler, request, *a, **kw)
            return add_request

        def schedule(original: Any) -> Any:
            def schedule(scheduler: Any, *a: Any, **kw: Any) -> Any:
                output = original(scheduler, *a, **kw)
                if (trace := recording.trace_of(scheduler)) is not None and output.total_num_scheduled_tokens > 0:
                    trace.schedule(id(output), output.num_scheduled_tokens)
                return output
            return schedule

        def update(original: Any) -> Any:
            def update_from_output(scheduler: Any, output: Any, runner: Any, *a: Any, **kw: Any) -> Any:
                trace = recording.trace_of(scheduler)
                if trace is None or id(output) not in trace.pending:
                    return original(scheduler, output, runner, *a, **kw)
                # read before vLLM's update, which cuts a finishing request's tokens in this list
                sampled = {r: len(t) for r, t in zip(runner.req_ids, runner.sampled_token_ids or ())}
                trace.updating = True
                try:
                    outputs = original(scheduler, output, runner, *a, **kw)
                finally:
                    trace.updating = False
                step = trace.ran(id(output), _step(output, runner, sampled))
                finished = []
                for client in (outputs or {}).values():
                    for o in client.outputs:
                        trace.emit(step, o.request_id, map(int, o.new_token_ids))
                        if o.finish_reason is not None:
                            finished.append((o.request_id, int(o.finish_reason)))
                for r, reason in finished:
                    trace.finish(r, step, FINISH.get(reason))
                return outputs
            return update_from_output

        def finish(original: Any) -> Any:
            def finish_requests(scheduler: Any, request_ids: Any, finished_status: Any, *a: Any, **kw: Any) -> Any:
                done = original(scheduler, request_ids, finished_status, *a, **kw)
                # an error finish inside the update reaches the trace through the update's outputs
                if (trace := recording.trace_of(scheduler)) is not None and not trace.updating:
                    for r in done or ():
                        trace.finish(r.request_id, trace.scheduled - 1, FINISH.get(int(r.get_finished_reason())))
                return done
            return finish_requests

        return {"engine-core-add-request": core_add, "engine-core-step": core_step,
                "engine-core-step-batch-queue": core_step, "block-pool-new-blocks": new_blocks,
                "scheduler-add-request": add, "scheduler-schedule": schedule,
                "scheduler-update-from-output": update, "scheduler-finish-requests": finish}

    def block_pool(self, core: Any) -> Any:
        sched = core.scheduler
        if sched.scheduler_config.policy != "fcfs" or sched.connector is not None \
                or core.vllm_config.parallel_config.data_parallel_size != 1:
            raise Refused("setting-mismatch", "a boundary requeues one engine's waiting requests in arrival order: it "
                                              "needs the FCFS policy, no KV connector and one data-parallel engine")
        return sched.kv_cache_manager.block_pool

    def index(self, pool: Any) -> PoolIndex:
        if held := [b.block_id for b in pool.blocks if b.ref_cnt and not b.is_null]:
            raise Refused("boundary-unrecordable", f"{len(held)} blocks are held at a boundary (block {held[0]} first)")
        free, b = [], pool.free_block_queue.fake_free_list_head.next_free_block
        while b is not None and b is not pool.free_block_queue.fake_free_list_tail:
            free.append(b.block_id)
            b = b.next_free_block
        return PoolIndex(blocks=len(pool.blocks), null=pool.null_block.block_id,
                    hashes={b.block_id: (b._block_hash.hex(), b._block_hash_num_tokens) for b in pool.blocks
                            if b._block_hash is not None},
                    cache=tuple((h.hex(), v.block_id if hasattr(v, "block_id") else tuple(v))
                                for h, v in pool.cached_block_hash_to_block._cache.items()),
                    more={i: tuple(sorted(h.hex() for h in hs)) for i, hs in pool.cached_block_hashes_by_block.items()},
                    free=tuple(free))

    def stop(self, core: Any) -> tuple[tuple[Waiting, ...], tuple[str, ...]]:
        sched = core.scheduler
        if sched.skipped_waiting:
            raise Refused("boundary-unrecordable", "requests outside the waiting queue at a boundary")
        now = time.monotonic()
        while sched.running:
            sched._preempt_request(sched.running.pop(), now)
        waiting = list(sched.waiting)
        sched.waiting.remove_requests(waiting)
        order = {r: i for i, r in enumerate(sched.requests)}
        for r in sorted(waiting, key=lambda r: order[r.request_id]):
            sched.waiting.add_request(r)
        return (tuple(Waiting(request=r, request_id=r.request_id, outputs=int(r.num_output_tokens),
                              preempted=r.status.name == "PREEMPTED") for r in sched.waiting),
                tuple(sched.reset_preempted_req_ids))

    def kv(self, worker: Any) -> tuple[list[torch.Tensor], int]:
        runner = worker.model_runner
        return list(runner.kv_caches), int(runner.kv_cache_config.num_blocks)

    def arguments(self, configuration: Configuration, checkpoint: Path) -> dict[str, Any]:
        from vllm.engine.arg_utils import EngineArgs

        c = configuration
        if unknown := sorted(set(c.engine) - {f.name for f in dataclasses.fields(EngineArgs)}):
            raise Refused("configuration-malformed", f"{c.name}.engine: {', '.join(unknown)}: no vLLM engine argument")
        drafting = None if c.drafting is None else {"method": c.drafting.method,
                                                    "num_speculative_tokens": c.drafting.tokens}
        engine: dict[str, Setting] = {k: dict(v) if isinstance(v, Mapping) else v for k, v in c.engine.items()}
        return {**engine, "model": str(checkpoint), "tensor_parallel_size": c.world,
                "kv_cache_dtype": KV_CACHE_DTYPE[c.kv_cache_dtype], "speculative_config": drafting}

    def engine(self, arguments: Mapping[str, Any]) -> Any:
        from vllm import LLM

        return LLM(**arguments)

    def core(self, llm: Any) -> Any:
        return llm.llm_engine.engine_core.engine_core

    def watch(self, core: Any, scheduled: Callable[[Mapping[str, tuple[int, int]]], None]) -> None:
        scheduler = core.scheduler
        schedule = scheduler.schedule

        def watched(*args: Any, **kwargs: Any) -> Any:
            out = schedule(*args, **kwargs)
            scheduled({r: (scheduler.requests[r].num_computed_tokens - n, n) for r, n in out.num_scheduled_tokens.items()})
            return out

        scheduler.schedule = watched

    def add(self, llm: Any, request_id: str, prompt: Sequence[int], sampling: tuple[float, int, float, float],
            seed: int | None, emitted: Sequence[int], *, cache_salt: str | None = None) -> str:
        from vllm import SamplingParams

        temperature, top_k, top_p, min_p = sampling
        model_len = llm.llm_engine.vllm_config.model_config.max_model_len
        inputs: dict[str, Any] = {"prompt_token_ids": list(prompt)}
        if cache_salt is not None:
            inputs["cache_salt"] = cache_salt
        internal = llm.llm_engine.add_request(
            request_id, inputs,
            SamplingParams(temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p, seed=seed, ignore_eos=True,
                           max_tokens=model_len - len(prompt)))
        if emitted:
            self.core(llm).scheduler.requests[internal].append_output_token_ids(list(emitted))
        return str(internal)

    def requests(self, core: Any) -> list[str]:
        return list(core.scheduler.requests)

    def abort(self, llm: Any, request_ids: Sequence[str]) -> None:
        llm.llm_engine.abort_request(list(request_ids), internal=True)

    def step(self, llm: Any) -> None:
        llm.llm_engine.step()

    def close(self, llm: Any) -> None:
        llm.llm_engine.engine_core.shutdown()

    def restore(self, pool: Any, index: PoolIndex) -> None:
        from vllm.v1.core.block_pool import BlockHashToBlockMap
        from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue

        if len(pool.blocks) != index.blocks or pool.null_block.block_id != index.null or \
                pool.get_num_free_blocks() != len(pool.blocks) - 1:
            raise Refused("values-unavailable", f"the replay's block pool ({len(pool.blocks)} blocks) is not the served one "
                                        f"({index.blocks} blocks) with no block held")
        blocks = pool.blocks
        for b in blocks:
            b.reset_hash()
        for b, (h, n) in index.hashes.items():
            blocks[b]._block_hash, blocks[b]._block_hash_num_tokens = bytes.fromhex(h), n
        cache = BlockHashToBlockMap()
        for h, v in index.cache:
            cache._cache[bytes.fromhex(h)] = blocks[v] if isinstance(v, int) else {b: blocks[b] for b in v}
        pool.cached_block_hash_to_block = cache
        pool.cached_block_hashes_by_block = {b: {bytes.fromhex(h) for h in hs} for b, hs in index.more.items()}
        pool.free_block_queue = FreeKVCacheBlockQueue([blocks[b] for b in index.free])

    def pad(self, worker: Any, launch_tokens: int | None) -> None:
        manager = worker.model_runner.cudagraph_manager
        if launch_tokens is None:
            del manager.dispatch
            return
        from vllm.config import CUDAGraphMode
        from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

        rank = self.rank(worker)

        def dispatch(num_reqs: int, num_tokens: int, uniform_token_count: int | None, num_active_loras: int,
                     max_query_len: int | None = None, num_ubatches: int = 1) -> Any:
            if num_tokens > launch_tokens:
                raise Refused("launch-diverged", f"rank {rank}: {num_tokens} tokens, served at {launch_tokens}")
            return BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=launch_tokens, num_reqs=num_reqs,
                                            num_active_loras=num_active_loras, num_ubatches=num_ubatches)

        manager.dispatch = dispatch


def _kv_format(vc: Any) -> KvFormat:
    """vLLM's KV cache dtype as the configuration names it (`KV_CACHE_DTYPE`), ``auto`` over a bfloat16 model bf16."""
    dtype = str(vc.cache_config.cache_dtype)
    if dtype == "auto" and str(vc.model_config.dtype) == "torch.bfloat16":
        dtype = KV_CACHE_DTYPE["bf16"]
    named = [k for k, v in KV_CACHE_DTYPE.items() if v == dtype]
    if named:
        return named[0]
    raise Refused("setting-mismatch", f"KV cache {dtype} with model dtype {vc.model_config.dtype}")


def _step(output: Any, runner: Any, sampled: Mapping[str, int]) -> StepFacts:
    cached = output.scheduled_cached_reqs
    stats = runner.cudagraph_stats
    mode = None if stats is None else str(stats.runtime_mode)
    return StepFacts(
        rows=tuple(runner.req_ids), scheduled={r: int(n) for r, n in output.num_scheduled_tokens.items() if n},
        start={**{r.req_id: int(r.num_computed_tokens) for r in output.scheduled_new_reqs},
               **dict(zip(cached.req_ids, map(int, cached.num_computed_tokens)))},
        first={r.req_id for r in output.scheduled_new_reqs} | set(cached.resumed_req_ids),
        preempted=tuple(sorted(output.preempted_req_ids or ())),
        drafts={r: len(d) for r, d in (output.scheduled_spec_decode_tokens or {}).items() if d}, sampled=sampled,
        launch_tokens=None if stats is None else int(stats.num_padded_tokens),
        full_graph=mode if mode is not None and mode.rpartition(".")[2] not in ("NONE", "PIECEWISE") else None)

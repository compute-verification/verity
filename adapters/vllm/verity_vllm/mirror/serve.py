"""vLLM's engine in this process, what fixes its program, and what the program is checked against after a run: what was asked,
what the scheduler decided, and what the model made. What the program does not express is refused by name."""
import dataclasses, os
from typing import Any
from ..errors import Refused, where

ENVIRONMENT = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_CPU_OMP_THREADS_BIND": "nobind"}
# What the program needs of an engine. An argument may repeat one of these and not change it.
FIXED = dict(enable_chunked_prefill=True, async_scheduling=False, enforce_eager=True)
# The sampling parameters the program expresses, and those that change nothing it computes.
EXPRESSED = {"n", "presence_penalty", "frequency_penalty", "repetition_penalty", "temperature", "top_p", "top_k", "min_p", "seed",
             "stop_token_ids", "ignore_eos", "max_tokens", "min_tokens", "logprobs", "logit_bias"}
TEXT = {"detokenize", "skip_special_tokens", "spaces_between_special_tokens", "include_stop_str_in_output", "output_kind", "stream_interval",
        "skip_clone", "output_text_buffer_length", "_eos_token_id", "_all_stop_token_ids", "flat_logprobs"}


@dataclasses.dataclass
class Request:
    """A prompt's tokens and vLLM's own `SamplingParams`. It arrives before engine step `step`. If it is still there before
    step `leaves`, it leaves."""
    prompt: list
    sampling: Any
    step: int = 0
    leaves: int | None = None


@dataclasses.dataclass(frozen=True)
class Room:
    """What the program has room for, fixed with it. A request with n samples takes n places."""
    requests: int
    steps: int = 32
    random: bool = False
    cut: bool = False  # top-k and top-p
    min_p: bool = False
    penalties: bool = False
    processors: bool = False  # a least number of tokens, and logit bias
    logprobs: int = 0
    stops: int = 4  # stop tokens for each request, its end-of-text tokens among them
    leave: bool = True  # requests may leave before they finish: a client goes away, or a stop string ends the reply


def engine(arguments):
    """vLLM's engine, in this process."""
    os.environ.update(ENVIRONMENT)
    from vllm import EngineArgs, LLMEngine
    for name, value in FIXED.items():
        if arguments.get(name, value) != value:
            raise Refused("setting-mismatch", f"{name}={arguments[name]!r} is not expressed")
    return LLMEngine.from_engine_args(EngineArgs(**{**arguments, **FIXED}))


def settings(llm, layers, room):
    """What the program is fixed by, as the engine has it."""
    c = llm.vllm_config
    s, cache, spec = c.scheduler_config, c.cache_config, c.speculative_config
    for ok, what in ((c.parallel_config.world_size == 1, "a model split over several workers"), (s.policy == "fcfs", f"the policy {s.policy}"),
                     (c.lora_config is None, "LoRA"), (spec is None or spec.method == "ngram", "drafts from a model"),
                     (c.model_config.runner_type == "generate", f"the runner {c.model_config.runner_type}")):
        if not ok:
            raise Refused("setting-mismatch", f"{what} is not expressed")
    check_caches(llm.engine_core.engine_core.scheduler.kv_cache_config, s.max_num_seqs, c.model_config.max_model_len, cache, spec)
    runner = llm.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    vocab = c.model_config.get_vocab_size()
    out = {"requests": room.requests, "positions": c.model_config.max_model_len, "layers": layers, "vocab": vocab, "budget": s.max_num_batched_tokens,
           "max_running": s.max_num_seqs, "blocks": cache.num_gpu_blocks - 1,  # vLLM keeps one block back as the null block
           "block_size": cache.block_size, "threshold": s.long_prefill_token_threshold, "steps": room.steps}
    asks = {"random": room.random, "prefix": cache.enable_prefix_caching, "cut": room.cut, "min_p": room.min_p, "penalties": room.penalties,
            "processors": room.processors, "top": room.logprobs, "ends": room.stops, "leave": room.leave,
            "split": runner.reorder_batch_threshold,
            "spec": spec and (spec.num_speculative_tokens, spec.prompt_lookup_min, spec.prompt_lookup_max)}
    return out | {k: v for k, v in asks.items() if v}


def check_caches(config, running, positions, cache, spec):
    """The program counts the blocks of one cache, which holds every token of a request. vLLM counts others for a layer with
    a window or a state. That changes nothing as long as they cannot run out."""
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
    specs = [g.kv_cache_spec for g in config.kv_cache_groups]
    if len(specs) == 1 and isinstance(specs[0], FullAttentionSpec):
        return
    state = any(isinstance(s, MambaSpec) for s in specs)
    if cache.enable_prefix_caching:
        raise Refused("setting-mismatch", "prefix caching with windows or states is not expressed")
    if state and spec:
        raise Refused("setting-mismatch", "drafts with states are not expressed")
    most = running * len(specs) * -(-positions // cache.block_size)
    if config.num_blocks - 1 < most:
        raise Refused("setting-mismatch", f"a cache of {config.num_blocks - 1} blocks, which {running} requests could fill: with windows or "
                                          f"states, the program needs {most}")


def check(p, room):
    """Refuse sampling parameters the program does not express or has no room for."""
    from vllm import SamplingParams
    plain = SamplingParams()
    for name in p.__struct_fields__:
        if name not in EXPRESSED | TEXT | ({"stop"} if room.leave else set()) and getattr(p, name) not in (getattr(plain, name), None, []):
            raise Refused("setting-mismatch", f"{name} is not expressed")
    drawn = p.temperature > 0
    for used, has, what in ((drawn, room.random, "random"), (drawn and (p.top_k > 0 or p.top_p < 1), room.cut, "cut"),
                            (drawn and p.min_p > 0, room.min_p, "min_p"), (p.min_tokens or p.logit_bias, room.processors, "processors"),
                            ((p.repetition_penalty, p.frequency_penalty, p.presence_penalty) != (1, 0, 0), room.penalties, "penalties"),
                            ((p.logprobs or 0) != room.logprobs, False, f"logprobs={p.logprobs}")):
        if used and not has:
            raise Refused("setting-mismatch", f"the program was made without room for {what}")


def check_stops(p, room):
    """The same for its stop tokens, which the engine completes from the model's own settings."""
    stops = {*(p.stop_token_ids or ()), p._eos_token_id} - {None}
    if len(stops) > room.stops:
        raise Refused("setting-mismatch", f"{len(stops)} stop tokens, and the program has room for {room.stops}")
    if p.min_tokens and p._all_stop_token_ids != stops:
        raise Refused("setting-mismatch", "min_tokens with a stop token it ignores is not expressed")


def serve(llm, requests):
    """Serve requests given in Python, each before the engine step it asks for."""
    from vllm.inputs import TokensPrompt
    step, k = 0, 0
    while k < len(requests) or llm.has_unfinished_requests():
        while k < len(requests) and requests[k].step <= step:
            llm.add_request(f"r{k}", TokensPrompt(prompt_token_ids=requests[k].prompt), requests[k].sampling)
            k += 1
        for i, r in enumerate(requests[:k]):
            if r.leaves == step:
                llm.abort_request([f"r{i}"])
        llm.step()
        step += 1


def check_all(requests, room):
    for i, r in enumerate(requests):
        with where(f"request {i}"):
            check(r.sampling, room)
    if sum(r.sampling.n for r in requests) > room.requests:
        raise Refused("advice-malformed", f"more than {room.requests} requests")
    if not room.leave and any(r.leaves is not None for r in requests):
        raise Refused("setting-mismatch", "the program was made without room for requests that leave")
    if [r.step for r in requests] != sorted(r.step for r in requests):
        raise Refused("advice-malformed", "requests are given in the order they arrive")


def record(notes, fixed, room, passes=None):
    """All that the program is checked against. `passes` is what the model made in each pass, where its kernels are stated."""
    import torch
    import vllm
    if notes.steps > room.steps:
        raise Refused("advice-malformed", f"the run took {notes.steps} steps, and the program has room for {room.steps}")
    prompts, sampling = zip(*notes.requests)
    for i, p in enumerate(sampling):
        with where(f"request {i}"):
            check_stops(p, room)
    vocab = fixed["vocab"]
    run = {"vllm": vllm.__version__, "torch": torch.__version__, "trace": notes.records, **fixed, "prompts": list(prompts),
           "outputs": notes.outputs, "stops": [r["stops"] for r in notes.records if r["kind"] == "arrive"]}
    if passes is not None:
        run["made"] = passes[:]
    if room.random:
        run |= {"temperatures": [p.temperature for p in sampling], "noise": notes.noise}
    if room.cut:
        run["cut"] = [[p.top_k if p.top_k > 0 else vocab, p.top_p] for p in sampling]
    if room.min_p:
        run["min_p"] = [p.min_p for p in sampling]
    if room.penalties:
        run["penalties"] = [[p.repetition_penalty, p.frequency_penalty, p.presence_penalty] for p in sampling]
    if room.processors:
        run["processors"] = [[p.min_tokens, [float((p.logit_bias or {}).get(t, 0)) for t in range(vocab)]] for p in sampling]
    if room.logprobs:
        run["logprobs"] = notes.likely
    if "spec" in fixed:
        run["drafted"] = [r["drafted"] for r in notes.records if r["kind"] == "step"]
    return run

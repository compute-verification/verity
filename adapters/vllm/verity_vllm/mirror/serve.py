"""Serve requests with vLLM in this process, and keep what the program is checked against: what was asked, what vLLM's
scheduler decided, and what its model made. What the program does not express is refused by name."""
import dataclasses, os
from typing import Any
from ..errors import Refused
from . import schedule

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
    """A prompt's tokens and vLLM's own `SamplingParams`. It arrives before engine step `step`."""
    prompt: list
    sampling: Any
    step: int = 0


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
    vocab = c.model_config.get_vocab_size()
    out = {"requests": room.requests, "positions": c.model_config.max_model_len, "layers": layers, "vocab": vocab, "budget": s.max_num_batched_tokens,
           "max_running": s.max_num_seqs, "blocks": cache.num_gpu_blocks - 1,  # vLLM keeps one block back as the null block
           "block_size": cache.block_size, "threshold": s.long_prefill_token_threshold, "steps": room.steps}
    asks = {"random": room.random, "prefix": cache.enable_prefix_caching, "cut": room.cut, "min_p": room.min_p, "penalties": room.penalties,
            "processors": room.processors, "top": room.logprobs,
            "spec": spec and (spec.num_speculative_tokens, spec.prompt_lookup_min, spec.prompt_lookup_max)}
    return out | {k: v for k, v in asks.items() if v}


def check(requests, room, vocab):
    """Refuse a request the program has no room for or does not express."""
    from vllm import SamplingParams
    plain = SamplingParams()
    if sum(r.sampling.n for r in requests) > room.requests:
        raise Refused("advice-malformed", f"more than {room.requests} requests")
    if [r.step for r in requests] != sorted(r.step for r in requests):
        raise Refused("advice-malformed", "requests are given in the order they arrive")
    for i, r in enumerate(requests):
        p = r.sampling
        for name in p.__struct_fields__:
            if name not in EXPRESSED | TEXT and getattr(p, name) not in (getattr(plain, name), None, []):
                raise Refused("setting-mismatch", f"request {i}: {name} is not expressed")
        drawn = p.temperature > 0
        for used, has, what in ((drawn, room.random, "random"), (drawn and (p.top_k > 0 or p.top_p < 1), room.cut, "cut"),
                                (drawn and p.min_p > 0, room.min_p, "min_p"), (p.min_tokens or p.logit_bias, room.processors, "processors"),
                                ((p.repetition_penalty, p.frequency_penalty, p.presence_penalty) != (1, 0, 0), room.penalties, "penalties"),
                                ((p.logprobs or 0) != room.logprobs, False, f"logprobs={p.logprobs}")):
            if used and not has:
                raise Refused("setting-mismatch", f"request {i}: the program was made without room for {what}")


def serve(llm, fixed, room, requests, passes=None):
    """Serve them all. `passes` is what the model makes in each pass, where its kernels are stated (`fixed_order.watch`)."""
    import torch
    import vllm
    from vllm.inputs import TokensPrompt
    from . import fixed_order
    vocab = fixed["vocab"]
    check(requests, room, vocab)
    first, places = [], []  # each request's first place, and each place's request
    for r in requests:
        first.append(len(places))
        places += [r] * r.sampling.n
    if passes is not None:
        passes.clear(), fixed_order.NOISE.clear()  # vLLM samples once while warming up

    def place(name):
        """vLLM names the i-th child of request r{k} i_r{k}, and adds a suffix of its own."""
        i, _, k = name.split("-")[0].rpartition("_")
        return f"r{first[int(k[1:])] + int(i or 0)}"
    outputs, likely, noise, step, k = {}, {}, [], 0, 0
    with schedule.watch(llm.engine_core.engine_core.scheduler, place) as records:
        ran = lambda: sum(r["kind"] == "step" for r in records)
        while k < len(requests) or llm.has_unfinished_requests():
            while k < len(requests) and requests[k].step <= step:
                llm.add_request(f"r{k}", TokensPrompt(prompt_token_ids=requests[k].prompt), requests[k].sampling)
                k += 1
            before, drawn = ran(), len(fixed_order.NOISE)
            for o in llm.step():
                for c in o.outputs:
                    at = first[int(o.request_id.split("-")[0][1:])] + c.index
                    outputs[at] = list(c.token_ids)
                    if room.logprobs:  # each token's: its own, its rank, and the likeliest by rank
                        likely[at] = [[[t, d[t].logprob, d[t].rank] for t in sorted(d, key=lambda t: (d[t].rank, t != token))]
                                      for token, d in zip(c.token_ids, c.logprobs)]
            if ran() > before:
                noise.append(fixed_order.NOISE[-1] if len(fixed_order.NOISE) > drawn else None)  # None: every row greedy
            step += 1
    sampling = [p.sampling for p in places]
    run = {"vllm": vllm.__version__, "torch": torch.__version__, "trace": records, **fixed, "prompts": [list(p.prompt) for p in places],
           "outputs": [outputs[i] for i in range(len(places))], "stops": stops(records, vocab)}
    if passes is not None:
        run["made"] = passes[:]
    if len(places) > len(requests):
        run["parallel"] = {str(k): r.sampling.n for k, r in zip(first, requests) if r.sampling.n > 1}
    if room.random:
        run |= {"temperatures": [p.temperature for p in sampling], "noise": noise}
    if room.cut:
        run["cut"] = [[p.top_k if p.top_k > 0 else vocab, p.top_p] for p in sampling]
    if room.min_p:
        run["min_p"] = [p.min_p for p in sampling]
    if room.penalties:
        run["penalties"] = [[p.repetition_penalty, p.frequency_penalty, p.presence_penalty] for p in sampling]
    if room.processors:
        run["processors"] = [[p.min_tokens, [float((p.logit_bias or {}).get(t, 0)) for t in range(vocab)]] for p in sampling]
    if room.logprobs:
        run["logprobs"] = [likely[i] for i in range(len(places))]
    if "spec" in fixed:
        run["drafted"] = [r["drafted"] for r in records if r["kind"] == "step"]
    return run


def stops(records, vocab):
    """Each request's one stop token. A request with none gets a number that is no token."""
    out = []
    for r in (r for r in records if r["kind"] == "arrive"):
        if len(r["stops"]) > 1:
            raise Refused("setting-mismatch", f"request {r['request']}: several stop tokens are not expressed")
        if r["sampling"]["min_tokens"] and r["held"] != r["stops"]:
            raise Refused("setting-mismatch", f"request {r['request']}: min_tokens with a stop token it ignores is not expressed")
        out.append(*r["stops"] or [vocab])
    return out

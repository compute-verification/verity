"""Serve a tiny random Llama with vLLM on the CPU and record what its scheduler decided.

Usage: record.py SCENARIO OUT.json, with vLLM built for the CPU. The recorder is `StepTrace`, which this tree's
adapter no longer has. VERITY_WITH_STEP_TRACE names a checkout that does. README.md gives the commit.
"""
import json, os, sys, tempfile

os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_CPU_KVCACHE_SPACE="1", VLLM_CPU_OMP_THREADS_BIND="nobind",
                  HF_HUB_OFFLINE="1", VLLM_USAGE_STATS_ENABLED="0", VLLM_NO_USAGE_STATS="1", PYTHONHASHSEED="0",
                  CUDA_VISIBLE_DEVICES="", VLLM_LOGGING_LEVEL="WARNING")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../integrations/program"))
import random
import torch
from transformers import LlamaConfig, LlamaForCausalLM

VOCAB, LAYERS, EOS = 64, 2, 2
SCENARIOS = {
    # prompts as (length, max_tokens, arrives before engine step)
    "batching": dict(reqs=[(5, 6, 0), (9, 4, 0), (3, 8, 2), (7, 5, 3)], budget=64, seqs=4, blocks=64, threshold=0),
    # As batching, stopping on a token this model is known to produce.
    "stops": dict(reqs=[(5, 6, 0), (9, 4, 0), (3, 8, 2), (7, 5, 3)], budget=64, seqs=4, blocks=64, threshold=0, eos=40),
    "chunked": dict(reqs=[(17, 4, 0), (4, 9, 0), (12, 3, 1), (6, 5, 4)], budget=8, seqs=4, blocks=64, threshold=0),
    "capped": dict(reqs=[(6, 5, 0), (8, 7, 0), (5, 4, 0), (4, 6, 1), (7, 3, 2)], budget=16, seqs=2, blocks=64, threshold=6),
    "preempt": dict(reqs=[(28, 12, 0), (30, 12, 0), (25, 14, 0), (20, 16, 1)], budget=128, seqs=4, blocks=4, threshold=0),
    # Small enough to compute every number of the model in Lean. It runs with the kernels of `fixed_order.py`. The first
    # layer has nothing to add to its input, so a loop needs three.
    "tiny": dict(reqs=[(5, 3, 0), (3, 4, 1)], budget=4, seqs=2, blocks=8, threshold=0, hidden=16, heads=2, positions=16, layers=3, fixed=True),
    # As tiny, with random sampling: one request drawing from vLLM's generator, one with its own seed, and a greedy one.
    # (temperature, seed) for each request. vLLM on the CPU fails when a request with a seed has its prompt split
    # ("CPU Generator does not use offset"), so the seeded one fits in a step.
    "sampled": dict(reqs=[(5, 4, 0), (3, 4, 1), (4, 3, 1)], budget=4, seqs=2, blocks=8, threshold=0, hidden=16, heads=2, positions=16,
                    layers=3, fixed=True, sampling=[(1.3, None), (0.8, 7), (0.0, None)]),
    # As sampled, served in bfloat16.
    "bf16": dict(reqs=[(5, 4, 0), (3, 4, 1), (4, 3, 1)], budget=4, seqs=2, blocks=8, threshold=0, hidden=16, heads=2, positions=16,
                 layers=3, fixed=True, sampling=[(1.3, None), (0.8, 7), (0.0, None)], dtype="bfloat16"),
    # As sampled, with (temperature, seed, top-k, top-p) for each request: one with both, one with only top-k, one
    # with only top-p, and a greedy one.
    "cut": dict(reqs=[(5, 4, 0), (3, 4, 1), (4, 3, 1), (2, 3, 2)], budget=4, seqs=3, blocks=8, threshold=0, hidden=16, heads=2,
                positions=16, layers=3, fixed=True, sampling=[(1.1, None, 5, 0.6), (0.9, 7, 3, 1.0), (1.4, None, 0, 0.35), (0.0, None, 0, 1.0)]),
    # As sampled, with (repetition, frequency, presence) penalties for each request: a greedy one with the first two,
    # one drawing at random with a presence penalty, and a greedy one with none.
    "penalized": dict(reqs=[(5, 6, 0), (4, 6, 1), (3, 5, 1)], budget=4, seqs=2, blocks=8, threshold=0, hidden=16, heads=2, positions=16,
                      layers=3, fixed=True, sampling=[(0.0, None), (1.2, None), (0.0, None)],
                      penalties=[(1.5, 0.4, 0.0), (1.0, 0.0, 0.9), (1.0, 0.0, 0.0)]),
    # As tiny, with vLLM's n-gram speculative decoding: up to two drafts, from n-grams of one or two tokens. Prompts
    # that repeat themselves make drafts that are accepted and drafts that are not.
    "spec": dict(reqs=[(6, 8, 0), (4, 8, 1), (5, 6, 2)], budget=8, seqs=2, blocks=8, threshold=0, hidden=16, heads=2, positions=16,
                 layers=3, fixed=True, spec=(2, 1, 2), repeat={0: [5, 6, 7, 5, 6, 7], 1: [9, 9, 9, 9]}),
    # Greedy, with vLLM's least number of tokens and logit bias for each request: the first would stop after four tokens,
    # the second has two tokens biased, and the third has neither.
    "processed": dict(reqs=[(6, 8, 0), (4, 6, 1), (5, 5, 1)], budget=8, seqs=2, blocks=8, threshold=0, hidden=16, heads=2, positions=16,
                      layers=3, fixed=True, repeat={0: [5, 6, 7, 5, 6, 7], 1: [9, 9, 9, 9]}, processors=[(6, {}), (0, {63: -5.0, 24: 3.0}), (0, {})]),
    # As sampled, with vLLM's log probabilities: of the sampled token and the three likeliest, and the sampled one's rank.
    "logprobs": dict(reqs=[(5, 4, 0), (4, 4, 1), (3, 3, 1)], budget=8, seqs=2, blocks=8, threshold=0, hidden=16, heads=2, positions=16,
                     layers=3, fixed=True, sampling=[(0.0, None), (1.2, None), (0.0, None)], logprobs=3),
    # As cut, with a min-p for two of the requests.
    "min_p": dict(reqs=[(5, 4, 0), (3, 4, 1), (4, 3, 1), (2, 3, 2)], budget=4, seqs=3, blocks=8, threshold=0, hidden=16, heads=2,
                  positions=16, layers=3, fixed=True, sampling=[(1.5, None, 0, 1.0, 0.3), (1.2, None, 0, 1.0, 0.0), (2.0, None, 6, 0.9, 0.1),
                                                                (0.0, None, 0, 1.0, 0.0)]),
    # Parallel sampling: the second request is given with n = 3, so vLLM makes it three children, each drawn at random.
    # Their slots are the three after the first.
    "parallel": dict(reqs=[(5, 4, 0), (4, 4, 1), (4, 4, 1), (4, 4, 1), (3, 3, 2)], budget=8, seqs=4, blocks=8, threshold=0,
                     hidden=16, heads=2, positions=16, layers=3, fixed=True, shared={2: (1, 4), 3: (1, 4)}, parallel={1: 3},
                     sampling=[(0.0, None), (1.3, None), (1.3, None), (1.3, None), (0.0, None)]),
    # As tiny, with prefix caching and room for two blocks of 32. The second request shares the first's first block
    # while the first runs. The third shares it after both have finished, when no running request holds it.
    # `shared` gives, for a request, whose prompt it starts with and for how many tokens.
    "prefix": dict(reqs=[(36, 3, 0), (35, 3, 1), (37, 2, 6)], budget=64, seqs=2, blocks=4, threshold=0, hidden=16, heads=2,
                   positions=64, layers=3, fixed=True, prefix=True, shared={1: (0, 32), 2: (0, 33)}),
}
# The CPU attention kernel takes blocks in multiples of 32 and heads of 32 or more.
POSITIONS, BLOCK = 64, 32


def model(hidden=64, heads=2, positions=POSITIONS, layers=LAYERS, **_):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=hidden, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=1, max_position_embeddings=positions,
                      bos_token_id=1, eos_token_id=EOS, pad_token_id=0, tie_word_embeddings=False, initializer_range=0.5)
    return LlamaForCausalLM(cfg).to(torch.float32)


def engine(sc):
    import vllm
    from vllm import EngineArgs, LLMEngine
    if sc.get("fixed"):
        import fixed_order
        fixed_order.install()
    with tempfile.TemporaryDirectory() as d:
        model(**sc).save_pretrained(d)
        return LLMEngine.from_engine_args(EngineArgs(
            model=d, skip_tokenizer_init=True, dtype=sc.get("dtype", "float32"), max_model_len=sc.get("positions", POSITIONS), block_size=BLOCK,
            max_num_batched_tokens=sc["budget"], max_num_seqs=sc["seqs"], long_prefill_token_threshold=sc["threshold"],
            enable_prefix_caching=sc.get("prefix", False), enable_chunked_prefill=True, async_scheduling=False, enforce_eager=True,
            # vLLM keeps one block back as the null block.
            num_gpu_blocks_override=sc["blocks"] + 1, seed=0, disable_log_stats=True,
            **({"speculative_config": dict(method="ngram", num_speculative_tokens=sc["spec"][0], prompt_lookup_min=sc["spec"][1],
                                          prompt_lookup_max=sc["spec"][2])} if sc.get("spec") else {})))


def settings(sc, requests):
    """What the program is fixed by."""
    return {"requests": requests, "positions": sc.get("positions", POSITIONS), "layers": sc.get("layers", LAYERS), "vocab": VOCAB,
            "budget": sc["budget"], "max_running": sc["seqs"], "blocks": sc["blocks"], "block_size": BLOCK, "threshold": sc["threshold"], **({"steps": sc["steps"]} if "steps" in sc else {})}


def main(name, out):
    sc = SCENARIOS[name]
    run = {"scenario": name, **serve(engine(sc), sc)}
    json.dump(run, open(out, "w"))
    steps = [r for r in run["trace"] if r["kind"] == "step"]
    print(name, "steps", len(steps), "tokens", sum(s["T"] for s in steps), "preempted",
          sum(len(s["preempted"]) for s in steps), "outputs", run["outputs"], "pool", run["header_blocks"])


def serve(llm, sc):
    """Serve a scenario's requests, and give what vLLM decided and made."""
    root = os.environ["VERITY_WITH_STEP_TRACE"]
    sys.path[:0] = [os.path.join(root, "adapters/vllm"), root]
    from verity_vllm.engine.step_trace import StepTrace
    import vllm
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    passes, noise = None, []
    if sc.get("fixed"):
        import fixed_order
        passes, = llm.apply_model(fixed_order.watch)
        fixed_order.NOISE.clear()  # vLLM samples once while warming up
    groups = sc.get("parallel", {})  # the first of n slots: one request vLLM is given with n samples, as its n children

    def slot(r):
        """A request's slot: vLLM names the i-th child of p{k} i_p{k}."""
        r = r.split("-")[0]
        if "_p" in r:
            i, k = r.split("_p")
            return f"r{int(k) + int(i)}"
        return r
    trace = StepTrace(request_id=slot).install(llm)
    drafted = []  # the drafts each step scheduled, by request
    if sc.get("spec"):
        sched = trace.sched
        schedule = sched.schedule

        def scheduled(*a, **k):
            out = schedule(*a, **k)
            drafted.append({slot(r): len(d) for r, d in out.scheduled_spec_decode_tokens.items()})
            return out
        sched.schedule = scheduled
    rng = random.Random(1)
    prompts = [[rng.randrange(3, VOCAB) for _ in range(n)] for n, _, _ in sc["reqs"]]
    for k, p in sc.get("repeat", {}).items():
        prompts[k] = p
    for k, (source, n) in sc.get("shared", {}).items():
        prompts[k][:n] = prompts[source][:n]
    outputs, logprobs, step, k = {}, {}, 0, 0
    while k < len(prompts) or llm.has_unfinished_requests():
        while k < len(prompts) and sc["reqs"][k][2] <= step:
            n = groups.get(k, 1)
            temperature, seed, top_k, top_p, min_p = (*sc["sampling"][k], 0, 1.0, 0.0)[:5] if "sampling" in sc else (0.0, None, 0, 1.0, 0.0)
            repetition, frequency, presence = sc["penalties"][k] if "penalties" in sc else (1.0, 0.0, 0.0)
            least, bias = sc["processors"][k] if "processors" in sc else (0, None)
            llm.add_request(f"p{k}" if n > 1 else f"r{k}", TokensPrompt(prompt_token_ids=prompts[k]),
                               SamplingParams(temperature=temperature, seed=seed, top_k=top_k, top_p=top_p, min_p=min_p, repetition_penalty=repetition,
                                              frequency_penalty=frequency, presence_penalty=presence, logprobs=sc.get("logprobs"), min_tokens=least, logit_bias=bias or None, max_tokens=sc["reqs"][k][1], n=n, detokenize=False,
                                              stop_token_ids=[sc.get("eos", EOS)]))
            k += n
        drawn = len(fixed_order.NOISE) if sc.get("fixed") else 0
        for o in llm.step():
            for c in o.outputs:  # each child's tokens so far, as it makes them
                if o.request_id.startswith("p"):
                    outputs[slot(f"{c.index}_{o.request_id}")] = list(c.token_ids)
            if o.finished:
                if not o.request_id.startswith("p"):
                    outputs[slot(o.request_id)] = list(o.outputs[0].token_ids)
                if sc.get("logprobs"):  # each token's: its own, its rank, and the likeliest by rank
                    logprobs[o.request_id.split("-")[0]] = [
                        [[t, at[t].logprob, at[t].rank] for t in sorted(at, key=lambda t: (at[t].rank, t != token))]
                        for token, at in zip(o.outputs[0].token_ids, o.outputs[0].logprobs)]
        if sc.get("fixed"):
            noise.append(fixed_order.NOISE[-1] if len(fixed_order.NOISE) > drawn else None)  # None: every row greedy
        step += 1
    sched = trace.sched
    run = {"vllm": vllm.__version__, "torch": torch.__version__, "trace": trace.records, **settings(sc, len(prompts)),
           "prompts": prompts, "outputs": [outputs[f"r{i}"] for i in range(len(prompts))], "eos": sc.get("eos", EOS),
           "header_blocks": sched.cache_config.num_gpu_blocks}
    if passes is not None:
        run["made"] = passes
    if sc.get("prefix"):
        run["prefix"] = True
    if groups:
        run["parallel"] = {str(k): n for k, n in groups.items()}
    if "penalties" in sc:
        run["penalties"] = sc["penalties"]
    if sc.get("logprobs"):
        run["logprobs"], run["top"] = [logprobs[f"r{i}"] for i in range(len(prompts))], sc["logprobs"]
    if "processors" in sc:
        run["processors"] = [[least, [bias.get(t, 0.0) for t in range(VOCAB)]] for least, bias in sc["processors"]]
    if sc.get("spec"):
        run["spec"], run["drafted"] = sc["spec"], drafted
    if "sampling" in sc:
        run |= {"random": True, "temperatures": [t for t, *_ in sc["sampling"]], "noise": noise}
        if any(len(s) > 2 for s in sc["sampling"]):
            run["cut"] = [[s[2] or VOCAB, s[3]] for s in sc["sampling"]]  # vLLM's own: no top-k is the vocabulary
        if any(len(s) > 4 for s in sc["sampling"]):
            run["min_p"] = [(*s, 0.0)[4] for s in sc["sampling"]]
    return run


if __name__ == "__main__":
    main(*sys.argv[1:])

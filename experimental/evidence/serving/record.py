"""Serve a tiny random Llama with vLLM on the CPU and record what its scheduler decided.

Usage: record.py SCENARIO OUT.json, and then record.py again OUT.json FOLDER for the program of a run on a model, with vLLM
built for the CPU. Everything but the scenarios is the adapter's own (`verity_vllm.integration`).
"""
import json, os, sys, tempfile

os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_CPU_KVCACHE_SPACE="1", VLLM_CPU_OMP_THREADS_BIND="nobind",
                  HF_HUB_OFFLINE="1", VLLM_USAGE_STATS_ENABLED="0", VLLM_NO_USAGE_STATS="1", PYTHONHASHSEED="0",
                  CUDA_VISIBLE_DEVICES="", VLLM_LOGGING_LEVEL="WARNING")
import random
import case  # sets the path
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from verity_vllm.integration import VerityVLLM
from verity_vllm.mirror import fixed_order, from_torch
from verity_vllm.mirror.model import attentions, entry, export, kind, window
from verity_vllm.mirror.schedule import Notes
from verity_vllm.mirror.serve import Request, Room, check_all, engine, record, serve, settings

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
    # As processed, with several stop tokens for a request: the first stops on its second, and the second would on its
    # second but for its least number of tokens. Each may stop on the model's own as well.
    "ends": dict(reqs=[(5, 8, 0), (3, 9, 1), (4, 6, 1)], budget=4, seqs=2, blocks=8, threshold=0, hidden=16, heads=2, positions=16, layers=3,
                 fixed=True, ends=[[9, 24], [34, 40], []], processors=[(0, {}), (5, {}), (0, {})]),
    # As tiny, with requests that leave: the first while it runs, the second with part of its prompt computed, the third
    # while it waits, and the fourth before the step it arrives for. The last takes the room they leave.
    "leaves": dict(reqs=[(3, 9, 0), (9, 4, 1), (4, 4, 1), (3, 3, 2), (5, 4, 3)], budget=4, seqs=2, blocks=2, threshold=0, hidden=16, heads=2,
                   positions=16, layers=3, fixed=True, leaves=[5, 3, 2, 2, None]),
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
    # A tiny Jamba instead: a Mamba layer that keeps a state of one size, then one that attends. vLLM puts its rows
    # of generated tokens before those of prompts. Prompts are cut into long pieces and short ones, and later requests take the
    # places of finished ones, so their states must start from zero again.
    "state": dict(reqs=[(6, 3, 0), (3, 5, 1), (4, 3, 2), (9, 3, 2), (8, 4, 3), (5, 3, 4)], budget=7, seqs=4, blocks=8, threshold=0, positions=16, fixed=True, jamba=True),
    # As tiny, with prefix caching and room for two blocks of 32. The second request shares the first's first block
    # while the first runs. The third shares it after both have finished, when no running request holds it.
    # `shared` gives, for a request, whose prompt it starts with and for how many tokens.
    "prefix": dict(reqs=[(36, 3, 0), (35, 3, 1), (37, 2, 6)], budget=64, seqs=2, blocks=4, threshold=0, hidden=16, heads=2,
                   positions=64, layers=3, fixed=True, prefix=True, shared={1: (0, 32), 2: (0, 33)}),
}
# The CPU attention kernel takes blocks in multiples of 32 and heads of 32 or more.
POSITIONS, BLOCK = 64, 32


def model(hidden=64, heads=2, positions=POSITIONS, layers=LAYERS, jamba=False, **_):
    torch.manual_seed(0)
    if jamba:
        from transformers import JambaConfig, JambaForCausalLM
        return JambaForCausalLM(JambaConfig(
            vocab_size=VOCAB, hidden_size=16, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            attn_layer_period=2, attn_layer_offset=1, num_experts=1, num_experts_per_tok=1, mamba_d_state=4, mamba_dt_rank=4,
            use_mamba_kernels=False, max_position_embeddings=positions, bos_token_id=1, eos_token_id=EOS, pad_token_id=0,
            tie_word_embeddings=False, initializer_range=0.5)).to(torch.float32)
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=hidden, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=1, max_position_embeddings=positions,
                      bos_token_id=1, eos_token_id=EOS, pad_token_id=0, tie_word_embeddings=False, initializer_range=0.5)
    return LlamaForCausalLM(cfg).to(torch.float32)


def arguments(sc, folder):
    """vLLM's engine arguments for a scenario, with its model saved in `folder`."""
    model(**sc).save_pretrained(folder)
    return dict(
        model=folder, skip_tokenizer_init=True, dtype=sc.get("dtype", "float32"), max_model_len=sc.get("positions", POSITIONS), block_size=BLOCK,
        max_num_batched_tokens=sc["budget"], max_num_seqs=sc["seqs"], long_prefill_token_threshold=sc["threshold"],
        enable_prefix_caching=sc.get("prefix", False),
        # vLLM keeps one block back as the null block.
        num_gpu_blocks_override=sc["blocks"] + 1, seed=0, disable_log_stats=True,
        **({"speculative_config": dict(method="ngram", num_speculative_tokens=sc["spec"][0], prompt_lookup_min=sc["spec"][1],
                                      prompt_lookup_max=sc["spec"][2])} if sc.get("spec") else {}))


def room(sc):
    drawn = sc.get("sampling", ())
    return Room(requests=len(sc["reqs"]), steps=sc.get("steps", 32), random=bool(drawn), cut=any(len(s) > 2 for s in drawn),
                min_p=any(len(s) > 4 for s in drawn), penalties="penalties" in sc, leave="leaves" in sc, processors="processors" in sc, logprobs=sc.get("logprobs", 0),
                stops=1 + max(map(len, sc.get("ends", [[]]))))  # and the model's own


def requests(sc):
    from vllm import SamplingParams
    rng, out, k = random.Random(1), [], 0
    prompts = [[rng.randrange(3, VOCAB) for _ in range(n)] for n, _, _ in sc["reqs"]]
    for i, p in sc.get("repeat", {}).items():
        prompts[i] = p
    for i, (source, n) in sc.get("shared", {}).items():
        prompts[i][:n] = prompts[source][:n]
    while k < len(prompts):
        n = sc.get("parallel", {}).get(k, 1)  # n places are one request with n samples
        temperature, seed, top_k, top_p, min_p = (*sc["sampling"][k], 0, 1.0, 0.0)[:5] if "sampling" in sc else (0.0, None, 0, 1.0, 0.0)
        repetition, frequency, presence = sc["penalties"][k] if "penalties" in sc else (1.0, 0.0, 0.0)
        least, bias = sc["processors"][k] if "processors" in sc else (0, None)
        _, limit, step = sc["reqs"][k]
        out.append(Request(prompts[k], SamplingParams(
            temperature=temperature, seed=seed, top_k=top_k, top_p=top_p, min_p=min_p, repetition_penalty=repetition, frequency_penalty=frequency,
            presence_penalty=presence, logprobs=sc.get("logprobs"), min_tokens=least, logit_bias=bias or None, max_tokens=limit, n=n,
            detokenize=False, stop_token_ids=sc["ends"][k] if "ends" in sc else [sc.get("eos", EOS)], ignore_eos="ends" not in sc), step,
            sc["leaves"][k] if "leaves" in sc else None))
        k += n
    return out


def save(folder, run, program, weights):
    """What `check.py` needs of a run on a model: the run, the program and the model's weights."""
    name = f"{folder}/{run['scenario']}"
    json.dump(run, open(f"{name}.json", "w"))
    open(f"{name}.bin", "wb").write(program)
    weights.astype("<u4").tofile(f"{name}.weights")
    return name


def remake(recorded, folder):
    """Write a recorded run's program again, and its weights. The run itself stays as it was."""
    run = json.load(open(recorded))
    c = case.config(run)

    def write_all(model):
        traces = export(model, c.positions)
        ours = from_torch.Model(c.positions, *traces)
        name = save(folder, run, from_torch.serving(c, ours), ours.numbers)
        if run["scenario"] != "tiny":  # the one whose tokens are also checked alone
            return
        open(f"{name}-token.bin", "wb").write(from_torch.one_token(ours))
        json.dump(list(token_cases(model, traces[0], ours)), open(f"{name}-token.json", "w"))
    sc = SCENARIOS[run["scenario"]]
    fixed_order.install()
    with tempfile.TemporaryDirectory() as d:
        engine(arguments(sc, d)).apply_model(write_all)


def token_cases(model, forward, ours):
    """One token after 2, 7 and as many cached entries as fit. The weights are left out."""
    torch.manual_seed(0)
    flat = lambda ts: [b for t in ts for b in from_torch.bits(t).tolist()]
    rooms = [ours.room(n) for n in ours.caches]
    for n in (2, 7, ours.capacity - 1):
        old = [[torch.randn(heads, min(n, window(m, ours.capacity) - 1), width, dtype=kind(model)) for heads, width in entry(m)]
               for m in attentions(model)]
        with fixed_order.InOrder(), torch.no_grad():
            hidden, new, _ = forward.module()(torch.tensor([5]), torch.tensor([n]), old)
        full = lambda pairs: flat(torch.cat([t[:, :room], torch.zeros(len(t), room - min(room, t.shape[1]), t.shape[2], dtype=t.dtype)], 1)
                                  for t, room in zip(ours.in_order([t for pair in pairs for t in pair]), rooms))
        yield {"inputs": [*full(old), 5, n], "outputs": [*flat([hidden]), *full(new)]}


def main(name, out):
    sc = SCENARIOS[name]
    with tempfile.TemporaryDirectory() as d:
        if sc.get("fixed"):
            run = VerityVLLM(arguments(sc, d), room(sc)).serve(requests(sc)).recorded
        else:  # vLLM's own kernels: only its schedule is described
            llm = engine(arguments(sc, d))
            notes, asks = Notes(), requests(sc)
            check_all(asks, room(sc))
            with notes.of(llm.engine_core.engine_core):
                serve(llm, asks)
            run = record(notes, settings(llm, sc.get("layers", LAYERS), room(sc)), room(sc))
    json.dump({"scenario": name, **run, **({"parallel": sc["parallel"]} if "parallel" in sc else {})}, open(out, "w"))
    steps = [r for r in run["trace"] if r["kind"] == "step"]
    print(name, "steps", len(steps), "tokens", sum(s["T"] for s in steps), "preempted",
          sum(len(s["preempted"]) for s in steps), "outputs", run["outputs"], "pool", run["blocks"])


if __name__ == "__main__":
    remake(*sys.argv[2:]) if sys.argv[1] == "again" else main(*sys.argv[1:])

"""The examples in vLLM as it comes: compiled by Inductor, prefix caching on, vLLM's own kernels for everything that is not
accounted. No file of vLLM's is changed. Its kernels have no program yet, so this checks what the integration adds.

    stock.py reads|multiplies|both    the accounted layers run in the compiled graph, answer each challenge exactly as their programs'
                                      kernels do, and change no token
    stock.py network                  the same releases, delivered at four sets of times, give the same batches
"""
import os, sys, tempfile
import numpy as np
import example, record
import torch
from verity_program import constructions
from verity_vllm.mirror import accounting, serve
from verity_vllm.mirror.schedule import Notes
from verity_vllm.network import gated
from verity.protocols.accounting.network.prover.admission import TickGate

PROMPTS = [5, 6, 7, 8, 9], [11, 12, 13]


def engine(folder, **changes):
    from vllm import EngineArgs, LLMEngine
    os.environ.update(serve.ENVIRONMENT)
    record.model(hidden=64, positions=64, layers=3).save_pretrained(folder)
    llm = LLMEngine.from_engine_args(EngineArgs(model=folder, skip_tokenizer_init=True, dtype="bfloat16", max_model_len=64, block_size=32, **changes))
    c = llm.vllm_config
    assert c.compilation_config.backend == "inductor" and not c.model_config.enforce_eager and c.cache_config.enable_prefix_caching
    return llm


def tokens(llm, run):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    for i, p in enumerate(PROMPTS):
        llm.add_request(f"{run}-{i}", TokensPrompt(prompt_token_ids=p), SamplingParams(temperature=0, max_tokens=8, detokenize=False, ignore_eos=True))
    done = {}
    while llm.has_unfinished_requests():
        done |= {o.request_id: list(o.outputs[0].token_ids) for o in llm.step() if o.finished}
    return [done[k] for k in sorted(done)]


def linear(name):
    with tempfile.TemporaryDirectory() as d:
        plain = tokens(engine(d, max_num_batched_tokens=64), "plain")
    compute = example.LINEAR[name]
    accounting.install(compute)
    with tempfile.TemporaryDirectory() as d:
        llm = engine(d, max_num_batched_tokens=64, quantization="verity")
    model, = llm.apply_model(lambda m: m)
    layers = [m for m in model.modules() if hasattr(m, "verity_fresh")]
    np.seterr(over="raise", invalid="raise")  # vLLM's warm-up ran on whatever was in memory. A real step may not.
    assert len(layers) == 12 and not any(hasattr(m, "weight") for m in layers)
    answers = []
    for seed in (1, 2):
        fresh = np.random.default_rng(seed).integers(0, 1 << 16, compute.fresh)
        layers[0].verity_fresh.copy_(torch.from_numpy(fresh.astype(np.int32)))
        assert tokens(llm, seed) == plain, "the accounted layers changed a token"
        for m in layers:  # the last step has one row for each request
            told = [getattr(m, n) for n, _ in m.verity_answers]
            answers.append([a.clone() for a in told])
            if name != "multiplies":
                assert np.array_equal(constructions.read_on_arrays(m.verity_key, m.verity_encoded, fresh[:constructions.ROWS])[1], told[0].numpy())
    half = len(answers) // 2
    assert all(not torch.equal(a, b) for one, two in zip(answers[:half], answers[half:]) for a, b in zip(one, two)), "an answer ignores its challenge"
    print(f"{name}: compiled, {len(layers)} layers answered both challenges, and the tokens are vLLM's own: {plain}")


def network(_):
    gate, runs = TickGate(example.TICK, hold_s=60), []
    with tempfile.TemporaryDirectory() as d:
        llm = engine(d, max_num_batched_tokens=4, max_num_seqs=2, scheduler_cls=gated(gate))
    asks = record.requests({**example.SCENARIO, "reqs": [(n, m, 0) for n, m, _ in example.RELEASED]})
    for seed in range(4):
        notes = Notes()
        with notes.of(llm.engine_core.engine_core):
            polls = example.deliver(llm, gate, asks, seed, f"run{seed}")
        runs.append((notes.records, notes.outputs))
        print(f"network: delivery {seed} took {polls} polls and {notes.steps} steps, requests starting before steps",
              [r["before_step"] for r in notes.records if r["kind"] == "arrive"])
    assert all(r == runs[0] for r in runs), "the batches depend on when requests were delivered"
    print("network: compiled, and every batch, its order and its tokens are the same in all four")


if __name__ == "__main__":
    (network if sys.argv[1] == "network" else linear)(sys.argv[1])

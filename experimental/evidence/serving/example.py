"""The tiny examples: a small random Llama in vLLM, served five ways. `check.py` runs each program in Lean on what this writes.

    example.py NAME FOLDER
        plain         its own linear layers
        reads         their weights by forced reads
        multiplies    their products forced multiplies
        both          one function that composes the two
        network       its own layers, and network accounting's gate in front of vLLM's scheduler

The verifier here is a random generator. vLLM's environment is as for `record.py`. The five also run in vLLM as it comes,
compiled and with its own kernels: `stock.py`.
"""
import os, random, sys, tempfile
import numpy as np
import record
from verity.protocols.accounting.network.prover.admission import Tick, TickGate
from verity_program import lean
from verity_vllm.integration import VerityVLLM
from verity_vllm.mirror.accounting import BOTH, MULTIPLIES, READS
from verity_vllm.mirror.from_torch import FAMILY

SCENARIO = dict(reqs=[(5, 3, 0), (3, 4, 1)], steps=8, budget=4, seqs=2, blocks=8, threshold=0, hidden=16, heads=2, positions=16, layers=3, fixed=True, dtype="bfloat16")
LINEAR = {"plain": None, "reads": READS, "multiplies": MULTIPLIES, "both": BOTH}
# For the network: a prompt's length, the most tokens, and the bucket the attester released it in.
RELEASED = [(5, 3, 0), (3, 4, 0), (4, 3, 1), (6, 3, 1), (3, 2, 9)]
TICK = Tick(bucket_us=100_000, sat_us=30_000, free_us=40_000)
KEPT = 48  # kernel calls whose values are kept for `check.py`


def deliver(llm, gate, asks, seed, run):
    """The front. Requests, their release records and the watermark reach the server at times of their own."""
    from vllm.inputs import TokensPrompt
    draw, feed, at = random.Random(seed), [], 0
    for n, (ask, (*_, bucket)) in enumerate(zip(asks, RELEASED)):
        when = draw.randrange(12) if seed else 0
        feed.append((when, lambda n=n, b=bucket: gate.take({"key": f"{run}.{n}", "run": run, "n": n, "bucket": b})))
        feed.append((when, lambda n=n, a=ask: llm.add_request(f"{run}.{n}", TokensPrompt(prompt_token_ids=a.prompt), a.sampling.clone())))
    for t in range(max(b for *_, b in RELEASED) + 1):
        at += draw.randrange(4) if seed else 0
        feed.append((at, lambda t=t: gate.take({"run": run, "t": t, "n": sum(b <= t for *_, b in RELEASED)})))
    feed.append((at, lambda: gate.take({"run": run, "end": True})))
    polls = 0
    while feed or llm.has_unfinished_requests():
        now, feed = [f for f in feed if f[0] <= polls], [f for f in feed if f[0] > polls]
        for _, f in now:
            f()
        llm.step()
        polls += 1
    return polls


def network(folder):
    """The same releases delivered three ways. Nothing in the program's inputs, its advice or its outputs may change."""
    sc, gate = {**SCENARIO, "reqs": [(n, m, 0) for n, m, _ in RELEASED], "steps": 12}, TickGate(TICK, hold_s=60)
    model, runs = VerityVLLM(record.arguments(sc, folder), record.room(sc), gate=gate), []
    for seed in range(3):
        with model.running() as notes:
            polls = deliver(model.llm, gate, record.requests(sc), seed, f"run{seed}")
        runs.append(notes.finish())
        print("network: delivery", seed, "took", polls, "polls and", len(runs[-1].steps), "steps")
    assert all(r.case == runs[0].case and r.recorded["trace"] == runs[0].recorded["trace"] for r in runs)
    return model, runs[0]


def main(name, out):
    with tempfile.TemporaryDirectory() as d:
        if name == "network":
            model, run = network(d)
        else:
            model, draw = VerityVLLM(record.arguments(SCENARIO, d), record.room(SCENARIO), LINEAR[name]), np.random.default_rng(1)
            run = model.serve(record.requests(SCENARIO), lambda step, answers: draw.integers(0, 1 << 16, model.mirror.challenge))
    calls = run.kernels()
    kept = sorted(random.Random(0).sample(range(len(calls)), KEPT))
    ports = run.materialize([calls[i] for i in kept])
    print(f"{name}: tokens {run.tokens}, a program of {len(model.program)} bytes, {len(run.advice)} bits of advice, {model.mirror.challenge} fresh words, "
          f"{model.mirror.answers} answers a step and {model.mirror.said} a token, {len(calls)} kernel calls; {KEPT} of them took {run.replayed} tokens again")
    if os.environ.get("EVERY"):  # hold every kernel call to Lean, not only those kept
        got = lean.compare(model.program, FAMILY.tags, run, calls, unknown=len(model.stored), made=run.case["made"])
        print(f"{name}: every kernel call is Lean's: {lean.exact(got)}, {got['kernels']} calls, {got['gates']} gates")
        assert lean.exact(got)
    tags = FAMILY.tags.index
    record.save(out, {"scenario": f"accounted-{name}", **run.recorded, "tags": FAMILY.tags, "ports": [
        [[[tags(n), k] for n, k in calls[i]], list(p)] for i, p in zip(kept, ports)]}, model.program, model.stored)


if __name__ == "__main__":
    main(*sys.argv[1:])

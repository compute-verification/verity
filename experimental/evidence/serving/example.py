"""The tiny example: a small random Llama, served by vLLM with a forced read and a forced multiply in every linear layer.

    example.py FOLDER    serve it, replay parts of it, and write what `check.py` needs

vLLM's environment is as for `record.py`. The verifier here is a random generator, asked for each challenge as its step
runs. `check.py` runs the program in Lean on what this writes.
"""
import json, sys, tempfile
import numpy as np
import record
from verity_vllm.integration import VerityVLLM
from verity_vllm.mirror.accounting import ForcedMatmul, ForcedReads
from verity_vllm.mirror.from_torch import FAMILY

SCENARIO = dict(reqs=[(5, 3, 0), (3, 4, 1)], steps=8, budget=4, seqs=2, blocks=8, threshold=0, hidden=16, heads=2, positions=16, layers=3, fixed=True, dtype="bfloat16")
# Two multiplies and a block's read.
PARTS = {"multiply": [("step", 3), ("row", 1), ("token", 0), ("forced matmul", 5)],  # next to a copy of the cache
         "prompt": [("step", 1), ("row", 1), ("token", 2), ("forced matmul", 0)],  # with no copy before it
         "read": [("step", 2), ("forced read", 7)]}


def make(accounting=()):
    with tempfile.TemporaryDirectory() as d:
        return VerityVLLM(record.arguments(SCENARIO, d), record.room(SCENARIO), accounting)


def main(folder):
    model, asks = make([ForcedReads(), ForcedMatmul()]), record.requests(SCENARIO)
    program = model.program
    asked, draw = [], np.random.default_rng(1)

    def challenge(step):
        asked.append(step)
        return draw.integers(0, 1 << 16, model.mirror.challenge)
    run = model.serve(asks, challenge)
    assert asked == list(range(len(run.steps))) and model.program is program
    print("steps", [[r[1:] for r in s["rows"]] for s in run.steps], "outputs", run.outputs)
    parts = {}
    for name, where in PARTS.items():
        p = run.replay(where)
        print(name, where, len(p.program), "bytes", len(p.inputs), "inputs", len(p.outputs), "outputs, tokens computed again:", run.replayed)
        parts[name] = {"part": where, "inputs": p.inputs, "outputs": p.outputs, "answered": p.answered}
        open(f"{folder}/accounted-{name}.bin", "wb").write(p.program)
    plain = make().serve(asks)
    numbers = lambda r: np.array([x for s in r.recorded["made"] for h in s["hidden"] for x in h], np.uint32).view(np.float32)
    same = plain.outputs == run.outputs
    print("without accounting", plain.outputs)
    print("program", len(program), "bytes; challenge", model.mirror.challenge, "words a step; answers", model.mirror.answers, "a step and",
          model.mirror.said, "a token; advice", len(run.advice))
    if same:
        a, b = numbers(run), numbers(plain)
        print("hidden numbers", len(a), "of which changed", int((a != b).sum()), "by at most", float(np.abs(a - b).max() / np.abs(b).max()))
    json.dump({"scenario": "accounted", **run.recorded, "tags": FAMILY.tags, "parts": parts}, open(f"{folder}/accounted.json", "w"))
    open(f"{folder}/accounted.bin", "wb").write(program)
    model.stored.tofile(f"{folder}/accounted.weights")


if __name__ == "__main__":
    main(*sys.argv[1:])

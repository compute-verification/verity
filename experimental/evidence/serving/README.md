# vLLM serving as one program

Can the new language describe vLLM's serving loop before the scheduler's decisions are known? [`scheduler.py`](scheduler.py) writes the scheduler and token loop as one program and saves it in [Core's format](../../verity/circuits/README.md#saving-a-program). Lean loads the file with `Program.deserialize`. Advice comes from a recorded run, and the unrolled circuit is compared with the rows vLLM ran.

Python only builds the program. [`frontend.py`](frontend.py) turns ordinary functions of wires into definitions, and never reads, checks or runs one. [`Gates.lean`](Serving/Gates.lean) says what each gate number means.

In the scheduler, model kernels are opaque gates, so this checks which operations ran and what they read. It does not compare numerical outputs. Prefix caching, asynchronous scheduling, speculation, priorities and distributed execution are not expressed.

## What is checked

- **One file, runs of different lengths:** the file depends on the engine's settings and a fixed capacity of 32 steps. The same bytes serve a run of 10 steps and a run of 7. Prompts, lengths, stop tokens and arrivals are inputs.
- **Schedule:** the program computes which requests run, how many tokens each gets and the row order. The trace supplies arrivals, lengths and stops, and the recorded rows it is compared with.
- **Row order:** compared in the model runner's own order, as recorded. The rule is vLLM's: a new request takes the lowest free row, and the last row fills any gap left. It costs no advice.
- **Gate order within a row:** token by token, then layer by layer. vLLM batches tokens and runs layer by layer, so this order is our convention.
- **Named calls:** the recorded steps, rows, tokens and layers are exactly the program's calls with those names. A layer is found in the unrolled circuit by step, row, token and layer. Core's static index refuses branches, so finding one without unrolling is not possible yet.
- **Advice:** Core's `unroll` takes one bit per reached test. [`Decode.lean`](Serving/Decode.lean) produces that word from shorter advice by evaluating the tests that known values settle. It isn't trusted: Core checks the word, and `walk_sound` states what follows.
- **Stop positions:** [`Stops.lean`](Serving/Stops.lean) supplies one position per request in place of one bit per generated token. That the positions recover each run's word is checked on the recorded runs, not proved in general.
- **Speed:** Core follows the wiring back each time it reads a wire, which is too slow here. [`Speed.lean`](Serving/Speed.lean) looks up the wires of each named call and branch once, for any circuit program, and proves its results equal to Core's `execute` and `unroll`.
- **Size:** about 4 kB for the recorded runs, and 13 kB for 256 requests, 131,072 positions, 80 layers and a million steps. The large file is loaded, not run.

These runs test that the program describes vLLM. What a verifier must check about a sampled computation is a separate question.

## A model layer from PyTorch

[`from_torch.py`](from_torch.py) turns a layer traced by PyTorch's exporter into a program of float32 gates. One trace covers every cache length up to a fixed capacity: the length is an input, and the program loops over the entries in use. Operations that only move data become wiring. An operation it does not know is refused.

[`layer.py`](layer.py) traces one layer of a random Llama. The recorded one is 8 wide with room for 16 cached positions. Lean runs the program, and every output bit equals [`fixed_order.py`](fixed_order.py), the same arithmetic written separately as Python loops, at cache lengths 2, 7 and 15.

- **Order of arithmetic:** ours. PyTorch does not promise one. Its own kernels agree to about 1e-7.
- **`exp`:** the C library's, so its last bit can depend on the machine. [`Arith.lean`](Serving/Arith.lean) treats it as one gate, like every float32 operation.
- **Which layer:** Hugging Face's Llama. vLLM's has its own attention code, which has not been traced.
- **Not joined yet:** the scheduler still uses opaque kernels.

## Run it

From `experimental/`, with Lean 4.34.0 and Python 3:

```sh
bash evidence/serving/run.sh
```

It builds the runner, audits the theorems' axioms, compares every recorded run, tries every one-bit change to its stop positions, and checks that wrong settings, advice, traces and files are rejected. Allow two minutes on four cores.

`serving-ops` measures single operations over NAND, such as reading one row of a table or stopping early, and checks their results. `state.py` measures how much earlier state one step reads.

## The recorded runs

`recorded/*.json` come from [`record.py`](record.py): vLLM `d9105ea8001e0a6d77a96327d17515bb5791fb36` built for the CPU, a random two-layer Llama, and `StepTrace` from Verity `6220fa231fd50b6cb65b40a8ace95b73be71a082`. This tree's adapter has a different recorder. `fake.json` is written by hand in [`fake.py`](fake.py) to test the tools.

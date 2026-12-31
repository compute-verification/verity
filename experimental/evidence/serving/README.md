# vLLM serving as one program

Can the new language describe vLLM's serving loop before the scheduler's decisions are known? [`Serve.lean`](Serving/Serve.lean) writes the scheduler and token loop as one program. Advice comes from a recorded run, and the unrolled circuit is compared with the rows vLLM ran.

Model kernels are opaque gates, so this checks which operations ran and what they read. It does not compare numerical outputs. Prefix caching, asynchronous scheduling, speculation, priorities and distributed execution are not expressed.

[`Program.execute` and `Program.unroll`](../../verity/circuits/Program.lean) run the program. This directory adds the scheduler, a decoder for short advice and the comparison with vLLM.

## What is checked

- **Schedule:** the program computes which requests run, how many tokens each gets and the row order. The trace supplies arrivals, lengths and stops, and the recorded rows it is compared with.
- **Row order:** compared in the model runner's own order, as recorded. The rule is vLLM's: a new request takes the lowest free row, and the last row fills any gap left. It costs no advice.
- **Gate order within a row:** token by token, then layer by layer. vLLM batches tokens and runs layer by layer, so this order is our convention.
- **Advice:** Core's `unroll` takes one bit per reached test. [`Decode.lean`](Serving/Decode.lean) produces that word from shorter advice by evaluating the tests that known values settle. It isn't trusted: Core checks the word, and `walk_sound` states what follows.
- **Stop positions:** [`Stops.lean`](Serving/Stops.lean) supplies one position per request in place of one bit per generated token. That the positions recover each run's word is checked on the recorded runs, not proved in general.
- **Tests:** Core branches only on Boolean wires, so every test in the scheduler reads a flag.
- **Speed:** [`Fast.lean`](Serving/Fast.lean) keeps a table of registers at each step and proves its results equal to Core's.
- **Calls:** annotations are dropped before Core sees the program, so recorded calls are not checked yet.

## Run it

From `experimental/`, with Lean 4.34.0 and Python 3:

```sh
bash evidence/serving/run.sh
```

It builds the program, audits the theorems' axioms, compares every recorded run, tries every one-bit change to its stop positions, and checks that wrong settings, advice and traces are rejected. Allow two minutes on four cores.

`serving-ops` measures single operations and `serving-scale` measures program size. `state.py` measures how much state one step reads.

## The recorded runs

`recorded/*.json` come from [`record.py`](record.py): vLLM `d9105ea8001e0a6d77a96327d17515bb5791fb36` built for the CPU, a random two-layer Llama, and `StepTrace` from Verity `6220fa231fd50b6cb65b40a8ace95b73be71a082`. This tree's adapter has a different recorder. `fake.json` is written by hand in [`fake.py`](fake.py) to test the tools.

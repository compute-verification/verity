# vLLM serving as one program

Can the new language describe vLLM's serving loop before the scheduler's decisions are known? [`scheduler.py`](scheduler.py) writes the scheduler and token loop as one program and saves it in [Core's format](../../verity/circuits/README.md#saving-a-program). Lean loads the file with `Program.deserialize`. Advice comes from a recorded run, and the unrolled circuit is compared with the rows vLLM ran.

Python only builds the program. [`frontend.py`](frontend.py) turns ordinary functions of wires into definitions, and never reads, checks or runs one. [`Gates.lean`](Serving/Gates.lean) says what each gate number means.

The five larger runs keep model kernels opaque, so they check which operations ran and what they read. A sixth, smaller run [computes the model too](#the-model-too). Prefix caching, asynchronous scheduling, speculation, priorities and distributed execution are not expressed.

## What is checked

- **One file, runs of different lengths:** the file depends on the engine's settings and a fixed capacity of 32 steps. The same bytes serve a run of 10 steps and a run of 7. Prompts, lengths, stop tokens and arrivals are inputs.
- **Schedule:** the program computes which requests run, how many tokens each gets and the row order. The trace supplies arrivals, lengths and stops, and the recorded rows it is compared with.
- **Row order:** compared in the model runner's own order, as recorded. The rule is vLLM's: a new request takes the lowest free row, and the last row fills any gap left. It costs no advice.
- **Gate order within a row:** token by token, then layer by layer. vLLM batches tokens and runs layer by layer, so this order is our convention.
- **Named calls:** the recorded steps, rows, tokens and layers are exactly the program's calls with those names. A layer is found in the unrolled circuit by step, row, token and layer. Core's static index refuses branches, so finding one without unrolling is not possible yet.
- **Advice:** Core's `unroll` takes one bit per reached test. [`Decode.lean`](Serving/Decode.lean) produces that word from shorter advice by evaluating the tests that known values settle. It isn't trusted: Core checks the word, and `walk_sound` states what follows.
- **Stop positions:** [`Stops.lean`](Serving/Stops.lean) supplies one position per request in place of one bit per generated token. That the positions recover each run's word is checked on the recorded runs, not proved in general.
- [Core traversal](../../verity/circuits/Traversal.lean) caches bounded wire bundles. The [advice decoder](Serving/Speed.lean) uses the same traversal and proves agreement with decoding over the full graph.
- **Size:** about 4 kB for the recorded runs, and 13 kB for 256 requests, 131,072 positions, 80 layers and a million steps. The large file is loaded, not run.

These runs test that the program describes vLLM. What a verifier must check about a sampled computation is a separate question.

## The model too

[`llama.py`](llama.py) puts vLLM's Llama into the same scheduler. PyTorch's exporter traces the layer, last norm and projection of the model vLLM loaded. [`from_torch.py`](from_torch.py) turns each trace into float32 gates. The embedding lookup and the choice of token are written by hand.

The recorded run `tiny` is small enough to compute in full: two requests, two layers, 16 wide with two heads, 13 tokens over 5 steps, with a prompt split across steps. Lean computes all 116,155 gates. The 416 numbers that vLLM's layers produced match bit for bit, and so do its 7 sampled tokens and its rows. The program is 8 kB, and its weights are inputs.

- **Advice:** the sampled tokens, 6 bits each, and nothing else. The prompts, lengths and arrivals are known inputs. The program learns each token bit by bit after computing it, so a wrong token doesn't match.
- **Kernels:** vLLM's C++ kernels round in their own order, so this run replaces them with [`fixed_order.py`](fixed_order.py): linear layers, the rotary embedding, attention and its cache write. The norm is called in a form the exporter can follow. An operation without a stated order is refused. At 32 wide with one head, which both accept, the two sets give the same tokens, and hidden numbers within 8e-7 of the largest one. This says nothing exact about the C++ kernels.
- **What is shared:** attention is one function, run by vLLM and traced. Its arithmetic is then written twice, as Python loops for vLLM and as gates for the program. A mistake in `attend` itself would be in both. Only the comparison with the C++ kernels would show it.
- **One trace, any cache length:** the length is a wire, up to a fixed capacity, and the program loops over the entries in use. The recorded `layer` checks lengths 2, 7 and 15. Operations that only move data become wiring. An operation the translator does not know is refused.
- **`exp`:** the C library's, so its last bit can depend on the machine. [`Arith.lean`](Serving/Arith.lean) treats it as one gate, like every float32 operation.

## Any model

The mirror should not need code for each model. [`model.py`](model.py) traces whatever vLLM loaded: one token through `forward` and `compute_logits`, with each layer's cache as an input. It knows two kinds of attention, the usual one and the compressed one of DeepSeek, and nothing about particular models.

[`survey.py`](survey.py) tries every text generation model in vLLM's registry. Each gets a tiny random configuration, is served by vLLM on the CPU, and is traced. The trace is then run one token at a time and compared with the scores vLLM served. Of 125 names, 56 are traced and agree to within 0.001%. Some names share an implementation: that is 48 of 113. They use 60 kinds of operation. [`recorded/models.json`](recorded/models.json) says what stopped each of the others: mostly a configuration we could not make offline, or a kernel vLLM lacks on the CPU.

These traces are not programs yet. `from_torch.py` translates only the operations Llama uses.

## Checking a run in blocks

The point of the program is to check a real run without repeating it. [`serving-replay`](Serving/ReplayRun.lean) does that for `tiny`. The verifier has the program, the inputs, the weights, the 42 bits of advice and vLLM's record. It never executes the whole model.

1. The advice gives the circuit. Each layer on one token is a block, and so is each choice of token: 33 in all. The verifier computes the 725 gates of the scheduler itself.
2. The record is 839 numbers from vLLM's memory: for each layer and token, the hidden state, key and value, and then the sampled tokens. Later blocks read 679 of them.
3. A block of at most 4,043 gates is recomputed from the record and compared with it.

[`replay_sound`](Serving/Replay.lean) proves that when every block passes, the record belongs to the program's one execution on those inputs. So a false record has a block that fails. The check changes one number and recomputes everything after it honestly, and exactly one block fails: the one that made the number. A changed weight fails every block whose result depends on it.

Core already proves the Boolean case, for any sampled blocks, as [`common_completion`](../../security/Proofs/Protocols/SPOT.lean). `replay_sound` is needed only because these wires carry numbers. It should go once Core's theorem covers other wire values.

What this leaves out: commitments to the record and the weights, choosing which blocks to replay, and the bound that gives. Those are [Core's protocols](../../verity/README.md). The unrolled circuit is still held in memory, and here all blocks are replayed.

## Run it

From `experimental/`, with Lean 4.34.0 and Python 3:

```sh
bash evidence/serving/run.sh
```

It builds the runner, audits the theorems' axioms, compares every recorded run, tries every one-bit change to its stop positions, and checks that wrong settings, advice, traces and files are rejected. It also runs the model and the replay above, with their negative cases. Allow a minute on four cores.

`serving-ops` measures single operations over NAND, such as reading one row of a table or stopping early, and checks their results. `state.py` measures how much earlier state one step reads.

## The recorded runs

`recorded/*.json` come from [`record.py`](record.py): vLLM `d9105ea8001e0a6d77a96327d17515bb5791fb36` built for the CPU, a random two-layer Llama, and `StepTrace` from Verity `6220fa231fd50b6cb65b40a8ace95b73be71a082`. This tree's adapter has a different recorder. `fake.json` is written by hand in [`fake.py`](fake.py) to test the tools. `llama.py` writes `tiny.bin`, `tiny.weights` and the `layer` files, in the same environment.

To survey the models, run `survey.py OUT.json` the same way as `record.py`. It takes about two minutes and needs no recorder.

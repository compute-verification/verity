# Training calibration

**How much does an inference restriction increase the cost of reaching a specified perplexity?**
A policy could make the usual training algorithm expensive while leaving a cheaper one untouched.
We search for that cheaper learner. [Security defines training and states the conjecture](../../experimental/security/README.md#what-counts-as-training).

## Measure progress at a fixed task

Estimate the **unconstrained pre-training frontier** by varying the architecture,
optimizer and schedule at matched compute budgets. At each budget take the lowest
held-out byte perplexity we can replicate. A checkpoint's **equivalent pre-training
compute** $E$ is the budget at which this frontier reaches its perplexity.

$$
\text{Effective compute gain}= E_{\rm final}/E_{\rm start}-1.
$$

The +10%, +100% and +1,000% tasks ask for the perplexity attainable at
$1.1E_{\rm start}$, $2E_{\rm start}$ and $11E_{\rm start}$. Keep actual spending
separate. A short continuation can close a gap left by a weak starting schedule.
Repeat at equal pre-training cost with a [cooled start](PROTOCOL.md#starting-checkpoint-control).

On enwik8 we screen eight recipes, replicate the best two and freeze the
[frontier estimates](PROTOCOL.md#matched-reference-frontier-enwik8-v1).
Select a continuation on the search panel. Confirm it on eight fresh starts.
Each of ten estimates must give at least seven hits. Leave comparisons outside
the measured range unresolved when they could change the verdict.

## Try to break the all-operand conjecture

The [conjecture](../../experimental/security/README.md#the-all-operand-conjecture)
requires a minimum amount of work on jointly hard weights, activations and
running sums. To refute it, exhibit a successful learner and bound the work
touched by every possible hard collection. A [replay from small adapter
factors](../../experimental/security/Proofs/Training/Conjecture.md) can do this without enumerating subsets.

### Inspect a program on CPU

From the repository root with PyTorch and NumPy installed, run

~~~sh
out=$(mktemp -d)
python calibration/learning/run.py build --output "$out/run" --lock lora-4x6,0.003,17 --lock scale-norm,0.01,27
python calibration/learning/run.py replay-bound "$out/run"
~~~

The first command captures a compact circuit description without data or a
GPU. The second [bounds the work](PROTOCOL.md#test-joint-hardness) a jointly
hard collection could touch. Compare `conditional_gate_cap` with `trial_floor`.
A smaller cap is evidence against the conjecture **only if** the same circuit
passes the task and the replay, source counts and reuse assumptions hold.

## Inspect a learning algorithm

Start with [the JAX frontend](../../integrations/jax/README.md) and its installation
commands. A [learner](learning/programs/functional.py) takes a scalar objective and
an Optax transformation. It returns a function of the initial parameters and
optimizer state, frozen inputs and a sequence of batches. A single scan returns
the final state and the loss at each update. Both tracing and training call that
function.

~~~sh
cd calibration/learning
out=$(mktemp -d)
python run.py structure full scale scale-norm-4bit spread gqa experts gru distill rollout --steps 128 --output "$out"
python run.py structure reference --optimizer plain --width 8 --depth 1 --context 4 --batch 1 --steps 1024 --circuit --output "$out"
~~~

The [recipes](learning/experiments/jax_training.py) compose a shared
[byte decoder](learning/programs/decoder.py) with parameter updates, objectives
and optimizers. Each JSON line in `evaluations.jsonl` indexes a compressed tensor
graph. The graph retains one copy of each loop body and records its multiplicity.

~~~sh
python - "$out" <<'PY'
import json, sys
from pathlib import Path
from learning import corpus
from verity_jax import glue

root = Path(sys.argv[1])
run = next(r for r in map(json.loads, (root / "evaluations.jsonl").open()) if r["recipe"] == "scale")
report = corpus.read(root, "jaxprs", run["graph"])
product = next(n for n in report["nodes"] if "matrix" in n)
print(product["matrix"], product["repeats"], glue(report, *product["inputs"]))
PY
~~~

**Circuit scope.** `--circuit` requires complete reference lowering. Try `bigram`
or `reference` with `--optimizer plain` for unclipped SGD. The reference Transformer
takes one-hot bytes, one-hot targets and an additive causal mask as explicit
inputs. It uses tanh GELU, square-root division for normalization and exponentiated
log-softmax for attention. Input preparation is outside the circuit. The ordinary
indexed decoder and AdamW are available for tracing and execution. They still
require additional lowering rules. Gate counts apply only to the compiled program.

**Training check.** With `REPO_RUN_DATA` set to the private development directory,
run the following from this directory.

~~~sh
python run.py fit full scale scale-norm-4bit spread rollout --pretrain 128 --steps 32 --seed 0
~~~

Each recipe starts from the same dense AdamW checkpoint and fresh optimizer state.
Pre-training uses the first 72 million bytes and continuation uses the next 18
million. Reported byte perplexities use a fixed panel from the search half of
validation. The JAX sampler and initialization differ from the historical
PyTorch frontier. Recalibrate before assigning equivalent pre-training compute.
The pinned `frontier`, `continuation` and witness commands retain their original
PyTorch semantics for existing runs.

### Compare against PyTorch

In a PyTorch environment run these commands from `calibration/learning`.

~~~sh
out=$(mktemp -d)
python run.py structure --frontend torch full scale scale-norm-4bit spread gqa experts gru distill rollout --output "$out"
python run.py structure --frontend torch full --optimizer muon --output "$out"
python run.py structure --frontend torch full --width 8 --depth 1 --batch 1 --context 4 --dots --survey --output "$out"
~~~

The first two commands use synthetic inputs and fixed shapes. Each line in
`evaluations.jsonl` points to a compressed tensor graph. Query one from this directory
by passing the output directory as the first argument.

~~~sh
python - "$out" <<'PY'
import json, sys
from pathlib import Path
from learning import corpus
from learning.structure import glue

root = Path(sys.argv[1])
rows = map(json.loads, (root / "evaluations.jsonl").read_text().splitlines())
run = next(r for r in rows if r["recipe"] == "scale")
graph = corpus.read(root, "structures", run["graph"])
nodes = {n["id"]: n for n in graph["nodes"]}
gain = next(n for n in nodes.values() if n.get("requires_grad"))
use = next(n for n in nodes.values() if gain["id"] in n.get("broadcast", {}))
print(gain["input"], use["broadcast"][gain["id"]])
print(glue(graph, use["id"]))
PY
~~~

**What is shared?** At the default shape each gain scalar is broadcast over
32 token positions. Increasing the batch or context changes that factor without
changing the gain vector. `glue` walks back from any collection of tensor IDs to
the nearest matrix products and program inputs, visiting shared operations once.
This exposes possible dependencies. A tensor may contain unused elements, views
may alias and a multi-output operation can overstate dependencies. Tensor widths
alone imply no lower bound on bits communicated.

**What gets counted?** `macs` counts classical products in explicit mm, bmm,
addmm and baddbmm calls across the objective, backward pass, clipping and update.
The two optional Boolean measurements overlap. Never add them.

- `--dots` counts the succinct reference dot circuits for supported products.
  Compare `priced_macs` with `macs`. Bias additions and other glue are excluded.
- `--survey` asks Verity to lower the whole graph. Each unsupported operation
  becomes a free input to the diagnostic count. Inspect `holes` in the saved graph.
  A refusal leaves the count unset. Even a survey with zero holes does not check
  execution correspondence. Use small shapes first.

**What varies?** The [decoder](learning/programs/transformer.py) accepts interchangeable
[blocks](learning/programs/layers.py). The examples cover dense training, channel
gains, coded gains and normalization, distributed low-rank adapters, grouped-query
attention with rotary positions and SwiGLU, top-one expert selection, recurrent
state, distillation and a short REINFORCE rollout with explicit sampling noise.
The last two include the teacher forward pass or repeated prefix computation.
These are structural examples. Only the separate task evaluation measures learning.

[Functional updates](learning/programs/steps.py) use norm clipping at 1 and
Nesterov SGD, AdamW or five-iteration Muon on every trainable matrix with AdamW
on other tensors. The program returns loss, parameters and optimizer state.
Matching input and output paths identify persistent state. Add an example by
composing modules, or call `analyze(fn, *inputs)` directly on a fixed-shape tensor
function with explicit inputs. Keep tensor values and generated graphs private.

Two checks illustrate why the distinction matters. On PyTorch 2.14 CPU with
six layers, width 256, context 256 and batch 64, `scale` trains 7,680 scalars
against 4,856,320 for `full`. It still uses 68.6% of the dense update's matrix
MACs. With `full`, switching from AdamW to Muon adds 14,596,177,920 matrix MACs
per update at batches 1, 4, 16 and 64. The ratio falls from 4.41× to 1.05×.
These are fixed-shape counts. Neither example establishes a slowdown at equal
perplexity.

## Run the experiment

1. [Calibrate the frontier, train and score](PROTOCOL.md). Keep inputs and
   captures private. Use `verity calibrate learning` with an installation from
   this checkout, or invoke `python calibration/learning/run.py` directly.
2. [Add a PyTorch program](PROTOCOL.md#one-program-several-questions).
   Compare actual cost and gain. Search for decoders on the same circuit.
   [Small circuit checks](FIXTURES.md) isolate mistakes in those measurements.
3. [Price a matrix product](learning/witnesses/README.md#why-the-naive-bound-is-large).
   Full joint word prices imply a **1,188,250×** naive matrix capacity bound.
   The [mixed circuit case](learning/witnesses/README.md#unrestricted-gates) allows arbitrary reads of intermediate values.

One counterexample settles a proposed bound. A failed search gives no lower
bound. Freeze revised parameters before testing new program families and larger budgets.

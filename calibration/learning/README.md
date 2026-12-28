# Training calibration

**Can a learner reach a target loss while keeping the cumulative local complexity of its computation low?** Start with one trace below. The [enwik8 study](PROTOCOL.md#the-enwik8-continuation-experiment) asks a separate question about one learner across multiple checkpoints. [Security](../../experimental/security/README.md#what-counts-as-training) states both arguments and their open premises.

## Local complexity of one trace

From the repository root, with Python 3.12 alone, run

~~~sh
python calibration/learning/run.py local
~~~

The learner starts by predicting zero. It fits one constant prediction by majority vote on the labels `101`, reducing the training errors from two to one. Its trace `01101101101` contains two constants, three labels and the six NAND results for $ab \lor c(a \lor b)$. The prediction is the last wire. Emitting it adds no trace bit. This example tests accounting. It measures no held-out improvement.

Fix a Boolean program $F$ before seeing the trace $\tau$. A block selects positions in $\tau$. Starting from scratch with input $x$, $F$ must emit both the positions and their correct values within $c$ units of work. Cover every position at least once. The [definitions](../../experimental/security/Definitions/README.md#local-complexity-of-one-trace) give two separate optimizations.

| JSON field | Minimum over covers |
|---|---|
| `total_bits` | $\Sigma K_F^c(\tau)$, the sum of input lengths. Independent of $k$. |
| `blocks` | $N_F^{c,k}(\tau)$, the number of blocks when each input has at most $k$ bits. |

A `null` means no cover meets that objective's constraints for this $F$. Every program has its own set of possible outputs. Keep the same $F$ for every block and for all runs compared under that program.

With the default $k=8$, each entry below is the pair `(total_bits, blocks)`.

| $F$ | $c=17$ | $c=20$ | $c=26$ |
|---|---|---|---|
| `literal` | (15, 2) | (12, 2) | (12, 2) |
| `replay` | (15, 2) | (15, 2) | (4, 1) |

**Check the arithmetic.** Each NAND, conditional and emitted bit costs one unit. Input `0` selects the whole trace. Prefixes `10` and `11` select literal halves of six and five bits. The halves cost $8+7=15$ input bits in total. Emitting the whole trace takes 19 outputs, including eight bits for the starting position and length.

* `literal` reads all eleven values after the selector. The whole block takes twelve input bits and $1+19=20$ units of work. At $k=8$ the block count still requires two halves.
* `replay` reads the three labels after the selector and recomputes the six NANDs. The whole block takes four input bits and $1+6+19=26$ units of work. Below that budget only the literal halves can cover the trace.

Change the number of groups of three labels, or sweep the programs and budgets. Each group gets a separate prediction. The output is one JSON object per setting.

~~~sh
python calibration/learning/run.py local --labels 101001 --program literal replay --c 26 31 43 --k 7 12
PYTHONPATH=calibration/learning python -m unittest discover -s tests/calibration/learning -p test_local.py
~~~

[Extend the experiment](PROTOCOL.md#local-complexity) to another trace or program. [The implementation](learning/local.py) solves finite examples exactly for its supported programs. A cheap cover can disprove a proposed lower bound on a successful run. A high cost for a few learners cannot establish one.

## Learning across starting checkpoints

How much does an inference restriction increase the cost of reaching a specified perplexity? A policy could make the usual training algorithm expensive while leaving a cheaper one untouched. The following JAX experiments search for that cheaper learner and test joint operand hardness. Their matrix counts and replay bounds do not measure $\Sigma K$.

### Measure progress at a fixed task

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
[frontier estimates](PROTOCOL.md#matched-reference-frontier-enwik8-jax-v2).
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

From the repository root after [installing the JAX training extra](../../integrations/jax/README.md), run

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
python run.py structure full --width 4 --depth 1 --context 2 --batch 1 --steps 1024 --circuit --output "$out"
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

**Circuit scope.** The second command compiles the indexed Transformer,
including embedding lookup, causal attention, normalization, tanh GELU,
cross-entropy, backpropagation, clipping and AdamW. The checkpoint, initial
optimizer state and batches are inputs. The scan returns the final state and
losses. At this tiny shape, 570 static sites describe 1,024 steps and
297,084,022,784 Boolean gates. This is a count for the FP32 reference circuit.
On one repeated-byte enwik8 update the reference and JAX losses both rounded
to 5.5178432. The largest absolute output difference was $1.86\times10^{-8}$.
The [numerical tests](../../tests/integrations/jax/test_learning.py) use synthetic inputs.

Use `structure` alone to study tensor dependencies. For example, at width 32,
depth 6, batch 2 and context 16, the dense and grouped-query decoders each
use 8,454,144 MACs per update. The GRU uses 4,325,376 across 579 matrix calls,
versus 111 calls for dense. A four-action rollout uses 30,457,344 MACs.
These counts include backward products. They leave the cost of routing,
normalization, optimizer arithmetic and other operations open.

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
The `enwik8-jax-v2` frontier and continuation records are versioned together.
The pre-migration programs and measurement protocol are archived in
[the previous checkout](https://github.com/compute-verification/verity/tree/a817d14ad5b/calibration/learning).

## Query full-sized training algorithms

The [ML library](../../library/ml/README.md) defines models and objectives.
These commands trace abstract inputs, compile Boolean circuits and query the
saved dataset on CPU. They require the [JAX installation](../../integrations/jax/README.md).
Run from the repository root.

~~~sh
out=$(mktemp -d)
python calibration/learning/run.py catalog llama405b deepseek-v3 deepseek-v3-all grpo --output "$out"
python calibration/learning/run.py survey "$out" > "$out/survey.jsonl"
~~~

Use `--trace-only` to skip Boolean compilation and `--context` or `--batch`
to vary a workload. All four defaults use FP32. Counts refer to the specified
reference implementations. MACs include backward products. Glue includes
all remaining Boolean computation, including optimizer steps and routing.

| Construction | Workload | Boolean gates | MAC share | Glue share |
|---|---|---:|---:|---:|
| Llama 3 405B | 2,048 × 8,192 tokens | 2.783 × 10²³ | 99.842% | 0.158% |
| DeepSeek-V3, gather expert weights | 1,536 × 4,096 tokens | 9.395 × 10²² | 11.876% | 88.124% |
| DeepSeek-V3, evaluate every expert | same | 1.621 × 10²³ | 99.946% | 0.054% |
| GRPO on Llama | 1 prompt, 4 completions, 2 epochs | 4.727 × 10¹⁹ | 99.785% | 0.215% |

**Why routing matters.** Both MoE programs choose the same eight experts per token.
The first selects weights by scanning the expert table. Its backward circuit
adds each potential contribution to every row and selects the applicable result.
The second computes all 256 expert outputs and mixes only the chosen ones.
It uses **1.73 times as many gates** despite its much smaller glue fraction.
Neither implements production sparse token dispatch. Their difference measures
the implementation sensitivity of the proposed structural statistic.
Even the Llama example misses a 99.9% threshold under these assumptions.

## Query training as a dataset

Save each construction once. Change the [metrics](learning/survey.py) and
rerun just the last command. Each row identifies the shape, update rule,
optimizer, graph and, when available, complete reference circuit.

~~~sh
out=$(mktemp -d)
for opt in adamw plain; do
  python run.py structure full scale spread --width 16 --depth 1 --context 8 --batch 2 --optimizer "$opt" --circuit --output "$out"
done
python run.py structure full --width 16 --depth 1 --context 8 --batch 16 --circuit --output "$out"
python run.py survey "$out" > "$out/survey.jsonl"
~~~

**Boolean work.** For this compiler, the MAC part consists of the Boolean
bodies of sequential fused multiply-adds inside classical dot products,
including backward products. Glue is the complement in the entire update.
The survey weights each body by execution multiplicity, checks the MAC count
against the Jaxpr and reconciles the total with Verity. Wiring and constants
cost zero. `glue_by_primitive` preserves the breakdown. A graph without a
compiled circuit has no Boolean share. Projection-only builds omit glue.

| Updated parameters | Glue with AdamW and clipping | Glue with plain SGD |
|---|---:|---:|
| All | 26.61% | 16.74% |
| Input channel gains | 19.41% | 19.22% |
| Rank-four adapters | 17.81% | 15.82% |

One FP32 reference update, width 16, one layer, two sequences of eight
bytes. Increasing only the batch to 16 reduced the dense AdamW glue share
to 17.05% even as its absolute cost rose from 1.63 to 7.39 billion gates.
A fixed threshold on MAC share would classify the same algorithm differently
at different batch sizes.

**Structure.** For each static product, trace both operands back to prior
products, inputs or loop boundaries. Count distinct intervening tensor values
(`largest_glue_cone` reports the maximum). `max_matrix_consumers` counts the
largest number of such product sites sharing one intervening value. These
overlapping sets describe dependencies, including free views. Never add their
sizes to price the circuit. `max_broadcast` and `max_reduction` measure local
expansion and reduction factors. None of these metrics proves hardness.

Keep learning measurements separate. Compare perplexity or equivalent
pre-training compute only for matched tasks, initialization, data, arithmetic,
update schedule and evaluation panels. A structural trace by itself contains
no observation of learning.

## Where can learning happen?

An **ML circuit** here is a Boolean circuit with a specified decomposition
into classical matrix products and the remaining gates, called glue.
Each product records its dimensions, scalar arithmetic, operand sources
and accumulation order. Glue includes normalization, routing, optimizer
state and any rollout computation. Count each gate once. A value can feed
many products. This description alone imposes no hardness or cost on reuse.

For example, one four-bit gain can change a whole column of activations.
Given the incoming column and that gain, one multiplication per token
reconstructs the column. Charging four new bits at every use would already
overstate this decoder's needs by the number of tokens.

**Candidate extension to the [joint conjecture](../../experimental/security/Proofs/Training/Conjecture.md).**
Allow a selection of distinct operand words and glue output bits. Credit the
union of MACs reading selected words and the glue gates producing selected
bits, once each. Blue conjectures that every successful circuit in the
specified budget admits a selection worth at least $158{,}208{,}556{,}321{,}997$
Boolean gates such that for every nonempty subset $S$ of the selected words (each glue bit is a one-bit word),

$$
X \overset{c,k}{\nrightarrow} S
\quad\text{whenever}\quad
c=5.367\times10^{14},\qquad 2k<|S|.
$$

Here $|S|$ counts distinct bit sources and $X$ contains the permitted starting
information. The arrow asks whether one decoder with at most $c$ gates and
$k$ input bits of run-dependent advice reconstructs those sources on every
allowed input. Red needs a passing circuit and a cheap subset for **every**
selection reaching the floor. Group replay can rule out many selections
at once. Crediting a gain's producing gates leaves its downstream uses
uncredited unless their own operands qualify. This extension is a hypothesis.
The current Lean claim and replay bounds cover forward projections only.

### First paired test

Four CPU starts on enwik8, width 32, six layers, 256 pre-training updates
and eight continuation updates. The table reports the change in search
bits per byte, final minus start. Uncertainty is the sample standard
deviation across starts. Smaller is better.

| Four-bit update | Forward advice bits per replay | Mean change | SD | Improved |
|---|---:|---:|---:|---:|
| Channel gains and normalization | 7,168 | −0.00989 | 0.00733 | 4/4 |
| Same channels plus delayed matrix readout | 7,168 | +1.53296 | 2.51511 | 0/4 |
| Rank-four adapters in six layers | 49,152 | −0.00745 | 0.01371 | 3/4 |

All twelve final-batch checks reproduced the projection inputs and outputs
byte for byte, both whole and in groups of two sequences. The advice
describes the forward pass given the checkpoint, batch and fixed initialization.
It excludes latent optimizer state. One readout run worsened by 5.30 bits
per byte. Retest at a smaller matrix learning rate before generalizing.
These results neither certify internal sums nor establish a task milestone.

~~~sh
for seed in 13 14 15 16; do
  python run.py continuation search --seed "$seed" --width 32 --replay 2 \
    --lock scale-norm-4bit,0.003,8 --lock readout-4bit,0.003,8 \
    --lock lora-6x4-4bit,0.003,8
done
~~~

## Run the experiment

1. [Calibrate the frontier, train and score](PROTOCOL.md). Keep inputs and
   captures private. Use `verity calibrate learning` with an installation from
   this checkout, or invoke `python calibration/learning/run.py` directly.
2. [Add a JAX program](PROTOCOL.md#one-program-several-questions).
   Compare actual cost and gain. Search for decoders on the same circuit.
3. [Price a matrix product](learning/witnesses/README.md#why-the-naive-bound-is-large).
   Full joint word prices imply a **1,188,250×** naive matrix capacity bound.
   The [mixed circuit case](learning/witnesses/README.md#unrestricted-gates) allows arbitrary reads of intermediate values.

One counterexample settles a proposed bound. A failed search gives no lower
bound. Freeze revised parameters before testing new program families and larger budgets.

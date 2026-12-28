# Training experiments

## Local complexity

[Run the CPU example](README.md#local-complexity-of-one-trace) before extending [`learning/local.py`](learning/local.py). It needs only Python 3.12. To cross-check the example with the [Lean Boolean evaluator](../../experimental/verity/circuits/ProgramCode.lean) and [span encoding](../../experimental/security/Definitions/LocalComplexity.lean), put Lean 4.34.0 on PATH and run this from the repository root.

~~~sh
PYTHONPATH=calibration/learning python tests/calibration/learning/lean_local.py
~~~

### Supply a new computation

1. Fix the learning task, success threshold, trace layout, candidate programs $F$ and grid of $c,k$ before evaluating the learner. Varying a public shape changes the program. Compare learners at matched shapes or charge the shape to the input.
2. Record every gate value in execution order, including input gates and unused gates. For a closed [Boolean program](../../experimental/verity/circuits/ProgramCode.lean), include the two constants, every read and every executed NAND. A conditional or output uses an earlier wire. For an actual interactive prover use [its recorded trace](../../experimental/security/Proofs/Period.lean). The task score and trace must describe the same run.
3. Pass a file containing one line of zeros and ones, with its predeclared bit length. For example, the following reproduces the eleven-bit example without running the learner.

~~~sh
dir=$(mktemp -d)
printf '01101101101\n' > "$dir/trace"
python calibration/learning/run.py local --trace "$dir/trace" --length 11 --program literal replay --c 20 26 --k 8
~~~

**Change the learner while holding $F$ fixed.** Swap the order of the two NANDs that invert the first two labels. This fits the same predictor on every triple. For `101`, two intermediate bits change. The [test](../../tests/calibration/learning/test_local.py) checks both programs. Try the second trace.

~~~sh
printf '01101110101\n' > "$dir/other"
python calibration/learning/run.py local --trace "$dir/other" --length 11 --program replay --c 26 --k 8
~~~

The original trace needs four input bits and one block. The second needs fifteen input bits and two blocks. The whole-trace option in `replay` emits the inversion of the first label first, so the second trace requires both literal halves. Adding the other order to $F$ could change the answer. This sensitivity is why calibration must specify $F$ and test several implementations of the same task.

For a file, supply the task score separately. Keep traces and cover inputs private. The JAX `structure` command gives tensor dependencies and counts. A complete Boolean trace for that computation still requires evaluating its Boolean gates in a specified order. A list of tensor values, MAC operands or model outputs alone cannot substitute for it.

### Add a reference program

Each entry yielded by `programs(length)` specifies one finite $F$. A prefix of $x$ chooses a leaf by binary branching. The leaf consumes exactly its payload, evaluates its gates and sends the addressed values. Unused branches halt. There is no free block index.

For example, add the following entry inside `programs` to let $F$ emit either a literal word or two copies of the same word. The only prior information is an even length. Run it with `--program twice` on an even-length input.

~~~python
if length and length % 2 == 0:
    half = length // 2
    refs = tuple(range(2, 2 + half))
    yield "twice", {
        "0": Leaf(length, ((0, tuple(range(2, 2 + length))),)),
        "1": Leaf(half, ((0, refs + refs),)),
    }
~~~

* `Leaf(reads, spans, gates)` numbers constants zero and one as wires 0 and 1, followed by payload wires and then computed wires. Each gate takes a pair of references and computes NAND. Reuse a reference to share a result.
* A span is an absolute start and a tuple of output wire indices. Use sorted, nonempty spans and merge adjacent spans. Different leaves may overlap. Each reached conditional, NAND and output bit costs one unit of work. The output includes the encoded start and length of every span.
* Every payload wire must occur directly in at least one output position. This restriction makes the candidate input at a leaf unique if it exists. The solver reads off that candidate and checks **all** emitted values. It charges the selector and payload anew on every use. This supports a subset of Lean programs.
* `blocks(F, trace)` enumerates every matching nonempty block. `optimum` tries every way to cover the first uncovered position and caches the residual problems. The worst case is exponential. It returns a cost and the selected blocks, or `None` for an impossible cover. Omitting leaves or pruning the search would turn the costs into upper bounds and make a failed search inconclusive.

For the built-in `repeat` program, a leading bit selects literal data or one repeated bit for each block. Test a new $F$ on matching and mismatching traces, and compare the optimizer with [exhaustive enumeration](../../tests/calibration/learning/test_local.py). Keep $F$ fixed across those tests.

## The enwik8 continuation experiment

[Research question and CPU example](README.md) · [Success and cost in Lean](../../experimental/security/README.md#what-counts-as-training)

| Stage | Command after `verity calibrate learning` | Next decision |
|---|---|---|
| [Calibrate](#matched-reference-frontier-enwik8-jax-v2) | `frontier`, then `regrade` | Which perplexity must a learner reach? |
| [Train](#continued-pretraining) | `continuation search`, then `continuation confirm` | Which settings will be fixed before testing? |
| [Score](#continued-pretraining) | `regrade` | Which programs pass the same task on fresh starts? |
| [Test joint hardness](#test-joint-hardness) | `build`, then `replay-bound` | Could any collection be hard enough to meet the conjecture? |

Run from the repository root. Substitute `python calibration/learning/run.py` for
`verity calibrate learning` to use this checkout directly. Only `frontier` and
`continuation` in this table need the two pinned development files. Supply the
directory via `REPO_RUN_DATA` or `--data`. Keep inputs and outputs private.
The loader never opens the final test split.

## Matched reference frontier (enwik8-jax-v2)

Measure unconstrained pretraining on the first 72 million training bytes.
Reserve the next 18 million for continuation. Use the first half of validation
for search and the second for confirmation. Both halves have their own reference
curves. The [score](learning/tasks/enwik8.py) is mean cross-entropy in bits
per byte, reported to six decimals. Byte-level perplexity is two raised to
that score. Averaging scores across seeds gives the log of the geometric mean
perplexity, in base two.

1. Run `verity calibrate learning frontier --recipe 0 --seed 12101` on one
   ROCm device and repeat for recipes 1–7. The [grid](learning/experiments/frontier.py)
   varies width, depth, optimizer, learning rate and schedule. Budgets use a
   [dense MAC estimate](learning/matrices.py) including both attention
   products, rounded to whole updates. Reserve five additional budgets for
   checking interpolation. They enter neither selection nor fitting.
2. Collect the eight rows in `screen.jsonl`. Run
   `verity calibrate learning regrade screen.jsonl`. Rank recipes by mean
   search score at five fixed budgets. Repeat both top recipes on the same four
   fresh seeds, 12201–12204. Save the eight rows in `replica.jsonl`.
3. At each budget keep the better replicated mean. Retain improvements in
   increasing compute order. The [grader](learning/experiments/reference.py)
   constructs this envelope on each panel with all four seeds and again
   omitting each paired seed in turn.

For each envelope, [interpolate](learning/frontier.py) bits per byte against
log compute. Invert the curve at each starting score, multiply its equivalent
pretraining compute by the milestone factor and read off the target. As a
sensitivity check, fit a power law with a constant floor. For a starting score
$y$, fitted floor $E$, exponent $\gamma$ and factor $m$, its target is
$E+(y-E)m^{-\gamma}$. Both estimates must lie within empirical support.
A missing start or target makes that comparison unknown for both methods.

## Continued pretraining

Use the six-block, width-256 decoder after 2,048 AdamW updates. Pair methods
on the same starting weights and continuation batches. The following commands
show one search seed and one confirmation seed for an example locked program.

~~~sh
verity calibrate learning continuation search --device rocm --seed 11401
verity calibrate learning continuation confirm --device rocm --seed 11601 --lock full,0.0003,16
~~~

Use four search seeds (11401–11404 for the specified study). Compare the
default five methods at three learning rates or specify the program grid
before search. Keep the packed rows intact. Fix the program, rate and stopping
point before confirmation. Use one `--lock arm,lr,steps` per candidate on
eight independent starts (11601–11608 for this study). A new selection needs
fresh confirmation. CPU smoke tests use a separate profile with smaller
widths and one eighth the steps. Never pool profiles.

Set `--update-batch` on `continuation` and `build` to vary the number
of sequences per continuation update. Pre-training and validation still
use the original batch. At equal sequence count the same seed selects
the same ordered windows. Compare the total matrix work including the
final merge once. The reference ceiling and uncovered allowance stay
fixed. The matched grader groups runs by continuation batch size.

For a search over different stopping points or rates in one invocation,
use `search --lock spread,0.003,16 --lock scale,0.01,24`. Each lock
reports its terminal score on the search panel. Search allows distinct
settings of the same program. Confirmation allows one setting per program.
An explicit rate must be finite and positive. The default rate grid is fixed.

Collect the emitted JSON lines in separate private files. Score the two
phases against the matched reference without repeating training.

~~~sh
verity calibrate learning regrade replica.jsonl gpu-search.jsonl gpu-confirm.jsonl > scored.json
~~~

For each of the ten estimates count starts at or below the target. Search
requires three of four and confirmation requires seven of eight **on every
estimate**. The successful starts can differ between estimates. A known hit
counts toward both the minimum and maximum possible hits. An unknown counts
only toward the maximum. Pass if every minimum reaches the requirement, miss
if any maximum falls short, and report unresolved otherwise. The ten estimates
test sensitivity to reference choice. They share data and supply no independent
confidence level.

When the first scored checkpoint already passes, use phase `resolution`
on new seeds with the same rates and a common length of 32. It scores every
prefix on the confirmation windows. Append its JSONL as a further argument to
`regrade`. Treat shorter prefixes chosen this way as exploratory.

## Test joint hardness

A passing program challenges the [all-operand conjecture](../../experimental/security/README.md#the-all-operand-conjecture)
if its MACs cannot contain enough jointly hard operands. Use the same program,
update count, batch size and arithmetic as in the learning experiment.

~~~sh
verity calibrate learning build --output adapters --lock lora-4x6,0.003,17
verity calibrate learning replay-bound adapters --sequences 16 --beta 1/2
~~~

The [replay calculation](learning/conjectures/joint.py) splits each batch into
groups of equal size. It supplies the current adapter factors, channel gains or normalization state
and recomputes the forward pass. A replay for one group is also a decoder
for every subset of its operands. The decoder may discard unwanted outputs.
The original checkpoint, text, constants and predetermined randomness are free.

* **Gate budget.** `dot_gates` counts the forward matrix products through the
  output head. Every other operation, including decoding and nonlinearities,
  must fit `remaining_gates`. If the products alone exceed `--c`, the cap
  is null. A positive remainder leaves this proof obligation open.
* **Source bits.** Assume at least 16 distinct source bits per selected
  nonconstant word after deduplication. Within a group each factor entry
  can serve all token positions. Each activation or running sum serves at
  most `max_other_reuse` MACs. The assumed bound includes the base
  projection and its adapter. Justify both assumptions for the actual wiring.
* **Decision.** Under these conditions `conditional_gate_cap` upper-bounds
  the projection gates touched by any jointly hard collection. Compare it
  with the fixed `trial_floor`, 1% of `reference_gates` rounded up. A
  strictly smaller cap only refutes the trial if the program passes and
  the same circuit satisfies all the replay premises. A larger cap is
  inconclusive.

Use a positive number of sequences dividing the continuation batch size.
Smaller groups cost fewer gates but give the decoder more state per token.
The replay analysis supports plain LoRA, channel scaling and deferred readout.
It charges FP32 for each trainable gain or normalization scalar, or four
bits for the discrete offsets of `scale-norm-4bit`. For other
programs [construct an explicit tile cover](#cover-all-three-projection-operands).
The tile search also limits advice per block. The hardness test asks how
many bits reconstruction needs at a specified gate budget.

### Compare directions and precision

For a six-layer rank-$r$ adapter, the two factors across all projections
contain $6 \cdot 16 \cdot 256 \cdot r$ numbers. A coded program fixes their
initialization by seed and learns signed offsets. Two-bit offsets are
multiples of 1/64 and four-bit offsets are multiples of 1/128. Both use
a straight-through gradient. Vary rank at fixed precision, then double
the rank and halve precision to hold forward state size constant. The
second contrast also changes the quantization grid and matrix work.

~~~sh
verity calibrate learning continuation search --device rocm --seed 1 --cooldown 128 \
    --lock lora-6x1-4bit,0.001,768 --lock lora-6x2-2bit,0.001,768 --replay 16
~~~

The optional [replay](learning/witnesses/replay.py) checks the state immediately
before the last update. It packs the offsets, restores a fresh copy and
compares both input tensors and the result of each forward projection
byte for byte, on a full batch versus groups. A mismatch challenges
this decoder. Agreement checks one input and leaves internal sums and
the all-input claim open. No activation or parameter values are returned.

When a single factor word has at least 16 distinct source bits and can
be decoded within the gate budget from its own $b$-bit offset, the strict
inequality $b<16\beta$ excludes that word from any jointly hard collection.
The [conditional cap](learning/conjectures/joint.py) then needs only the
maximum reuse of activations and running sums.

### Delay matrix updates until readout

Can a learner make use of dense gradients without exposing any updated
projection matrix in a subsequent forward pass? With `readout`, collect
gradients at the original checkpoint on every batch. AdamW updates a
separate copy of each matrix, including the embeddings. The learner returns
these copies once, after the last batch. The learning rate supplied in the
lock controls those updates. Each forward pass can be replayed from the
original inputs alone, subject to the gate budget above.

With `readout-4bit`, the same optimizer also updates the four-bit gains
and normalization offsets online at a fixed rate of 0.003. Replay then
requires at most 57,344 extra bits per group. Both programs pay for dense
backpropagation and optimization. The conjecture measures the operands
of forward projections only. A successful decoder says nothing about
the cost of reconstructing the optimizer state or the returned model.

## Challenge the reference

### Starting checkpoint control

Does the gain persist after the starting model has already cooled down?
Use `continuation --cooldown 128` to decay the pre-training learning rate
from 0.001 toward 0.0001 over its last 128 updates with a half cosine.
Keep the same 2,048 updates, text order, continuation optimizer reset and
reference curve. Score each model from its own starting perplexity. The
default has no decay. The grader keeps these starting distributions separate.
A pass on a different distribution cannot settle the original trial.

### Matched text control

Run `continuation control` with the same locks as confirmation on new seeds.
For each start, the program trains twice from the same weights and random
initialization. It uses corresponding byte offsets in two 18-million-byte
intervals, the continuation pool and the tail of the pre-training pool.
The latter was available during pre-training. A particular window may
still be new. Compare `loss` with `prefix_loss` on the same confirmation
panel. The difference measures sensitivity to text source. Exposure and
document distribution both vary. Keep these control scores separate from
the primary grading data.

### Sensitivity to the training horizon

Add `--extended` to a frontier invocation to train for four times the
original budget, retaining all original checkpoints plus ten later ones.
Cosine schedules stretch over the new horizon, so even scores at equal
budgets may change. These rows carry a distinct task identifier. Keep the
original thresholds frozen. Report any extended envelope as a separate
sensitivity analysis, with its own interpolation checks and support.

A checkpoint taken midway through a long schedule may understate what the
same budget buys. Use `frontier --recipe 5 --seed 14201 --horizons 1280 1408 1536`
to train from the same initialization three times, each time ending the
schedule at the indicated budget. Supply budgets from the original grid.
Keep the five interpolation checks out of the fit. Compare estimates from
these independent schedules separately from the frozen reference.

## One program, several questions

Write a JAX program. Run it on one task. Save the measurements privately.
Any comparable program can improve the empirical frontier. A witness search
can use the same observations later. Adding a search never requires editing
the program or repeating training.

| Question | Code |
|---|---|
| Which bytes, batches and validation windows? | [tasks/enwik8.py](learning/tasks/enwik8.py) |
| What updates the predictor? | [programs](learning/programs) and the ordinary [training loop](learning/train.py) |
| Which trials and seeds do we run? | [experiments](learning/experiments) |
| What did we observe? | [corpus](learning/corpus.py) and [population](learning/population.py) |
| How much effective compute was gained? | [frontier](learning/frontier.py) and the frozen [reference protocol](learning/experiments/reference.py) |
| What evidence can we extract? | [matrix shapes](learning/matrices.py) or the shared Verity [compiler adapter](../../integrations/jax/README.md) |
| How cheaply can operands be supplied? | [witnesses](learning/witnesses/README.md) |
| Which conditional bounds survive? | [conjectures](learning/conjectures) |

A baseline and an attack can be the same program. For example, a low-rank
update can improve the measured cost/loss curve and also supply a cheap
reconstruction of some weights. Only the second claim needs a witness.
Keep general circuit arithmetic, definitions and wire lookup in Verity.

### Prepare a continuation without data

~~~sh
verity calibrate learning build --output catalog --steps 17
verity calibrate learning build --output paired --lock full,0.0003,16 --lock spread-dense-first,0.003,17 --lock spread-dense-last,0.003,17
~~~

The first command builds every [program](learning/programs/updates.py) at the
same exposure. Use repeated `--arm` to narrow it. The second uses the same
individual settings as `continuation confirm`. Neither reads text or trains.
The original five methods remain the default training search. Other methods
are opt-in.

| Comparison | What changes |
|---|---|
| `spread`, `lora-5x4`, `lora-3x8`, `local` | Adapt the top 6, 5, 3 or 1 blocks at ranks 4, 4, 8 or 24 |
| `fixed-6x4` vs `spread` | Freeze the first factor and train only the second |
| `spread-dense-first` vs `spread-dense-last` | Move one dense AdamW batch at 0.0003 across the adapter phase |
| `scale`, `scale-norm`, `scale-norm-last` | Rescale activation channels before frozen attention output and feed-forward down projections, optionally fitting LayerNorm too |
| `norm`, `norm-last`, `attn-out-norm-last` | Move learning into normalization, then allow one projection |
| `accumulate` vs `full` | Average gradients across the entire stream before a single clipped update |
| `ternary`, `ternary-top4` | Train sparse ternary deltas on one or four blocks with a straight-through gradient |

The scale programs multiply each channel by a learned scalar before the
projection. Only the final readout folds those scalars into the columns
of the weight matrix. The returned predictor has the original architecture.
The matrix screen leaves these elementwise multiplies and the fold unpriced.
The projection matrices come directly from the starting checkpoint throughout.
A full circuit comparison must include both operations and account for
rounding when the scale is folded.

Steps count **batches**, including the dense batch. The dense phase updates
the base with unmerged factors frozen. The other phase updates factors with
a frozen base. Each phase starts a fresh optimizer. Score these hybrids and
accumulation only at the end. Search at an off-grid length also returns just
the terminal score. In a hybrid, trainable size counts the union across phases.

Each line in `evaluations.jsonl` links a phase schedule to Jaxpr product
shapes, reference dot circuits and a literal projection witness. At width 256,
depth 6, batch 64 and context 256, `build` prices a hypothetical BF16
implementation with FP32 accumulation and an FP32 adapter merge. The
`reference_dot_gates` field covers the dots alone. The current learner
runs in FP32. Applying the BF16 bound to that learner would require a
separate correspondence argument. Use `structure --circuit` for an entire
supported reference computation.

Inspect a single MAC in the second batch of the dense-first program with
`calibration/learning` on the Python path. All indices start at zero.

~~~python
import json
from pathlib import Path
from learning.build import inspect

root = Path("paired")
rows = map(json.loads, (root / "evaluations.jsonl").read_text().splitlines())
row = next(r for r in rows if r["arm"] == "spread-dense-first")
print(inspect(root, row, "blocks.0.qkv", batch=1, token=0, out=0, inner=0))
~~~

The [witness](learning/witnesses/projections.py) maps the actual dot weight
port to an initial view, an advice word or an uncovered word. It spends
advice on the most reused versions first. It charges even initial adapter
words and uses the effective dense weight for ternary layers. A fixed
schedule specifies the wiring before training. Advice values depend on the
run. Tiny synthetic tests observe BF16 reads and check covered bits, including
corruption tests. These checks give no learning verdict.

### Cover all three projection operands

Use `verity calibrate learning projection-cover catalog` on the saved build.
The [decoder search](learning/witnesses/README.md#cover-all-three-projection-operands)
covers weights, activations and running sums with tiles. It can also expose
a cheaper encoding than the one assumed by a proposed lower bound.

### Compare completed runs

Use a new private directory for each import. Inputs are the existing enwik8-jax-v2
sweep and continuation JSON lines, including packed worker output.

~~~sh
verity calibrate learning collect study screen.jsonl replica.jsonl gpu-search.jsonl gpu-confirm.jsonl early.jsonl
verity calibrate learning envelope study > frontier.jsonl
verity calibrate learning dot-bounds study --c 64000000 --fma 12615 --qw 1 --qa 1 > dots.jsonl
~~~

The import retains original records including failures. It excludes reserved
check budgets from analysis. For each model shape and update rule, JAX
abstract values give a histogram of explicit matrix products in a forward pass,
backward pass and final readout. Each checkpoint references two histograms.
Fixed work includes pretraining, one final merge and any single dense phase.
Only the remaining batches incur the repeated cost. Evaluation and optimizer scalar
operations are outside this MAC proxy. No training data or GPU is needed.

The envelope keeps decreasing mean bits per byte in increasing MAC order.
It reports sample standard deviation across seeds. Compare within one device
profile, study cohort, panel and exact set of seeds. The exploratory resolution
sweep stays separate from locked confirmation even at identical checkpoints.
Use the [matched reference](#matched-reference-frontier-enwik8-jax-v2) for claims about effective compute.

The example dot query assumes 12,615 gates per FMA, a 64M gate budget per
piece and rates of 1/qw and 1/qa bits per gate for the two orientations.
It reports a conditional upper bound on markable gates in those products
using literal FP32 cuts. Change these assumptions without retraining.
This extrapolation cannot certify actual ROCm gates, operand values or
hardness. See [the reference circuit](README.md#inspect-a-learning-algorithm) for complete FP32 examples.

### Extend the experiment

- Write a scalar objective of trainable parameters, frozen values and a batch.
  Pass it and an Optax transformation to [learner](learning/programs/functional.py).
  Use the same function with JAX and the circuit frontend.
- For a new fixed-shape program, use `matrices.capture(loss, params, frozen, batch)`. Check operator coverage. Pass the shape counts and measured
  losses to population.curve and append each row with corpus.append. See the
  [unregistered program test](../../tests/calibration/learning/test_population.py).
  The existing JSON adapters live in [curves.py](learning/experiments/curves.py).
- For a new additive matrix bound, pass a function of (rows, inner, columns)
  to population.priced. For claims involving actual gates, inspect the
  content-addressed succinct circuit with Verity instead.

## Why the naive bound is large

The [matrix calculation](learning/witnesses/README.md#why-the-naive-bound-is-large)
compares an input-limited block with ordinary dense training. Its inputs are
assumed joint word prices. The enwik8 frontier estimates only the task targets.

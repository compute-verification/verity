# Training calibration protocol

[Experimental design](README.md) · [Reference frontier](#matched-reference-frontier-enwik8-v1) · [Continuation](#continued-pretraining) · [Matrix bound](#why-the-naive-bound-is-large) · [Programs and witnesses](#one-program-several-questions)

Run the commands from the repository root. Keep datasets and experiment outputs
private. The data loader reads the two pinned development files from
`REPO_RUN_DATA`. The final test split stays outside the loader.

## Matched reference frontier (enwik8-v1)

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
   [dense MAC estimate](learning/experiments/gain.py) including both attention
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

### Reproduce the initial candidate selection

The single-curve `grade` command reconstructs the selection of the initial
candidates. Use `regrade` above for the enwik8-v1 verdict. Keep results from
these two estimators separate.

~~~sh
verity calibrate learning continuation reference --device rocm --width 256 --seed 11201
verity calibrate learning grade reference.jsonl gpu-search.jsonl
~~~

For the initial fit use widths 128 and 256 and seeds 11201–11204 at each
width. Step 2253 is reserved for checking. Select the earliest checkpoint
passing three search starts at one rate per method, breaking ties by more
hits and then lower rate. Supply confirmation JSONL as a third argument to
reproduce the single-curve check.

## Why the naive bound is large

A classical multiply-accumulate (MAC) updates a running sum
$S_{ij,t+1}=S_{ij,t}+A_{it}W_{tj}$. A weight can serve many tokens. Each of
those tokens also needs an activation and a running sum. How much work can a
block do when all three compete for the same input budget?

| Operand | Where a block can reuse it | Naive price per distinct incoming word |
|---|---|---:|
| Updated weight $W_{tj}$ | Across token rows $i$ | 16 bits (BF16) |
| Activation $A_{it}$ | Across output columns $j$ | 16 bits (BF16) |
| Accumulator $S_{ij,t}$ | Within one dot product, by continuing its chain | 32 bits (FP32) |

The assumed rates $(\beta_w,\beta_a,\beta_s)=(16,16,32)$ are in
bits per word. After accounting for free inputs, the block needs the sum of
these prices even with joint compression. This example assumes every indexed
weight and activation is chargeable once per block. Initial zeros are free.
Charge a partial sum only when it enters from outside. A block may recompute
a prefix from zero using its own operands and gates. Assume fixed dot order
and whole MACs. A block may expose any number of intermediate results.

The illustrative reference policy charges $c=5.367\times10^{14}$ gates per
block and allows $k=65{,}536$ extra input bits. At 12,615 Boolean gates per
reference fused multiply-add, that capacity ordinarily fits **42.5 billion
MACs**. Now consider a block continuing existing dots. Write $w,a,s$ for its
three incoming word counts and $M$ for its MAC count. The three index
projections of a MAC set give the Loomis–Whitney inequality. Together,

$$
16w+16a+32s\le k,\qquad M^2\le was
\quad\Longrightarrow\quad
M\le\sqrt{\frac{k^3}{27\cdot16\cdot16\cdot32}}\approx35{,}673.
$$

A block starting many dots at zero can exceed this count. Across the whole
multiplication each dot needs only one free start. For dot length 8,192,
accounting for that exception gives **at least 1,188,250×** for the matrix work.

| Assumed share of each word price still required | Matrix capacity ratio, lower bound |
|---:|---:|
| 100% | 1,188,250× |
| 50% | 419,470× |
| 25% | 147,985× |
| 10% | 37,277× |
| 1% | 1,148× |

These are sensitivity calculations with all three prices scaled together.
If the argument applies to one third of ordinary training gates, that part
alone would require about **396,000×** the ordinary total at full prices,
provided those charges remain valid when work shares blocks. The fraction
is illustrative. No GPU timing or end-to-end slowdown follows from this table.

<details>
<summary>Derivation including free starts and reproducible arithmetic</summary>

Assign each required MAC once. For each dot, assign the longest prefix
computed from zero in any one block to a block computing it. Assign remaining
MACs to blocks computing them. Any other block assigned work on this dot
must have needed an incoming sum to reach beyond that prefix.

Let $z$ count dots whose free starts are assigned to a block. The number of
distinct dots among its assigned MACs is at most $s+z$. Thus

$$
M\le\sqrt{wa(s+z)}\le(2048-s)\sqrt{s+z}\le35{,}673.28+30z.
$$

For $0\le z\le1024$ the maximum over $s$ is $2((2048+z)/3)^{3/2}$.
This convex function lies below the line at both endpoints. For larger $z$
the maximum is $2048\sqrt z\le30z+2048^2/120$.

For $Q$ required MACs of dot length $d$, the sum of $z$ over all blocks is
at most $Q/d$. At a common price multiplier $r>0$, apply the inequality to
$rw,ra,rs,rz$ and divide by $r^{3/2}$. Sum over $n$ blocks and compare
charged capacity $nc$ to ordinary cost $fQ$, where $f=12{,}615$ gates per MAC.

$$
\rho=\frac{nc}{fQ}\ge
\frac{c\,r^{3/2}}{35{,}673.28\,f}
\left(1-\frac{30}{d\sqrt{r}}\right).
$$

Round down after division to reproduce the table.

~~~python
from math import floor, sqrt

c, d, fma = 536_700_000_000_000, 8192, 12_615
for r in (1, 0.5, 0.25, 0.1, 0.01):
    bound = c * r**1.5 / (fma * 35_673.28) * (1 - 30 / (d * sqrt(r)))
    print(f"{r:.0%}  {floor(bound):,}×")
~~~

**Capacity versus occupied gates.** With a flat input allowance per block,
this prices full blocks even when partly empty. To charge actual occupied
gates $g\le c$ instead, it suffices to limit imports to $kg/c$ per block.
Then the constant term scales by $(g/c)^{3/2}\le g/c$ and the coefficient of
$z$ can only decrease. Without either constraint the conversion is unjustified.

</details>

### How to interpret the rates

The calculation prices incoming words. The
[Lean joint rate](../../experimental/security/Models/Training.lean) prices
distinct source bits. Translating between them requires a packing argument.
A rate per internal Boolean gate is yet another hypothesis. The reference
curves estimate task difficulty only. They supply neither the three word
prices nor the 1.25× trial floor of the
[weights-only conjecture](../../experimental/Training/Conjecture.md).

The [first-sum witness](#cover-all-three-projection-operands) illustrates
why full pricing is a useful stress test. A block can reconstruct a particular
32-bit running sum using only 25 bits and 17 gates. For an end-to-end bound
we must also handle split MACs, shared work and any operations left uncovered.

## One program, several questions

Write a PyTorch program. Run it on one task. Save the measurements privately.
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
| What evidence can we extract? | [matrix shapes](learning/matrices.py) or the shared Verity [compiler adapter](learning/compiler.py) |
| How cheaply can operands be supplied? | [witnesses](learning/witnesses) |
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
A weights-only witness can use the initial projection words throughout.
A full circuit comparison must include both operations and account for
rounding when the scale is folded.

Steps count **batches**, including the dense batch. The dense phase updates
the base with unmerged factors frozen. The other phase updates factors with
a frozen base. Each phase starts a fresh optimizer. Score these hybrids and
accumulation only at the end. Search at an off-grid length also returns just
the terminal score. In a hybrid, trainable size counts the union across phases.

Each line in `evaluations.jsonl` links a phase schedule to reusable forward
and gradient FX graphs, Verity dot circuits and a literal projection witness.
The shape check compares CPU BF16 autocast tracing against independent meta
execution at width 256, depth 6, batch 64 and context 256. Optimizers and
accumulation are specified by the schedule. `reference_dot_gates` sums exact
Boolean counts for the reference dots of explicit mm and bmm calls, including
one adapter merge. It excludes scalar work such as nonlinearities, clipping,
quantization and optimizer arithmetic. ROCm correspondence remains open.

Inspect a single MAC in the second batch of the dense-first program with
`calibration/learning` on the Python path. All indices start at zero.

~~~python
import json
from pathlib import Path
from learning.build import inspect

root = Path("paired")
rows = map(json.loads, (root / "evaluations.jsonl").read_text().splitlines())
row = next(r for r in rows if r["arm"] == "spread-dense-first")
print(inspect(root, row, "blocks.0.qkv.base", batch=1, token=0, out=0, inner=0))
~~~

The [witness](learning/witnesses/projections.py) maps the actual dot weight
port to an initial view, an advice word or an uncovered word. It spends
advice on the most reused versions first. It charges even initial adapter
words and uses the effective dense weight for ternary layers. A fixed
schedule specifies the wiring before training. Advice values depend on the
run. Tiny synthetic tests observe BF16 reads and check covered bits, including
corruption tests. These checks give no learning verdict.

### Compare cost without pricing every operation

~~~sh
verity calibrate learning build --output pair --lock full,0.0003,16 --lock lora-6x8,0.003,17
verity calibrate learning compare-cost pair
~~~

Use a fresh build with the full reference and plain LoRA programs at the
reference batch size. The [comparison](learning/conjectures/comparison.py)
prices dots, elementwise additions and BF16 conversions using the shared
compiler. This includes the product and addition at final readout. Write
$Q$ for this sum. For each remaining operation $j$, count occurrences $n_j$
with the same shapes, types and constant arguments.

Assume a fixed additive implementation with nonnegative unit costs $u_j$.
The candidate costs at most $Q(A)+\sum_j n_j(A)u_j$, and the reference
costs at least $Q(R)+\sum_j n_j(R)u_j$. Then

$$
4Q(A)<5Q(R),\qquad 4n_j(A)\le5n_j(R)\quad\text{for each }j
\quad\Longrightarrow\quad 4|A|<5|R|.
$$

[Lean](../../experimental/Training/Frontier.lean) proves the implication
given these cost decompositions. The command reports a sufficient test
and a ratio upper bound. A kernel missing from the reference prevents
this comparison. Failure to bound the ratio leaves the question open.

The comparison treats static indexing and copies as wiring. It permits
computing all LayerNorm gradients and discarding unused ones. It models
gradient clipping and AdamW with common charges per step, per tensor and
per scalar. Predetermined adapter initialization is a free input. A fused
implementation, different operator pricing, paid random generation or
different numerical semantics would need their own justification. The
measured ROCm loss still needs to transfer to the chosen Boolean circuit.

### Cover all three projection operands

~~~sh
verity calibrate learning projection-cover catalog > covers.jsonl
~~~

Run this on a saved `build` directory. The [search](learning/witnesses/blocks.py)
checks the reference dot wiring, then covers every forward projection FMA
with independent decoders. Defaults use the reference policy above. Set
`--c` and `--k` to change the per-block gate and advice limits. This gives
a constructive **upper bound** on the required number of blocks. It covers
the MACs only. Output rounding, nonmatrix operations, attention products,
backward work and optimizer updates remain outside this cover.

Each profile lists consecutive dot segments as
`[length, token rows, output columns, incoming bits per sum]`. Repeat its
rectangular tile across the matrix, clipping the final row and column tiles.
A tile gets its two BF16 panels and one entering FP32 state per dot. Initial
checkpoint weights and starting zeros are free. Charge every other weight
and activation again in each block that uses it. The search minimizes the
count over regular grids and depth splits, allowing a new grid at each split.
It makes no claim about arbitrary partitions or alternative decoders.

* `blocks` counts this cover. `all_paid_blocks` reruns it charging even
  checkpoint weights. `literal_blocks` keeps initial weights free and uses
  32 bits for every incoming partial sum. A null comparison means no grid
  in that class fit the budgets.
* The first partial sum admits a **25-bit witness**. A product of two BF16
  significands has at most 16 significant bits. Normal FP32 results have
  eight trailing zero bits. Subnormals have a zero exponent. Keep the sign,
  high 15 fraction bits, a selector and eight bits for either the exponent
  or the low fraction. Sixteen AND gates and one inversion restore the word.
  This also handles zero, infinity and the reference FMA's canonical NaN.
  Subsequent sums can need both fields. This exception to full pricing matters
  only for a cut immediately after the first MAC.

For a scale check, use the same full-price assumptions as the lower bound
and a 4096 × 8192 by 8192 × 8192 multiplication. Start with 56 terms on
36 × 37 tiles, continue with 165 segments of 49 terms on 25 × 29 tiles,
then finish with 51 terms on 24 × 29 tiles. This costs 7,731,681 blocks,
or **1,196,681.10×** ordinary FMA work. The lower and upper bounds differ
by less than 0.71% in this model. The interval concerns the stated matrix
and assumptions. It says nothing about how much work a learner must do
with fully priced operands.

### Replay from a small forward state

`scale-norm-4bit` keeps projection matrices fixed during continuation.
It updates 13 LayerNorms and the input gains of 12 frozen linear maps.
Each scalar offset is a signed four-bit integer divided by 64 in the forward
pass. AdamW updates full-precision latent offsets with straight-through
gradients. Fold the gains into the predictor once for evaluation.

At width 256, the state has $13(2\cdot256)+6(256+1024)=14{,}336$ entries.
The [decoder](learning/witnesses/state.py) packs them in **57,344 bits**
per forward pass. At any single update, give it the starting checkpoint,
this payload and the batch from the free training text. It can rerun any
whole sequence and recover the projection operands, including intermediate
sums under fixed arithmetic. Each independent replay pays for the payload
and the computation again. This needs finite offsets, per-sequence execution
and the same arithmetic. It covers neither optimizer history nor the
latent state needed to resume training. Count all arithmetic before claiming
that a replay fits a policy block.

### Compare completed runs

Use a new private directory for each import. Inputs are the existing enwik8-v1
sweep and continuation JSON lines, including packed worker output.

~~~sh
verity calibrate learning collect study screen.jsonl replica.jsonl gpu-search.jsonl gpu-confirm.jsonl early.jsonl
verity calibrate learning envelope study > frontier.jsonl
verity calibrate learning dot-bounds study --c 64000000 --fma 12615 --qw 1 --qa 1 > dots.jsonl
~~~

The import retains original records including failures. It excludes reserved
check budgets from analysis. For each model shape and update rule, PyTorch
meta tensors give a histogram of explicit matrix products in a forward pass,
backward pass and final readout. Each checkpoint references two histograms.
Fixed work includes pretraining, one final merge and any single dense phase.
Only the remaining batches incur the repeated cost. Evaluation and optimizer scalar
operations are outside this MAC proxy. No training data or GPU is needed.

The envelope keeps decreasing mean bits per byte in increasing MAC order.
It reports sample standard deviation across seeds. Compare within one device
profile, study cohort, panel and exact set of seeds. The exploratory resolution
sweep stays separate from locked confirmation even at identical checkpoints.
Use the [matched reference](#matched-reference-frontier-enwik8-v1) for claims about effective compute.

The example dot query assumes 12,615 gates per FMA, a 64M gate budget per
piece and rates of 1/qw and 1/qa bits per gate for the two orientations.
It reports a conditional upper bound on markable gates in those products
using literal FP32 cuts. Change these assumptions without retraining.
This extrapolation cannot certify actual ROCm gates, operand values or
hardness. For structural witnesses on compiled programs use weight-bounds
and operand-bounds below.

### Extend one layer

- For ordinary training, pass a scalar-loss module, batches, checkpoints and
  scoring function to train. Supply a readout only when the scored predictor
  differs from the training module. Keep functional updates explicit when
  tracing optimizer state.
- For a new fixed-shape program, use matrices.capture on a fresh model and
  example batch. Check operator coverage. Pass the shape counts and measured
  losses to population.curve and append each row with corpus.append. See the
  [unregistered program test](../../tests/calibration/learning/test_population.py).
  The existing JSON adapters live in [curves.py](learning/experiments/curves.py).
- For a new additive matrix bound, pass a function of (rows, inner, columns)
  to population.priced. For claims involving actual gates, inspect the
  content-addressed succinct circuit with Verity instead.

## Weight sharing

How does sharing weights across depth change the amount of text needed to reach
4 validation bits per byte? Compare six applications of one block (shared),
three applications of a two-block sequence (alternating), six independent blocks
with identical starting values (cloned) and six independently initialized blocks.
The primary comparison is shared minus cloned loss at fixed exposure. Record
the first observed hit at or below the target and keep misses. Compare seeds
within a device profile. Neither parameter count nor bytes seen measures gates.

~~~sh
verity calibrate learning weight-sharing --dry-run
verity calibrate learning weight-sharing --seed 7101
~~~

Supply the two pinned split files via --data or REPO_RUN_DATA. Only the first
72 million training bytes are sampled. Use the fixed development windows for
all arms. The final holdout is outside the loader. Every seed pairs the same
text and initialization across treatments and shuffles execution order.
Train from scratch using clipped AdamW, learning rate 0.001, no dropout.

| Profile | Width | Batch | Context | Updates | Validation targets |
|---|---:|---:|---:|---:|---:|
| CPU FP32 | 64 | 4 | 64 | 256 | 2048 |
| ROCm BF16 autocast | 256 | 32 | 256 | 512 | 131072 |

CPU runs create a new directory under runs/learning. Use --output to choose
a new private directory. A run appends evaluations.jsonl as each arm finishes,
including misses and errors. Traces are compressed, content-addressed PyTorch
FX graphs of one full update, with explicit state and bias correction inputs.
They share storage when only initial values differ. Each trace is compared
with eager execution at capture. These are operation graphs, not Boolean gate
counts or operand hardness certificates. ROCm without --output emits only a
compact result on stdout. Retain it together with the source revision.

The experiment in learning/experiments/weight_sharing.py owns the algorithm.
The task owns text windows and scoring. Shared contains the byte decoder and
device checks also used by the earlier continuation experiments. Keep all raw
data, captures and run records private.

Use `verity calibrate learning fixtures --list` for the small exact circuit
[fixtures](FIXTURES.md). These test the measurement tools separately.

## Compile and inspect a byte update

~~~sh
verity calibrate learning byte-update --output runs/learning/one
verity calibrate learning inspect runs/learning/one --column 97
~~~

The first command needs the same pinned development splits and CPU PyTorch.
The second needs only the saved directory. Select any next-byte class from 0
through 255. Use the checkout's Torch adapter and its numerical definitions.

The [byte predictor](learning/experiments/byte_update.py) takes the eight
little-endian bits of the current byte as features. Starting at zero, it
updates an 8 by 256 FP32 matrix by SGD with step size 0.25 on the first four
adjacent next-byte pairs. The objective is mean cross-entropy. The final
matrix product reads the updated weights on the same features so we can
inspect their use. Its count is reported separately. Feature extraction,
the post-update loss and evaluation on the first 4,096 validation pairs
are outside the circuit. This small instance checks the compiler path.
It cannot establish generalization or Transformer coverage.

[compiler.py](learning/compiler.py) passes a live, flattened FX graph and
explicit initial weight positions to derive_graph with reference training
rules. Refusals stop compilation. On this small instance the word evaluator
streams the gates and temporarily holds their values, comparing every returned
FP32 bit pattern with eager execution. The corpus saves the compressed Verity
descriptor by SHA256 and a separate evaluation row. No Boolean expansion,
training inputs or value transcript is needed for inspection.

Inspection decodes the descriptor, counts exact two-input gates from its
Boolean definitions, and follows the first example's selected logit back
through its eight MACs. Its block comprises the eight SGD subtractions,
eight scales and eight four-term gradient dots. Initial weights, training
inputs and constants are free. Each other distinct incoming wire is charged
once at its declared bit width. The result upper-bounds the joint advice
for these eight updated words at the reported block cost. It does not
certify the minimum or characterize other programs.

## Bound joint weight hardness after a Transformer update

~~~sh
verity calibrate learning transformer-update --output runs/learning/transformer
verity calibrate learning weight-bounds runs/learning/transformer
~~~

The first command needs REPO_RUN_DATA. The second reads only saved descriptors
and evaluation rows. It writes content-addressed witness tables. To inspect a
single start use --seed on the first command. The default seeds are 8101–8108.

[The Transformer](learning/experiments/transformer.py) has six independent
blocks, width eight, causal single-head math attention, learned byte and position
embeddings, RMS normalization without gain, quadratic feed-forward layers of
width 16, residual connections and an untied output matrix. All parameters
receive one SGD update at rate 0.125. A second forward pass on the same input
makes updated matrix uses observable. Both passes, loss, backward and SGD count
toward the circuit budget. This CPU reference variant differs from the
weight-sharing experiment in architecture, scale, optimizer and numerical rules.

For contexts 2 and 4 use the same seeded start offset in the first 72 million
training bytes. The context length changes the positional table and hence the
initialization stream. Each start is an individual task instance. Success means
at least 0.01 bpb improvement on the first 4,096 validation targets in contiguous
nonoverlapping prediction windows. The external PyTorch scorer uses the actual
FP32 weights returned by Verity. Eager training is a diagnostic. Differences
above atol 1e-5 plus rtol 1e-4 stop the run. No bit equality or GPU equivalence
is assumed. Every completed start is retained, including missed targets.

### What the witness proves

In these small Transformer diagnostics, the output field `p` denotes a
coverage fraction, separate from the perplexity target in the [design](README.md).

Fix a local Boolean budget c and a positive hardness beta, in bits per distinct
weight. A jointly hard set H must require at least beta times |S| advice bits
for every subset S of H given the initial parameters and text, with one fixed
decoder for all inputs. Let p be the fraction of weight uses in H. The table
bounds the largest possible p from above. A passing instance rules out any
larger universal p when its total circuit size fits the task budget.

[The search](learning/witnesses/tiles.py) verifies the updated right operands
of the dense projections in the second forward pass by following the first
member of each broadcast matrix product. Each weight is used once per position.
Lookup tables, attention between activations and reductions are outside this
projection population. A separate bound uses every F32Fma right operand in the
whole circuit. It excludes checked free initial matrix uses and allows every
unclassified use to be hard.

At context t, each SGD gradient entry is a t-term dot product. The checker
follows each dot, verifies sharing of factor wires by row and column, and
groups projections sharing the same left signals. An a by b rectangle costs
at most a*b times the per-word Boolean cost of t FMAs, a scale and a subtraction.
It needs at most 32*t*(a+b) advice bits. Thus at most floor(32*t*(a+b)/beta)
of its words can belong to H. This bound also applies to any subset of the
rectangle because unwanted outputs can be dropped.

For each group, search all rectangular tile shapes dividing both dimensions
and sum the tightest disjoint cover caps. Witnesses store root node indices
and widths in concatenation order, with tile dimensions per group. [0,0]
leaves a group unconstrained. Recompute the table from the descriptor to
check it independently of training. The sweep uses integer beta from 1 to 32
and five gate budgets. A surviving point only means this search failed to
exclude it. The evidence concerns one-step tasks, with no extrapolation to
long runs.

### Conditional operand conjecture

~~~sh
verity calibrate learning operand-bounds RUN --replay
~~~

Fix the task and total size limit, the legal family of inputs X (starting
parameters and text), the readout from updated parameters and the budgets c.
For a set S of distinct operand wires, compare two ways to recover S.

* K_c(S | X) is the fewest advice bits for one Boolean decoder of size at most
  c that works across the input family. Advice may vary with the input.
* R_c(S) is the fewest FP32 words supplied to replay S using at most c gates
  of the readout. Start with X and constants for free. Supply any other wires
  at their width divided by 32, including intermediates outside S. Or execute
  the original scalar operations on available inputs at their Boolean costs.
  Reuse every result freely. Updated parameters are boundary inputs to this
  replay. Only the unrestricted decoder can go back through the update.

Replay is one possible decoder, so K_c <= 32 R_c. Blue proposes a lower
bound. For every passing circuit within the size limit, a single set H
covering at least fraction p of post-update projection MACs must satisfy

    K_c(S | X) >= beta(c) R_c(S)

for every tested c and every subset S of inputs to those MACs. All eligible
MACs have the same FMA price here. Beta is in bits per supplied word.
For any ordering, the successive differences in R_c over prefixes sum to
R_c(S). This charges shared work once with a single budget. Only the joint
inequality is conjectured. Individual differences need no lower bound.

To refute it, give one passing circuit within budget. For each eligible H,
find c and S with a decoder using b bits and a certified R_c(S) >= r such
that b < beta(c) r. One covering argument can rule out many H. A feasible
replay alone gives the opposite direction for R_c. On updated projection
weights alone R_c equals the distinct count, so weight-bounds still applies.

#### Exact replay on feedforward pairs

The CLI computes R_c for all MAC inputs of one or all feedforward pairs.
This is a structural calculation, independent of the fit of p and beta.
For each pair the two weight matrices are boundary inputs. Each position
and channel entering the first projection has a disjoint path back through
the residual to an updated attention output weight. Position j follows its
own dot to row j of that column. These FP32 paths force one supplied word
each, attained by supplying the input activations. The extractor checks the
paths, dot chains, squares and wire identities. It requires context <= width.

Every saved internal accumulator needs its own FMA. Saving a squared activation
needs both the unrequested last FMA of its dot and the square. Supplying the
last dot output instead costs a word too. The operations for these savings
are disjoint. Replay as many internal sums as possible, then as many final
FMA and square pairs as fit. Supplying the remaining words attains this
bound. Fields for activations and accumulators describe one optimal choice.
The same budget covers all selected layers together.

The gradient field reports a competing decoder when both matrix updates
fit. Supply the two pairs of SGD factors, compute the updated matrices, then
use the remaining gates for readout replay. Each reconstructed matrix replaces
its literal words. Divide the resulting advice bits by supplied to bound beta
if H includes this whole request. Compare with 32 bits per word for direct
replay. A violation eliminates H containing that request. To exclude a given
p the witnesses must cover all eligible H.

### Additive operand control

~~~sh
verity calibrate learning operand-bounds RUN
~~~

Reuse the saved transformer-update run. Fix c and three rates in bits per
distinct FP32 wire. Choose H among the post-update projection MACs. For every
subset of their nonfree input wires, require joint advice complexity at least
the sum of its rates for weights, activations and incoming accumulators.
Count repeated wires once, taking the highest applicable rate. Zero initial
accumulators are free. Let p be the fraction of MACs in H. Setting both new
rates to zero recovers the projection weight bound because each weight has
the same multiplicity. The CLI reports upper limits on p for trial rates.

The arithmetic control supplies literal operands. Two consecutive hard MACs
would expose the first FMA's inputs and output. One FMA and 96 bits suffice
for those wires, or 64 bits at the start of the dot. If the charge exceeds
this, the pair is forbidden. The checker also tries full-depth tiles with
r input features, b output columns and t positions. Any h selected MACs
touch at least ceil(h/t) weights, ceil(h/b) activations and max(0,h-t*b)
distinct nonzero-position accumulators. The checker verifies the broadcast
and chains by wire identity. To recover all internal sums, supply t*r
activations and run t*b*(r-1) FMAs. Supply r*b weights literally or reconstruct
them using the SGD witness above, including its gate cost. Drop unwanted
outputs. Each tile caps h at the largest chargeable count within its advice.

The combined column takes the best valid cap per projection group and sums
across disjoint MACs. Each certificate lists the group cap, rule and tile
dimensions (zero when unused). Every rule respects c independently.
This tests an additive conjecture. A smaller cap eliminates more proposed
hardness values. An enforced circuit-size bound requires a separate argument.

## Screen the weights conjecture

Run `verity calibrate learning coverage scored.json` on the JSON produced by
the [enwik8-v1 regrade](#continued-pretraining). Compare the [absolute allowance](../../experimental/Training/Conjecture.md)
with 90% coverage after charging extra frozen square projections. The screen
uses continuation matrix work including the final merge. It gives the decoder
the initial BF16 views and supplies up to 65,536 more BF16 words, counting a
word once across all tokens and batches using the same version. Its wiring uses zero computed gates.
The uncovered count is an upper bound for this particular choice of witness.
Keep search and resolution hits exploratory. A negative search establishes
no hardness bound. A MAC estimate alone cannot refute the Boolean conjecture.

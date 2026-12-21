# Circuit diagnostics

For the +10% enwik8 verdict use the [continuation study](PROTOCOL.md).
The checks here isolate questions that can be studied independently.

| Question | Experiment |
|---|---|
| Can the scorer check every subset on small inputs? | [Finite fixtures](#finite-circuit-fixtures) |
| How do tied layers compare with independent copies? | [Weight sharing](#weight-sharing) |
| Can I inspect one compiled update? | [Byte predictor](#compile-and-inspect-a-byte-update) or [Transformer](#bound-joint-weight-hardness-after-a-transformer-update) |
| How do decoders exploit shared work? | [Conditional operands](#conditional-operand-conjecture) and [additive control](#additive-operand-control) |
| How do I reproduce the older single-curve selection? | [Initial candidate selection](#reproduce-the-initial-candidate-selection) |

## Finite circuit fixtures

Run `verity calibrate learning fixtures regression` to test exhaustive subset
scoring or `verity calibrate learning fixtures compare` to compare autograd
and explicit gradients. These small CPU fixtures exercise the Torch adapter.
They do not measure text learning.

## Check an extracted block

Use `verity calibrate learning fixtures attack --expand` and load the generated
bits file with gzip and json. The attack supplies lists of computed gate IDs.
A block pays once for each entering wire outside the free inputs and constants.
It covers every designated weight whose bits it produces or receives for free.

~~~python
from calibration.learning import measure, upper_bound

# An intentionally generous first block uses every computed gate.
block = [i for i, g in enumerate(circuit["gates"]) if g["op"] != "input"]
measurement = measure(circuit, [block])
print(upper_bound(measurement, c=len(block), beta=1))
~~~

For a hypothetical jointly hard collection H, any block of at most c gates
with b incoming bits can cover at most floor(b / beta) members of H.
Maximize MAC usage of H subject to all these constraints. The LP relaxation
gives an upper bound on the hard fraction. The checker assigns nonnegative
rational prices to the constraints and pays explicitly for any uncovered uses.
An upper bound below p rules out the proposed hard fraction on this circuit.
Task success and total circuit size still need separate checks. Never pass
an FX trace as an expanded circuit.

## Write one learner

From the checkout root, pass a Python function directly. No registration or file writes are needed.

~~~python
import torch
from calibration.learning.learning.fixtures import evaluate
from calibration.learning.learning.fixtures.witness import reconstruct


def train(model, batches, lr):
    with torch.no_grad():
        for x, y in batches:
            direction = (y - model(x)).T @ x
            model[0].weight.add_(direction, alpha=2 * lr / x.shape[0])


def first_weight(theta, x, y):
    return (y.T @ x) * 0.25


result = evaluate(train)
print(result["rows"][0])
report, descriptor = reconstruct(result["observations"], first_weight)
print(report)
~~~

The default task has dimension 2, two updates and learning rate 0.25. The model is a Sequential containing one bias-free Linear. Update its parameters in place. The same function runs in eager PyTorch and inside Verity steps_program. Use deterministic, fixed-shape operations supported by the adapter. A refusal or bit disagreement stops the run.

The first gradient at zero gives the displayed first weight for these defaults. The harness derives a separate circuit from the decoder and matches each output word against actual weight wires. A match must hold over every label vector and every selected design. Each returned output_wires entry lists all indistinguishable matches for that output. Pass Witness(decode, targets=(...)) from the fixture witness module to constrain matches to specific word gate indices in output order.

For extra information use Witness(decode, advice=encode). The encoder receives theta, x and y. Its fixed-shape FP32 tensor is the fourth argument of decode. Every element costs 32 advice bits. The decoder gate count excludes producing advice, as appropriate for local conditional complexity. Advice generation is not a free operation in an end-to-end implementation.

The result includes scored rows, observations, descriptor bytes, automatic witnesses. Each report bounds joint advice at its **own** gate budget. Coverage includes directly available weights and the recovered words. phi3_upper_bits gives bounds for the indicated percentages of MAC work. These certificates do not change exact results at smaller budgets.

## Algorithm

1. **Build each learner once.** Cross the selected learner functions, dimensions, update counts and learning rates. Trace the whole PyTorch computation into a Verity circuit.
2. **Evaluate the task.** For each compatible input design, evaluate every allowed instance and compare the output words against eager PyTorch. Keep the worst loss ratio.
3. **Measure the circuit.** For each decoder budget, compute joint costs for all weight subsets once. Each selected Φ reads those costs and returns its scores and witness.
4. **Apply the targets.** Compare the worst loss ratio with each target. The decoder budget changes the measurement and leaves success unchanged.

The regression sweep has 24 circuits and 16 tasks. A circuit can only run tasks of its own dimension, giving 192 compatible pairs. Two budgets produce 384 rows. The terminal counts successful pairs once. The smallest score among observed successes bounds the minimum from above. A failed search establishes no lower bound.

## Change the experiment

| Goal | Command |
| --- | --- |
| Preview the grid | `verity calibrate learning fixtures regression --dry-run` |
| Run an edited file | `verity calibrate learning my-attack.toml` |
| Change targets, measures or budgets without retraining | `verity calibrate learning my-attack.toml --reuse runs/learning/regression` |
| Check results | `verity calibrate learning --check runs/learning/regression` |
| Export individual Boolean gates | `verity calibrate learning fixtures attack --expand` |

Relative paths resolve from the repository root. The first run writes to runs/learning/NAME. Further runs use NAME-2, NAME-3 and so on. An explicit `--output DIR` must name a fresh directory.

Run with PyTorch, NumPy and SciPy in the CLI environment. From a full checkout use `uv run --all-packages --extra torch-cpu --with scipy verity calibrate learning fixtures regression` for a one-off run.

## Extend it

- **New grid** — Add a TOML file beside regression.toml. Its filename stem becomes the command automatically.
- **New input design** — Add the matrix constructor to DESIGNS in [regression.py](learning/fixtures/regression.py). Keep the label domain and task predicate explicit.
- **New measure** — Add a scorer to MEASURES in [measure.py](learning/fixtures/measure.py). It receives shared subset costs and returns named columns and evidence. Choose unique keys for both.
- [sweep.py](learning/fixtures/sweep.py) contains the experiment loop in build and tables. [cli.py](learning/fixtures/cli.py) handles names, arguments and output directories.

## Attack file

The example uses a bias-free FP32 linear model initialized at zero and a fixed number of full-batch gradient updates on mean squared error. Choose dimensions (2 or 4), updates and positive learning rates in rates. Each combination is traced once through the existing PyTorch adapter. The training batch repeats at every update. Verity counts the Boolean bodies of the whole learner, including backward and optimizer work.

Choose designs from orthogonal (Sylvester Hadamard) and triangular (identity plus the lower subdiagonal). For either matrix X, the domain includes every label vector y in {-3,-1,1,3}² or {-1,1}⁴ according to dimension. The target is a ceiling on the worst squared distance from the solution of Xw = y divided by its initial squared distance. The output predicate is evaluated outside the training circuit. Apply any size cap separately to the gates column.

Set budgets to a list of local decoder gate counts from 0 and 1. Optionally set measures = ["phi1", "phi3"] to compute and certify just those two measures. Omitting measures runs all four. Reuse a capture when changing only targets, budgets, or measures.

## Evidence

Each dataset.csv row joins a task, a circuit and a decoder budget. Its circuit ID is the SHA256 of the uncompressed descriptor. The witness key indexes witnesses.json.gz. The attack and observations.json.gz accompany the table. Repeated thresholds share the same observations. The check command verifies descriptor digests and recomputes scores from saved observations using rational primal and dual certificates. Replay additionally evaluates saved wiring with primitive semantics from a matching trace and compares every instance with eager PyTorch.

Every F32Fma_v1 uses the right multiplicand as the designated weight, including in the backward pass and optimizer. Reuse is by wire index. For a subset of weights, count distinct bit functions across the finite input domain beyond free input bits and constants. At zero gates each such function requires a separate advice bit. With one gate at most one bit can be saved. Try all AND and XOR pairs of the remaining columns and free inputs, including XOR with one for NOT. Exact enumeration supports up to 14 nonfree words and a positive count of equal-cost FMAs. Only phi4 requires an even count.

- phi1 maximizes the sum of complexity charges weighted by FMA gate mass, subject to every subset's joint advice cost. phi1_per_gate divides by MAC gate count.
- phi2_b1 and phi2_b3 give the maximum fractions of MAC work simultaneously chargeable at the specified bit threshold.
- phi3_half, phi3_90 and phi3_all give the cheapest joint advice in bits for groups reaching the requested share.
- phi4_halves minimizes the larger advice cost for a partition into equal halves by gate mass.

## One-bit interchange

Use --expand for small cases. Each additional .bits.json.gz is an experimental expanded circuit with zero-based wire IDs and least-significant bit first. The two fixed input wires supply zero and one. The inputs map assigns the remaining input wires to original word IDs. Each subsequent gate is one binary AND or XOR and reads earlier wires. NOT becomes XOR with the fixed one. Only computed gates count toward size. The outputs list flattens the final words in order.

Each MAC identifies its disjoint computed gates, original word ID, left and right multiplicands, designated weight, incoming accumulator and result wires. During export the evaluator compares outputs and weight bits over every instance and checks total, AND and per-MAC counts. Check and replay use the compact descriptor. The expanded file is a derived view and has no Lean proof attached.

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

See the [study](learning/experiments/weight_sharing.py), [byte decoder](learning/programs/transformer.py)
and [device checks](learning/device.py). Keep data and run records private.

Use `verity calibrate learning fixtures --list` for the small exact circuit
[fixtures](#finite-circuit-fixtures). These test the measurement tools separately.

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

## Reproduce the initial candidate selection

The single-curve `grade` command reconstructs the selection of the initial
candidates. Use [`regrade`](PROTOCOL.md#continued-pretraining) for the enwik8-v1 verdict. Keep results from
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

## Earlier weight coverage screen

The `coverage` and `compare-cost` commands reproduce the original weight
diagnostics. The current [joint test](PROTOCOL.md#test-joint-hardness)
includes activations and accumulators. Neither diagnostic settles that test.

Run `verity calibrate learning coverage scored.json` on the JSON produced by
the [enwik8-v1 regrade](PROTOCOL.md#continued-pretraining). Compare the allowance of one reference pass
with 90% coverage after charging extra frozen square projections. The screen
uses continuation matrix work including the final merge. It gives the decoder
the initial BF16 views and supplies up to 65,536 more BF16 words, counting a
word once across all tokens and batches using the same version. Its wiring uses zero computed gates.
The witness upper-bounds the minimum uncovered work. The reference
allowance stays fixed even when the continuation batch size changes.
Keep search and resolution hits exploratory. A negative search establishes
no hardness bound. A MAC estimate alone cannot establish Boolean cost.

## Compare cost without pricing every operation

~~~sh
verity calibrate learning build --output pair --advice 0 --lock full,0.0003,16 --lock lora-6x8,0.003,17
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

The command reports a sufficient test and a ratio upper bound under
these cost decompositions. A kernel missing from the reference prevents
this comparison. Failure to bound the ratio leaves the question open.

The comparison treats static indexing and copies as wiring. It permits
computing all LayerNorm gradients and discarding unused ones. It models
gradient clipping and AdamW with common charges per step, per tensor and
per scalar. Predetermined adapter initialization is a free input. A fused
implementation, different operator pricing, paid random generation or
different numerical semantics would need their own justification. The
measured ROCm loss still needs to transfer to the chosen Boolean circuit.

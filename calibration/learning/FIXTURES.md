# Finite circuit fixtures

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
- [sweep.py](learning/fixtures/sweep.py) contains the experiment loop in build and tables. [fixtures.py](learning/fixtures/cli.py) handles names, arguments and output directories.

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

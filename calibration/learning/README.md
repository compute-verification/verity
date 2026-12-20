# Learning attacks

An attack specifies a family of training circuits to try against a task. A successful row gives a candidate for testing a proposed lower bound. The smallest score found in a sweep is an upper bound on the minimum among successful learners.

## Run

From the repository root, use the Verity CLI with CPU PyTorch, NumPy and SciPy in the same environment. With a full checkout, a one-off invocation uses uv.

~~~sh
uv run --all-packages --extra torch-cpu --with scipy verity calibrate learning calibration/learning/attack.toml
~~~

With that environment active, the equivalent commands for a fresh run, rescoring and optional replay are

~~~sh
verity calibrate learning calibration/learning/attack.toml --expand
verity calibrate learning calibration/learning/attack.toml --reuse runs/learning/attack --output runs/learning/rescored
verity calibrate learning --check runs/learning/attack --replay
verity calibrate learning calibration/learning/breadth.toml --dry-run
~~~

Relative paths resolve from the repository root. The default destination is runs/learning/ followed by the attack filename stem. Use a new destination for each run. All execution is local. The example is synthetic and requires no dataset or accelerator.

## Attack file

The example uses a bias-free FP32 linear model initialized at zero and a fixed number of full-batch SGD updates on mean squared error. Choose dimensions (2 or 4), updates and positive learning rates in rates. Each combination is traced once through the existing PyTorch adapter. The training batch repeats at every update. Verity counts the Boolean bodies of the whole learner, including backward and optimizer work.

Choose designs from orthogonal (Sylvester Hadamard) and triangular (identity plus the lower subdiagonal). For either matrix X, the domain includes every label vector y in {-3,-1,1,3}² or {-1,1}⁴ according to dimension. The target is a ceiling on the worst squared distance from the solution of Xw = y divided by its initial squared distance. The output predicate is evaluated outside the training circuit. Apply any size cap separately to the gates column.

Set budgets to a list of local decoder gate counts from 0 and 1. Optionally set measures = ["phi1", "phi3"] to select CSV columns. All four measures are computed and certified by default, and the full certificates are retained even when columns are filtered. Reuse a capture when changing only targets, budgets or measures.

## Evidence

Each dataset.csv row joins a task, a circuit and a decoder budget. Its circuit ID is the SHA256 of the uncompressed descriptor. The witness key indexes witnesses.json.gz. The attack and observations.json.gz accompany the table. Repeated thresholds share the same observations. The check command verifies descriptor digests and recomputes scores from saved observations using rational primal and dual certificates. Replay additionally evaluates saved wiring with primitive semantics from a matching trace and compares every instance with eager PyTorch.

Every F32Fma_v1 uses the right multiplicand as the designated weight, including in the backward pass and optimizer. Reuse is by wire index. For a subset of weights, count distinct bit functions across the finite input domain beyond free input bits and constants. At zero gates each such function requires a separate advice bit. With one gate at most one bit can be saved. Try all AND and XOR pairs of the remaining columns and free inputs, including XOR with one for NOT. Exact enumeration supports up to 14 nonfree words and a positive even count of equal-cost FMAs.

- phi1 maximizes the sum of complexity charges weighted by FMA gate mass, subject to every subset's joint advice cost. phi1_per_gate divides by MAC gate count.
- phi2_b1 and phi2_b3 give the maximum fractions of MAC work simultaneously chargeable at the specified bit threshold.
- phi3_half, phi3_90 and phi3_all give the cheapest joint advice in bits for groups reaching the requested share.
- phi4_halves minimizes the larger advice cost for a partition into equal halves by gate mass.

## One-bit interchange

Use --expand for small cases. Each additional .bits.json.gz is an experimental expanded circuit with zero-based wire IDs and least-significant bit first. The two fixed input wires supply zero and one. The inputs map assigns the remaining input wires to original word IDs. Each subsequent gate is one binary AND or XOR and reads earlier wires. NOT becomes XOR with the fixed one. Only computed gates count toward size. The outputs list flattens the final words in order.

Each MAC identifies its disjoint computed gates, original word ID, left and right multiplicands, designated weight, incoming accumulator and result wires. During export the evaluator compares outputs and weight bits over every instance and checks total, AND and per-MAC counts. Check and replay use the compact descriptor. The expanded file is a derived view and has no Lean proof attached.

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

### Run the experiment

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

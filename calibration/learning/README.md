# Training calibration

**Can a computer constrained to serve inference still train a frontier model efficiently?**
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

[Blue proposes](../../experimental/security/README.md#the-all-operand-conjecture)
that every successful circuit needs substantial work on jointly hard **weights,
activations and running sums**. Red needs one passing learner and evidence that
no sufficiently large collection of those operands is jointly hard.
A [replay from small adapter factors](../../experimental/Training/Conjecture.md)
can bound the work touched by *every* such collection at once.

### Inspect a program on CPU

From the repository root with PyTorch and NumPy installed, run

~~~sh
out=$(mktemp -d)
python calibration/learning/run.py build --output "$out/run" --lock lora-4x6,0.003,17
python calibration/learning/run.py projection-cover "$out/run" > "$out/cover.jsonl"
~~~

This needs no dataset or GPU. The first command captures one compact circuit
description per phase. The second constructs [tiles covering every forward
projection MAC](learning/witnesses/README.md#cover-all-three-projection-operands).
Compare `blocks` with `all_paid_blocks` to see the effect of using the checkpoint
for free, and with `literal_blocks` to test a shorter partial-sum encoding.
A feasible cover gives an upper bound. Learning and a universal hardness
claim require separate evidence.

### Run the experiment

1. [Calibrate the frontier, train and score](PROTOCOL.md). Keep inputs and
   captures private. Use `verity calibrate learning` with an installation from
   this checkout, or invoke `python calibration/learning/run.py` directly.
2. [Add a PyTorch program](PROTOCOL.md#one-program-several-questions).
   Compare actual cost and gain. Search for decoders on the same circuit.
   [Small circuit checks](FIXTURES.md) isolate mistakes in those measurements.
3. [Price a matrix product](learning/witnesses/README.md#why-the-naive-bound-is-large).
   Full joint word prices imply a **1,188,250×** naive matrix capacity bound.
   How much survives compression, replay and changes to the training algorithm?

One counterexample settles a proposed bound. A failed search gives no lower
bound. Freeze revised parameters before testing new program families and larger budgets.

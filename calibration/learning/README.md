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

## Try to break the conjecture on CPU

The [weights-only conjecture](../../experimental/security/Training/Conjecture.md) says
a learner that passes +10% and has cheaply recoverable projection weights must
cost at least 1.25 times 16 full AdamW updates. A rank-eight adapter leaves
most weights unchanged. Can we wire those directly from the checkpoint and
afford to ignore the rest?

From the repository root, with PyTorch and NumPy installed, run

~~~sh
out=$(mktemp -d)
python calibration/learning/run.py build --output "$out/pair" --advice 0 \
  --lock full,0.0003,16 --lock lora-6x8,0.003,17
python calibration/learning/run.py compare-cost "$out/pair"
~~~

This uses compact circuit descriptions and needs no dataset or GPU.
Read the LoRA row in each command.

| Question | What to check |
|---|---|
| Can the decoder leave the adapters out? | `uncovered_over_allowance` at most 1. Here the [matrix dimensions](../../experimental/security/README.md#a-falsifiable-cost-conjecture) give $51/73$ at equal gate cost per MAC. |
| Can the continuation beat the cost floor? | `below_trial` under [shared additive operation costs](PROTOCOL.md#compare-cost-without-pricing-every-operation). A `ratio_upper` of $17/16$ suffices. |
| Does that same circuit learn? | This requires [training and scoring](PROTOCOL.md#continued-pretraining) and a link between the measured arithmetic and the Boolean implementation. The offline commands cannot answer it. |

One counterexample settles the proposed bound. A failed search gives no lower
bound. Freeze any revised claim before testing new program families and larger
budgets. Keep datasets, captures and results private.

## Where to continue

* [Run the enwik8 study](PROTOCOL.md) or [add a PyTorch program](PROTOCOL.md#one-program-several-questions). The command `verity calibrate learning` runs the same entry point when installed from this checkout.
* [All three operands](learning/witnesses/README.md) gives the **1,188,250×** naive matrix capacity bound and a decoder that challenges a premise. This is a separate model from the weights-only trial.
* [Circuit diagnostics](FIXTURES.md) exercise tracing, single updates and small exact examples independently of the text-learning verdict.

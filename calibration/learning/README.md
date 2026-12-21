# Training calibration

**Can compute provisioned for inference train a frontier model efficiently?**

A policy could make standard training prohibitively expensive while leaving
a cheaper algorithm untouched. We ask what *every* successful training
algorithm must do, then what it would cost to do that under a given policy.

## Measuring learning

First we estimate the **unconstrained pre-training frontier**. On a fixed
dataset, we vary the architecture, optimizer and training schedule with
all inference restrictions removed. At each compute budget we take the
lowest held-out perplexity we can replicate. A better method can move
this empirical frontier.

A checkpoint's **equivalent pre-training compute** $E$ is the budget at
which the frontier reaches its perplexity. We measure learning by how far
a continuation moves along that curve.

$$
\text{Effective compute gain} = \frac{E_{\mathrm{final}}}{E_{\mathrm{start}}} - 1
$$

Suppose a checkpoint cost 150 units to train, but the frontier reaches its
perplexity in 100. The **+10%** milestone is the perplexity the frontier
reaches in **110** units. The **+100%** and **+1,000%** milestones correspond
to 200 and 1,100 units. We measure the actual cost of the continuation
separately.

## The conjecture and its counterexample

Fix the distribution of starting checkpoints, the training text, the output
format and the evaluation protocol. A milestone specifies a target perplexity
$p$ for each start. Write $T_p(C)$ when a single Boolean circuit $C$ trains
a model to that target with the required reliability. Lean defines
[training success](../../experimental/security/Models/Training.lean#L15) and
[the enwik8 milestones](../../experimental/Training/Frontier.lean#L109).

**Blue** proposes a computational property $\Phi_p$ that every successful
circuit must satisfy. **Red** exhibits one successful circuit and evidence
that it violates the property.

$$
\begin{aligned}
\text{Blue} &\quad \forall p,C,\quad T_p(C) \implies \Phi_p(C) \\
\text{Red}  &\quad \exists p,C,\quad T_p(C) \land \neg\Phi_p(C)
\end{aligned}
$$

If enforcement rules out $\Phi_p$ for every circuit below a given cost,
Blue's conjecture implies a lower bound on the cost of training to $p$.

## A concrete test on enwik8

We screen eight pre-training recipes at matched budgets of matrix
multiply-accumulates and replicate the best two. We test continuations of a
six-layer Transformer. Programs have no access to evaluation text and we
assume they contain no precomputed solution.

For **+10%**, we fix a program before confirmation. It must reach the target
byte-level perplexity on at least seven of eight fresh starts under each of
[ten reference estimates](PROTOCOL.md#matched-reference-frontier-enwik8-v1).
Comparisons outside the measured range remain unresolved.

A low-rank update can change millions of weights using two small matrices.
Can a learner exploit that structure to pass cheaply while keeping its
weights easy to reconstruct?

**Blue's [weights-only conjecture](../../experimental/Training/Conjecture.md)**
says these three conditions cannot hold together. **Red** can refute it
with one program and one decoder that satisfy all three.

1. **Learning.** The program passes the +10% task.
2. **Cost.** The entire continuation uses fewer than 1.25 times as many
   Boolean gates as 16 full AdamW updates.
3. **Reconstruction.** A fixed decoder with at most 64 million gates and
   128 KiB of extra information recovers the weights used by forward
   projections. The uncovered gates may total at most one sixteenth of
   the reference continuation's forward projection gates.

The decoder gets the checkpoint, training text and predetermined randomness
for free. It must work across all allowed inputs, even beyond the eight
starts. The extra bits may vary with the input. The cost and decoder
budgets are trial values.

## How we learn from attacks

Each run informs every supported milestone. To guide the search, we can
predict which milestones a circuit can reach from its computational
properties. The most costly error is declaring an achievable milestone
impossible. We test new programs and search their circuits for
[reconstruction witnesses](PROTOCOL.md#one-program-several-questions).
One counterexample rules out the proposed parameters. A failed search
establishes no lower bound. To test extrapolation, we must freeze the
conjecture before evaluating new algorithm families and larger models.

## What would the bound mean at scale?

The [all-operand model](PROTOCOL.md#why-the-naive-bound-is-large) also
accounts for activations and running sums. Suppose a block must pay full
width for every distinct incoming operand, even after joint compression.
Under the illustrative block policy, a dense matrix product with dot length
8,192 then requires **at least 1,188,250×** the ordinary gate count in
provisioned block capacity. This calculation alone gives no end-to-end
training slowdown.

Even the first partial sum challenges this assumption. In our reference
arithmetic, [25 bits and 17 gates](PROTOCOL.md#cover-all-three-projection-operands)
suffice to recover that 32-bit value. The open question is how much of the
penalty survives compression, recomputation and changes to the learning
algorithm at larger scales.

[Experimental protocol](PROTOCOL.md) · [Lean formalization](../../experimental/Training/README.md) · [Security model](../../experimental/security/Models/Training.lean)

# Training proofs

[Security](../../README.md#what-counts-as-training) gives the three arguments and the assumptions each needs.

1. **One task.** The [profile](../../Definitions/README.md#input-complexity-of-a-task) bounds local and total work and input bits together. [The input bound](../InputComplexity.lean) requires one representation preserving both tasks across draws. [The calibration](../../../../calibration/learning/README.md#input-complexity-of-a-task) runs the [verified search](../InputComplexity/Search.lean). For a separate fixed-receiver model, [Forced.learning](../Examples/Forced.lean) bounds joint success directly on the [diagonal prediction problem](Prediction.lean), including selective refusals.
2. **One actual trace.** [`LocalComplexity.excludes`](../LocalComplexity.lean) compares a proposed lower bound on cumulative local complexity with a cover derived from enforcement. [Run a small example](../../../../calibration/learning/README.md#local-complexity-of-one-trace) to vary the reference program and budgets.
3. **One learner across starts.** The files here study the [task](../../Definitions/Models/Training.lean) and [all-operand conjecture](Conjecture.md) about jointly recovering weights, activations and running sums. The [enwik8 experiment](../../../../calibration/learning/PROTOCOL.md#the-enwik8-continuation-experiment) tests these premises. Evidence for this question cannot establish the first on its own.

| Question | Lean entry point |
|---|---|
| What can one circuit recover across the family of starts? | [Reconstruction](Reconstruction.lean) links the arrows to [causality](../../Definitions/Causality.lean) and [complexity](../../Definitions/Complexity.lean). |
| How does a proposed floor rule out training? | [Frontier](Frontier.lean) proves a general exclusion rule and the [exact negation](Frontier.lean) of the [enwik8 study](../../Definitions/Models/Enwik8.lean). |
| What if some operands are jointly hard on every subset? | [Bound](Bound.lean), [Cost](Cost.lean) and [Rate](Rate.lean) derive the gate bound below. |
| Is there a task with a proved floor? | [Prediction](PREDICTION.md) uses a finite label task. [Bounds](../../../evidence/Proofs/Training/Bounds.lean) counts possibilities conditional on a store. Its hypotheses differ from the enwik8 conjecture. |

## From selected operand hardness to a gate lower bound

Here the selected operands belong to the **training computation**. The
[full-sized survey](../../../../calibration/learning/learning/experiments/README.md#query-full-sized-training-algorithms)
counts every MAC in one reference circuit. The hypothesis below needs a
lower bound on gates covered by jointly hard operands in **every** learner
in scope. A target slowdown tells us how large a bound would suffice.

The training assumption and the policy concern different quantities.
Training counts all the gates of a MAC when any of its three inputs is
selected. One policy block pays for each distinct nonregistered external
source once. A MAC can also cross a block boundary.

[Bound.lean](Bound.lean) uses the shared policy and training definitions. Its policy_cost takes the
local price bound as a premise. [Cost.lean](Cost.lean) proves that premise
from a decoder and hardness. It works at one local budget c. The task supplies a
success predicate and a family $\Omega$ on which recovery must work. Set X to the free
information for reconstruction, including training data. The policy exempts
only its registered inputs, which must be available in X. Every statement
concerns the same circuit and fixed input wiring over $\Omega$. The task, numerical
MAC decomposition and its annotation of each gate by its operand words are
supplied by the caller. No learning law is assumed globally.

* Hardness gives a selected set U covering at least G computational gates.
  Every subset S requires at least β times its distinct source count in
  extra bits at work c, with β = p/q. This uses the exact decoder on $\Omega$ (δ = 0).
* This already implies $\beta v\le\alpha|\hat C|$ under the occupied rate α. Here v sums
  distinct source bits in the fully visible selected words in each block,
  counting repeated uses only once there. The proof in [Rate.lean](Rate.lean)
  (visible_cost) works for any choice of such words per block. The missing
  step is a lower bound on v from G that holds for all allowed layouts.
* Packed is one sufficient hypothesis. Each block chooses a subset S of U
  visible in full. Its selected work touching S is bounded by r times the
  number of distinct source bits of S. The remaining selected work in that
  block is bounded by an exception count. Write L for their sum.
* If k_j bits suffice to decode the visible wires of block j, then
  β G ≤ β L + r Σ k_j. The proof partitions the actual computed gates.
  Repeated use of one value never increases the information lower bound.

The uniform policy gives β G ≤ β L + r n k for n blocks with at most k
imports each (blocks). The occupied rate α = a/b gives

$$
\beta(G-L)\le r\alpha|\hat C|.
$$

Here $|\hat C|$ counts computed Boolean gates in the declaration ([Rate.lean](Rate.lean),
occupied_cost). The integer statements cross-multiply the rates. Use
positive denominators and positive r and α when dividing. The bound matters
only when it excludes a candidate gate count, with G evaluated at that count. Charging
every partial block as c gates would give a different result.

[Reuse.lean](../Examples/Reuse.lean) checks an explicit GF(2) circuit. A six-term dot
needs one bit of advice at budget four even with all raw bits supplied.
Two one-term MACs use that same bit. A block of four gates can run both
on a single import. Moving the two XORs to a further block makes two charged
gates invisible to the whole-operand count there, for any choice of r.
This tests the implication about local work, independently of task success.

## Build

Run `bash check.sh --proofs` from the experimental directory with Lean 4.34.0.
The [model](../../Definitions/Models/Training.lean), [conditional complexity](../../Definitions/Complexity.lean)
and [block proof](../Accounting/BlockCost.lean) are part of the same build.
This bound alone gives no hardware slowdown or verifier soundness guarantee.

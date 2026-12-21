# Training

**Did the circuit learn?** Fix the starts, the test of the returned model and
the required number of successes. Run one circuit on every start. Count the
starts on which its output passes. This is [`Learning.learns`](../security/Models/Training.lean#L15).

For example, on enwik8 each start has a checkpoint and training text.
The circuit returns a predictor. The test measures its perplexity on separate
text. A **+10%** target asks for the perplexity reached by an unconstrained
pre-training run with 1.1 times the *equivalent pre-training compute* of
the starting checkpoint. A checkpoint that cost 150 units can be worth
only 100. Its target is then 110. Report the 150 separately.

[`Study.reaches`](Frontier.lean#L109) applies this definition to a chosen
percentage. Each of ten estimates must give at least seven hits on eight
starts. One program faces every test. A missing threshold cannot certify
a hit. [Calibration](../../calibration/learning/README.md#training-calibration)
supplies the estimates. Lean does not establish the frontier or the scores.

**What must learning cost?** [`Learning.lowerBound`](../security/Models/Training.lean)
says that every successful circuit satisfying a specified constraint costs
at least a proposed number of gates. The task is unchanged when the
constraint or budget changes. [`Study.conjecture`](Frontier.lean#L130)
tests one [weights-only constraint](Conjecture.md). [`Study.red_iff`](Frontier.lean#L151)
gives its exact negation. One cheap successful circuit and one qualifying
decoder suffice. The all-operand argument below uses a different constraint.

| Question | Lean entry point |
|---|---|
| Does X determine Y? What can a decoder compute with advice? | [Reconstruction](Reconstruction.lean) links the arrows to [causality](../Causality.lean) and [complexity](../security/Complexity.lean). |
| Can one decoder cover the required weight uses? | [Weights](Weights.lean) defines relative and absolute coverage. [Recovery](Recovery.lean) transfers trace evidence. |
| How does a proposed floor rule out training? | [Frontier](Frontier.lean) contains the general implication, the enwik8 instance and its negation. |
| What if some operands are jointly hard on every subset? | [Bound](Bound.lean), [Cost](Cost.lean) and [Rate](Rate.lean) give the separate argument below. |
| Is there a task with a proved floor? | [Prediction](../PREDICTION.md) uses a finite label task. [Bounds](Bounds.lean) counts possibilities conditional on a store. Its hypotheses differ from the enwik8 conjecture. |

## From selected operand hardness to a gate lower bound

The training assumption and the policy concern different quantities.
Training counts all the gates of a MAC when any of its three inputs is
selected. One policy block pays for each distinct nonregistered external
source once. A MAC can also cross a block boundary.

[Bound.lean](Bound.lean) uses the shared policy and training definitions. Its policy_cost takes the
local price bound as a premise. [Cost.lean](Cost.lean) proves that premise
from a decoder and hardness. It works at one local budget c. The task supplies a
success predicate and the family E of successful runs. Set X to the free
information for reconstruction, including training data. The policy exempts
only its registered inputs, which must be available in X. Every statement
concerns the same circuit and fixed input wiring over E. The task, numerical
MAC decomposition and its annotation of each gate by its operand words are
supplied by the caller. No learning law is assumed globally.

* Hardness gives a selected set U covering at least G computational gates.
  Every subset S requires at least β times its distinct source count in
  advice at work c, with β = p/q. This uses the exact decoder on E (δ = 0).
* This already implies β V ≤ α N under the occupied rate α. Here V sums
  distinct source bits in the fully visible selected words in each block,
  counting repeated uses only once there. The proof in [Rate.lean](Rate.lean)
  (visible_cost) works for any choice of such words per block. The missing
  step is a lower bound on V from G that holds for all allowed layouts.
* Packed is one sufficient hypothesis. Each block chooses a subset S of U
  visible in full. Its selected work touching S is bounded by r times the
  number of distinct source bits of S. The remaining selected work in that
  block is bounded by an exception count. Write L for their sum.
* If k_j bits suffice to decode the visible wires of block j, then
  β G ≤ β L + r Σ k_j. The proof partitions the actual computed gates.
  Repeated use of one value never increases the information lower bound.

The uniform policy gives β G ≤ β L + r n k for n blocks with at most k
imports each (blocks). The occupied rate α = a/b gives

    β (G − L) ≤ r α N

where N counts occupied Boolean gates in the declaration ([Rate.lean](Rate.lean),
occupied_cost). The integer statements cross-multiply the rates. Use
positive denominators and positive r and α when dividing. The bound matters
only when it excludes a candidate N, with G evaluated at that N. Charging
every partial block as c gates would give a different result.

[Reuse.lean](../Examples/Reuse.lean) checks an explicit GF(2) circuit. A six-term dot
needs one bit of advice at budget four even with all raw bits supplied.
Two one-term MACs use that same bit. A block of four gates can run both
on a single import. Moving the two XORs to a further block makes two charged
gates invisible to the whole-operand count there, for any choice of r.
This tests the implication about local work, independently of task success.

## Build

Run `bash check.sh --proofs` from the experimental directory with Lean 4.34.0.
The [model](../security/Models/Training.lean), [conditional complexity](../security/Complexity.lean)
and [block proof](../Accounting/BlockCost.lean) are part of the same build.
This bound alone gives no hardware slowdown or verifier soundness guarantee.

# From selected operand hardness to a gate lower bound

The training assumption and the policy concern different quantities.
Training counts all the gates of a MAC when any of its three inputs is
selected. One policy block pays for each distinct nonregistered external
source once. A MAC can also cross a block boundary.

[Bound.lean](Bound.lean) imports only Policy. Its policy_cost takes the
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

where N is the actual Boolean gate count ([Rate.lean](Rate.lean),
occupied_cost). The integer statements cross-multiply the rates. Use
positive denominators and positive r and α when dividing. The bound matters
only when it excludes a candidate N, with G evaluated at that N. Charging
every partial block as c gates would give a different result.

[Reuse.lean](Reuse.lean) checks an explicit GF(2) circuit. A six-term dot
needs one bit of advice at budget four even with all raw bits supplied.
Two one-term MACs use that same bit. A block of four gates can run both
on a single import. Moving the two XORs to a further block makes two charged
gates invisible to the whole-operand count there, for any choice of r.
This tests the implication about local work, independently of task success.

## Build

Use Lean 4.34.0. Pass the standalone Core learning source directory as the
argument to check-training.sh. It needs the modules listed there, including
the binary example. The rate specialization expects local_cost from Blocks in
namespace Verity.Learning to expose its per-block form local_cost_at, with
the uniform policy premise replaced by the two inequalities for that block
from policy_iff. The uniform theorem and counterexamples use the original API.
This is a standalone mathematical model. No hardware or verifier soundness
claim follows from this build.

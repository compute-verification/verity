# Joint hardness of training operands

[Security states the conjecture](../../README.md#the-all-operand-conjecture).
Here is how to try to disprove it on [enwik8](../../../../calibration/learning/PROTOCOL.md).

The study tests [operand hardness](../../README.md#the-all-operand-conjecture) on tensor circuits. The separate [universality conjecture](../../README.md#tensor-circuits-and-universality) transfers an enforced gate bound to arbitrary circuits. A successful tensor learner with sufficiently cheap operand recovery challenges hardness directly, regardless of $\gamma$.

## What is fixed

* **Task.** Start a six-layer, width-256 byte Transformer after 2,048 updates.
  The program sees the checkpoint including its BF16 views, training text,
  predetermined randomness and constants. Fix its input wiring, predictor format
  and evaluation before confirmation. Exclude precomputed solutions. The
  [+10% milestone](../../Definitions/Models/Enwik8.lean) uses eight fresh starts.
* **Circuit.** Use a fixed Boolean basis and annotate all forward linear projection
  MACs, including adapters and the tied output head. Each implementing gate belongs
  to one MAC. Its ports give the three words the MAC reads. Count distinct source
  gates within a collection. Two equal values at distinct gates can still compress.
* **Parameters.** Use $c=5.367\times10^{14}$ computed gates and $\beta=1/2$.
  At width 256 the reference has $73\cdot256^2$ projection MACs per token,
  including the output head. With 16 batches of 64 sequences of 256 tokens and
  12,615 gates per MAC, the reference gate count is $15{,}820{,}855{,}632{,}199{,}680$.
  Set $G=158{,}208{,}556{,}321{,}997$, one percent rounded up. These are
  trial values. No inference policy enters the definition of success.

## How replay can rule out every large collection

**The decoder gets to pick a subset.** Partition the MACs into groups and
replay each group's operands. For any proposed hard collection $U$, keep
only the words in that group belonging to $U$. A replay that uses at most
$c$ gates and $b$ advice bits still works after discarding other outputs.
Joint hardness therefore limits how many distinct source bits $U$ can have
in that group. Sum the resulting bounds on touched MACs. If the total is
strictly below $G$, no choice of $U$ can rescue a passing circuit.

Consider 17 batches with [rank-six adapters in four layers](../../../../calibration/learning/learning/programs/updates.py).
Replay 16 sequences at a time, or $t=4096$ positions. The calculation assumes that replay reproduces every requested bit within
$c$ gates, including all nonmatrix operations.

1. The four projection shapes per layer need $16d$ factor entries per rank at
   width $d$. The two factors together have $e=4\cdot16\cdot256\cdot6=98304$
   entries across the adapted layers. Supply their BF16 values in $16e$ bits.
   Compute the forward pass from the checkpoint and text. Frozen weights
   and initial zeros already have zero advice cost, so no hard collection
   can contain one of those words.
2. Suppose each remaining selected word contributes at least 16 distinct
   source bits after deduplication. If $w$ are adapter weights and $a$ are
   activations or sums, then $8(w+a)\le16e$. Each weight serves at most
   $4096$ MACs. Each other word serves at most $1024+6=1030$, allowing an
   activation to feed both a base projection and an adapter.
3. Since $w\le e$, the group can touch at most
   $4096w+1030a\le(4096+1030)e$ MACs. There are four groups per batch.
   In units of the reference projection work, the upper bound is

$$
\frac{17\cdot4\cdot(4096+1030)\cdot98304}
{16\cdot64\cdot256\cdot73\cdot256^2}<0.02733.
$$

This challenges **3%** if the learner passes and the assumptions hold. It
leaves **1%** open. A denominator based on the candidate's own MACs would
give a different percentage. Here the denominator is fixed across programs.

## What would settle the trial?

A counterexample requires a passing learner and a valid argument of this kind below $G$.
A single cheap subset alone is insufficient. The replay must work on every
allowed input, beyond the eight scored starts. Check its arithmetic, fan-out,
source counts and gate budget on the same circuit. Advice used to challenge
hardness can exceed the policy's import allowance. That makes this a test
of the conjecture, independent of hardware enforceability.

## What about learned work outside projections?

One extension to test is to let each other computed gate nominate its own
output bit. Keep the same joint test on every subset and count distinct
sources once. A selected output contributes one gate toward $G$. Its
[producing block](../Accounting/BlockCost.lean) always sees it, so this
contribution needs no assumption about downstream reuse.

This would weaken the current conjecture at fixed $G$. A positive rate
on **every** output fails even for a constant. Crediting every downstream
use would require a separate bound on reuse. One learned gain could feed
an entire layer.

[Joint hardness in Lean](../../Definitions/Models/Training.lean) · [Exact negation](Frontier.lean) · [From a claim to a cost bound](FRONTIER.md) · [Other decoders](../../../../calibration/learning/learning/witnesses/README.md)

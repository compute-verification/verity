# Joint hardness of training operands

The [enwik8 experiment](../../../../calibration/learning/PROTOCOL.md) tests the [all-operand conjecture](#the-all-operand-conjecture) on tensor circuits. A successful learner with sufficiently cheap recovery of its operands challenges this conjecture directly. Extending a bound to all circuits requires a separate argument.

## A learner across a family of starts

The [enwik8 study](../../Definitions/Models/Enwik8.lean) asks whether one fixed learner $A$ succeeds across several starting checkpoints. Its [training model](../../Definitions/Models/Training.lean) uses recovery across inputs. A bound for that family alone implies no lower bound on $\Sigma K$ for a single trace.

Give $A$ a checkpoint and new text. Score the model it returns on held-out text. Fix the information available before evaluation, excluding evaluation text and precomputed solutions. Write $T(A)$ for success across the prescribed starts and $|A|$ for its computed Boolean gates. At a budget of $G_{\max}$ gates the study prohibits learners in

$$
\{A\mid T(A)\ \land\ |A|\le G_{\max}\}.
$$

To demonstrate a cost increase, we need an unconstrained learner that succeeds within $G_{\max}$ and an argument excluding **every** learner within $G_{\max}$ under the policy. A lower bound for one optimizer would leave open the possibility of a cheaper algorithm.

## Tensor circuits and universality

Fix a library $\mathcal L$ of scalar Boolean circuits, including their word types and gate costs. A **tensor circuit** is the Boolean circuit obtained by composing two operations over finite rectangular index sets.

* **Map** applies one scalar circuit at every index $i$, producing $Y_i=f(X^1_{\pi_1(i)},\ldots,X^m_{\pi_m(i)})$.
* **Fold** carries a state along an ordered axis $k$, starting from a specified initial state and computing $S_{i,k+1}=f(S_{i,k},X^1_{\pi_1(i,k)},\ldots,X^m_{\pi_m(i,k)})$.

Here $f\in\mathcal L$ and each $\pi_j$ selects coordinates. Composition permits fixed reshapes, axis permutations, broadcasts, slices, concatenation and static repetition. Count every executed scalar circuit after unrolling. A view can reuse a source freely. Data-dependent selection must itself be computed. Channel gains $Y_{ij}=X_{ij}g_j$ are a map. Classical matrix multiplication is a fold with state $S_{ij,k}$ and inputs $A_{ik},B_{kj}$.

**[Universality conjecture](../../Definitions/Models/Training.lean).** Fix the task $T$, the enforced set $\mathcal E$, the tensor class $\mathcal M$ and a factor $\gamma\ge 1$. Every successful enforced circuit admits a successful tensor circuit under the same policy at most $\gamma$ times as large.

$$
\forall A\in\mathcal E,\quad T(A)\implies
\exists A'\in\mathcal E\cap\mathcal M,\quad T(A')\land |A'|\le\gamma |A|.
$$

The replacement may return a different predictor. At $\gamma=1$ it costs no more than the original. A counterexample must rule out **every** successful enforced tensor replacement within that cost.

**[Proved consequence](../Models/Training.lean).** If every successful enforced tensor circuit costs at least $G_{\mathrm{tensor}}$ gates, every successful enforced circuit costs at least $G_{\mathrm{tensor}}/\gamma$. To exclude budget $G_{\max}$, it suffices that $G_{\mathrm{tensor}}>\gamma G_{\max}$. Lean takes tensor membership as a predicate and represents $\gamma=a/b$ exactly. Certifying membership for a particular compiler and estimating $\gamma$ remain open.

## The all-operand conjecture

Membership in $\mathcal M$ alone guarantees no hard operands. The following hypothesis concerns successful training in that class, independently of the enforced set. It counts MACs only. A learner that reaches the target through other tensor operations can challenge it.

Consider a layer with registered weights $W$. An inference block can read $W$ freely. After an update, a later block may need $W+\Delta W$. It can import the update, reconstruct it from low-rank factors if available, or repeat the computation that produced it. The matrix has the same size in all three cases.

**How many bits must the block import if it has only $c$ gates to reconstruct what it needs?** In the [recovery problem](../../README.md#how-to-read-a-resource-claim), give the decoder all original inputs $X$, including the checkpoint, training text, prescribed randomness and constants. The decoder can always try to repeat training, but doing so may exceed the gate budget.

A multiply-accumulate operation (MAC) computes $wx+s$. Its weight $w$, activation $x$ and running sum $s$ can all carry information from previous updates. We price the three kinds of operands jointly to account for information they share.

**[Conjecture](../../Definitions/Models/Training.lean).** Fix a reconstruction budget $c$, a work threshold $G$ and a rate $\beta>0$. Every successful tensor circuit has a collection $U$ of operand words satisfying two conditions.

* **Coverage.** Call a gate covered if it implements a MAC that reads at least one word in $U$. At least $G$ distinct Boolean gates are covered.
* **Recovery cost.** Let $b(S)$ count the distinct source bits of a subset $S$ of $U$. Every decoder that recovers $S$ exactly across all allowed inputs in at most $c$ gates needs at least $\beta b(S)$ extra bits.

$$
\forall S\subseteq U,\ \forall k,\qquad
X\xrightarrow{c,k}S\quad\Longrightarrow\quad k\ge\beta b(S).
$$

We need the condition for **every subset** because a block may use only one slice of an updated matrix. That slice could be cheap to reconstruct even when the full matrix is expensive.

## How much work fits in one inference block?

**The block itself is a decoder.** Take a block $j$ of at most $c$ gates. Supply its registered inputs from $X$ and its $k_j$ other incoming bits as extra information. [Run the block](../Accounting/BlockCost.lean) and read off any collection $S_j$ of words in $U$ whose bits it reads or computes. The recovery condition gives

$$
X\xrightarrow{c,k_j}S_j \quad\Longrightarrow\quad b(S_j)\le k_j/\beta.
$$

To turn a bound on bits into a bound on work, we need to control [two effects](../Examples/Reuse.lean). A block may reuse one imported weight for thousands of MACs. Splitting a MAC can put some of its gates in a block that never sees a complete operand.

**[Packing assumption](Bound.lean).** For every collection $U$ satisfying the recovery condition, suppose we can choose $S_j$ in each block so that MACs reading those words account for at most $r\,b(S_j)$ gates there. Allow at most $L$ of the covered gates to escape this count across all blocks.

If $\sum_j k_j\le Q$, [summing over blocks](Cost.lean) shows that success requires

$$
G\le L+r\sum_j b(S_j)\le L+\frac{rQ}{\beta}.
$$

## Which efficient learners does this exclude?

Apply the packing and recovery arguments to the tensor circuit. If their bounds depend on size, they must hold through $\gamma G_{\max}$ to exclude arbitrary circuits of size at most $G_{\max}$. Universality alone supplies no relation between a declaration and the actual computation.

The existing [enwik8 proof](Enwik8.lean) takes a separate, direct route from the checked declaration $\hat C$ to a comparison learner. It assumes the following **protocol transfer**.

> For every feasible learner within budget $G_{\max}$ satisfying all protocol relations together, there exists a learner in the same study that returns the same predictor on every scored start and satisfies the block, import and packing bounds above.

This direct route applies hardness to the entire study class, so the comparison learner must belong to that class. The two learners may use different circuits. If the wiring of $C$ varies with the input, we still need one comparison learner that works across starts. Establishing this from the protocol relations remains open.

Under these assumptions, a sufficient condition for exclusion is

$$
\beta(G-L)>rQ.
$$

A prohibited learner would yield an equally successful comparison learner, contradicting the bound above. The [composition theorem](../../README.md#composition) then bounds the probability of a positive verdict on prohibited computation.

For a [policy](../../README.md#2-policy) allowing $n$ blocks with at most $k$ imports each, take $Q=nk$. This yields a minimum block count for success. Since blocks may be partially full, multiplying that count by $c$ can overstate the work required. A [gate bound](FRONTIER.md) follows if imports are limited in proportion to the gates actually used.

The [enwik8 study](../../Definitions/Models/Enwik8.lean) asks a learner to match the held-out perplexity attainable with 10% more equivalent pretraining compute. The baseline is the least unconstrained compute needed to match the starting checkpoint's perplexity. The [experiment](../../../../calibration/learning/PROTOCOL.md#matched-reference-frontier-enwik8-jax-v2) specifies how to estimate that baseline and score the learner.

The [calculator](../../../evidence/enwik8.html) evaluates the inequality with $\beta=1/2$. It gives no estimate of elapsed training time.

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

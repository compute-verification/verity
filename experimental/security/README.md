# What a verifier verdict establishes

**Read [Definitions](Definitions/README.md) first.** These are the mathematical claims to review. [Properties](Properties) states what particular functions establish. [Proofs](Proofs) contains the derivations. A successful build checks the implications, including any explicit assumptions.

| Implementation | What Lean checks | What still needs justification |
|---|---|---|
| [Computation](Properties/Computation.lean) | [A realized program reproduces the sends and cannot use future inputs](Proofs/Computation.lean) | Honest delivery, the initial information and freshness of inputs. Aborts at P can leave a prefix unexplained. |
| [Period](Properties/Period.lean) | [The joint bound at a chosen verifier decision](Proofs/Period.lean) | Per-protocol errors, replay coverage, exclusion, honest performance and privacy |
| [Policy](Properties/Policy.lean) | [Block and input limits](Proofs/Protocols/Policy.lean) | Which inputs are registered and what values they have |
| [SPOT](Properties/SPOT.lean) | [The request uses the first challenge, intermediate commitment and second challenge in order](Proofs/Protocols/SPOT.lean) | Binding before sampling and the distribution of challenges |

An optional [proof protocol](../evidence/Constructions/Flock/Properties.lean) specializes the [child obligation](Definitions/Protocols/SPOT.lean). Its [checkpoint theorem](../evidence/Constructions/Flock/Proofs.lean) assumes soundness of the supplied check.

## Memory review

**The bandwidth and space claims are drafts.** Start with [the hardware model](Definitions/Models/Hardware.lean). Use one placement and one legal pebbling of the actual circuit for both claims. Fix the devices, the time window and the information available before the challenge. [Hardware accounting](Proofs/HARDWARE.md#storage-and-memory-bandwidth) works through the counts and the assumptions when the circuit varies.

| Question | Start here | Check the derivation |
|---|---|---|
| **PoUS** — What must already be stored when the address is chosen? | [Space](#5-pous) and [`Accounting.storage`](Proofs/Accounting/Consequences.lean). No standalone PoUS predicate has been chosen. | [`Storage.space` and `fresh`](Proofs/Accounting/Space.lean) use [recovery with corrections](Proofs/Accounting/Storage.lean). [Probes](Proofs/Accounting/Probes.lean) charges help that can depend on the address. |
| **PoUB** — What must arrive before the receipt? | [Bandwidth](#6-poub) and [`Requires` and `Tradeoff`](Definitions/Protocols/PoUB.lean). The first lower-bounds incoming information. The second states a minimum receiver cost for each import budget. | [`required_incoming`](Proofs/Accounting/Memory.lean) relates information to deliveries. [`Accounting.bandwidth`](Proofs/Accounting/Consequences.lean) studies a specific eight-byte example. |

**Check the connection to the code.** [`pous` and `poub`](../verity/Exchange/Protocols.lean) specify message order and take the tests as arguments. In `period`, the memory script receives its own inputs. If a claim concerns a declared value, show how the memory test refers to that same value. There is no memory theorem in [Properties](Properties) that derives these premises from a verifier verdict.

**Try these cases first.** Can an empty device fetch just the requested word after learning the address? Can a warm cache supply the receipt with no new traffic? See [remote help](Proofs/Examples/Pebbling.lean), [the warm cache](Proofs/Accounting/Consequences.lean) and [the receipt width bound](Proofs/Protocols/PoUB.lean). For an HBM bandwidth claim, identify the link and duration, account for other routes, and justify how the deadline maps to ticks. The [fixed example](Proofs/Accounting/Fixed.lean) uses predictable probes. Fresh challenges require a separate argument.

## One run or a family?

A materialization statement identifies a value at a gate in **one** evaluated circuit. A recovery statement compares **many** inputs to the same prover. Fix the script, program, decision index, available inputs $X$ and comparison family $E$. Write $C_P(x,\rho)$ for the circuit obtained by unrolling prover program $P$ through this decision with inputs $x$ and random choices $\rho$. We shorten this to $C_P$ when the run is clear. The declaration $\hat C$ can differ from $C_P$.

[The family theorem](Proofs/Period.lean) separates two obligations for a finite target $Y$.

1. **Accounting.** Show that a positive, explained run satisfying all component relations yields one decoder $X\xrightarrow{c,k}Y$ valid throughout $E$. This implication needs proof even if each local check is correct.
2. **Task model.** Show that membership in $\mathcal C_-$ requires the failure of $X\xrightarrow{c,k}Y$ on that same family. For training this can depend on an empirical conjecture.

Together they bound positive verdicts for a prohibited family by the component errors plus unexplained positives. The comparison family and the weighted list of verifier runs play different roles. Keep aborts in the run list and specify what the target means wherever replay is missing. The theorem proves the implication and leaves both obligations explicit.

The [network proof](Proofs/Accounting/Network.lean) recovers incoming values by tick given coverage of the cut. The [storage proof](Proofs/Accounting/Storage.lean) recovers a store from information sufficient to predict responses plus a bounded correction code. Both use unrestricted recovery. The [bandwidth proof](Proofs/Accounting/Tradeoff.lean) also charges receiver gates.

## One period

[AtPeriod](Properties/Period.lean) applies the three security goals to a compiled script and a decision index, counting from zero. Each run executes the verifier and attesters with supplied inputs and candidate prover packets. To explain the verdict at boundary $t$, replay one fixed prover program through rounds $[0,t)$. The [recorded theorem](Proofs/Period.lean) ties any reconstructed circuit and its evaluation to that exact prefix. Later aborts cannot erase it.

| Verifier at this decision | Replay | Accounting |
|---|---|---|
| Positive | Matches | Bound failures of the individual relations on the same computation and explanation. |
| Positive | Missing or inconsistent | Charge once to the allowance for unexplained positives. |
| Negative or incomplete | Either | Keep the run in the denominator. It fails usefulness on a valid request. |

For a fixed decision, let $u$ bound unexplained positives and $e_i$ bound positive, replayed runs violating relation $i$. If the feasible computations satisfying every relation exclude the prohibited set, [Lean proves](Proofs/Period.lean) a bound of $u + \sum_i e_i$ runs. Divide by the original number of runs for a rate. This gives no bound for choosing the decision after seeing the run.

The experiment must represent real inputs, releases, replies and run weights faithfully. The [sampling argument](Proofs/Protocols/Period.lean) provides a way to bound one component. The [worked example](Proofs/ENFORCEMENT.md) still assumes successful local checks and physical observations. Usefulness needs a feasible honest implementation and a bound on failed or nonpermitted runs. Privacy needs an auditor view, authorized disclosure and a simulator proof for that same implementation.

Write $X\xrightarrow{c,k}Y$ when one fixed circuit can recover $Y$ from $X$ throughout the chosen family with at most $c$ gates and $k$ additional bits per run. Write $X\xrightarrow{\infty,0}Y$ for unrestricted recovery with zero additional bits. This second relation applies directly to histories and observations. See [the notation and input conventions](Definitions/README.md#one-notation-for-recovery).

[Unroll the prover](Definitions/Computation.lean) on the inputs it receives. The actual circuit $C$ has an evaluation $\tau$. The prover describes a circuit $\hat C$ and commits to claimed values $\hat\tau$, which can be incorrect. A hat always denotes a declaration. Write $\tau[g_1,\dots,g_k]$ for values in order, retaining repetitions.

Fix the registered values $\theta$ and the decoder. On advice $a$, the decoder identifies $\hat C$ and only the references required by the chosen protocols. A fixed reference takes no advice. The verifier derives the references from the same advice for every check. A proof that relies on an early choice must establish when that choice became fixed. Private values can remain hidden.

## How to read a resource claim

Use the [three questions](../README.md) on the same computation and family of runs.

| Question | What the proof must identify | A common overclaim |
|---|---|---|
| **Materialization** | The [actual sources](Definitions/Protocols/PoUW.lean), device and deadline for a declared value or a specified function of it | An early receipt implies the full data was present. |
| **Causality** | What was [fixed before each challenge](Definitions/Computation.lean) and what can vary across continuations | A later delivery must depend on the new challenge. |
| **Complexity** | The [inputs, cost model and joint lower bound](Proofs/Accounting/Tradeoff.lean) for producing the required values | Two uses of a value require two computations or transfers. |

**Functional correspondence** connects runs. A source that carries the required bit on one run may fail to do so on another. When a bound needs one source to work throughout the family, prove that explicitly. Causality separately constrains which inputs that source can depend on.

## 1. Registration and policy

**Setup only.** The experiment fixes the initial history before the first period. For any two continuations $u,v$ of that history, including observations in different periods, [RegisteredAtSetup](Definitions/Protocols/Registration.lean) requires

$$\mathrm{setup}(u)=\mathrm{setup}(v)\implies\theta_u=\theta_v.$$

The entry identifiers and their values are fixed at setup. A commitment binds a value. Registration designates it for later reference. Policy decides which uses qualify for an exemption.

The decoder supplies a partial map $r_a$ from declared gates to entries of $\theta$. On each run with $\langle P,V\rangle=1$, [registration consistency](Definitions/Protocols/Registration.lean) requires

$$r_a(\hat g)=i \implies \hat\tau(\hat g)=\theta(i).$$

The reference may name an input or a computed output. Two gates referring to the same entry agree, even across periods with different gate numbers. Naming an output says nothing about whether its producing equation holds. Registering newly computed values after setup would require an explicit policy for additions and when they take effect. Earlier work would still count. Reusing a proof about an earlier block also requires that the [old wiring and values](../verity/Circuit/Growth.lean) agree wherever that proof depends on them. A wire from an earlier result keeps its ordinary meaning.

[Policy](Definitions/Protocols/Policy.lean) exempts only referenced primary inputs from the limit of $k$ distinct external sources per block. A computed source in another block still counts. The [matrix verifier](../evidence/Examples/Matrix/Run.lean) compares four commitments with the setup record. In this transparent encoding, equality of commitments implies equality of values. Setup supplies this record. [The joint proof](Proofs/Accounting/Enforced.lean) identifies the same four values in the bandwidth opening. Establishing their use by the actual multiplication is a separate obligation.

**Choice matters.** With 0 and 1 registered, a single advice bit can select either value even at $k=0$. For fixed $\theta$ and public parameters, if $a$ has at most $2^r$ possibilities, any tuple of registered reads selected by that advice has at most $2^r$ possibilities jointly.

Suppose the same advice selects the circuit, its $n$ blocks, the references and the operations to inspect. With at most $k$ other external bits per block, [the number of possible tuples](Proofs/Accounting/Declared.lean) of correctly evaluated results is at most

$$2^r \cdot (2^k)^n = 2^{r+kn}.$$

This counts the advice once, even when it changes the wiring. Applying the bound to claimed results requires a correctness argument. A fresh independent choice must also be accounted for.

## 2. Network

For each monitored direction and tick, $L$ lists the actual source gates delivered by the [pebbling](Definitions/Models/Hardware.lean). The decoder supplies the ordered declared references $\hat L$. The protocol fixes how to read each reference as a bit string $F(\hat g)$ from the same declaration.

$$\hat L=[\hat g_1,\ldots,\hat g_m]\quad\implies\quad \tau[L]=F(\hat g_1)\Vert\cdots\Vert F(\hat g_m).$$

[The relation](Definitions/Protocols/Network.lean) preserves order, repeated transfers and empty ticks. The [reference schedule](../evidence/Constructions/Link.lean) sends one existing commitment every other tick. Its frame contains a value byte and a blinding byte. The [port argument](Proofs/Accounting/Network.lean) takes accurate observation of the directed link as a premise. [Combining the checks](Proofs/Accounting/Enforced.lean) also requires the local report check, the clock and queue behavior and coverage of every incoming route.

## 3. SPOT and its argument

The decoder specifies blocks. Their boundary values all come from one $\hat\tau$. Let $M$ be the set of blocks with incorrect equations. For the sampled blocks $S$, the required implication is

$$\langle P,V\rangle=1 \implies S\cap M=\varnothing$$

up to the [child argument's error](Definitions/Protocols/SPOT.lean). The child must establish the exact statement selected by its parent. [Sampling](Definitions/Protocols/SPOT.lean) needs $M$ fixed before the challenge. In the [four-product example](../evidence/Examples/Matrix/Sampling.lean), sampling two adjacent tiles with a uniform start misses a nonempty $M$ with probability at most $1/2$.

## 4. PoUW

For a nominated multiplication in $\hat C$, let $z(x)$ be the ordered tuple of bits required by the protocol on run $x$. Read these bits from $\hat\tau_x$. For a Pearl+ hash query, include exactly the designated data positions in that query. An ordinary product, a salted product and their operands are different tuples.

**1. Materialization.** On one run, the identified operation in $C$ receives the required bits in order. If $g_i$ supplies input $i$, then

$$\forall i,\qquad \tau_x(g_i)=z_i(x).$$

[Materialized](Definitions/Protocols/PoUW.lean) requires each source to exist. The Pearl+ construction still owes the argument from $\langle P,V\rangle=1$ to the relevant query, its timing and its inputs, up to a stated error. A digest alone cannot identify those gates.

**2. Functional correspondence.** Fix a nonempty family $X$ of runs, for example varying the salt with the same circuit and initial state. For a block $S$ of actual gates, the claim is

$$\forall i,\quad\exists g_i\in S,\quad\forall x\in X,\qquad \tau_x(g_i)=z_i(x).$$

[match_inputs](Proofs/Protocols/PoUW.lean) proves this when the same source positions in $S$ materialize the tuple throughout $X$. Take $S=C$ for a claim about the whole circuit. If the source changes with the salt, or the unrolling changes, this deduction needs a separate argument. The construction must justify the size of $X$ and which inputs vary.

**3. Joint complexity.** Let $R$ supply every input entering $S$ through fixed wires. Write $s$ for the number of computed gates in $S$. [Extracting the producers](Proofs/Accounting/Compute/Block.lean) gives $R\xrightarrow{s,0}z$ across $X$. A separate lower bound on recovery now applies directly.

$$
\big(\forall c,\ R\xrightarrow{c,0}z \implies m\le c\big)
\quad\Longrightarrow\quad m\le s.
$$

If $R$ already contains $z$, the minimum is zero. If positions share producers, count their joint cost once. [Eight positions across two periods](Proofs/Examples/SharedWork.lean) require exactly two gates.

[Replacing known values](Proofs/WORK.md) is a further argument. A cost bound alone does not identify which gates could be removed.

### How SPOT and PoUW compose

For a particular output bit, let $z$ be the claimed bit and $f$ the bit the specified operation should produce from its declared operands. On the same runs, [compose two equalities](Proofs/Protocols/PoUW.lean)

$$\underbrace{\tau(g)=z}_{\text{actual source}}\quad\land\quad
  \underbrace{z=f}_{\text{declared equation}}\quad\Longrightarrow\quad \tau(g)=f.$$

The first equality needs evidence about the actual computation. The second needs correctness of the relevant equations. The conclusion preserves exactly the restrictions already proved on $g$. In particular, a delivery can identify a source without showing that the receiver computed the bit.

* **One multiplication.** [The matrix proof](Proofs/Accounting/Enforced.lean) treats the salted product and the ordinary result separately. Only the corresponding output positions need to match. For a fixed delivery schedule, sampling the same tile throughout the family suffices for that tile.
* **Changing samples.** The [four-tile example](../evidence/Examples/Matrix/Sampling.lean) counts misses for one fixed incorrect set per history. [Sampling](Proofs/Protocols/SPOT.lean) takes the child implication as a premise. A bound on the number of missed equations cannot identify an actual source.
* **Across periods.** A later equation may hold on an incorrect earlier operand. To infer an intended result, justify the inputs along the entire path, including uses of earlier outputs.
* **Counting work.** In the [transparent example](Proofs/Examples/Realized.lean) even the correct salted and ordinary product bits can all come from primary inputs. In a [separate Boolean example](Proofs/Examples/SharedWork.lean) eight nominated positions share two computed gates. Neither example prices a hardware multiplication.

## 5. PoUS

At a [fresh address](Proofs/Accounting/Storage.lean) $i$, the designated block must return $\theta(i)$ by the deadline. Compare possible addresses from the same earlier state, including all later help. If all addresses succeed and $(\text{state},i)\xrightarrow{\infty,0}\theta(i)$, different stores require different states. [The storage proof](Proofs/Accounting/Space.lean) allows missed addresses and charges corrections.

## 6. PoUB

**Which information had to reach the chip by the deadline?** Fix a family of runs, a receiving block of $C$ and a time window.

* $Z$ is the required function of the nominated data in $(\hat C,\hat\tau)$ and the public challenge. Specify it before examining the traffic.
* $A$ is the starting fast memory and every other input available to the receiver.
* $R$ is the ordered stream of bits delivered across the chosen boundary in that window.

[PoUB requires at least $b$ bits for $Z$](Definitions/Protocols/PoUB.lean) when

$$ (A,R)\xrightarrow{\infty,0} Z \quad\text{and}\quad
   \forall f,\quad (A,f(A,R))\xrightarrow{\infty,0} Z \implies |f(A,R)|\ge b. $$

Here $f$ has fixed output width and may perform arbitrary computation. Imagine replacing the stream by the shortest summary that still lets the receiver recover $Z$. Padding and duplicate deliveries cannot increase the minimum. Taking the stream itself gives $|R|\ge b$. This is a family bound for a fixed layout. It identifies neither individual bytes nor their eventual use by a particular kernel.

**How to prove it.** Suppose the values in the actual block satisfy $\tau|_S\xrightarrow{\infty,0}Z$ and $Z$ takes at least $2^m$ values. If the starting cache has $s$ bits and all other inputs have $c$ bits, [required_incoming](Proofs/Accounting/Memory.lean) gives $b=\max(0,m-s-c)$. A summary with $k$ bits permits at most $2^{s+c+k}$ answers. The hardware proof traces every input of the block to the cache, an arrival or a local input. [matched_target](Proofs/Accounting/Memory.lean) supplies the first premise for a tuple located by PoUW in that same block across the same runs.

**What the checker establishes.** Fix a seed and vary the eight-byte store. For each store, one early receipt must support both possible later openings. The [opening check](Proofs/Accounting/Bandwidth.lean) then fixes the early table to the two prescribed sketches. [all_receipts](Proofs/Accounting/Memory.lean) proves $m=16$ suffices as a lower bound. With eight cache bits and no other help this forces at least eight bits of traffic. The later opening can fetch additional bytes. A single successful opening gives a weaker statement. See [hardware assumptions and sampling error](Proofs/HARDWARE.md) and the [fixed probes](Proofs/Accounting/Fixed.lean).

**Repeated reads.** Charge each period against its own starting cache. [Adjacent periods](Proofs/Accounting/Probes.lean) have additive physical traffic. [Two deliveries of one bit](Proofs/Examples/Pebbling.lean) together require only one bit of information in the example. A cached answer requires zero fresh bits. To claim HBM traffic, isolate that link or account for every other route in $A$. Fix or charge timing, addresses and control. Variable schedules need a separate argument.

**Resealing.** A receipt of $r$ bits is itself a sufficient summary, so $b\le r$. For a stronger claim, identify the larger data-dependent tuple that had to be available before the deadline. If that tuple can be generated from $A$, its information bound is zero even when regeneration is costly. The resealing estimates motivate a separate question about the cost of generating it.

### Compute and traffic together

Keep the same $A,R,Z$ and family $X$. Let $r=|R|$ and let $w$ count operations in the actual receiving block. If fixed wires in the block or at its inputs carry $Z$ throughout $X$, [extract the receiving circuit](Proofs/Accounting/Tradeoff.lean). It witnesses

$$(A,R)\xrightarrow{w,0}Z \quad\Longrightarrow\quad A\xrightarrow{w,r}Z.$$

The second arrow counts the actual arrivals as extra bits. A [bandwidth assumption](Definitions/Protocols/PoUB.lean) says every $A\xrightarrow{c,r}Z$ requires $L(r)\le c$. Hence $L(r)\le w$. A receiver with at most $w_{\max}$ gates rules out any $r$ with $L(r)>w_{\max}$. A claim about bits per second also needs the duration and the measured link.

[PoUB.tradeoff_iff](Proofs/Accounting/Tradeoff.lean) connects this statement to the minimum bit count for finite tuples. [Composition](Proofs/Complexity.lean) adds the budgets of successive recoveries on the same family and gate basis.

In the [block proof](Proofs/Accounting/BlockCost.lean) the extra bits are distinct imported sources of the declaration. In PoUB they can encode arrivals at the actual receiver. Equating these two counts would require a separate argument.

There is an important distinction between knowing and computing. $A$ supplies actual input bits. A compressed copy goes into $A$ in compressed form. Its decoder costs gates. $Z$ must be located at actual sources, since an arbitrary function of the block could itself perform the expensive computation for free.

**One general lower bound.** If $d$ requested bit functions are pairwise distinct across $X$ and none is already an input wire in $A$, then $r+w\ge d$. Each requires a distinct delivery position or a distinct gate output. Repeated uses count once. This holds for a single-output Boolean gate basis, even allowing a sender that knows the answers. It puts no price on sender work. For a [solved example and the role of timing](Proofs/HARDWARE.md#when-can-a-transfer-replace-computation), see the two-period circuit.

The same gates may also witness PoUW. Apply both bounds to the same computation. Adding their work charges requires a disjointness argument or a joint bound.

## What counts as training?

We study whether resource constraints compatible with inference can rule out
efficient training. The benchmark asks how much unconstrained pre-training
would be needed to match the improvement in a model's held-out perplexity.
We then ask what every circuit attaining that improvement must compute.

### Measuring progress in equivalent pre-training compute

Let $F(e)$ be the lowest held-out byte perplexity we can replicate with
unconstrained pre-training at compute budget $e$. A checkpoint with perplexity
$p$ has **equivalent pre-training compute** $E(p)$, the least budget at which
the frontier reaches $p$. Our enwik8 task asks a continuation to match the
quality attainable with 10% more equivalent pre-training compute.

$$
p_{\mathrm{final}} \le F\bigl(1.10 E(p_{\mathrm{start}})\bigr).
$$

For example, if a checkpoint cost 150 units to train but its perplexity is
attainable in 100, its target is $F(110)$. Actual expenditure enters the
efficiency comparison separately. We estimate the frontier only over the
range of measured budgets.

### Training success

Fix $n$ inputs $x_j$, a binary test $Q_j$ on each returned model and a required
number of successes $h$. The same Boolean circuit $C$ operates on every input.
[The task and the prohibited class](Definitions/Models/Training.lean) at gate
budget $B$ are

$$
T(C) \iff \sum_{j=1}^{n} Q_j(C(x_j)) \ge h,
\qquad
C\in\mathcal C_{-} \iff T(C) \land |C|\le B.
$$

For enwik8 each input supplies a checkpoint, training text and predetermined
randomness. The program is fixed before evaluation. We assume it has no access
to the evaluation text or a precomputed solution. The test evaluates the
returned predictor on separate text.

Write $T_{10}(C)$ for the +10% task. For **each** of ten estimates of $F$,
at least seven of the same eight fresh starts must meet the target. The
successful starts may differ across estimates. A target outside calibration
support cannot certify a success.

### The all-operand conjecture

Each forward projection multiply-accumulate (MAC) reads a weight, an activation
and a running sum. These values can share information. A single updated matrix
can serve many tokens, and a partial sum can be recomputed from earlier products.
We therefore price reconstruction **jointly**.

* $m_C(U)$ counts the Boolean gates implementing MACs that read at least one
  operand in $U$. Count each gate once.
* $b(S)$ counts the distinct source bits of a collection $S$ of operand words.
  Reading the same source twice adds no bits.
* $X\xrightarrow{c,k} S$ means one decoder of at most $c$ Boolean gates recovers
  every value in $S$ from the original input bits $X$, constants and at most $k$
  additional bits. The decoder must work on every allowed input. Its wiring is
  fixed, while the additional bits may depend arbitrarily on the input.

**Conjecture.** Every successful continuation admits a collection $U$ that
touches at least $G$ gates of MAC work. For every subset of $U$, recovery
within $c$ gates requires at least $\beta$ extra bits per distinct source bit.

$$
\forall C,\quad T_{10}(C)\implies
\exists U,\quad m_C(U)\ge G
\quad\land\quad
\forall S\subseteq U,\ \forall k,\quad
(X\xrightarrow{c,k}S)\implies k\ge\beta b(S).
$$

**Scope.** A learner can improve by updating channel gains or normalization
parameters while keeping the projection matrices fixed. The conjecture
counts the effects visible at projection inputs. It gives no credit for
the work that produced those updates outside the projections.

**Falsification.** Exhibit a passing circuit for which **every** collection
covering $G$ gates contains a subset recoverable below the claimed rate.
A decoder for one subset rules out only collections containing it.
[Replaying groups of tokens](Proofs/Training/Conjecture.md) can instead bound
the work covered by any jointly hard collection.

### Which efficient learners does this exclude?

[Explore parameter regimes](../evidence/enwik8.html) by opening the file in a browser.
The experiment evaluates one fixed learner across starts. If the wiring of $C_P$
varies with the inputs, a proof must justify representing the family by that
learner and account for the cost. One observed circuit cannot supply this step.

Fix a total gate budget $B$. [The prohibited set](Definitions/Models/Enwik8.lean)
contains exactly the learners that meet the continuation target within $B$.
The block policy and the operand conjecture are separate from membership.

$$
\mathcal C_-(B)=\{C:T_{10}(C)\land |C|\le B\}.
$$

**Baseline.** With nonempty operand words, the [replay proof](Proofs/Training/Enwik8.lean)
already excludes $B\le c$ under the conjecture alone. Recompute the entire learner
from the free inputs and read every chosen word with zero extra bits.
A successful learner this small would refute the conjecture.

**What policy adds.** For $B>c$, suppose the joint evidence gives a single
comparison learner in the same study reproducing the actual learner's predictions
on all eight starts. It may use a different circuit. Each block costs at most $c$.
Let $Q$ here be the total import allowance summed across blocks, counting each
external source once per consuming block. For the hard collection, assume at most
$L$ covered gates escape local accounting and at most $r$ covered gates can be
charged per visible source bit. At the assumed rate of one half, success requires

$$G\le L+2rQ.$$

The [Lean proof](Proofs/Training/Enwik8.lean) applies the block decoder to
whole visible words. A fixed cap of $k$ imports on $m$ blocks gives $Q=mk$.
A rate cap of $\alpha$ per occupied gate and transfer overhead $h$ gives
$Q=\alpha(B+h)$. The fixed cap alone gives no occupied-gate rate.

When $L+2rQ<G$, the comparison learner cannot succeed. Matching predictions
transfer the same loss test for every fit. Thus the number of verifier runs
with $\langle P,V\rangle=1$ and a prohibited learner is at most the sum of
the component error counts. Each run identifies a whole learner, separately
from its eight evaluation starts. The conjecture, faithful experiment model,
component errors, packing and transfer from joint evidence remain premises.
A declaration matching a single observed run does not establish transfer.

### Calibration and scope

* **Learning target.** [The experiment](../../calibration/learning/PROTOCOL.md#matched-reference-frontier-enwik8-v1)
  screens eight recipes at matched budgets and replicates the best two on
  four paired seeds. Two estimators, each fit on all four seeds and with each
  seed omitted in turn, give ten sensitivity checks. They share observations.
  A [schedule control](../../calibration/learning/PROTOCOL.md#starting-checkpoint-control)
  tests whether the gain persists from a stronger checkpoint at equal cost.
* **Work threshold.** Set $G$ to 1% of the forward projection gates in 16
  full reference updates, rounded up. This absolute threshold is unchanged
  by padding a candidate with frozen projections.
* **Reconstruction.** Set $c=5.367\times10^{14}$ and $\beta=1/2$.
  Under explicit replay and fan-out assumptions, [rank-six adapters in four
  layers](Proofs/Training/Conjecture.md#how-replay-can-rule-out-every-large-collection)
  cap the jointly hard work at less than 2.733% of the reference. This
  challenges a 3% threshold if the learner passes. It leaves 1% open.

[Lean states the experiment](Definitions/Models/Enwik8.lean) and proves
[the exact negation](Proofs/Training/Frontier.lean). The numerical
parameters are hypotheses. Establishing them at frontier scale would require
evidence across model sizes, training budgets and algorithm families.

### Naive slowdown for dense frontier training

To estimate the scale of the effect on a conventional matrix product, assume each block pays
the full joint price of its distinct incoming words, 16 bits per weight,
16 per activation and 32 per partial sum. A block of $5.367\times10^{14}$
gates admits 65,536 additional bits. For $w,a,s$ such words and $z$ free
dot starts, the three index projections bound the assigned MAC count $M$.

$$
16w+16a+32s\le 65536,\qquad
M^2\le wa(s+z)\quad\implies\quad M\le35673.28+30z.
$$

Each dot has one free start. At length 8,192 and 12,615 gates per MAC,
[summing across blocks](../../calibration/learning/learning/witnesses/README.md#why-the-naive-bound-is-large)
requires **at least 1,188,250 times the ordinary matrix gate count in provisioned capacity**.
If the products account for one third of ordinary training gates and the
charges survive shared blocks, that alone requires **at least 396,083 times the ordinary total training cost**.

This calculation assumes whole MACs in fixed order. A [25-bit encoding](../../calibration/learning/learning/witnesses/README.md#cover-all-three-projection-operands)
already challenges full price for the first 32-bit sum. The [Lean implication](Proofs/Training/README.md#from-selected-operand-hardness-to-a-gate-lower-bound)
requires a packing argument and an import limit proportional to occupied
gates to bound actual circuit size. Neither claim proves a wall-clock slowdown.

## Composition

Fix the [feasible, permitted and prohibited sets](Definitions/Goals.lean) before interaction. Use a family as the object of a claim that compares inputs. Each relation takes just its own arguments. [Combine them](Definitions/Composition.lean) on the same computation, placement, pebbling and common explanation $e$, including the decoder result and claimed values. Only then forget the explanation.

$$C\in\mathcal E\iff \exists e,\quad \bigwedge_i R_i(C,e).$$

Each error bounds the joint event $\langle P,V\rangle=1$ and failure of a relation. [Count](Definitions/Finite.lean) every run, including refusals. If every run is feasible and $\mathcal H\cap\mathcal E\cap\mathcal C_- = \varnothing$, the sum of the errors bounds the probability of a positive verdict on prohibited computation. Otherwise also bound the remaining overlap.

[Hardware](Definitions/Models/Hardware.lean), [inference](Definitions/Models/Inference.lean) and [training](#what-counts-as-training) give examples of the three sets. From `experimental/`, run `bash check.sh --definitions` with Lean 4.34.0 for the statements and `bash check.sh --accounting` for the derivations.

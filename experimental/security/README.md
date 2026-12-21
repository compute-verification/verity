# What a verifier verdict establishes

[Unroll the prover](Computation.lean) on the inputs it receives. The actual circuit $C$ has a determined evaluation $\tau$. The prover describes a circuit $\hat C$ and commits to claimed values $\hat\tau$, which can be incorrect. A hat always denotes a declaration. Write $\tau[g_1,\dots,g_k]$ for values in order, retaining repetitions.

Fix the registered values $\theta$ and the decoder. On advice $a$, the decoder identifies $\hat C$ and only the references required by the chosen protocols. A fixed reference takes no advice. The verifier derives the references from the same advice for every check. A proof that relies on an early choice must establish when that choice became fixed. Private values can remain hidden.

## How to read a resource claim

Use the [three questions](../README.md) on the same computation and family of runs.

| Question | What the proof must identify | A common overclaim |
|---|---|---|
| **Materialization** | The [actual sources](Protocols/PoUW.lean), device and deadline for a declared value or a specified function of it | An early receipt implies the full data was present. |
| **Causality** | What was [fixed before each challenge](../Causality.lean) and what can vary across continuations | A later delivery must depend on the new challenge. |
| **Complexity** | The [inputs, cost model and joint lower bound](../Accounting/Tradeoff.lean) for producing the required values | Two uses of a value require two computations or transfers. |

**Functional correspondence** connects runs. A source that carries the required bit on one run may fail to do so on another. When a bound needs one source to work throughout the family, prove that explicitly. Causality separately constrains which inputs that source can depend on.

## 1. Registration and policy

**Setup only.** The experiment fixes the initial history before the first period. For any two continuations $u,v$ of that history, including observations in different periods, [RegisteredAtSetup](Protocols/Registration.lean) requires

$$\mathrm{setup}(u)=\mathrm{setup}(v)\implies\theta_u=\theta_v.$$

The entry identifiers and their values are fixed at setup. A commitment binds a value. Registration designates it for later reference. Policy decides which uses qualify for an exemption.

The decoder supplies a partial map $r_a$ from declared gates to entries of $\theta$. On each run with $\langle P,V\rangle=1$, [registration consistency](Protocols/Registration.lean) requires

$$r_a(\hat g)=i \implies \hat\tau(\hat g)=\theta(i).$$

The reference may name an input or a computed output. Two gates referring to the same entry agree, even across periods with different gate numbers. Naming an output says nothing about whether its producing equation holds. Registering newly computed values after setup would require an explicit policy for additions and when they take effect. Earlier work would still count. Reusing a proof about an earlier block also requires that the [old wiring and values](../Growth.lean) agree wherever that proof depends on them. A wire from an earlier result keeps its ordinary meaning.

[Policy](Protocols/Policy.lean) exempts only referenced primary inputs from the limit of $k$ distinct external sources per block. A computed source in another block still counts. The [matrix verifier](../Examples/Matrix/Run.lean) compares four commitments with the setup record. In this transparent encoding, equality of commitments implies equality of values. The theorem assumes the verifier receives its record from setup and allows arbitrary later transcripts. [The joint proof](../Accounting/Enforced.lean) identifies the same four values in the bandwidth opening. Establishing their use by the actual multiplication is a separate obligation.

**Choice matters.** With 0 and 1 registered, a single advice bit can select either value even at $k=0$. For fixed $\theta$ and public parameters, if $a$ has at most $2^r$ possibilities, any tuple of registered reads selected by that advice has at most $2^r$ possibilities jointly.

Suppose the same advice selects the circuit, its $n$ blocks, the references and the operations to inspect. With at most $k$ other external bits per block, [the number of possible tuples](../Accounting/Declared.lean) of correctly evaluated results is at most

$$2^r \cdot (2^k)^n = 2^{r+kn}.$$

This counts the advice once, even when it changes the wiring. Applying the bound to claimed results requires a correctness argument. A fresh independent choice must also be accounted for.

## 2. Network

For each monitored direction and tick, $L$ lists the actual source gates delivered by the [pebbling](Models/Hardware.lean). The decoder supplies the ordered declared references $\hat L$. The protocol fixes how to read each reference as a bit string $F(\hat g)$ from the same declaration.

$$\hat L=[\hat g_1,\ldots,\hat g_m]\quad\implies\quad \tau[L]=F(\hat g_1)\Vert\cdots\Vert F(\hat g_m).$$

[The relation](Protocols/Network.lean) preserves order, repeated transfers and empty ticks. The [reference schedule](../Constructions/Link.lean) sends one existing commitment every other tick. Its frame contains a value byte and a blinding byte. The [port theorem](../Accounting/Network.lean) requires an authentic report, an accurate observation of the directed link and the specified clock and queue behavior. To cover every incoming bit, also account for all other routes.

## 3. SPOT and its argument

The decoder specifies blocks. Their boundary values all come from one $\hat\tau$. Let $M$ be the set of blocks with incorrect equations. For the sampled blocks $S$, the required implication is

$$\langle P,V\rangle=1 \implies S\cap M=\varnothing$$

up to the [child argument's error](Protocols/Flock.lean). The child must establish the exact statement selected by its parent. [Sampling](Protocols/SPOT.lean) needs $M$ fixed before the challenge. In the [four-product example](../Examples/Matrix/Sampling.lean), sampling two adjacent tiles with a uniform start misses a nonempty $M$ with probability at most $1/2$.

## 4. PoUW

For a nominated multiplication in $\hat C$, let $z(x)$ be the ordered tuple of bits required by the protocol on run $x$. Read these bits from $\hat\tau_x$. For a Pearl+ hash query, include exactly the designated data positions in that query. An ordinary product, a salted product and their operands are different tuples.

**1. Materialization.** On one run, the identified operation in $C$ receives the required bits in order. If $g_i$ supplies input $i$, then

$$\forall i,\qquad \tau_x(g_i)=z_i(x).$$

[Materialized](Protocols/PoUW.lean) requires each source to exist. The Pearl+ construction still owes the argument from $\langle P,V\rangle=1$ to the relevant query, its timing and its inputs, up to a stated error. A digest alone cannot identify those gates.

**2. Functional correspondence.** Fix a nonempty family $X$ of runs, for example varying the salt with the same circuit and initial state. For a block $S$ of actual gates, the claim is

$$\forall i\;\exists g_i\in S\;\forall x\in X,\qquad \tau_x(g_i)=z_i(x).$$

[match_inputs](Protocols/PoUW.lean) proves this when the same source positions in $S$ materialize the tuple throughout $X$. Take $S=C$ for a claim about the whole circuit. If the source changes with the salt, or the unrolling changes, this deduction needs a separate argument. The construction must justify the size of $X$ and which inputs vary.

**3. Joint complexity.** Let $R$ supply every input entering $S$ through fixed wires. Let $\mathrm{CC}_X(z\mid R)$ be the minimum number of computed gates needed to produce the entire tuple from $R$ throughout $X$, in the same gate basis. Then

$$m\ \le\ \mathrm{CC}_X(z\mid R)\ \le\ \#\{\text{computed gates in }S\}.$$

The left inequality is a separate lower bound to prove or assume. [producers and work_lower_bound](../Accounting/Compute/Block.lean) prove the right inequality and transfer the lower bound to $S$. If $R$ already contains $z$, the minimum is zero. If positions share producers, count their joint cost once. [Eight positions across two periods](../Examples/SharedWork.lean) require exactly two gates.

[Replacing known values](../WORK.md) is a further argument. A cost bound alone does not identify which gates could be removed.

### How SPOT and PoUW compose

For a particular output bit, let $z$ be the claimed bit and $f$ the bit the specified operation should produce from its declared operands. On the same runs, [compose two equalities](Protocols/PoUW.lean)

$$\underbrace{\tau(g)=z}_{\text{actual source}}\quad\land\quad
  \underbrace{z=f}_{\text{declared equation}}\quad\Longrightarrow\quad \tau(g)=f.$$

The first equality needs evidence about the actual computation. The second needs correctness of the relevant equations. The conclusion preserves exactly the restrictions already proved on $g$. In particular, a delivery can identify a source without showing that the receiver computed the bit.

* **One multiplication.** [The matrix proof](../Accounting/Enforced.lean) treats the salted product and the ordinary result separately. Only the corresponding output positions need to match. For a fixed delivery schedule, sampling the same tile throughout the family suffices for that tile.
* **Changing samples.** [The four-tile theorem](../Examples/Security.lean) uses one event for both forms and all four tiles. With a sound child, at most half of all equally weighted trials yield a positive verdict with any incorrect tile. Add the count of positive verdicts missing the required observation. The source match is a separate premise. Prove distinctness on the remaining runs before adding work credits. This bound alone does not guarantee that any runs remain.
* **Across periods.** A product may be correct on its supplied operands even if an earlier operand is incorrect. For the intended chain product, [follow the wires](../Examples/Influence.lean) and exclude outputs whose paths intersect possible errors. The [two-period example](../Examples/Fanout.lean) changes one earlier result. All four later equations hold, yet zero, two or four final values differ depending on the later operands.
* **Counting work.** In the [transparent example](../Examples/Realized.lean) even the correct salted and ordinary product bits can all come from primary inputs. In a [separate Boolean example](../Examples/SharedWork.lean) eight nominated positions share two computed gates. Neither example prices a hardware multiplication.

## 5. PoUS

At a fresh address $i$, the designated block must return $\theta(i)$ by the deadline. Compare possible addresses from the same earlier state, including all later help. If all addresses succeed and that state alone determines the answers given the address, different stores require different states. [The storage proof](../Accounting/Space.lean) allows missed addresses and charges corrections.

## 6. PoUB

**Which information had to reach the chip by the deadline?** Fix a family of runs, a receiving block of $C$ and a time window. Write $U\to V$ if equal $U$ always gives equal $V$ across those runs. This is [FixedBy](../Causality.lean).

* $Z$ is the required function of the nominated data in $(\hat C,\hat\tau)$ and the public challenge. Specify it before examining the traffic.
* $A$ is the starting fast memory and every other input available to the receiver.
* $R$ is the ordered stream of bits delivered across the chosen boundary in that window.

[PoUB requires at least $b$ bits for $Z$](Protocols/PoUB.lean) when

$$ (A,R)\to Z \quad\text{and}\quad
   \forall f,\quad (A,f(A,R))\to Z \implies |f(A,R)|\ge b. $$

Here $f$ has fixed output width and may perform arbitrary computation. Imagine replacing the stream by the shortest summary that still lets the receiver determine $Z$. Padding and duplicate deliveries cannot increase the minimum. Taking the stream itself gives $|R|\ge b$. This is a family bound for a fixed layout. It identifies neither individual bytes nor their eventual use by a particular kernel.

**How to prove it.** Suppose the actual block determines $Z$ and $Z$ takes at least $2^m$ values. If the starting cache has $s$ bits and all other inputs have $c$ bits, [required_incoming](../Accounting/Memory.lean) gives $b=\max(0,m-s-c)$. A summary with $k$ bits permits at most $2^{s+c+k}$ answers. The hardware proof traces every input of the block to the cache, an arrival or a local input. [matched_target](../Accounting/Memory.lean) supplies the first premise for a tuple located by PoUW in that same block across the same runs.

**What the checker establishes.** Fix a seed and vary the eight-byte store. For each store, one early receipt must support both possible later openings. The [opening check](../Accounting/Bandwidth.lean) then fixes the early table to the two prescribed sketches. [all_receipts](../Accounting/Memory.lean) proves $m=16$ suffices as a lower bound. With eight cache bits and no other help this forces at least eight bits of traffic. The later opening can fetch additional bytes. A single successful opening gives a weaker statement. See [hardware assumptions and sampling error](../HARDWARE.md) and the [fixed probes](../Accounting/Fixed.lean).

**Repeated reads.** Charge each period against its own starting cache. [Adjacent periods](../Accounting/Probes.lean) have additive physical traffic. [Two deliveries of one bit](../Examples/Pebbling.lean) together require only one bit of information in the example. A cached answer requires zero fresh bits. To claim HBM traffic, isolate that link or account for every other route in $A$. Fix or charge timing, addresses and control. Variable schedules need a separate argument.

**Resealing.** A receipt of $r$ bits is itself a sufficient summary, so $b\le r$. For a stronger claim, identify the larger data-dependent tuple that had to be available before the deadline. If that tuple can be generated from $A$, its information bound is zero even when regeneration is costly. The resealing estimates motivate a separate question about the cost of generating it.

### Compute and traffic together

Keep the same $A,R,Z$ and family $X$. Let $r=|R|$ and let $w$ count operations in the actual receiving block. If fixed wires in the block or at its inputs carry $Z$ throughout $X$, [extract the receiving circuit](../Accounting/Tradeoff.lean). It witnesses

$$\mathrm{CC}_X(Z\mid A,R)\le w.$$

A [trade-off](../Accounting/Tradeoff.lean) gives a lower bound $L(r)$ on this complexity for every allowed $r$-bit stream. Hence $w\ge L(r)$. A hardware work limit $w_{\max}$ rules out any $r$ with $L(r)>w_{\max}$. This also explains why a linear price per regenerated bit needs its own argument.

[Conditional circuit complexity](Complexity.lean) describes the same frontier from the other direction. Fix a family of runs, local inputs $A$ and a finite target tuple $Z$. Write $K_c(Z\mid A)$ for the least number of extra bits that let one circuit of at most $c$ computed gates recover $Z$ on every run. The extra bits can be arbitrary functions of the run. [PoUB.tradeoff_iff](../Accounting/Tradeoff.lean) proves that a proposed work lower bound $L$ holds exactly when $K_c(Z\mid A)\le r$ implies $L(r)\le c$ for every $c,r$.

In the [block proof](../Accounting/BlockCost.lean) the extra bits are distinct imported sources of the declaration. In PoUB they can encode arrivals at the actual receiver. Equating these two counts would require a separate argument.

There is an important distinction between knowing and computing. $A$ supplies actual input bits. A compressed copy goes into $A$ in compressed form. Its decoder costs gates. $Z$ must be located at actual sources, since an arbitrary function of the block could itself perform the expensive computation for free.

**One general lower bound.** If $d$ requested bit functions are pairwise distinct across $X$ and none is already an input wire in $A$, then $r+w\ge d$. Each requires a distinct delivery position or a distinct gate output. Repeated uses count once. This holds for a single-output Boolean gate basis, even allowing a sender that knows the answers. It puts no price on sender work. For a [solved example and the role of timing](../HARDWARE.md#when-can-a-transfer-replace-computation), see the two-period circuit.

The same gates may also witness PoUW. Apply both bounds to the same computation. Adding their work charges requires a disjointness argument or a joint bound.

## What counts as training?

**A circuit learns if it returns a model that meets the target on enough
starts.** Fix the inputs, the test of each output and the required number
of successes. Evaluate the same circuit on every start.

On enwik8 the inputs are a starting checkpoint and training text. The
circuit returns a predictor. We measure its perplexity on separate text.
We assume the program is fixed before evaluation and has no access to
that text or a precomputed solution.

**How much did it learn?** Suppose a checkpoint cost 150 units to train
but the best unconstrained pre-training method we measured reaches the
same perplexity in 100. Its **equivalent pre-training compute** is 100.
The **+10%** task asks for the perplexity attainable in **110** units.
One circuit must reach the target on at least seven of eight fresh starts
under each of ten estimates of the unconstrained frontier. The seven can
differ across estimates.

**How cheaply can it do that?** Keep the task fixed. A cost conjecture
says that every successful circuit satisfying a specified constraint
uses at least a proposed number of gates. One successful circuit below
that cost, with evidence that it satisfies the constraint, refutes the
conjecture. Whether a protocol enforces the constraint is a separate claim.

[Training.lean](Models/Training.lean#L4-L63) defines success, the enwik8
test and the cost claim together. [Calibration](../../calibration/learning/README.md)
estimates the thresholds. [Training proofs](../Training/README.md) study
specific constraints, including $K_c$ on matrix operands.

## Composition

Fix the [feasible, permitted and prohibited sets](Goals.lean) before interaction. Use a family as the object of a claim that compares inputs. Each relation takes just its own arguments. [Combine them](Composition.lean) on the same computation, placement, pebbling and common explanation $e$, including the decoder result and claimed values. Only then forget the explanation.

$$\mathcal E=\{C\mid \exists e,\; \bigwedge_i R_i(C,e)\}.$$

Each error bounds the joint event $\langle P,V\rangle=1$ and failure of a relation. [Count](Finite.lean) every trial, including refusals. If every run is feasible and $\mathcal H\cap\mathcal E\cap\mathcal C_- = \varnothing$, the sum of the errors bounds the probability of a positive verdict on prohibited computation. Otherwise also bound the remaining overlap.

[Hardware](Models/Hardware.lean), [inference](Models/Inference.lean) and [training](#what-counts-as-training) give examples of the three sets. Run `bash check.sh --security` with Lean 4.34.0 for the standalone layer and `bash check.sh --accounting` for the derivations.

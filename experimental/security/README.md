# The security argument for Verity

Could a prover produce convincing evidence for a permitted workload while doing something prohibited on the same devices? The verifier sees messages and its own inputs. The security claim concerns **everything the prover computed**, including work that contributed to none of those messages.

The protocols jointly constrain the relationship between the prover's declaration and its actual computation. Let $\mathcal E$ be the set of computations for which **one common explanation** satisfies all these constraints. The central question is whether

$$
\mathcal H \cap \mathcal E \cap \mathcal C_- = \varnothing,
$$

where $\mathcal H$ is the feasible set and $\mathcal C_-$ is the prohibited set. We call this condition *exclusion*.

**Lean proves a conditional soundness bound.** Under exclusion, the probability of a positive verdict on a feasible prohibited computation is at most the sum of the component errors and an allowance for unexplained verdicts. A deployment must justify those bounds and exclusion.

The [memory review](#memory-review) develops the space and bandwidth claims. The [training argument](#what-counts-as-training) derives a sufficient condition for exclusion. The [status table](#status-of-the-argument) lists the outstanding assumptions.

```mermaid
flowchart TD
    V[Positive verdict on a feasible run] --> U[No matching replay]
    V --> F[Matching replay with a failed relation]
    V --> E[Matching replay with all relations satisfied]
    U --> A[Unexplained verdict bound]
    F --> B[Component error bounds]
    E -->|Exclusion| S[Outside the prohibited set]
```

## Computational model

| Symbol | Meaning |
|---|---|
| $P,V$ | A prover program and the verifier |
| $\langle P,V\rangle=1$ | A positive verdict at the chosen verifier decision |
| $C_P(x,\rho)$ | The circuit obtained by unrolling $P$ through a specified decision on inputs $x$ and random choices $\rho$ |
| $\tau(g)$ | The evaluated bit at gate $g$ of $C_P$ |
| $\hat C,\hat\tau$ | The declared circuit and the claimed values at its gates |
| $\theta$ | Values designated at registration |
| $\mathcal H,\mathcal C_+(w),\mathcal C_-$ | Feasible computations, permitted computations for workload $w$, and prohibited computations |
| $\mathcal E$ | Computations admitting a common explanation |

**What ran.** The [prover program](Definitions/Computation.lean) starts with public and private inputs, registered values, prior state and randomness. It can receive external inputs, messages, fresh random bits and challenges over time. It branches on available bits. A send selects an existing bit. [Unrolling](Proofs/Unroll.lean) records each executed operation, even one whose output is never sent. An input can change which branch runs and hence the wiring of $C_P$.

**What was declared.** A fixed decoder maps advice to $\hat C$ and the references the protocols need. The declaration can grow across periods. It may describe a computation retrospectively even if the protocol fixes particular values earlier. Evaluating $C_P$ on the actual inputs gives $\tau$. The equations of $\hat C$ can fail on $\hat\tau$. A proof about $\hat C$ needs an explicit relation to $C_P$ before it constrains actual work.

**Where and when.** A [placement](Definitions/Models/Hardware.lean) assigns each gate a device and a tick. A wire records a use. A *pebbling* records the copies held at the start of each tick and the ordered deliveries during it. A gate may read only available values. Recomputation uses a new gate. Two deliveries of the same bit count twice.

Select a [block of the actual circuit](Proofs/Accounting/Blocks.lean) by devices and a time interval $[a,b)$. The hardware model bounds operations per device per tick, retained bits per device and deliveries per directed link per tick. All bounds apply to one placement and one legal pebbling. A block of $\hat C$ can span several devices and time intervals.

### One period

Fix a verifier decision before observing the run. In the security experiment, [replay](Properties/Period.lean) checks the messages against one fixed $P$ on the inputs released so far. The verifier need never see the program or its private inputs. A later abort preserves the [replayed prefix](Proofs/Period.lean). The [error bound](#composition) applies to that fixed decision. Reusing a result from an earlier period requires agreement on the [wiring and values](../verity/Circuit/Growth.lean) that result used.

## Security goals

Fix the sets before interaction. Each $\mathcal C_+(w)$ must be disjoint from $\mathcal C_-$. Computations may lie in neither. The [definitions](Definitions/Goals.lean) allow the object being classified to be an individual computation or a whole family indexed by inputs. Choose the same object for all sets in an argument.

**Soundness.** For any $P$ and $x$ with every continuation feasible, the remaining random choices must satisfy

$$
\Pr\big[\langle P,V\rangle=1 \ \land\ C_P\in\mathcal C_-\big]\le\delta.
$$

This is a joint probability. The experiment counts every run, including refusals and aborts.

**Usefulness.** Choose one implementation $P_w$ per workload. For every valid request it must be feasible on every continuation and satisfy

$$
\Pr\big[\langle P_w,V\rangle=1 \ \land\ C_{P_w}\in\mathcal C_+(w)\big]\ge 1-\eta.
$$

The [inference model](Definitions/Models/Inference.lean) illustrates how a permitted set can specify both behavior and resource limits.

**Privacy.** For these same implementations, each auditor $A$ must have one efficient simulator $S_A$ that works across all valid requests $x$ and workloads. For each such request,

$$
\operatorname{View}_A(x)\ \approx\ S_A(\operatorname{Disclose}_A(x)).
$$

The simulator receives only the authorized disclosure, which includes the verdict. The experiment specifies the observations, disclosure and comparison. Some [reference examples](../evidence/README.md) disclose private values.

## Composition

Let $e$ contain the shared declaration, claimed values and any witnesses needed by the checks. Each relation uses only the parts it needs. [Composition](Definitions/Composition.lean) requires

$$
\mathcal E=\{C_P\mid \exists e,\ \forall i,\ R_i(C_P,e)\}.
$$

**The order of the quantifiers matters.** Suppose a memory check concerns one matrix and a computation check concerns another. Both checks could succeed without establishing that the multiplication used the matrix in memory. A common explanation must connect the two references to the same value. Any required timing of that choice belongs in the relations too.

Fix one explanation $e$ per run. Let $\delta_i$ bound the probability of a positive verdict with a matching replay but a false $R_i(C_P,e)$. Let $u$ bound the probability of a positive verdict with no matching replay. Count all such runs against soundness. Under feasibility and exclusion, [the period theorem](Proofs/Period.lean) gives

$$
\Pr\big[\langle P,V\rangle=1 \ \land\ C_P\in\mathcal C_-\big]
\le u+\sum_i\delta_i.
$$

On a matching replay with every relation true, $C_P\in\mathcal H\cap\mathcal E$. Exclusion rules out membership in $\mathcal C_-$. The [union bound](Proofs/Composition.lean) covers the remaining cases without an independence assumption. Lean [counts runs](Definitions/Finite.lean) with multiplicity. Dividing by the original nonzero count gives the displayed rates. If exclusion fails, the remaining overlap needs its own bound.

## How to read a resource claim

1. **Materialization.** Which bits must occur at which actual sources, on which devices, by what deadline?
2. **Causality.** What was fixed before the challenge? Which later inputs could affect the response?
3. **Complexity.** Given those inputs, how much work or additional information does producing the required tuple cost?

For the last two questions, fix a family $\Omega$ of runs. Write

$$
X\xrightarrow{c,k}Y
$$

when [one fixed circuit](Definitions/Complexity.lean) with at most $c$ computed gates recovers the entire tuple $Y$ from $X$ and $k$ extra bits on every run in $\Omega$. The extra bits may depend arbitrarily on the run. Their production is free. Specify the gate basis, all input wires and whether constants are available. With free constants a single run gives no lower bound.

Write $X\xrightarrow{\infty,0}Y$ when equal $X$ implies equal $Y$ throughout $\Omega$. For example, if $X$ is the history before a challenge, this [causality statement](Proofs/Causality.lean) says that later choices cannot change $Y$. It places no finite bound on work. For a common basis and family, [composition of decoders](Proofs/Complexity.lean) gives

$$
X\xrightarrow{c,k}Y \ \land\ Y\xrightarrow{d,b}Z
\quad\Longrightarrow\quad X\xrightarrow{c+d,k+b}Z.
$$

These are upper bounds. A joint circuit may share intermediate results. Adding lower bounds requires justification that the same work cannot satisfy both claims.

**When the circuit varies.** The [family theorem](Proofs/Period.lean) requires a decoder valid across the entire comparison family, derived from even one positive run satisfying all relations. The comparison family specifies where the decoder must work. The list of verifier runs supplies the error weights. A [common rule for each tick](Proofs/Accounting/Local.lean) is one way to justify this. Its inputs must include any control choices that convey information.

## Protocol guarantees

Registration, policy and SPOT constrain the declaration. Resource accounting connects selected facts about that declaration to the actual computation.

### 1. Registration

**Which values were fixed at setup?** The [registration relation](Definitions/Protocols/Registration.lean) fixes entry identifiers and values $\theta$ across all continuations of the same setup. A declaration may change which gates refer to them. For every reference,

$$
\operatorname{ref}(\hat g)=i\quad\Longrightarrow\quad\hat\tau(\hat g)=\theta(i).
$$

[Two references to one entry agree](Proofs/Protocols/Registration.lean), even when their gate numbers differ. A reference may name a computed output. Correctness of its producing equation still requires a proof. A construction must bind the references to the setup record and account for any [choices encoded by advice](Proofs/Accounting/Declared.lean).

### 2. Policy

**What fits in a declared block?** The [block policy](Definitions/Protocols/Policy.lean) assigns the computed gates of $\hat C$ to $n$ blocks. Each contains at most $c$ operations and reads at most $k$ distinct external sources after exempting registered primary inputs. A computed source from another block still counts, even if registered.

[Lean proves these limits](Proofs/Protocols/Policy.lean) for the declaration given registration consistency. Transferring them to $C_P$ or a circuit reproducing its results requires another argument.

### 3. SPOT

**Which declared equations hold?** Let $M$ be the blocks with incorrect equations on the common assignment $\hat\tau$. For the sample $S$, the [child argument](Definitions/Protocols/SPOT.lean) must prove the exact request, including openings consistent with one assignment. With those openings bound to $\hat\tau$, the required implication outside the child error is

$$
\langle P,V\rangle=1 \quad\Longrightarrow\quad S\cap M=\varnothing.
$$

Suppose the history before sampling fixes $M$, and at each history any fixed nonempty set has miss probability at most $\epsilon$ over fresh challenges. [Lean bounds](Proofs/Protocols/SPOT.lean) the probability of a positive verdict with $M\ne\varnothing$ by $\epsilon$ plus the probability that the implication fails. The [two-stage script](Properties/SPOT.lean) orders the first challenge, intermediate commitment and second challenge. Each stage needs its own justification of binding and freshness.

### 4. PoUW

**Where do the declared values occur in the actual computation?** Proof of useful work relates a nominated tuple $z$ of declared bits to actual gates. The tuple can concern any selected multiplication, independently of SPOT's partition.

* **Materialization.** On one run the [designated sources](Definitions/Protocols/PoUW.lean) of an observed operation carry the bits $z_i$. For Pearl+, deriving this from a verdict requires evidence of the relevant query, its inputs and its timing. A digest alone leaves that step open.
* **Functional correspondence.** Across $\Omega$, [a common source](Proofs/Protocols/PoUW.lean) for each position in a block $B$ gives
  $\forall i,\ \exists g_i\in B,\ \forall \omega\in\Omega,\ \tau_\omega(g_i)=z_i(\omega)$.
  Choosing $g_i$ separately after observing each run would be weaker.
* **Joint complexity.** If $X$ supplies every input to $B$ through fixed wires, [extracting its producers](Proofs/Accounting/Compute/Block.lean) gives $X\xrightarrow{s,0}z$ for $s$ computed gates in $B$. A lower bound on the cost of this recovery now applies to $s$. Repeated uses can share producers. An imported answer may cost zero local gates.

**Composition with SPOT.** Suppose PoUW locates an output bit $\tau(g)=z$ and the relevant declared equations establish $z=f(\text{operands})$. Then $\tau(g)=f(\text{operands})$. To identify the function at $g$, both equalities must hold across the same family. The conclusion inherits exactly the restrictions established on the source and operands. [Bounding work](Proofs/WORK.md) requires the additional complexity argument.

### Memory review

Space concerns what must already be present when an address is chosen. Bandwidth concerns what must arrive during a window. **The same retained bit can support a space claim and eliminate a bandwidth claim.** Evaluate both on the same [hardware model](Proofs/HARDWARE.md#storage-and-memory-bandwidth).

The [memory attester](../verity/Exchange/Protocols.lean) exchanges queries and responses with the prover and reports one bit to the verifier. The caller supplies the tests. The period script does not automatically pass its declaration to them. For either claim, the open implementation question is how this bit certifies a fact about the **same data** named by the declaration, on the specified devices, by the specified deadline.

### 5. PoUS

**How much information was available before the address was revealed?** Proof of useful space has a [conditional storage bound](Proofs/Accounting/Consequences.lean). The choice of a standalone protocol relation is open.

Consider stores of $n$ words over an alphabet of size $q$. Fix the machine and prediction rule. For each store, vary the fresh address $i$ while holding the earlier history fixed. Suppose a common observation $Y$ and $i$ suffice to predict the word whenever the read succeeds by the deadline. Include in $Y$ all the help needed across the possible addresses.

If $Y$ takes at most $N$ values on stores with at most $e$ missed addresses, [the number of such stores](Proofs/Accounting/Space.lean) is at most

$$
N(nq+1)^e.
$$

The proof records [up to $e$ corrections](Proofs/Accounting/Storage.lean) to the predicted words. If $Y$ consists solely of prior state and no address can fail, covering all $q^n$ stores requires at least $n\log_2 q$ bits of that state. For one fresh uniform address, the separate [fresh probe bound](Proofs/Accounting/Space.lean) counts successes across all stores and addresses.

**What needs review.** An [empty device can fetch a requested word](Proofs/Examples/Pebbling.lean) after learning the address. To infer local storage, bound that later help. For a fixed placement and delivery schedule, the [probe argument](Proofs/Accounting/Probes.lean) counts a source produced before the cut once across alternative addresses. A later source may carry a different answer for each address. A deadline matters only insofar as it restricts those alternatives.

### 6. PoUB

**How much information must reach the receiver?** For proof of useful bandwidth, fix the receiving devices, time window and directed link.

* $A$ contains the starting cache and all other inputs to the receiver apart from the measured stream.
* $R$ is the fixed-width sequence of incoming bits on the link.
* $Z$ is the required function of the declared data and initial challenge, due by the receipt deadline.

The [information requirement](Definitions/Protocols/PoUB.lean) first asks for $(A,R)\xrightarrow{\infty,0}Z$. It then requires that for every $k$-bit summary $f$,

$$
(A,f(A,R))\xrightarrow{\infty,0}Z\quad\Longrightarrow\quad k\ge b.
$$

Taking the entire stream as the summary gives $|R|\ge b$. For a fixed circuit, placement and schedule, suppose $Z$ takes at least $2^m$ values and is recoverable from the block's computed values. With $s$ cache bits and $d$ other input bits, [counting observations](Proofs/Accounting/Memory.lean) gives $b=\max(0,m-s-d)$ as a lower bound.

**Why regeneration matters.** If the cache suffices, [the information bound is zero](Proofs/Protocols/PoUB.lean). If $Z$ is only a short receipt, its own width caps the bound. A stronger argument can identify a larger tuple at actual wires and price the computation needed to regenerate it. Given fixed source positions and schedule, $r$ delivered bits and $w$ receiver operations, [extracting the receiver](Proofs/Accounting/Tradeoff.lean) gives $A\xrightarrow{w,r}Z$. Suppose the task has the tradeoff

$$
\forall c,r,\quad A\xrightarrow{c,r}Z\ \Longrightarrow\ L(r)\le c.
$$

A receiver with at most $w_{\max}$ operations rules out every $r$ with $L(r)>w_{\max}$. The tradeoff is a premise. This argument charges the decoder for expanding a compressed cache entry.

**What needs review.** In the [receipt proof](Proofs/Accounting/Bandwidth.lean), the prover sends a receipt before learning which position to open. For each store the same receipt must support both possible openings. A single successful opening supplies less evidence. To infer a rate from high-bandwidth memory (HBM) into fast local memory, isolate that link, account for other routes, charge timing and address choices, and establish the elapsed time. Repeating the argument requires a fresh accounting of the cache at each boundary.

### 7. Network

**What crossed a monitored link?** At each tick on one directed link, let $L$ list the source gates of the delivered bits and $\hat L=[\hat g_1,\ldots,\hat g_m]$ the declared references in order. The [network relation](Definitions/Protocols/Network.lean) requires

$$
\tau[L]=\operatorname{encode}(\hat g_1)\Vert\cdots\Vert\operatorname{encode}(\hat g_m).
$$

Read $\tau[L]$ in order, including repeated bits. The encoding uses the common declaration. An empty list requires silence. [The port argument](Proofs/Accounting/Network.lean) assumes accurate observation of that direction. Inferring all arrivals at the selected devices requires covering every incoming route. The report also needs a justified clock and a rule relating queued traffic to delivery ticks.

## What counts as training?

The [enwik8 continuation experiment](Definitions/Models/Enwik8.lean) defines a prohibited set by a task and a gate budget.

Let $F(e)$ be the best held-out byte perplexity on the unconstrained pretraining frontier at budget $e$. Let $E(p)$ be the least budget at which that frontier reaches perplexity $p$. The target for a starting checkpoint is

$$
p_{\mathrm{final}}\le F\big(1.10\,E(p_{\mathrm{start}})\big).
$$

One fixed learner must meet the target on at least seven of eight starts for **each** of ten frontier estimates. The seven may differ across estimates. A missing threshold cannot certify success. Write $T_{10}(C)$ for this test on learner circuit $C$. At a budget of $B$ computed Boolean gates, define

$$
\mathcal C_-(B)=\{C\mid T_{10}(C)\ \land\ |C|\le B\}.
$$

In the [experiment](../../calibration/learning/PROTOCOL.md#matched-reference-frontier-enwik8-v1) each input supplies a checkpoint, training text and predetermined randomness. The model assumes no access to the evaluation text or a precomputed solution. If $C_P$ varies with the input, applying this model requires a justified representation of that family as a learner, including its cost.

### The all-operand conjecture

A forward projection multiply-accumulate operation (MAC) reads a weight, an activation and a running sum. Let $m_C(U)$ count the Boolean gates implementing MACs that read at least one operand word in $U$, counting each gate once. Let $b(S)$ count the distinct source bits in words $S$. Let $X$ include the original inputs and constants.

**Empirical hypothesis.** Every successful learner has a collection $U$ covering substantial work whose operands are jointly expensive to recover. For fixed $G,c,\beta$,

$$
\begin{aligned}
T_{10}(C)\ \Longrightarrow\ \exists U,\quad &
m_C(U)\ge G \quad\land\\
&\forall S\subseteq U,\ \forall k,\quad
(X\xrightarrow{c,k}S)\Rightarrow k\ge\beta b(S).
\end{aligned}
$$

Recovery must be exact on **all allowed inputs**, beyond the eight scored starts. The [current conjecture](Definitions/Models/Enwik8.lean) uses $c=5.367\times10^{14}$ gates, $\beta=1/2$ and $G=158{,}208{,}556{,}321{,}997$ gates, one percent of the reference projection work rounded up. These are hypotheses. Work outside the annotated projections, such as updating normalization parameters, can improve the model without contributing directly to $G$. See [scope and falsification](Proofs/Training/Conjecture.md).

### Which efficient learners does this exclude?

**Baseline.** For nonempty operand words, the conjecture alone [excludes learners of size at most $c$](Proofs/Training/Enwik8.lean). Replaying such a learner would recover every selected word using zero extra bits.

**What the policy adds.** For $B>c$, suppose the joint evidence for any feasible learner within budget supplies a comparison learner in the same study. It returns the identical predictor on each corresponding start. Its wiring is fixed, each block costs at most $c$, and the total allowance for imported bits is $Q$, summed across blocks.

The [packing assumption](Proofs/Training/Bound.lean) controls reuse and splitting. Many MACs can reuse one operand. Some gates of a split MAC may never share a block with a whole operand. For every jointly hard collection, suppose we can select whole words visible in each block so that at most $r$ covered gates are charged per distinct selected source bit in that block. Allow at most $L$ covered gates to escape this count in total.

A block with $k_j$ imports can [recover its selected words](Proofs/Accounting/BlockCost.lean) using at most $c$ gates and $k_j$ extra bits. At $\beta=1/2$ this allows at most $2k_j$ distinct selected bits. [Summing over blocks](Proofs/Training/Cost.lean), success requires $G\le L+2rQ$. Hence the **sufficient condition for exclusion** is

$$
L+2rQ<G.
$$

A fixed cap of $k$ imports per block gives $Q=nk$ for $n$ blocks. A separate rate bound of $\alpha$ per occupied gate with transfer overhead $h$ gives $Q=\alpha(B+h)$. The fixed cap alone yields a block-count bound. Partially filled blocks may execute far fewer than $c$ gates.

The [end-to-end theorem `Study.sound`](Proofs/Training/Enwik8.lean) applies exclusion to the comparison learner and transfers the result by equality of predictions. Under the stated premises, the sum of component errors bounds positive verdicts on prohibited learners. Each verifier run identifies a whole learner. The eight starts belong to the learning test. Use the [parameter calculator](../evidence/enwik8.html) locally to inspect the inequality.

## Status of the argument

| Question | What Lean checks | What remains open |
|---|---|---|
| What did $P$ compute? | [Unrolling and replay](Proofs/Computation.lean) for a realized program | Faithful initial information, input releases and replay coverage |
| How do claims combine? | [Joint error bound](Proofs/Composition.lean) and [period theorem](Proofs/Period.lean) | Concrete component errors and exclusion for the chosen sets |
| What do memory checks imply? | [Space and traffic bounds](Proofs/Accounting/Consequences.lean) under explicit observation and hardware assumptions | A PoUS relation and evidence that the attester establishes the premises for both protocols |
| Does the training example exclude efficient learners? | [Conditional exclusion and soundness](Proofs/Training/Enwik8.lean) | The conjecture, faithful task model, packing and transfer from joint evidence |
| Can the same prover satisfy usefulness and privacy? | [Usefulness and privacy obligations](Definitions/Goals.lean) in the [period argument](Proofs/Period.lean) | An implementation, error bound, disclosure model and simulator satisfying them together |

Review [Definitions](Definitions/README.md) for the mathematical claims and [Properties](Properties) for statements about the implementation. [Proofs](Proofs) contains the derivations. With Lean 4.34.0, run these checks from [experimental](../README.md).

```sh
bash check.sh --definitions  # Mathematical statements
bash check.sh --accounting   # Resource accounting without workload models
bash check.sh --proofs       # Full experimental proof audit, including training
```

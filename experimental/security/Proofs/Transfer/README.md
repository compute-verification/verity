# From declared work to the actual computation

**What does checking a computation tell us about everything else the prover can do?**

Start with [the circuit complexity of selected outputs of $f$](../../README.md#complexity-of-the-declared-function). The input wires, timing of auxiliary bits and agreement domain are parameters. A **transfer theorem** uses evidence that the actual computation supplies those outputs. A **joint complexity** argument introduces the target $g$ and allows arbitrary sharing. A **security theorem** bounds the chance of passing while solving a specified task $Q(x,g(w))$, where $w$ includes the task input $x$ and any randomness that changes the work.

| Declared property | Downstream use |
|---|---|
| [`TwoReads.optimal`](../Examples/Transfer/TwoReads.lean) identifies the inputs of any exact two-gate solution. | [`ReadParity.joint`](../Examples/Transfer/ReadParity.lean) prices a chosen parity alongside the two responses. |
| [`Read.exact`](../Examples/Transfer/LogicalReads.lean) proves one NAND per logical read. | [`Read.endpoints`](../Examples/Transfer/ReadCost.lean) compares a payload-only target with the answers themselves. |
| [`TwoMul`](../Examples/Transfer/TwoMul.lean) proves gate and source bounds at fixed data and a communication bound at fixed challenges. | [`TwoMul.transfer`](../Examples/Transfer/TwoMulTransfer.lean) applies [`by_columns`](Columns.lean) to reconstruct the entire trace. The transfer works before choosing a target. |
| [`LongDot.sources`](../Examples/Transfer/LongHardness.lean) counts computed checkpoint gates. [`RowScale`](../Examples/Transfer/RowScale.lean) compares that lower bound with the declared implementation. | [`RowExample`](../Examples/Transfer/RowExample.lean) asks for parities. [`RowJoint`](../Examples/Transfer/RowJoint.lean) asks for the unmasked scalar NANDs. |

[Notation for the declared and target functions](../../README.md#functions-of-one-draw) · [Definitions](../../Definitions/Transfer.lean) · [Import the proofs](All.lean) · [Worked constructions](../Examples/Transfer/) · [Security goals](../../README.md#properties-and-transfer-theorems)

<a id="marginal-cost"></a>

## Joint circuit cost

For a draw $w=(x,\sigma)$, let $X(w)$ be the available bits. The **declared function** $f$ specifies what must be computed. The **target function** $g$ specifies which actual outputs we care about. The actual circuit $C$ may compute both with arbitrary sharing. The declared circuit $\hat C$ is one implementation of $f$.

Use the **same** inputs $X$ and domain $E$ throughout. [`Size X f a E`](../../Definitions/Declared.lean) gives an upper bound. [`MinSize X f F E`](../../Definitions/Declared.lean) says $F$ is the least such NAND count. Write $F,G,J$ for the minima for $f,g,(f,g)$ respectively. Let $D=|\hat C|$ and let $B$ be the gate budget. Ratios require positive denominators.

$$
\alpha=D/B,\quad \beta=F/D,\quad
\gamma=1-\frac{J-F}{G},\quad \rho=\frac{J}{G}.
$$

[The budget theorem](Cost.lean) gives $J=\alpha\beta B+(1-\gamma)G$. If both functions fit, $(1-\gamma)G\le(1-\alpha\beta)B$. This includes the case $\alpha\beta=1$.

**What sharing buys.** Let $A$ be the minimum cost of computing $g$ from $(X,f)$. Under `LimitedReuse X f Δ` with nonempty input ports, [`marginal_bounds`](Cost.lean) gives $J-F\le A\le J-F+\Delta$. Even when $\Delta=0$, the outputs of $f$ may themselves solve $g$.

| Exact example | Declared function | Target function | Result |
|---|---|---|---|
| [Masked binary matmul](../Examples/Transfer/MatmulCost.lean) | Masked values and ordinary product | Every unmasked scalar NAND on the same operands | $\beta>97.39\%$, $\gamma<13.38\%$, $\rho>5.999$ |
| [Logical reads](../Examples/Transfer/ReadCost.lean) | One NAND of the addressed bit and its own challenge bit per read | Any positive-cost function of the payload alone | $\beta=1$, $\gamma=0$ |
| Same reads | Same function | The declared answers themselves | $\beta=1$, $\gamma=1$ |

Matmul uses the [fixed dimensions](../Examples/Transfer/RowScale.lean), an injective operand layout and the honest size cap for a conservative β. The [sampled bound](../Examples/Transfer/RowJoint.lean) concerns joint success. The exact ratios require correctness on every input and challenge. The logical NAND example allows repeated addresses and requires at least one read. The [masked XOR reads](../Examples/Transfer/Reads.lean) use a different gate basis and also count retained and delivered bits.

**Adding a construction.** Prove bounds on $f$ for fixed inputs $X$ and a stated domain first. In a separate module choose $g$, bound its standalone and joint costs, then use [`ratio_bounds`](Cost.lean). Separately prove what acceptance implies on the actual runs. For [forced reads](../../../constructions/ForcedReads.lean), `passes_fix_digests` establishes sampled digest equations. Using the encoding as $f$ still requires a proof that the prover computed it. Inferring physical loads requires a device model.

## Writing a transfer once

For a proof that only uses a joint size bound, follow [`outer_transfer`](../Examples/Transfer/OuterExample.lean). For each sufficiently likely set $E$ of draws and **any** target function $g$, derive `DistributionalComm` for $g$ on $E$ from `Size inputs (Complexity.joint f g) G E` and properties of $f$. The actual circuit may share arbitrary work between the two functions.

- [`Correspondence.by_size`](Joint.lean) supplies that hypothesis for a fixed circuit. [`Dataflow.by_unrolling`](Dataflow.lean) supplies it separately for each possible wiring of a [dynamic program](../Examples/Transfer/DynamicHash.lean). Each case uses the original draw distribution.
- [`partial_transfer`](../Examples/Transfer/SampledXor.lean) applies the same argument to a restriction of $f$ when different positions can be correct on different draws.
- For a proof inspecting actual NAND connections, use [`limited_iff_trace`](Splice.lean) to prove limited reuse from a trace argument or [`Correspondence.joint`](Bound.lean) to apply a structural result directly.

## Reading the bounds

Use the [joint cost definitions](../../README.md#four-quantities-for-joint-computation) with one fixed domain and input layout. Lean works with integer gate bounds. The ratios below are consequences of those bounds.

* **Relative circuit complexity $\beta$.** If every circuit for $f$ needs at least $L$ gates and the declared circuit has at most $H$ gates, then $\beta\ge L/H$. A reference implementation gives an upper bound. Check that the declaration under discussion fits it.
* **Shareability $\gamma$ and cost multiplier $\rho$.** Suppose $\mathrm{Cost}(f,g)\ge J$, $\mathrm{Cost}(f)\le H$ and $0<\mathrm{Cost}(g)\le U$. For $J\ge H$,
  $$
  \gamma\le 1-\frac{J-H}{U},\qquad \rho\ge\frac{J}{U}.
  $$
  The subtraction needs an **upper** bound on the cost of $f$. Substituting $L$ for $H$ can overstate how much work $g$ adds.
* **Declared fraction $\alpha$.** None of these circuit bounds sets the available budget. Only use $\alpha$ when comparing a specific declaration with that budget.

A bound on sampled success can imply an exact lower bound if an exact circuit would pass every sample. Keep the success event, input distribution and fixed wiring hypotheses explicit when making that step. See [the masked matrix calculation](#cost-bounds-for-exact-matrix-computation).

## Two targets for the same read

Consider the [masked read](../Examples/Transfer/Reads.lean) with one use of each of two encoded bits. Supply $z_1,z_2$ and the fresh challenge bits $\sigma_1,\sigma_2$ directly. Use all 16 inputs, free wiring, a supplied zero bit and one gate per XOR. The declared circuit computes

$$
f(z,\sigma)=(z_1\oplus\sigma_1,\ z_2\oplus\sigma_2).
$$

[`Reads.passive`](../Examples/Transfer/Reads.lean) requires two gates for success on more than half of the uniform draws, even with arbitrary retained state fixed before the challenges. The direct circuit uses two, so $\beta=1$. Here are two exact calculations for that same declaration.

| Target $g$ | $\mathrm{Cost}(g)$ | $\mathrm{Cost}(f,g)$ | $\gamma$ | $\rho$ |
|---|---:|---:|---:|---:|
| First returned bit $z_1\oplus\sigma_1$ | 1 | 2 | 1 | 2 |
| Parity $z_1\oplus z_2$ | 1 | 3 | 0 | 3 |

The first target is already an output wire. In the second row the three output functions are distinct and none is an input wire. Each needs its own one-bit gate by [`fits.lower`](../Complexity/Trace.lean), and three XORs suffice. These values of $\gamma$ follow from the choices of $g$. The read lower bound alone is compatible with either extreme.

### Two reads and a parity

[ReadParity](../Examples/Transfer/ReadParity.lean) fixes the target $g=A\oplus B$ and varies which encoded bits the reads use. Write $z=(A,B)$ and let $a$ be the address map. The declared function returns $f_i=z_{a(i)}\oplus\sigma_i$ for two fresh challenges. One circuit must be correct on all 16 draws. Gates can be shared arbitrarily. The receiver's work $w$ counts one per AND or XOR.

Choose any $s$ retained bits and $r$ delivered bits as functions of $z$ alone. Both sets are available throughout the computation. [Reads.split](../Examples/Transfer/Reads.lean) shows that only their sum $k=s+r$ matters here. Preprocessing work lies outside this budget.

The table gives every minimal pair $(k,w)$ from `TwoReads.alone` and `ReadParity.joint`. Increasing either budget preserves feasibility.

| Addresses | $f$ alone | $(f,g)$ together | A joint circuit |
|---|---|---|---|
| AA or BB | $(1,2)$ | $(2,2)$ | Supply the requested bit and parity. XOR the bit with each challenge. |
| AB or BA | $(2,2)$ | $(2,3)$ or $(3,2)$ | Supply both bits and compute parity, or supply all three values. |

**Why can't two bits and two gates suffice for AB?** [`TwoReads.optimal`](../Examples/Transfer/TwoReads.lean) proves that the two response gates exhaust the budget and the receiver must have both $A$ and $B$ on fixed input wires. [`ReadParity.supplied`](../Examples/Transfer/ReadParity.lean) adds one observation. Parity is independent of the challenges, so neither response gate can supply it. It needs a third input wire.

The calculation above with $A,B$ supplied directly fixes the representation. Here the receiver can choose it, including a precomputed parity. Fix the input wires before comparing $\beta$, $\gamma$ or $\rho$. The joint theorem takes a fixed address map. Applying it across encoding cycles would require accounting for state carried between them.

## Main results

1. **How much of the prover's work can we account for?** For the limited reuse argument, the answer is capped by the number of distinct new Boolean functions the check establishes. [The proof is tight](#how-much-does-sharing-help-a-second-task). A digest can stand for a much wider vector if the protocol establishes which actual wires supplied it.
2. **Can a narrow check still force a lot of work?** Yes. [A one-bit answer can require a long chain](#can-final-answers-alone-force-nearly-all-the-work). Restricting which other inputs can reach the prover's outputs gives a different transfer. It can rule out a specified task even when the general argument gives almost nothing.
3. **What happens for a useful calculation?** [Masked binary matrix products](#long-binary-matrix-products) give a finite example including the cost of obtaining the ordinary product. It relies on a large table of claimed values fixed before inspection. [The same inspection questions](#what-if-the-inspection-is-known-when-wiring-the-circuit) become cheap if the prover can choose wiring after seeing them.

[Property graph](#which-proofs-compose) · [Transfer bounds](#what-kind-of-transfer-is-available) · [What hashing buys](#what-does-hashing-every-value-buy) · [Sampling](#when-the-incorrect-positions-change) · [Design comparisons](#what-changes-joint-success)

## What limited reuse measures

**The exact loss can be computed from the declared problem alone.** Assume a nonempty set of input wires and a declared function $f$ computable from them. Compare two minima over the full input domain.

1. $\mathrm{Cost}(f)$ is the fewest NANDs needed to compute $f$ from the available inputs.
2. $k$ is the fewest extra bits needed to supply $f$ from the available inputs using **zero gates**. The wiring is fixed. Each bit may be an arbitrary function of the draw. Thus $k$ counts distinct output functions absent from the input wires. Repetition costs nothing. A complement counts separately unless already available.

This $k$ is the distinct output count $d(f)$ in the [declared-function analysis](../../README.md#complexity-of-the-declared-function). [`Prepared.total_iff`](../Complexity/Prepared.lean) also gives $k=\min(c+b)$ over decoders with $c$ gates and $b$ unrestricted bits. [`sources_of_zero`](Declared.lean) converts any $k$-bit zero-gate solution and any implementation of $f$ into an implementation with at most $k$ distinct computed output sources, without increasing its gate count. [`supply_zero`](Declared.lean) gives the reverse implication.

[Lean proves `limited_iff_gap`](Marginal.lean). With the input wires fixed, write $\Delta(f)$ for the least $\Delta$ satisfying `LimitedReuse inputs f Δ`. Then

$$
\Delta(f)=\mathrm{Cost}(f)-k.
$$

Take **any** actual circuit of $G$ gates supplying $f$ on a family $E$. We can compute $f$ from the available inputs on $E$, then reproduce the entire actual trace from $(\mathrm{inputs},f)$ on $E$, with at most $G+\Delta$ gates between the two circuits. The same $\Delta$ works for **every** family $E$, even though we measured the gap only once. Neither circuit receives an indicator of $E$.

**Why equality holds.**

- **Lower bound.** Apply the split to an optimal $\mathrm{Cost}(f)$-gate circuit on the full domain. Its first part already needs $\mathrm{Cost}(f)$ gates. The second therefore recovers that circuit's trace in at most $\Delta$ gates given $f$. Supply $f$ using $k$ extra bits. [For a complete evaluated trace](../Complexity/Trace.lean), one extra bit can save at most one gate. Hence $\mathrm{Cost}(f)\le \Delta+k$.
- **Upper bound.** In the same optimal circuit, at least $k$ distinct gates supply outputs. Remove them. Given $f$, the remaining $\mathrm{Cost}(f)-k$ gates suffice for this reference trace. Now take the arbitrary actual circuit on $E$ and let $j$ count its different computed gates supplying $f$. Provide their values as $j$ extra bits. The trace result again shows that $f$ can be computed in at most $j+\mathrm{Cost}(f)-k$ gates on $E$. Removing the $j$ gates from the actual circuit leaves at most $G-j$ for recovery. Add the two bounds.

**Consequence.** If every circuit solving the declared problem on a sufficiently large family needs $L$ gates, at least $L-\Delta$ different computed gates must directly supply the answers there. [`LimitedReuse.sources`](Reuse.lean) proves this implication. Even the strongest full-domain lower bound $L=\mathrm{Cost}(f)$ gives credit for just $\mathrm{Cost}(f)-\Delta=k$ gates by this argument. If a billion-gate problem has a single new output bit, the bound credits **one gate**. This limitation applies to reproducing arbitrary private answers given $f$. [The output width of $f$ bounds this credit](Reuse.lean) on every attainable agreement family above the probability threshold. The [masked product](#where-the-generic-bound-loses) shows how much a proof about a particular task can gain.

### How much does sharing help a second task?

Let $D=\mathrm{Cost}(g\text{ given } f)$ count gates when both the original inputs and the values of $f$ are supplied. A joint circuit can also reuse the intermediate gates that produce $f$. For $\mathrm{Cost}(g)>0$, [`LimitedReuse`](../../Definitions/Transfer.lean) gives

$$
(1-\gamma)\,\mathrm{Cost}(g)=\mathrm{Cost}(f,g)-\mathrm{Cost}(f)\ge D-\Delta(f).
$$

Thus a lower bound on $D$ can bound $\gamma$. The gap $\Delta(f)$ alone cannot. Even if $\Delta(f)=0$, choosing a positive-cost target $g=f$ gives $D=0$ and $\gamma=1$. [`LimitedReuse.witness`](Marginal.lean) shows the maximum saving beyond access to the values of $f$ is attained.

$$
\max_g \bigl[\mathrm{Cost}(f)+\mathrm{Cost}(g\text{ given }f)-\mathrm{Cost}(f,g)\bigr]
= \mathrm{Cost}(f)-k.
$$

The maximum is over computable finite output vectors on the full domain, including those with zero cost. The same upper bound holds on every restricted domain with all three costs measured there.

**When can we remove the first answer?** Suppose $w=(x,r)$ with $x$ and $r$ independent. If $f$ depends only on $r$, and fixing $r$ leaves only the task input and constants, [`Size.standalone`](LimitedReuse.lean) converts a circuit recovering $g$ given $f$ into a circuit for the task given $x$ alone. Choose an $r$ with at least average joint success and supply $f(r)$ as literals. This preserves the NAND budget. The guarantee concerns task success. The distribution of $g$ can change.

```lean
(reuse.residual hard run large room).standalone pos ports layout lit literal Q
```

Here `pos` says the challenge set is nonempty. For each challenge, `ports` and `layout` specify how to obtain the original inputs from the task input, and `lit` and `literal` provide both Boolean constants. The resulting circuit solves the task with at least the original joint success probability. Obtaining a solver that handles all matrix pairs from a guarantee about one pair would take a separate argument.

With shared inputs, [`Choice.shared_answer`](../Examples/Transfer/Choice.lean) proves the obstruction. Let both answers be the negation of the same fair bit. One NAND supplies both, and $\Delta=0$. Given the first answer, the second costs zero gates. From the input alone, zero gates succeed at most half the time. This is why the general transfer accounts for the cost of reproducing the first answer.

**One bit can attain the maximum.** [Take a chain](../Examples/Transfer/OneBit.lean) of $d+1$ NANDs on $d+2$ independent input positions. Check the last bit $f$. Let $g$ be the preceding bit.

- The whole chain needs $d+1$ gates since every input can affect the answer. One output of $G$ NANDs can depend on at most $G+1$ inputs.
- Given $f$, recovering $g$ still takes $d$ gates. Set the last input to zero. Then $f=1$ regardless of the preceding inputs, and all $d+1$ earlier inputs can still affect $g$.
- The joint circuit has $g$ already. Thus a single bit realizes the entire saving $\Delta=d$. This example concerns exact computation. [The result changes if some errors are allowed](#same-circuit-different-input-distributions).

<details>
<summary>Does one private bit always suffice? A finite cross-check.</summary>

No. For XOR of two inputs with both constants available, $\mathrm{Cost}(f)=4$, $k=1$ and $\Delta=3$, yet joint computation saves at most one gate for any one-bit second answer. More generally, grant both constants and both input bits. Twelve other Boolean functions remain. For each of their 4,096 subsets $f$, compare the largest saving over arbitrary $g$ with the largest over answers of at most one bit.

| Exact loss $\Delta$ | Number of sets $f$ | One bit achieves all of $\Delta$ |
| ---: | ---: | ---: |
| 0 | 518 | 518 |
| 1 | 1,357 | 1,357 |
| 2 | 1,391 | 28 |
| 3 | 671 | 0 |
| 4 | 147 | 0 |
| 5 | 12 | 0 |

This is an exhaustive calculation in Python, separate from Lean. Each state is a set of available truth tables. Adding a NAND adds one new table. Repeated functions never help because wires can be reused. Search in order of increasing gate count, recording the first cost for every subset of the available answers. There are $3^{12}=531{,}441$ disjoint pairs $(f,g)$ to check because a coordinate already in $f$ never affects the saving.

```python
from collections import Counter
from itertools import combinations_with_replacement

# Four-bit truth tables, indexed by the two input bits.
inputs = {0, 15, 12, 10}
V = sorted(set(range(16)) - inputs)
N = 1 << len(V)
steps = []
for s in range(N):
    wires = inputs | {a for i, a in enumerate(V) if s >> i & 1}
    new = {15 ^ (a & b) for a,b in combinations_with_replacement(wires, 2)} - wires
    steps.append([1 << V.index(a) for a in new])

def costs(t):
    best = {}
    todo = [t]
    seen = {t}
    for u in todo:
        for bit in steps[u]:
            if u | bit not in seen:
                seen.add(u | bit)
                todo.append(u | bit)
        extra = u ^ t
        y = extra
        while True:
            best.setdefault(y, extra.bit_count())
            if not y:
                break
            y = (y - 1) & extra
    return best

g = costs(0)
counts = Counter()
for t, gates in g.items():
    loss = gates - t.bit_count()
    saving = {y: gates + b - g[t|y] for y,b in costs(t).items()}
    assert min(saving.values()) == 0 and max(saving.values()) == loss
    one = max(v for y,v in saving.items() if y.bit_count() <= 1)
    counts[loss,one] += 1
print(sorted(counts.items()))
```

</details>

### Which intermediate values should we check?

[`completion_iff`](Completion.lean) gives another exact interpretation. At any gate budget sufficient for $f$, the least $\Delta$ is also the **fewest additional Boolean coordinates needed to make the loss zero** at that same budget.

- In an optimal circuit, expose the computed gates that do not already supply a checked coordinate. There are at most $\mathrm{Cost}(f)-k$ of them. The enlarged vector includes the full trace.
- Conversely, omitting any $r$ coordinates can increase the loss by at most $r$. Supply them as $r$ extra bits when applying the cost comparison. Thus fewer than $\Delta$ extra coordinates cannot suffice.
- [Check any first $r$ coordinates of a shortest completion](Completion.lean), for $0\le r\le \Delta$. The loss becomes **exactly $\Delta-r$**. Checking the remaining $\Delta-r$ can bring it to zero. Any faster reduction would contradict minimality.
- For one AND of two independent bits, $\mathrm{Cost}(f)=2,k=1$. Check its negated intermediate as well and $\mathrm{Cost}(f)=k=2$.

This counts coordinates whose values are established, even if one message checks many of them. It gives no efficient procedure for finding an optimal circuit. And a zero loss still lets the prover use the checked values elsewhere. The split bounds the work needed to reproduce the rest **given those values**.

### Which second answers fit?

Fix a target function $g$ with finitely many output bits. Require exact answers on the given domain. A **completion** adds coordinates $U$ so that checking $(f,U)$ gives zero loss.

[`joint_completion_iff`](Completion.lean) characterizes exactly when a circuit with at most $G$ gates can produce **both** $f$ and $g$.

1. Some completion $(f,U)$ fits in $G$ gates, with $k+|U|\le G$.
2. One fixed choice of wires from $(\mathrm{inputs},f,U)$ gives $g$ on every input.

To see necessity, take the circuit that solves both. Include in $U$ every computed gate that does not already supply $f$. This exposes the full trace. For sufficiency, route the selected wires directly. At $G=\mathrm{Cost}(f)$ this asks whether **any shortest completion within budget** contains the desired answer. For correctness on a smaller domain, apply the result on that domain and recompute $k$ there.

**Example.** Take $m\ge 2$ independent uniform bit pairs $(a_i,b_i)$. The required bit is $f_i=a_i\lor\neg b_i$. The private task asks for all the NANDs $g_i=\neg(a_i\land b_i)$. Both choices below use $f_i=\mathrm{NAND}(U_i,b_i)$. The base problem needs exactly $2m$ gates and has $\Delta=m$. Each choice adds the fewest possible checked bits to achieve zero loss.

| Extra bit checked per pair | Joint success for $m=2^{20}$ |
| --- | --- |
| $U_i=\neg(a_i\land b_i)$ | Perfect at $2m$ gates. The private answer is present already. |
| $U_i=\neg a_i$ | At most $2^{-64}$ even with 49% extra gates. Perfect with 50% extra. |

[The proof](../Examples/Transfer/Completions.lean) counts three distinct new functions per pair in the second case. If joint success exceeds $(15/16)^{d+1}$, fixing at most $4d$ input bits leaves a family of successful inputs exhibiting every pattern on any four remaining bits. Those tests distinguish the functions even between different pairs, forcing at least $3m-12d$ gates. Take $d=703$. These are fixed circuits with fixed answer wires. The example isolates how much work the second answer shares with the first. It makes no assumption about the communication complexity of that answer.

## What changes joint success?

**A prover can spend its entire budget on checked work and still get a useful second result.** The choice of checked function matters, even when we keep the operands, challenge distribution, gate budget and private task unchanged.

| What changes? | What Lean proves in the NAND model |
| --- | --- |
| [Which intermediate bit to check](#which-second-answers-fit) | Two shortest completions of the same function both give zero loss. One supplies the private answer immediately. The other requires almost 50% extra work for appreciable joint success. |
| [Implication versus AND](#same-inputs-and-budget-different-functions) | With $2m$ gates, one implementation of the implications passes and identifies a hidden zero in an $m$-bit input via a pair of output bits per position with probability $1/4$. For AND, **every** fixed circuit has joint probability at most $243/m$. |
| [Which inputs the verifier supplies](#same-circuit-different-input-distributions) | For the same chains, tests on inputs differing in one pivotal bit force over 99% of the gates. Uniform inputs allow a circuit using less than a third of the budget to answer every chain and compute the private parities. |
| [Adding work on exactly the same matrix operands](#when-both-tasks-use-exactly-the-same-input) | For a masked binary product, 15% extra gates give joint probability at most $2^{-63}$ of passing and obtaining every unmasked scalar NAND. With 20% extra, a circuit does both perfectly. |
| [When the checked values are fixed](#what-if-the-inspection-is-known-when-wiring-the-circuit) | Keep the same parity queries. If the prover may choose wiring after seeing the inspection and owes only the queried answers, both tasks fit in 20% of the original budget. |

The private tasks here are specified mathematical tests. The matrix example includes recovering the ordinary matrix product in the honest budget. **No example establishes a bound for training, a deployed matrix proof or a physical GPU.**

## Which proofs compose?

Fix the prover before drawing $w$, which contains the private task input $x$ and the challenges that change the work. Write $\mathrm{inputs}(w)$ for the available bits, $f(w)$ for the declared values and $g(w)$ for the $q$ target bits. Let $G$ count the actual NANDs. The actual circuit may share work between $f$ and $g$.

**Step 1. Establish agreement.** On a family $E$ of draws, the same actual wire must supply a given coordinate of $f$ throughout $E$. Different coordinates may use the same wire. Extra randomness visible to the prover must have the same distribution for each $w$ in [this formulation](../../Definitions/Transfer.lean). Fix it first and average afterward. [Dynamic programs](Dataflow.lean) can require a separate argument for each wiring.

**Step 2. Transfer a property of the declaration.** Each row below assumes the relevant agreement. Follow one path. The input to a path may require several hypotheses together.

```mermaid
flowchart LR
  G["Size lower bound and limited reuse"] --> S["Many distinct computed sources"]
  S --> C["Recover actual trace given checked values"]
  D["Tests on pairs of declared values"] --> F["Restrict edges between actual gates"]
  F --> O["Recover private wires on every draw"]
  V["Many varying functions or many essential inputs"] --> E["Limit task inputs reaching actual outputs"]
  H["Size lower bound at each task input"] --> M["Limit actual gates predictable across challenges"]
```

- [Checking every value](#what-does-hashing-every-value-buy) gives limited reuse with zero loss. [Checking fewer](#what-if-we-check-fewer-products) can change the conclusion. [Sampling](#when-the-incorrect-positions-change) can still give the required tests even if the wrong positions change on each draw.
- [Essential inputs](#can-final-answers-alone-force-nearly-all-the-work) and [functions up to negation](#when-external-inputs-suffice) provide two ways to limit task inputs. [Ordinary gate hardness](#can-ordinary-gate-hardness-suffice) can also do so with a hypothesis on the task input distribution.
- A bound on predictable gates [applies to many disjoint groups at once](#when-both-tasks-use-exactly-the-same-input). This can suffice for a task with many required outputs, even when input counting cannot distinguish the two tasks.

**Step 3. Apply a task bound.** These are alternative security arguments. Count the probability of accepting outside the required agreement separately.

```mermaid
flowchart LR
  C["Trace recovery plus cheap inputs and checked values"] --> Y["Cheap private answer on agreement"]
  D["Recovery on all draws plus cheap inputs"] --> Y
  E["Few task inputs in a block that fits"] --> Y
  Y --> A["Apply task hardness at that budget"]
  T["Trace recovery given checked values"] --> B["Apply task hardness with those values supplied"]
  P["Few predictable gates"] --> F["Show the task needs more such gates"]
  A --> J["Bound joint success"]
  B --> J
  F --> J
```

For the first route, let the probability of accepting outside $E$ be at most $\varepsilon$. Suppose the transfer applies when $\Pr[E]>p_0$ and the comparison can solve the task with probability at most $\delta$. On a smaller family, joint success inside it is already at most $p_0$. On a larger family, the comparison reproduces the private answer there, giving at most $\delta$. Thus [joint success](Bound.lean) is at most $\varepsilon+\max(p_0,\delta)$.

The [conditional route](#what-if-we-supply-all-the-checked-values) can avoid reproducing $f$. The [output argument](FixedOutputs.lean) needs its own gate count. Neither requires low communication of the prover's physical wiring.

### How do two declarations compose?

Suppose the prover supplies both $f_1$ and $f_2$ on the **same** family of inputs. We may analyze them in either order. To analyze $f_1$ first, give the second problem $(\mathrm{inputs},f_1)$ as inputs. This is a proof technique. The actual circuit may compute them in any order and share any intermediate results.

| Facts about $f_1$ given the original inputs and $f_2$ given $(\mathrm{inputs},f_1)$ | Consequence for $(f_1,f_2)$ given the original inputs |
| --- | --- |
| The two losses are bounded by $\Delta_1,\Delta_2$ | Loss at most $\Delta_1+\Delta_2$ by [`LimitedReuse.compose`](Stages.lean) |
| At least $a,b$ distinct computed gates supply the respective answers | At least $a+b$ computed gates supply the joint answers by [`SourceBound.compose`](Stages.lean) |
| At least $a$ computed gates supply $f_1$. Computing $f_2$ given $(\mathrm{inputs},f_1)$ takes at least $b$ gates. | Joint cost at least $a+b$ by [`SourceBound.and_hardness`](Stages.lean) |

The lower bounds must hold above the same probability threshold. To prove the second row, replace the actual gates supplying $f_1$ by inputs. The remaining circuit still supplies $f_2$. Every gate counted in that second circuit is additional. This handles overlap exactly where it matters. If $f_2=f_1$, zero gates suffice in the second stage.

**Exactly how loose is the sum of the losses?** Let $\Delta(f_1)$ and $\Delta(f_1,f_2)$ denote the least losses, and $\Delta(f_2\mid f_1)$ the least loss for the second problem given $(\mathrm{inputs},f_1)$. Assume the pair is computable from the available inputs. Then

$$
\Delta(f_2\mid f_1)\ \le\ \Delta(f_1,f_2)\ \le\ \Delta(f_1)+\Delta(f_2\mid f_1).
$$

[`LimitedReuse.conditional`](Completion.lean) proves the lower inequality. To see what separates the two bounds, count new output functions. Each one is either new in $f_1$ or first appears in $f_2$ given $(\mathrm{inputs},f_1)$. So $k(f_1,f_2)=k(f_1)+k(f_2\mid f_1)$. Substituting $\Delta=\mathrm{Cost}(f_1)-k$ gives

$$
\Delta(f_1)+\Delta(f_2\mid f_1)-\Delta(f_1,f_2) = \mathrm{Cost}(f_1)+\mathrm{Cost}(f_2\text{ given }f_1)-\mathrm{Cost}(f_1,f_2).
$$

Thus the overestimate from adding the losses is **exactly the gate saving from joint computation**. In particular, if the first loss is zero then the second conditional loss gives the exact joint loss. If the second answer exposes a shortest completion of the first at the optimal budget, the joint loss falls to zero.

For independently written declarations, [`LimitedReuse.parallel`](Completion.lean) also lets us add the two standalone **loss upper bounds**, provided $f_2$ is computable from the available inputs on the full domain. Adding two standalone **work lower bounds** would count $f_1$ twice when $f_2=f_1$.

## What kind of transfer is available?

Count additional gates beyond the specified starting values. Each additional gate costs at most two incoming bits in the [comparison model](../../Definitions/Communication.lean), using one NAND per block. A strategy can use independent random bits to reproduce the joint law of the input and challenge. It gets no bit indicating whether $E$ occurred.

| Declared property with the required agreement | What follows about the prover | Starting values | Additional gates |
| --- | --- | --- | ---: |
| [Any circuit computing the answers needs $L$ gates](LimitedReuse.lean) | $G\ge L$ | — | — |
| [At least $L$ different computed wires directly supply the answers](Sources.lean) | Recover every actual gate on $E$ | $\mathrm{inputs},f$ | $G-L$ |
| [Gate lower bound $L$ and limited reuse $\Delta$](LimitedReuse.lean) | Recover every actual gate on $E$ | $\mathrm{inputs},f$ | $G+\Delta-L$ |
| [Pairwise simultaneous zeros for $m$ distinct computed outputs](Layer.lean) | Recover the private answer on every draw, $s=G-m$ | $\mathrm{inputs}$ | $3s+q$ |
| [Simultaneous zeros only between groups of $b$ outputs](Groups.lean) | Recover the private answer on every draw, $s=G-m$ for $m$ distinct computed outputs | $\mathrm{inputs}$ | $s+b(2s+q)$ |
| [NAND probes for $m$ outputs](Structural.lean) | Recover the private answer on $E$, $s=G-2m$ | $\mathrm{inputs},f$ | $4s+q$ |
| [Same probes](AllInputs.lean) | Recover the private answer on every draw, $s=G-2m$ | $\mathrm{inputs}$ | $6s+2q$ |

**Worked budget.** Suppose the prover has $G=1{,}000{,}000$ gates. On every sufficiently large family, the answers take at least $L=950{,}000$ gates. Two cases illustrate what “accounting for 95%” could mean.

- If $\Delta\le 10{,}000$, a circuit given $(\mathrm{inputs},f)$ can reproduce the actual trace on the agreement family with $G_{\mathrm{rem}}=G+\Delta-L\le 60{,}000$ gates. If $(\mathrm{inputs},f)$ can be reproduced using $c_0$ gates and $k_0$ incoming bits, [the comparison](LimitedReuse.lean) gets $c_0+60{,}000$ gates and $k_0+120{,}000$ incoming bits. The local limits must permit a NAND with two inputs. For a security result we still need a task bound **at those totals**.
- If $f$ is just one new bit with exact gate cost $950{,}000$, the sharp loss is $949{,}999$. The same argument leaves $999{,}999$ gates for recovery. A useful bound here would need [another property](#can-final-answers-alone-force-nearly-all-the-work) of the function or the task.

**Why groups work.** A NAND cannot be zero when any of its inputs is zero. If every pair of gates supplying declared values from different groups can be zero together, no gate can read directly from another group. Keep the $s$ gates outside the groups. Those gates and the $q$ private outputs can read from at most $2s+q$ groups, so keeping those groups too suffices on every input. The prover can still share arbitrary work through the $s$ gates.

[`probed_groups`](ProbedGroups.lean) derives this structure even when errors move. A test can depend on a long history of coins. It suffices that changing $k$ specified coins can force it to hold starting from *any* history. [`LocalTest.frequent`](LocalTests.lean) makes these tests frequent together after discarding a few groups of coins. Each test can have its own witness.

**Why gate hardness alone gives no general subtraction rule.** One AND requires two NANDs. The optimal implementation also computes its complement. Even if the AND result is given, recovering the entire trace costs one more gate. [Lean proves $\Delta=1$ is tight](../Examples/Transfer/And.lean). For many products [the loss can grow with their number](../Examples/Transfer/Positive.lean). This matters even when the gate lower bound accounts for 100% of the available gates.

**Why an AND is different.** [Additional tests](Parents.lean) force a separate parent gate per output. [Further restrictions on those parents](Links.lean) give the last two bounds. All these arguments preserve whatever the prover actually outputs, even if we do not know what private task it was solving.

**How to combine results.** To claim both a source bound and a parent bound, [remove the first sources](Checkpoints.lean) and test the remaining outputs *with the removed values available as inputs*. Otherwise the two lower bounds might count the same gate. [Length-two binary dot products](../Examples/Transfer/Five.lean) use four direct sources and one additional checked output with a forced parent. This forces six gates per retained cell from five checked values. It leaves open the cost of forcing a long dot product from its final bit alone.

## What does hashing every value buy?

Three choices have distinct effects.

1. **Which values are checked?** If $f$ lists every computed value of a reference circuit, providing $\mathrm{inputs},f$ recovers its trace with zero gates. [This implies limited reuse with $\Delta=0$](Reuse.lean) for every matching prover. More generally, if the omitted values can be recovered in $\Delta$ gates, the same proof gives that loss. A lower bound on producing $f$ is still needed.
2. **How are the values checked?** [One ideal query on the vector or fresh hidden tags per value](../Examples/Transfer/Correspondence.lean) give agreement except with probability at most $2^{-b}$ for $b$-bit replies under their respective interfaces. The proof specifies the actual wires supplying the query. It does not extract such wires from an arbitrary commitment.
3. **Where does input variation come from?** With literals available, every bit of a fixed known vector can be supplied without gates. Even a perfect check of that vector gives no gate lower bound. Independent masks after choosing operands let us test many combinations while holding the task input fixed. The tag randomness protects the check. It need not cause any variation in the checked functions. Salt is one way to create that variation. An existing source of input variation can suffice if the required lower bound holds under its distribution.

[An example with dynamic control flow](../Examples/Transfer/DynamicHash.lean) applies [`Dataflow.by_unrolling`](Dataflow.lean). For each fixed visible tape it pays a factor of at most $2^s$ on the fixed-circuit probability bound when the program makes at most $s$ binary choices under the theorem's hypotheses. The ideal check error is added once. Conditioning the challenge distribution on a realized branch would generally change the problem.

## Can final answers alone force nearly all the work?

**Yes, for a computation that combines many distinct inputs.** A NAND circuit with $G$ gates and $p$ outputs can depend on at most $G+p$ input bits. [Count backwards from the outputs](Cone.lean). If $c$ gates are reachable, their $2c$ input slots and the $p$ output slots must name all $c$ gates at least once. At most $c+p$ slots remain for external inputs. This allows arbitrary sharing.

**Transfer.** For one fixed prover, suppose that on successful draws at one task input $x$, distinguishing challenges that require incompatible replies takes at least $D$ challenge positions. Fix $m$ wires that agree with $f$ on successful draws and select any $q$ wires for $g$. Then

$$G\ge D-m,\qquad \text{task input bits needed by the private answer}\ \le G+m+q-D.$$

Apply the count first to the wires for $f$, then to the wires for $(f,g)$ together. The second bound holds on **every** input for each fixed choice of private wires. [Fix a challenge and replace unused inputs by constants](LeafTests.lean) to obtain a comparison with one block, at most $G$ gates and that many incoming task bits.

**How to get $D$.** Repeat a Boolean function on $m$ disjoint groups of $d$ challenge bits. Each argument must affect the function on some pair of strings differing only there.

1. For each group independently, choose one of the $d$ positions uniformly and one endpoint of its pair by a fair coin. Supply the resulting $d$ bits to the circuit.
2. Independently inspect each final bit with probability $1/t$. Fixed wires must supply all $m$ answers. No computation inside a group is prescribed.
3. [If success exceeds $2^{-a}$](Sensitivity.lean), fewer than $2dta$ input positions can be missing. To see why, erase the endpoint choice whenever the chosen position is missing and inspection is active. On successful draws this is injective. Two draws that become equal agree on every input the circuit used, so their common answer must identify every erased endpoint. Each missing position eliminates one of $2dt$ symbols for its group. After $k$ omissions the surviving fraction is at most $(1-1/(2dt))^k$.

Thus $D=md-2dta$ suffices. For $m$ read-once NAND trees the reference work is $m(d-1)$ gates. For a matrix multiplication the number of distinct inputs can be much smaller than the number of gates, so this argument alone says little.

### Same circuit, different input distributions

[Compare 65,536 chains](../Examples/Transfer/ChainExample.lean) of 1,023 NANDs each. The accumulator starts at the first input and each gate combines it with the next input. The reference budget is 67,043,328 gates. The private task is 128 parities, each on 32,768 separate uniform task bits, independent of the challenges. It fits alone.

| Inputs supplied to the prover | Result |
| --- | --- |
| [Pairs chosen to make one bit pivotal](../Examples/Transfer/NandChain.lean), $t=4$ | At the reference budget, passing inspection and computing the private task has probability at most $2^{-64}$. The challenge forces over 99% of the gates above that threshold. |
| [Independent uniform bits](../Examples/Transfer/UniformChain.lean) | With less than a third of the budget, compute the private task exactly and **all** chain answers with probability at least $1-2^{-64}$. |

In the first case, at most 524,416 task input bits can affect 128 private outputs. At least 64 parities each have an unseen bit. In the second, compute just the last 80 gates of each chain, starting from a raw input. Any zero among the last 80 inputs resets the accumulator to one. A union bound gives $2^{16}2^{-80}=2^{-64}$.

**The input format matters as much as the distribution.** [Label each endpoint by its correct answer](../Examples/Transfer/PackedChain.lean). The expanded input distribution is unchanged, but a circuit given those labels can answer with zero gates. The transfer assumes access only to the expanded challenge bits, task data and literals. This is an example about combining inputs, with roughly one supplied bit per gate. It gives no evidence that a short seed, useful training work or a real commitment has this property.

## When the incorrect positions change

In the sampling examples, the **report** is the prover’s table of claimed values. The prover fixes it before inspection. The verifier may check only a few entries against $f(w)$, so other entries can be wrong.

A first approach is to [count subsets](Sampling.lean). If at least $\ell$ of $N$ values are correct, at least $\binom{\ell}{k}$ subsets of size $k$ are fully correct. Applying a bound per subset costs a factor $\binom{N}{k}/\binom{\ell}{k}$. This can overwhelm the bound when $k$ is close to $N$.

**Sampling and wiring choices compose.** [The XOR proof](../Examples/Transfer/SampledXor.lean) fixes the report before inspection. For each inspection and each set of $k$ correct positions, [count the possible wirings](Choices.lean) that produce the report and the private answer together. With at most $2^d$ wirings and a per-wiring joint bound $p$, the total bound is

$$
\varepsilon+\frac{\binom{N}{k}}{\binom{\ell}{k}}\,2^d p.
$$

Here $\varepsilon$ bounds acceptance with fewer than $\ell$ correct positions. This event is counted once. Each circuit is tested on the original distribution. The theorem permits the input to select a wiring. A fixed circuit uses $d=0$.

**A stronger result for binary products.** Let $N$ distinct unordered pairs of different bits have maximum degree $D_{\max}$. Mask each operand once, then reuse it across all its products. Assume the masks are independent of the task input and uniform on every set of at most $k(d+1)$ positions. Suppose the whole report has at most $e$ errors with probability above $p_0$. No particular position need be correct on every such draw.

1. [Fix a task input and a few mask bits](Density.lean) so that every pattern on at most $k$ remaining operands occurs on more than a $1/r$ fraction of the resulting good draws. This fixes at most $kd$ bits if
   $$\left(\frac{(2^k-1)r}{2^k(r-1)}\right)^{d+1}\le p_0,\qquad r>2^k.$$
2. [Discard unreliable positions](Robust.lean) and pairs touching a fixed bit. If each test needs at most $j$ correct reported positions simultaneously, at most $kdD_{\max}+jre$ positions are lost. On the others, every local test has a witness. Two tests can use different draws.
3. These tests restrict the **same actual wiring**. Take $m=\max(0,N-kdD_{\max}-jre)$. For [negated products](../Examples/Transfer/Negative.lean), $(k,j)=(4,2)$ and $m$ gates are forced. For [ordinary products](../Examples/Transfer/RobustProducts.lean), $(k,j)=(5,4)$ and $2m$ gates are forced. Apply the corresponding all-inputs row above.

### A finite experiment

[Lean checks both cases](../Examples/Transfer/SampledExample.lean) on $2^{14}$ disjoint outer products of side $2^{12}$. There are $N=2^{38}$ pairs and $2^{27}$ mask positions. Each operand before masking is a task bit or literal. The private task is to return 128 parities on disjoint groups of $2^{29}$ independent uniform bits each.

| Quantity | Negated product | Ordinary product |
| --- | ---: | ---: |
| Gate cap including masking | 275,414,777,856 | 550,292,684,800 |
| $r, d$ | 32, 1,407 | 64, 2,815 |
| Allowed wrong positions $e$ | $2^{26}-1$ | $2^{22}-1$ |
| Forced gates when often within tolerance | 270,559,887,424 | 547,493,028,352 |
| Upper bound on incoming bits to reproduce the private answer | 29,129,342,848 | 33,595,877,888 |
| Positions sampled with replacement | 262,144 | 4,194,304 |

The private task fits alone under the smaller cap. Each checked computation fits alone under its own cap. The cap covers the masked values specified by $f$. Recovering usable unmasked products, commitments and proof generation would need their own budget.

**Security argument.** Set $p_0=2^{-64}$. If the report is rarely within tolerance, [sampling at least $64N/(e+1)$ positions](../Protocols/Replacement.lean) bounds acceptance by $2^{-63}$. Otherwise the transfer applies to the private answer on *all* inputs. Even counting the 128 direct readout wires, the input budget falls below $65\cdot 2^{29}$. [At least 64 parities each have an unseen bit](../Examples/Transfer/Support.lean), so private success is at most $2^{-64}$. [Joint success](Sampling.lean) is therefore at most $2^{-63}$.

The verifier samples after the prover fixes the report. The private answer may depend on the sample. This example tests access to many independent input bits. A claim about training would need its own task bound at the transferred budget, including any baseline inputs. A deployed protocol would also need to justify the fixed report, the allowed variation in wiring and the actual hardware budget.

### How much randomness does this proof use?

The only distributional step is [the restriction argument](Density.lean). Each time a pattern is too rare, fixing another assignment increases the density of good draws. After $d+1$ such steps we would have fixed at most $k(d+1)$ bits and exceeded the maximum mass of one assignment. Thus uniformity on that many coordinates suffices. More generally, [`PatternBound`](../../Definitions/Declared.lean) allows each pattern up to a factor $f$ above its uniform probability. Multiply the left side of the density inequality by $f$.

| Mask source | Negated product | Ordinary product |
| --- | ---: | ---: |
| Independent bit per operand | 134,217,728 | 134,217,728 |
| Sufficient order of independence | 5,632 | 14,080 |
| Sufficient fresh bits with a fixed public table | 157,696 | 394,240 |

[Lean proves existence](ShortMasks.lean) of a suitable public table. Each fresh bit selects whether to XOR one row into the mask. For every nonempty set of at most $k(d+1)$ columns, some row must have odd parity on those columns. Picking the rows independently and counting failed tests proves some table works. [`short_masks`](../Examples/Transfer/SampledExample.lean) specializes this argument.

This saves random bits only. Storing the first table densely would take over 2 TiB. The experiment gives the prover the expanded masks. Giving it a seed as additional input would require checking the hypothesis about primary wires again.

## Long binary matrix products

Multiply $t$ pairs of binary matrices of shapes $m\times n$ and $n\times m$. Mask each operand bit independently with XOR. Start each cell with its own independent bias bit. For each term use one NAND for the negated product and four NANDs to XOR it into the accumulator. The declared function $f$ returns those five values for every term. A sample checks **one entire cell**, or $5n$ bits.

[The reference circuit](../Examples/Transfer/LongCircuit.lean) uses at most $8tmn+5ntm^2$ NANDs. [Unmasking](../Examples/Transfer/LongCorrect.lean) recovers the intended product, but the correction contains cross products involving the masks. The cap here excludes that work.

**Why length matters.** A late intermediate value depends on the entire preceding sum. Yet [six coin changes](../Examples/Transfer/LongTests.lean) suffice for each test. In each of two cells set the two current operands and then choose the bias to obtain the desired accumulator. If the cells share an operand, [set that operand high](../Examples/Transfer/LongPair.lean). Within a cell, the current product can change a later bit while leaving all earlier steps fixed.

[`LongDot.sources`](../Examples/Transfer/LongHardness.lean) fixes the operands and assumes that the checkpoint table gets all but $e$ cells right with probability above $2^{-a}$ under independent uniform coins. With $d=89a-1$, it retains any count $M$ satisfying

$$M+2dm^2+256e\le tm^2.$$

This forces $5nM$ computed sources. [The transfer theorem](../Examples/Transfer/LongTransfer.lean) uses the same structural facts across input draws. With $s$ further gates, the private answer on every draw costs at most $s+5n(2s+q)$ gates and twice as many incoming bits. With independent grouping by matrix, each failure can discard two entire matrices. More generally, if each cell uses at most $u$ groups of coins and each group affects at most $D_{\max}$ cells, [the same proof](ProbedGroups.lean) replaces $2dm^2$ by $2udD_{\max}$. Each exposed group can cost an entire dot product.

[At $n=128$](../Examples/Transfer/LongExample.lean), $t=2^{31}$ and $m=2^{18}$, the lower bound reaches 99.9973% of the cap if the error tolerance $e=tm^2/2^{24}$ holds often enough. Recovering 128 private bits costs at most 3.42% of the cap. For 128 independent parities each on $tm^2$ inputs, checking $2^{30}$ random cells with replacement gives joint success at most $2^{-63}$. Both tasks fit individually. This is a finite separation at a very large scale.

### Including the cost of recovering the useful product

Can the prover obtain the ordinary product within the very budget that excludes the private task? [Yes, with structured masks](../Examples/Transfer/RowExample.lean). Give each row and column a [distinct pair of labels](../Examples/Transfer/RowMasks.lean) from $\{1,\ldots,b\}^2$, with $m\le b^2$. For each side, draw two banks of $b$ independent uniform vectors of length $n+1$ per matrix. XOR the two vectors selected by a row, one per bank. The first $n$ bits mask the row. Use separate banks for columns. Start cell $(i,j)$ with the XOR of the extra bits of row $i$ and column $j$.

1. **Why the transfer still applies.** [Each test](../Examples/Transfer/RowTests.lean) sees at most two rows and two columns. Two different labels differ on at least one bank. Vary that bank to steer the two operands independently. Use a row or column where the cells differ to set their starting bits independently. The other bank lets us test against a raw seed bit. Changing these bits can affect many other cells, which the test never reads.
2. **Why recovery is cheap.** Write $A'=A+L$ and $B'=B+R$ over $\mathbb F_2$. Then $AB=A'B'+LB'+AR$. Each correction reuses two rectangular products of $b$ vectors with $m$ opposite operands. [The proof](../Examples/Transfer/RowCorrect.lean) handles the bias and all product negations, including for odd $n$.
3. **What is counted.** The [declared circuit](../Examples/Transfer/RowCost.lean) uses at most $t(16mn+8m+4m^2+5nm^2+20bmn+20m^2)$ NANDs for masking the operands, forming the extra bits, initializing cells, producing the checked values, computing four rectangular products and removing the masks respectively. The verifier supplies $4tb(n+1)$ random input bits. The prover fixes the output wires before sampling. There is no cost here for a commitment, transmission or the verifier's work.

**How many matrices are needed?** [Each cell reads four vectors](../Examples/Transfer/RowLocality.lean). Each vector affects at most $bm$ cells, since the other label distinguishes rows sharing that vector. Thus the loss is $8dbm$ cells. At $m=2^{18}, b=512$ this reduces the sufficient batch size by a factor of 128 at the same fractional loss.

For $t=2^{13}, m=2^{18}, b=512, n=256$, the verifier uses fewer than one mask bit per 130,000 cells. The lower bound exceeds **95% of this entire cap** if at most $tm^2/2^{15}$ cells are wrong with probability above $2^{-64}$. Consider the private task of returning 128 disjoint parities of $2tm^2$ uniform input bits each. It fits alone.

[The selected-output bound](#when-external-inputs-suffice) gives two regimes for this task. In either case the probability of both passing and solving the task is at most $2^{-63}$. Each inspection reads a whole cell of $5n$ bits, sampled uniformly with replacement.

| Sampled cells | Prover gate budget covered |
| ---: | ---: |
| 262,144 | 100% of the reference cost |
| 2,097,152 | 105% of the reference cost |

Write $G_{\mathrm{rem}}$ for the remaining gate allowance. The earlier proof counted inputs to every gate and used 2,097,152 checks at 100%. At [the new gate limit](../Examples/Transfer/RowExample.lean) for that sample count (about 105.49%), the comparison needs at most 62% of the incoming bits in the generic $k_0+2G_{\mathrm{rem}}$ estimate, even setting $k_0=0$ and crediting every output bit of $f$. The comparison uses one block for the entire circuit. It says nothing about communication between smaller blocks.

### Which cost should we try to reduce?

Keep these dimensions and the [reference budget](../Examples/Transfer/RowCost.lean) of $739{,}725{,}052{,}068{,}495{,}360$ NANDs. Suppose the argument credits only distinct computed gates directly supplying checked values. Even perfect agreement cannot earn more gate credit than the number of bits in the checked vector.

| Checked vector | Bits per cell | Maximum fraction of this budget from counting sources |
| --- | ---: | ---: |
| Only the final result | 1 | 0.0761% |
| All the negated scalar products | 256 | 19.48% |
| Every NAND in the masked dot product | 1,280 | 97.41% |

These ceilings are rounded ratios of bit counts to the common budget. Only the last row comes with the 95% lower bound here. Its full table has about 90 decimal petabytes of logical values. This measures the width of the statement about the circuit. It does not require the prover to store or transmit that many bytes.

There are two different ways to reduce the cost.

- **Read fewer bits of the same table.** [Batching](#can-one-answer-bit-check-a-batch) reduces audit traffic. The proof still needs the wide table to be determined before inspection.
- **Establish a property of more gates than the number of values checked.** [Length-two dot products](../Examples/Transfer/Five.lean) force six gates from five values by identifying a necessary parent gate. The open question for long dots is how far that ratio can grow. Counting direct sources alone cannot do it.

### How small could this example be?

**The cost of tightening the fraction.** Keep the two mask banks, $d=89\cdot64-1$ and tolerance $e\ge tm^2/32768$. Write $S=5ntm^2$ for the full table size in bits. Let $\eta$ be the fraction of the honest cap we want this proof to certify. It is a lower bound on $\beta$ for an exact declaration within the cap. To certify $\eta$ with the inequality above, the available slack is $w=1-\eta-1/128$. [Lean gives a lower bound and explicit dimensions](../Examples/Transfer/RowScale.lean) for this particular proof.

| Target $\eta$ | Lower bound on $S$ | Achieved $S$ | Matrices $t$ | Tags $b$ | Terms $n$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50% | $1.75\cdot10^{10}$ | $2.39\cdot10^{10}$ | 52,964 | 8 | 22 |
| 75% | $3.07\cdot10^{12}$ | $3.44\cdot10^{12}$ | 41,315 | 22 | 71 |
| 90% | $7.98\cdot10^{14}$ | $8.28\cdot10^{14}$ | 37,278 | 66 | 234 |
| 95% | $4.93\cdot10^{16}$ | $5.02\cdot10^{16}$ | 35,732 | 151 | 540 |
| 99% | $1.55\cdot10^{23}$ | $1.56\cdot10^{23}$ | 34,460 | 3,019 | 10,861 |

The witnesses use $m=b^2$ and round the tolerance up. The 95% witness is within 1.6% of the floor. The table counts wire positions. An audit reads only a sample. The other matrix examples keep the original power-of-two dimensions.

**Why a fifth power?** Divide the losses by $S$ and drop two positive costs. Restricting challenge bits, correcting the masks and finishing the dot products must together satisfy

$$
A+B+D\le w,\qquad A=\frac{8db}{tm},\quad B=\frac{4\eta b}{m},\quad D=\frac{24\eta}{5n}.
$$

Since $b^4\ge m^2$, multiplying gives $AB^3D\cdot S\ge 8d(4\eta)^3(24\eta)$. Apply AM–GM to $A,B/3,B/3,B/3,D$.

$$
S\ge \frac{5^5\cdot8d(4\eta)^3(24\eta)}{27w^5}.
$$

Tuning dimensions alone has little room left at 95%. Reducing the table substantially requires improving one of those costs, tightening the proof or changing the tolerance.

### When both tasks use exactly the same input

What does the prover get beyond the ordinary product? Ask it to also return the unmasked **negated scalar products**, one for each term of each cell. A prover that implements the ordinary matrix product by the usual NANDs has these values available internally. They are not required by the definition of the matrix product.

**A transfer for any challenge problem.** At each fixed task input $x$, suppose a circuit needs $L$ gates to satisfy the check on more than a $p_0$ fraction of the challenges. Take any such family $E$ of successful challenges. Choose disjoint groups of computed gates in the actual circuit. In group $i$ let $D_i$ be the number of gates. Suppose we can reproduce their values from the original inputs on $E$ using $c_i$ gates and $k_i$ extra bits per draw. Each group may use a different circuit, fixed across $E$. With $G$ actual gates, [`disjoint_subsets`](Subsets.lean) gives

$$
\sum_i \max(0,D_i-c_i-k_i)\le G-L.
$$

**Why a single allowance?** Keep the first gate computing each bit function on $E$ absent from the inputs. Redirect all later copies to it. These representatives suffice to [reproduce the full trace](../Complexity/Trace.lean), so there are at least $L$. A group can contain at most $c_i+k_i$ representatives, one per gate or extra bit. The differences on the left therefore count at most the gates outside this common list. The list may depend on $x$ and $E$. This is a count of distinct functions, with no claim that their values are statistically independent.

**Constant outputs.** With literals available, any fixed vector has $c=k=0$. Consequently [at most $G-L$ computed gates](FixedOutputs.lean) can have values constant on $E$, even when other gates use those values.

**Security.** Suppose a deterministic private answer $Q(x)$ requires $K$ distinct computed sources for success above $\delta$. Fix the private output wires and let $D$ count their distinct computed sources. When $G<L+K$,

- If $D\ge K$, fix $x$. On joint success those wires must carry $Q(x)$. The transfer bounds joint success by $p_0$ over challenges.
- If $D<K$, fix the challenge. Its bits are now literals. The task bound limits private success to $\delta$ over $x$.

For independent draws this gives $\max(p_0,\delta)$. Each source counts once, regardless of how often it is read. The argument uses a lower bound on the **number of computed outputs** of $Q$. A gate lower bound for producing a short answer would not justify this step.

**Several allowed answers.** [`joint_by_subset`](FixedOutputs.lean) gives the same probability bound for $G+c+k<L+K$. For each challenge, answering the task still needs $K$ computed sources to beat $\delta$ over $x$. For each $x$, **every** choice of valid answers on the successful challenges must be reproducible there with $c$ gates and $k$ extra bits. One convenient choice of answers only proves that an honest solver can do it.

**Matrix result.** Use [the original parameters](../Examples/Transfer/RowJoint.lean) $t=2^{13},m=2^{18},b=512,n=256$, with independent uniform bits in the operands and no other task data. The lower bound $L=5nM$ applies to the [approximate challenge problem](../Examples/Transfer/LongHardness.lean) at each $x$. [The private task](../Examples/Transfer/RawProducts.lean) needs at least $K=tm^2n-4(11\cdot64-1)m$ computed sources for success above $2^{-64}$. A separate communication bound requires at least $2K$ incoming bits with at most two per block, even with unlimited gates.

| Gates relative to the reference budget | What Lean proves |
| ---: | --- |
| 100% | The declared values and ordinary matrix product fit. All unmasked scalar NANDs also fit alone. |
| 115% | Passing the sample and obtaining all unmasked scalar NANDs has probability at most $2^{-63}$. |
| 120% | A circuit produces the declared values, the product and every unmasked scalar NAND on every draw. |

Sampling adds $2^{-64}$ for excess errors. The private output wires may depend on the sample. The lower bound for joint success above $2^{-63}$ is within 4% of the constructed joint circuit's budget. This example distinguishes two ways of obtaining the **same product**. Its conclusion concerns the specified intermediates. It cannot rule out computing the product by another procedure.

### Cost bounds for exact matrix computation

Fix the injective operand layout above. Both problems use the same operands, independent mask seeds, constants and NAND basis. Take $f$ to return the masked checkpoints **and** the ordinary product, as in [`answer`](../Examples/Transfer/RowCost.lean). Take $g$ to return every unmasked scalar NAND. Require exact answers on the full domain. The following bounds use the [Lean parameters](../Examples/Transfer/RowJoint.lean).

| Quantity | Lean expression | Reason |
|---|---|---|
| $H$ | `cap` | [`honest`](../Examples/Transfer/RowCost.lean) computes $f$ within this many gates, including unmasking. Choose that implementation as the declaration. |
| $L$ | `retain * (terms * 5)` | [`Shared.Example.hardness`](../Examples/Transfer/RowScale.lean) projects $f$ to the checkpoints and applies [`LongDot.sources`](../Examples/Transfer/LongHardness.lean) at fixed operands. |
| $U$ | `extra` | [`unmasked`](../Examples/Transfer/RowJoint.lean) computes $g$ with one NAND per scalar product. |
| $J$ | `threshold` | [`joint`](../Examples/Transfer/RowJoint.lean) limits joint success below this gate count. |

**From sampled success to exact cost.** An exact joint circuit would use the same checkpoint wires for every sample and the same target wires regardless of the sample. It would pass and return $g$ with probability one. Below $J$, `joint` bounds that probability by $2^{-63}$ under the uniform experiment, which [`feasible`](../Examples/Transfer/RowJoint.lean) shows is nonempty. Hence $\mathrm{Cost}(f,g)\ge J$. This implication only uses the checkpoint part of $f$.

**Consequences for this pair.** Here $L=5nM$ and $J=L+K$ with $M$ retained cells and $K$ as above. Substituting the integer bounds gives

$$
\beta\ge L/H>0.9559,\qquad
\gamma\le 1-(J-H)/U<0.2263,\qquad
\rho\ge J/U>5.90.
$$

The denominator of $\rho$ is the cost of $g$ alone, bounded above by $U$. The 115% row uses $H$, the reference cost for $f$, as its denominator. Changing the target to logits, reducing the declaration to a digest, or allowing errors requires its own argument.

### Where the generic bound loses

For the **same operands and unmasked scalar products**, [`generic_limit`](../Examples/Transfer/RowJoint.lean) considers blocks with two incoming bits. It applies `LimitedReuse` to the checkpoint table alone. Both $L$ and $\Delta$ in this argument refer to that projection. Once the gate budget reaches **104.2%**, every comparison budget supplied by the generic $\Delta$ argument already admits a perfect solver of the private task. The direct proof above still excludes joint success above $2^{-63}$ at **115%**.

Write $N=tm^2$, $R=4tb(n+1)$ for the number of mask bits, and $D=4(11(R+1)-1)m$.

1. **Reproducing the checkpoints already costs something.** With the all-zero mask, the first slot of every term is its unmasked scalar NAND. [Any exact reproduction](Bound.lean) therefore solves the private task with probability at least $2^{-R}$ by selecting those slots. This holds even when the sampler chooses masks as a function of the operands. Apply the [task bound](../Examples/Transfer/RawProducts.lean) at error $2^{-(R+1)}$. Reproduction needs $k_0\ge 2(nN-D)$ incoming bits. It also needs $c_0\ge nN-D$ gates, since one block per NAND would use at most $2c_0$ bits.
2. **Recovering the rest adds enough for a perfect solver.** The [generic transfer](LimitedReuse.lean) budgets $c_0+G_{\mathrm{rem}}$ gates and $k_0+2G_{\mathrm{rem}}$ bits. On any sufficiently likely agreement family the checkpoint count implies $L-\Delta\le 5nN$, so $G_{\mathrm{rem}}\ge G-5nN$. At 104.2%, $G_{\mathrm{rem}}\ge D$. The budget now covers $nN$ gates and $2nN$ bits. One NAND per unmasked scalar product suffices.
3. **The direct proof skips reproduction.** Hold the operands constant. The private answer must stay constant on joint successes while the checked work needs many gates that vary with the masks. Hold the masks constant to count the distinct gates required by the private answer. Both counts refer to the same wiring.

This limits one proof strategy. It gives no attack at 104.2%. The reproduction argument depends on exact preservation of a very rare event and on the two-bit block limit. The direct joint bound needs neither.

### What if the private task can also make mistakes?

Let $N=tm^2n$ be the number of unmasked scalar products. Allow up to $h$ wrong target bits and $e$ erroneous cells in the claimed masked product. The two sets of errors can move together arbitrarily.

1. **Hold the masks constant.** [Two distinct scalar NANDs](../Examples/Transfer/ApproximatePairs.lean) can disagree in either direction by specifying at most three input bits per direction. On a suitable family of inputs each direction occurs more than $1/9$ of the time, apart from products involving a few restricted inputs. Two bits that are each wrong at most $1/9$ of the time cannot share a wire. This gives at least $N-3dm-9h$ computed sources, where $d=45\cdot64-1$.
2. **Hold the operands constant.** The private answer is now prescribed. [A shared wire](Overlap.lean) would have to follow the masked value as it changes and stay near a constant. On a suitable family either value of the masked bit occurs more than $1/9$ of the time. Exclude report cells wrong more than $1/90$ of the time and private bits wrong more than $1/10$ of the time. The two remaining sets cannot share a wire.
3. **Count the same private output wires in both arguments.** [The additional losses](../Examples/Transfer/LongErrors.lean) in step 2 are at most $(4dbm+90e)5n+10h$ gates. The two families used for counting can be disjoint. Their wiring must be the same.

[Lower bounds](../Examples/Transfer/RowErrors.lean) and [explicit circuits](../Examples/Transfer/SkipProducts.lean) bracket the cost of doing both tasks. Each entry is the gate budget as a percentage of the reference computation. The gap between the columns remains open.

| Allowed fraction of wrong private bits | Joint success at most $2^{-63}$ | Joint success at least $1/4$ |
| ---: | ---: | ---: |
| 0.1% | 114% | 120% |
| 1% | 110% | 119% |
| 2% | 107% | 118% |
| 1/32 | 102% | 118% |
| 1/26 | 100% | 117% |
| 1/4 | — | 100% |

For the right column, compute $f$ and the ordinary matrix product exactly. Omit $4h$ private NANDs and guess 1 on those positions. Consider flipping every left operand, every right operand, both or neither. Each omitted position is wrong on exactly one of these four inputs. At least one input has at most $h$ errors. Since each flip preserves the uniform input distribution, the success probability is at least $1/4$, even when many products share operands. At tolerance $N/4$ the private answer can be entirely constant.

### How few cells can an audit read?

For the original matrix dimensions, [Lean brackets the optimal worst-case number of reads](../Examples/Transfer/RowInspections.lean) between **1,453,569 and 1,453,632**. This requires a test for every pattern with $k=e+1$ wrong cells, error at most $2^{-64}$, and perfect acceptance of the correct table. It covers adaptive tests whenever changing uninspected cells cannot affect the verdict. Extra evidence about unread cells can invalidate this premise.

**Lower bound.** For each random tape, run the verifier on the correct table and record the at most $q$ cells it reads. Among the $k$-subsets of $N$ cells, at least $\binom{N-q}{k}$ avoid all those reads. Averaging over tapes gives a fixed set of errors with acceptance probability at least

$$
\frac{\binom{N-q}{k}}{\binom{N}{k}}.
$$

**Upper bound.** [A uniform subset of size $q$ with exact checks attains this bound](Inspections.lean) for every $k$-subset. Even independent draws with replacement suffice here. With $N=2^{49}$ and $k=2^{34}+1$, each group of 22,713 independent draws avoids the errors with probability at most $1/2$. Repeat 64 times. This gives the same joint security bound as the earlier $2^{21}$ inspections.

### Can one answer bit check a batch?

[Yes, for a fixed table](Batch.lean). In the same matrix experiment replace the exact cell inspections by the following test.

1. Choose 16 independent uniform 49-bit addresses. Start with the first. For each of the remaining 15, append a copy of the current list with that address XORed into every entry. Use the resulting 32,768 cells as rows of a matrix with 1,280 columns. Keep repeats.
2. Toss a fair coin for each row and each column, independently. Return the XOR of the entries whose row and column were both selected. Compare that one bit to the same parity of the intended table.
3. Repeat independently 333 times. Reject on any disagreement.

Why can we reuse addresses? The rows are pairwise independent. [Lean bounds the second moment directly](Offsets.lean). If $Z$ counts erroneous rows and $\mu$ is its expectation, then $\mathbb E[Z^2]\le \mu+\mu^2$. Above the error allowance $\mu\ge 1$, so $\Pr[Z>0]\ge\mu/(1+\mu)\ge1/2$.

In a column with an error, the row parity then differs with probability $1/2$. If any column parity differs, the column mask detects that with probability $1/2$. Thus $(7/8)^{333}\le 2^{-64}$. [The same joint bound follows](../Examples/Transfer/RowBatch.lean) with the same gate budget.

| Audit | Cell selections | Answer bits | Total query and answer bits |
| --- | ---: | ---: | ---: |
| Exact cells, original bound | 2,097,152 | 2,684,354,560 | 2,787,115,008 |
| Exact cells, tighter bound | 1,453,632 | 1,860,648,960 | 1,931,876,928 |
| Batch parities, explicit addresses | 10,911,744 | 333 | 546,013,773 |
| Batch parities, XOR offsets | 10,911,744 | 333 | 11,599,389 |

Counts include both masks. With offsets the cost per probe is $16\cdot49+32768+1280+1$ bits. Compared with the tighter exact inspection bound, this cuts traffic by a factor of 166 while selecting 7.5 times as many cells. The counts cover the audit only. They exclude the initial matrix challenges, the work of evaluating the checks and any mechanism to bind the report. Both results assume answers **about the same table chosen before sampling**. Sending an arbitrary bit after seeing the mask does not establish that premise.

### What if the inspection is known when wiring the circuit?

For **each** possible sequence of probes, [one circuit](../Examples/Transfer/AfterSampling.lean) works perfectly for **all** operands and masking coins. [Compute only the requested cells](../Examples/Transfer/OnDemand.lean). Each cell needs $2n+1$ masked bits, each obtained by XORing at most four inputs, then $5n$ NANDs for the entire dot product. For $r$ cells in one batch, the two parity reductions cost at most $4(r+1)5n$ further gates.

With these parameters, all 333 answers cost at most 137,009,562,624 NANDs, less than one five-millionth of the reference budget. Adding **every** private scalar NAND still costs less than 20% of the budget. The earlier lower bound at 115% therefore depends critically on what is fixed before inspection.

Here the wiring selects the requested inputs and no full report is required. A single circuit receiving arbitrary requests as data would also have to implement that selection. This example gives no bound on its routing cost.

### How much variation can the argument tolerate?

[Count two things](Choices.lean). Let $w$ contain the operands and masking coins, and let $z$ be the independent inspection.

1. At each $w$, as $z$ varies, suppose at most $m_R$ different full reports occur on accepting runs. For each possible report with too many errors, bound its acceptance probability over $z$ by $\varepsilon$. The union costs $m_R\varepsilon$.
2. At each $z$, as $w$ varies, suppose at most $m_C$ circuits supply the report and private answer on accepting runs, including all input and output wiring. For each circuit, bound the probability over $w$ of a sufficiently accurate report and a successful private answer by $\delta$. The union costs $m_C\delta$.

The joint probability is at most $m_R\varepsilon+m_C\delta$. Both bounds use the original distributions. The choice may depend arbitrarily on both inputs. A circuit can vary with every inspection at no loss in the second term if its wiring is then independent of $w$.

[For the 333 batch inspections](../Examples/Transfer/RowChoices.lean), at 115% of the gate budget with exact private products, each error is $2^{-64}$. Up to $2^{23}$ choices on each axis therefore give joint probability at most $2^{-40}$. The theorem needs a full report supplied by the circuit even for a one-bit inspection. A protocol must justify this premise.

## How much task data reaches the prover's outputs?

### When external inputs suffice

Fix one task input $x$ and vary only the challenges. Suppose $L$ wires supplying declared values compute distinct functions even up to negation, and none is a function of a single primary input. For each function, find the first gate that supplies it in either polarity. Both its parents must vary. Otherwise it would be a constant or a negation of an earlier wire.

**Transfer.** [Those $L$ gates cannot read task bits directly](Varying.lean). In a circuit of $G=L+s$ gates, all direct uses of task bits by gates therefore fit into $2s$ input positions. This constrains the same wiring on every input. With the challenge held fixed instead, [one block containing the entire circuit](../Examples/Transfer/VaryingInputs.lean) reproduces its full trace for $G$ gates and at most $2s$ incoming bits. The $q$ output wires can also expose $q$ raw bits directly. The argument permits arbitrary communication inside the block.

**Selected outputs.** For $q$ private outputs, [trace their dependencies backwards](Cone.lean). Mark wires constant as the challenge varies at the chosen $x$. Every task input is marked. A NAND with two marked parents has a marked result, so replacing it by its parents adds at most one marked wire. A NAND with one marked parent also adds at most one. The $L$ gates with two varying parents add none. Starting from at most $q$ marked outputs gives at most $s+q$ task inputs, including any raw outputs. [The same set works on every draw](Varying.lean) because the wiring stays fixed. Combining the two proofs bounds the block's incoming bits by $\min(2s,s+q)$, with direct raw outputs allowed separately by the communication model.

The same [local tests](../Examples/Transfer/LongTests.lean) can make distinct slots agree on one draw and differ on another. Thus they force different functions up to negation. Return to the [128-term matrix experiment](#long-binary-matrix-products) with $t=2^{31}$ and $m=2^{18}$. At the same cap and probability for the parity task, [`fewer_samples`](../Examples/Transfer/LongExample.lean) permits $e=tm^2/4096$ errors. Checking 262,144 cells suffices, a factor of 4,096 fewer than the original $2^{30}$ checks. This compares two sufficient bounds. A task whose difficulty comes from communication *between* small blocks may still need the first proof.

### Can ordinary gate hardness suffice?

**Yes, for bounding external inputs under a distributional assumption.** This route uses neither a prescribed intermediate value nor limited reuse. The order of quantifiers matters.

1. For each task input $x$, give the solver $x$ as literals and vary the independent challenge $r$. Assume every circuit with fewer than $L$ NANDs passes the declared check with probability at most $p_0$ over $r$. The check may accept approximate answers.
2. Fix an actual circuit with at most $L+s$ gates. If it passes with probability above $p_0+\delta$, then on more than a $\delta$ fraction of task inputs it passes with conditional probability above $p_0$. For each such $x$, [at most $s$ gates become constant](FixedGates.lean) as functions of $r$. Otherwise replace all those gates by literals to violate the lower bound.
3. Suppose the task bits are uniform on every set of at most $d+1$ coordinates. Choose $\lambda>2$ with $(\lambda/(2(\lambda-1)))^{d+1}\le\delta$. On a subset of those good task inputs [all but $d$ bits are zero at least a $1/\lambda$ fraction of the time](Density.lean). Each NAND reading one such bit is then constant at least this often. A NAND reading two task bits is always constant when $x$ is fixed.
4. Summing over the gates gives [at most $d+\lfloor\lambda s\rfloor$ distinct task inputs consumed by the entire circuit](FixedInputs.lean). This is a property of the wiring, so it holds on every draw. [Merge repeated input wires](Whole.lean) to obtain one comparison block. As before, raw inputs selected directly as outputs are extra.

[`of_hardness`](FixedInputs.lean) uses `SizeLowerBound` for exact answers. [`of_check`](FixedInputs.lean) uses `Task.Hard` with a gate budget for a general check. The second use of `Task.Hard` in the security argument is for the private task under the transferred input bound.

**Example.** For the ordinary products [above](#a-finite-experiment), [apply only the per-input gate bound](../Examples/Transfer/FixedProducts.lean) with $p_0=\delta=2^{-65}$, $d=194$ and $\lambda=3$. The same mask source suffices. Tolerating $2^{24}-1$ errors gives $L=541{,}050{,}577{,}408$ and at most 27,726,322,370 external inputs. [`positive_inputs`](../Examples/Transfer/SampledExample.lean) reaches the same joint bound with 1,048,576 samples, a quarter of the small-block guarantee.

### Arbitrary task inputs

Can we drop step 3? Yes, if we allow several comparison circuits and count how many we need. Keep steps 1 and 2. On each task input where the prover passes more often than $p_0$, at most $s$ of its $G$ NANDs **receive a zero directly from a task input**. Each such gate is constant one as the challenge varies.

* **Zero incoming bits.** [Those positions determine every computed gate](Blocked.lean) at each challenge. Elsewhere every direct task input is one. A comparison can return those computed values as literals and forward raw inputs unchanged. If the private task has success at most $\delta$ for such a comparison, joint success is at most $p_0+\delta\sum_{i=0}^{s}\binom{G}{i}$. We pay for guessing the positions only in the second term.
* **More incoming bits.** [Guess $k$ gates that receive no zero task bit](Tradeoff.lean), with $k\le G-s$. [Replace their direct task inputs by ones](Constants.lean). A single block then reproduces the trace on those inputs with $G$ gates and at most $2(G-k)$ incoming bits. Every good input has at least $\binom{G-s}{k}$ valid guesses. For task success at most $\delta$ at this larger budget, joint success is at most
  $$
  p_0+\delta\,\frac{\binom{G}{k}}{\binom{G-s}{k}}.
  $$
  For example, leave $d$ of the guaranteed $G-s$ gates unspecified, with $G-s\le t d$. The factor is at most $t^s$ for $t\ge1$, at a cost of $2(s+d)$ incoming bits.

The comparison never learns which guess worked. The bound counts successes across guesses. Even a single gate position can convey $\log_2 G$ bits, which matters in the next example.

### Why the task distribution matters

[An example with a single zero](../Examples/Transfer/OneCold.lean) separates three properties of the declaration from a claim about the actual computation. Let $x$ be uniform on $m$ positions. The input wires are $u_i=[i\ne x]$. The private task asks for $m$ pairs of bits, with $(1,1)$ at position $x$ and nowhere else.

For each position, draw independent fair bits $r_i,s_i$. Check every bit of $f_i=r_i\lor\neg s_i$. These are $m$ implications. They ignore the private input entirely.

1. **Cost.** Two NANDs per position suffice. For each fixed $x$, any circuit correct on more than $1/256$ of the challenges needs at least $2m-4{,}224$ gates. The proof uses tests on three positions at a time.
2. **Information.** Given a seed independent of $x$, a comparison circuit can supply the joint inputs and checked answers with zero gates and zero incoming bits. It returns the task inputs and literals. This uses the precise distributional definition of simplicity.
3. **Actual computation.** [Use $u_i$ in the inverter](../Examples/Transfer/Implication.lean). Compute $a_i=\neg(r_i\land u_i)$ and report $\neg(a_i\land s_i)$. Return $(r_i,a_i)$ privately. At each ordinary position the two bits are complements. At $x$ they are $(r_x,1)$. The whole report is correct unless $r_x=s_x=1$. Joint success occurs exactly when $(r_x,s_x)=(1,0)$, with probability $1/4$.
4. **What fails.** A comparison with $K$ incoming bits can solve the private task on at most $K+3$ positions. Outside the $K$ inputs consulted by gates, every gate is constant across positions. In one more successful row, at most two direct input wires can distinguish that row from the others. Hence reproducing the answer even just on agreement requires $K\ge m/4-3$.

At $m=2^{22}$, ignoring the task distribution in the preceding argument would give $K=23+3\cdot4{,}224=12{,}695$. [The actual lower bound](../Examples/Transfer/Implication.lean) is $1{,}048{,}573$. Most task bits almost never vanish, so almost no gates become constant at each fixed $x$.

[The loss in the trace split is exactly $\Delta=m$](../Examples/Transfer/ImplicationLoss.lean) for $m\ge3$. Even on the agreement event the forced answers require $2m$ gates. Set every $r_i=1$ and $s_i=0$. Agreement holds for every $x$, all checked bits are constant, and the first gates supply $m$ distinct complements of the task inputs. Reproducing them still takes $m$ gates. Conversely, supplying all reference inverters costs at most $m$.

This is an example about a particular task and the NAND model. A controlled comparison with products follows.

## Same inputs and budget, different functions

[Change each implication to AND](../Examples/Transfer/PlainProducts.lean). Keep the input distribution, challenge distribution, cap of $2m$ NANDs, check of every output, and private task above. In both cases an honest prover computes the declared bits within the cap.

| Checked function | Joint probability of passing and solving the private task |
|---|---|
| $r_i\lor\neg s_i$ | Exactly $1/4$ for the implementation above |
| $r_i\land s_i$ | At most $1/256$ for **every** fixed circuit when $m\ge896{,}768$ |

**Which property makes the difference?** Fix a task input on which the report is often correct. Vary the challenges and use the product probes. For each of the $M$ retained outputs we can identify a distinct parent gate. Call the other $s=G-2M$ gates spare.

- [Count inputs](ParentInputs.lean). If a parent reads a task bit directly, that bit must be one on the probes. The other input to the parent must be a spare gate. In particular, it cannot be a challenge bit, since the product can vanish while that bit is high. Two parents cannot use the same spare this way. The spare must vary with the challenges, so at most one of its own inputs is fixed. Each spare thus accounts for at most two fixed inputs, including any such use by a parent.
- [Supply the reported values](ProductInputs.lean). Hold the challenges fixed and vary the task input. Replace the retained output gates by the declared answers. The resulting circuit recovers the entire actual trace on agreement. Its remaining gates use at most $2s$ task bits in a single block. This step needs no regularity of the task input distribution. For implication the high-bit test fails. Setting $r_i=1$ precludes a zero output.
- [For masked products on a graph](../Examples/Transfer/EdgeInputs.lean), choose the effective masks independently. For $v$ operands and $N$ products the comparison reconstructs the original challenges and the whole trace with at most $v+N+s$ gates and $3v+2s$ incoming bits. Allow $N+s$ gates and $v+2s$ inputs in one block. No term depends on the length of the private answer.

For the independent ANDs, joint success above $1/256$ would retain at least $m-875$ pairs, leaving at most $1{,}750$ spare gates. The input bound of $3{,}500$ would allow success at only $3{,}503$ positions at each fixed challenge.

### What extra gates buy

Let $s$ now count gates **above the honest $2m$**, so the cap is $2m+s$. [For AND, Lean bounds the best joint success probability on this task](../Examples/Transfer/InputScaling.lean) for $0\le 2s\le m$ and $m>0$.

$$\frac{2s}{m}\ \le\ \sup \Pr[\text{pass and solve}]\ \le\ \min\left(1,\frac{2s+243}{m}\right).$$

[The lower bound](../Examples/Transfer/PairedMarks.lean) uses each extra NAND for two positions. For a pair $i,j$ compute $a=\neg(u_i\land u_j)$ and return $(a,u_j)$ at position $i$ and $(a,u_i)$ at position $j$. Both entries of a row are one precisely when the hidden zero is in that row. The honest products are always correct. At zero slack the upper bound is $243/m$, which improves the preceding $1/256$ bound for $m>62{,}208$.

**Why there is no logarithmic factor.** Let $p$ be the largest conditional probability of passing at any one position $x$. If $p>0$, choose $d$ with $(31/32)^{d+1}<p\le(31/32)^d$. Use the probes at that single $x$. This puts at most $2s+20d$ positions in a [common set](Literals.lean) chosen independently of the challenge. On the other positions, for each challenge the computed gates are identical throughout agreement. Only direct outputs can distinguish positions, contributing at most $3/m$. Each position in the common set contributes at most $p/m$. Now use $dp\le12$.

There is a modeling lesson here. Complementing one input and the output turns implication into AND. Gate costs, access to the two polarities of a wire and the choice of which value is checked matter in this model. The result alone gives no separation for real hardware.

### What if we check fewer products?

Keep the independent ANDs, private task and cap of $2m$ NANDs. The prover fixes its entire report before sampling. Let $p$ be the probability that a particular position is **omitted**, the same for every position. [The best joint success probability satisfies](../Examples/Transfer/ProductCoverage.lean)

$$\frac34p\ \le\ \sup \Pr[\text{pass and solve}]\ \le\ p+\frac{243}{m}.$$

* [One fixed circuit](../Examples/Transfer/HiddenProduct.lean) computes $a_i=\neg(r_i\land s_i)$, reports $b_i=\neg(a_i\land u_i)$ and privately returns $(a_i,b_i)$. The two bits are complements everywhere except possibly at $x$. With probability $3/4$, $a_x=1$. This solves the task and makes $x$ the only incorrect product. Checking even the entire first layer would leave this strategy unchanged.
* Conversely, a completely correct report contributes at most $243/m$ by the full check. Otherwise pick one incorrect position before sampling. Acceptance requires omitting it. This upper bound allows the choice of private output wires to depend on the sample.

For $k$ uniform checks, $p=(1-1/m)^k$ with replacement and $p=1-k/m$ without replacement. Even a checker that chooses positions using the challenge and correct answers has joint success at least $3/4-k/m$ against this strategy if fixing those $k$ answers guarantees acceptance. This includes adaptive queries along the honest path. A check of an aggregate over the whole report requires its own analysis.

### Which value should we sample?

Now check the **negated products** directly. Give the prover the corresponding honest budget of $m$ NANDs plus $s$ extra. Keep the same task, operands, fixed output wires, and $k$ uniform samples with replacement. Set $t=\lceil m/k\rceil$. When $1\le k\le m$ and $2(t+s)\le m$,

$$\frac{s+t}{m}\ \le\ \sup \Pr[\text{pass and solve}]\ \le\ \min\left(1,\frac{2s+355+512t}{m}\right).$$

* **[Lower bound](../Examples/Transfer/Skip.lean).** Output one at $t$ positions, saving $t$ gates. A random check catches an error with probability $t/(4m)$. Since $kt\le2m$, at least half the runs pass. The $s+t$ available gates distinguish $2(s+t)$ task positions.
* **[Upper bound](../Examples/Transfer/SampledNand.lean).** Suppose the conditional probability of passing at one task input exceeds $2/2^a$ for $1\le a\le k$. Then [more than $2^{-a}$ of the reports have at most $2ta$ errors](Rates.lean). At least $m-88a-128ta$ gates must have **two inputs varying with the challenges**. They cannot read a task bit directly. Thus across *all* draws at most $2s+(176+256t)a$ task positions can feed a gate. Multiply that count by the maximum conditional pass probability as in [the full check](#what-extra-gates-buy). The proof permits the private readout to depend on the sample.

For instance, with $m=2^{30}$, $k=2^{20}$ and no slack, the positive products admit joint success above $74\%$. For negated products the upper bound is below $0.05\%$. Both conclusions are about the same private task. The comparison **changes the budget** from two gates per output to one. The second gate in the positive implementation is exactly where the hidden input entered.

**[What generalizes](SmallFunctions.lean).** Let each output depend on at most $b$ operands, each operand appear in at most $D_{\max}$ outputs and each direct input depend on at most one operand. Each coordinate of $f$ must depend on at least two operands and no two may be equal or complementary. For fair independent operands, suppose the probability of at most $e$ errors exceeds

$$\left(\frac{(2^{2b}-1)r}{2^{2b}(r-1)}\right)^{d+1},\qquad r>2^{2b}.$$

Then at least $m-2bdD_{\max}-2re$ NANDs need two varying parents. The proof tests one output against a raw bit or two outputs against each other, with at most $2b$ operands per test. Bounded independence to depth $2b(d+1)$ suffices. For the negated products, take $b=2$, $D_{\max}=1$, $r=32$ and $d+1=22a$. A bound of one gate per function is useful here because it matches the honest cost.

## Two computations on the same inputs

Is there still a separation if the private task uses exactly the inputs of the checked computation? [Yes, in a model with two incoming bits per block](../Examples/Transfer/SameInputs.lean).

Take $t$ groups of six independent uniform bits. Within each group, match three left bits to three right bits.

- **Declared work.** Compute XOR on each matched pair and check all four NAND values of each XOR. This takes $12t$ gates and $6t$ incoming bits with one block per pair.
- **Private task.** Return all $9t$ pairwise NANDs between the two sides, including the $3t$ already computed. This takes $9t$ gates on its own.

**Transfer.** For a fixed prover with at most $12t+s$ gates, suppose the checked wires agree on a family of probability greater than $2^{-64}$. [Local tests](../Examples/Transfer/XorBlocks.lean) force at least $12t-11248$ distinct computed sources. Removing them and supplying the declared values recovers the actual trace throughout that family with at most $12t+s+11248$ gates and $6t+2(s+11248)$ incoming bits. The local limits are four gates and two incoming bits.

**Private task bound.** The task needs exactly $18t$ incoming bits for perfect success in this model. This is three times the input length. A block per NAND achieves the bound. The lower bound allows unlimited gates, sharing, and even wires running both ways between two blocks.

1. Each pair of distinct requested NANDs can realize all four output patterns. Neither polarity of an individual NAND is already a primary input.
2. [Find the first gate](Imports.lean) carrying each requested bit or its negation. Its block needs both imports before this gate. With just one, a nonconstant Boolean output would already be present in that import up to negation.
3. [No block can be first for two such bits](TwoBits.lean). Recovering both from two incoming bits would require a permutation of the four possible input patterns. Every permutation of two bits preserves at least one coordinate up to reordering and negation. That would put one of the requested bits on an earlier wire.
4. For success above $2^{-64}$, [the same test](../Examples/Transfer/PairTask.lean) applies to all but at most 8,436 pairs. This gives a lower bound of $18t-16872$ incoming bits.

At $t=65536$ and $s=373531$, the prover has 1,159,963 gates. Reproduction uses at most 1,162,774 incoming bits. Private success above the threshold requires at least 1,162,776. With [one ideal 128-bit vector query](../Examples/Transfer/Correspondence.lean), joint success is at most $2^{-64}+2^{-128}$.

Here the workload itself supplies the input variation. No salt is needed under that hypothesis. The prover must use the same wiring across those inputs for each fixed query answer.

### How much does block size matter?

[`width_matters`](../Examples/Transfer/GroupSizes.lean) changes just the local input limit from two bits to three. At the very same total budget, private success can now be **one**. A single block can reuse a row bit to compute two entries from three incoming bits.

| Incoming limit per block | Gate limit per block | Achievable total incoming bits |
| ---: | ---: | ---: |
| 2 | 4 | $18t$ (optimal) |
| 3 | 4 | $14t$ |
| 4 | 4 | $11t$ |
| 5 | 6 | $9t$ |
| 6 | 9 | $6t$ |

Each construction uses $9t$ gates. The rows after the first give upper bounds only. This sensitivity matters when using a task bound. It does not change the actual prover or the direct joint gate bound below.

## What if we supply all the checked values?

The six-bit example starts by recovering actual wires from $(\mathrm{inputs},f)$ with a residual budget $G_{\mathrm{rem}}$. At this point we can [bound joint success directly](Bound.lean). It suffices that no circuit with $G_{\mathrm{rem}}$ gates can often solve the private task given $(\mathrm{inputs},f)$.

- **Reusable argument.** If $(\mathrm{inputs},f)$ is reproducible everywhere at cost $(c,K)$, a task bound at $(c+G_{\mathrm{rem}},K+2G_{\mathrm{rem}})$ implies the required conditional hardness. This is `DistributionalComm.conditional`. The same task bound works for many different choices of $f$.
- **Specific argument.** In the six-bit groups, every supplied wire depends on at most a single matched pair. [Every other pair](../Examples/Transfer/ConditionalPairs.lean) has an endpoint missing from that wire. Varying this endpoint can change the requested product while leaving the supplied wire unchanged. For success above $2^{-64}$, all but at most 8,436 of these $6t$ additional products need distinct new gates.

[Lean checks the same experiment both ways](../Examples/Transfer/SharedGates.lean). With room for the declared work, **both arguments give the same threshold**. Joint success is at most $2^{-64}+2^{-128}$ whenever $G+11248+8436<18t$. A circuit with $18t$ gates computes both vectors exactly. Summing their separate costs would give $21t$ because it would count the $3t$ shared NANDs twice. These counts exclude the ideal query. The upper bound constructs the two vectors alone.

### Sampling the XORs

Can we check a small fraction of this computation without relying on the ideal digest? [`fixed_samples`](../Examples/Transfer/SampledXor.lean) proves the following result for any positive integer $a$.

- Take $t\ge 1024a$ groups with uniform inputs and a fixed circuit with at most $14t$ NANDs. Fix the report before sampling.
- Sample $1536a$ of the $3t$ XORs uniformly with replacement. Check the four bits of each one. The private readout may depend on the sample.
- Joint success is at most $2^{1-a}$. At $a=64$ and $t=2^{20}$ this checks 98,304 positions among 3,145,728 and bounds joint success by $2^{-63}$. The sample count stays fixed as $t$ grows.

**Derivation.** Let $e=\lfloor t/512\rfloor$, $\ell=3t-e$ and $k=\lfloor 3\ell/4\rfloor$. Above $e$ errors the probability of passing is at most $2^{-a}$. Otherwise at least $\ell$ positions are correct. [The subset multiplier](Survivors.lean) is at most $4^e$. For each fixed $k$-subset use the communication proof at exponent $a+2e$. Replace the unobserved XORs by arbitrary residual gates. The extra allowance is $4(3t-k)$ gates. The resulting per-subset bound is $2^{-a-2e}$. After multiplication the contribution is at most $2^{-a}$.

**Dynamic Core programs.** [`sampled_dataflow`](../Examples/Transfer/SampledXor.lean) allows up to $d$ binary decisions. The same sample count and success bound hold for $t\ge 1024(a+d)$ and at most $14t-3$ computed NANDs per run. The program must terminate on every input. Each sample can select a program and a layout of the input bits, provided the report is the same for every sample.

- Each inspection has at most $2^d$ possible wirings. The stronger requirement on $t$ yields a per-wiring bound of $2^{-a-2e-d}$ for each subset.
- Core supplies literal 0 and 1. The XOR lower bound starts with data bits alone. Three NANDs recover both literals from any bit $x$ by computing $\neg x$, then $\neg(x\land\neg x)=1$, then $0$. These gates belong to the comparison circuit.

At $a=64$ and $t=2^{20}$ the same $2^{-63}$ bound permits up to 960 binary decisions and 14,680,061 computed NANDs per run. Both theorems assume direct checks against a fixed report. Establishing that a real commitment binds the report before sampling is a separate obligation.

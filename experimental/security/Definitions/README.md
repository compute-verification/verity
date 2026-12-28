# Verity security definitions

Use the [shared notation](../README.md#computational-model). Write $b=\langle P(z),V(r)\rangle$ for the verdict. The analysis uses the actual computation $C$ from that same run. [Goals](Goals.lean) classifies $C$ using four sets fixed before interaction. Within the feasible set $\mathcal H$, the enforced set $\mathcal E$ must contain every permitted computation in $\mathcal C_+(w)$ and exclude every prohibited computation in $\mathcal C_-$. Membership in $\mathcal E$ must be efficiently decidable given the full computation.

* **Soundness** bounds the joint event $b=1$ and $C\notin\mathcal E$ for every feasible prover and input. [Exclusion](../Proofs/Composition.lean) transfers that bound to prohibited computation.
* **Completeness and usefulness** require one feasible implementation per workload. On each supported input, the same run must yield a positive verdict and a permitted computation except for the stated error.
* **Privacy** requires one efficient simulator per efficient, possibly malicious auditor. It must reproduce the auditor's view across all supported workloads and inputs without being told which one ran. The verdict and any observable failure are part of the view. Prohibited workloads have no privacy guarantee.

[Composition](Composition.lean) uses a single declaration message $d$. For a check $i$, the claim $R_i(C,d)$ relates that message to the actual computation. [SufficientFor](Composition.lean) expresses the obligation for each allowed message. Together these obligations require

$$
\forall C\in\mathcal H,\ \forall d,\qquad
\mathrm{policy}(d)=1\ \land\ \bigwedge_i R_i(C,d)\ \Longrightarrow\ C\in\mathcal E.
$$

In Lean, `one i r C d` means that child $i$ returned one in run $r$ with computation $C$ and message $d$. The [period proof](../Proofs/Period.lean) reads $d$ from the transcript. When checks rely on the same private values, their [openings must agree](../Proofs/Protocols/Commitment.lean). The [period theorem](../README.md#composition) explains which errors to count. [Finite](Finite.lean) counts every run, including aborts.

## What ran?

[Computation](Computation.lean) records the unrolled circuit, the bit at each input gate and the ordered references tested by conditionals. Inputs include bits delivered during the interaction. Output references identify the bits sent, in order. Two input gates carrying the same bit remain distinct. Claims about where a bit came from require the corresponding program history or protocol evidence. Given the gate semantics, [trace_eq](../Proofs/Program.lean) characterizes $\tau_C$ as the unique assignment that agrees on the inputs and satisfies every gate equation.

[Period](../Properties/Period.lean) obtains $C$ by replaying $P$ on its inputs, coins and local deliveries. A positive verdict without a matching replay consumes soundness error. [The full claim](../Proofs/Period.lean) also requires that the experiment reproduce every realizable outcome.

For the declared circuit $\hat C$, the [SPOT argument](../README.md#3-spot) uses a partial assignment $\hat\tau$ of values fixed at a given stage. The verifier may see only commitments to these values.

[Coverage](Protocols/SPOT.lean) bounds the probability that sampling succeeds and checks no incorrect child by $\epsilon$ whenever the set of incorrect stage-one blocks is harmful. This includes every possible choice of incorrect children made before the second challenge. The consumer defines harm. In [compute accounting](../Properties/Compute.lean), too few positions retain all their prerequisites. [Selected](Protocols/SPOT.lean) requires a successful selection and the stated property at every selected index. A [private declaration](../README.md#private-sampling-designs) must connect these two claims to the same design.

## Local complexity of one trace

Fix a [NAND program](../../verity/circuits/ProgramCode.lean) $F$ before choosing $C$. It may include a baseline model. For a bit string $y$, define

$$
K_F^c(y)=\min\{ |x| : F(x)=y,\ \mathrm{cost}(F,x)\le c\}.
$$

A block $S$ selects positions in $\tau$. Write $K_F^c(\tau|_S)$ for the cost in input bits of producing both those positions and their values. A cover $S_1,\ldots,S_m$ includes every position at least once. Set $b_i=K_F^c(\tau|_{S_i})$.

1. **Cumulative local complexity.** $\Sigma K_F^c(\tau)=\min_{\mathrm{covers}}\sum_i b_i$. There is no cap on an individual input.
2. **Block count.** $N_F^{c,k}(\tau)$ minimizes $m$ over covers with every $b_i\le k$.

The [CPU example](../../../calibration/learning/README.md#local-complexity-of-one-trace) reports $\Sigma K$ as `total_bits` and $N$ as `blocks`. A cover minimizing one quantity can fail to minimize the other.

[Lean](LocalComplexity.lean) uses `K_le`, `sumK_le` and `N_le` for finite upper bounds. The minima use `none` for infinity. [N_le_iff](../Proofs/LocalComplexity.lean) gives the block formulation. A cover by at most $n$ blocks under cap $k$ implies $\Sigma K_F^c(\tau)\le nk$ and $|\tau|\le nc$. The converse can fail. [Two further lemmas](../Proofs/LocalComplexity.lean) let us combine bounds on subsets of the same trace and solve for the least feasible input cap. [One two-bit trace](../Proofs/Examples/LocalComplexity.lean) has $\Sigma K=3$ and $N=2$ at $c=8$ and $k=2$, yet no cover at $k=1$.

**What counts?** For each block, $F$ starts with the same two constants and consumes exactly its own $x$. It receives no position, block index or previous result. Repeated inputs count each time. The output for one block lists maximal consecutive spans in increasing order. Each span gives the absolute zero-based starting position, length and literal values. The integers use [self-delimiting binary](../../verity/circuits/ProgramCode.lean). There is no end-of-input test. Excess or missing input makes the run undefined.

**Work.** Charge one unit per executed NAND, reached conditional and emitted bit. The trace contains input gates and computed gates. A test or output references an existing gate. [Lean proves](../Proofs/LocalComplexity.lean) that evaluating the recorded circuit recovers the trace and outputs, and that its computed gate count plus the number of tests and outputs gives exactly this work. The [binary description](../../verity/circuits/ProgramCode.lean) fixes wiring and control flow. Its length is separate from the varying input length $|x|$. [K_le_iff_U](../Proofs/LocalComplexity.lean) proves that a bound on $K$ is equivalent to running those program bits through $U$ and measuring work and outputs on the resulting computation.

## Input complexity of a task

Fix a bit program $F$, a work limit $c$ per copy, a finite experiment and an input rule $x$. On draw $w$, the task $Q(w,y)$ judges the answer $y$. The program sees only $x(w)$ and its own fixed advice. Repeated draws carry their full weight.

1. Choose one advice string $z$ before sampling. The first copy receives the length of $z$, then $z$ and $x(w)$.
2. Each copy emits its contribution to $y$, followed by payloads for successive future copies. Each field starts with its [encoded length](../../verity/circuits/ProgramCode.lean). The first payload goes to the next copy, the second to the copy after that, and so on. An empty payload reserves a position for a later sender. If the inbox is still empty when its turn arrives, the run cannot succeed. The same deterministic program already consumed a nonempty first input. Each recipient reads the concatenated payloads in sender order. Concatenate the answer fields in that same order.
3. Stop when no deliveries remain. Every copy must halt, consume its entire input and spend at most $c$ on NANDs, tests and emitted bits, including lengths. A failure earns no success.

[IC_le](InputComplexity.lean) asks whether some fixed $z$ solves $Q$ on at least $t$ draws using at most $K$ total input bits **on each of those draws**. Count the first input and every delivered payload, including repeated deliveries. The [execution is deterministic](../Proofs/InputComplexity.lean) given $F,c,z,x(w)$. No external choice of wiring or stopping time is available.

[Search](../Proofs/InputComplexity/Search.lean) computes this minimum through a specified budget. [The CPU example](../../../calibration/learning/README.md#input-complexity-of-a-task) uses `minimumThrough`. An unsuccessful bounded search leaves larger budgets open. The bound is exact even if a program could keep sending forever. Every successful copy consumes at least one bit, so $K$ total input bits suffice to limit the run to $K$ copies.

This model supplies $x(w)$ all at once. Applying it to an interactive protocol requires justifying the input rule, including when challenges become available. The [transfer theorem](../README.md#from-forced-work-to-an-input-bound) uses a fixed choice of which results the two tasks inspect.

## Recovery across a family of runs

Fix a family of runs $\Omega$ and the available inputs $X$. In Lean, `E` often names the predicate selecting those runs. The enforced set $\mathcal E$ is a separate choice. [Complexity](Complexity.lean) asks what it takes to recover the entire tuple $Y$.

| Statement | Meaning |
|---|---|
| $X\xrightarrow{c,k}Y$ | One fixed circuit with at most $c$ computed gates recovers $Y$ using $X$ and $k$ extra bits per run. |
| $X\xrightarrow{\infty,0}Y$ | [Equal $X$](Causality.lean) implies equal $Y$ across the family. Recovery is unrestricted, even for histories without a bit encoding. |
| $X\not\xrightarrow{c,k}Y$ | No such circuit works on the whole family. |

**Subtraction.** [Supplying required results](../Proofs/Complexity/Subtract.lean) can save gates, incoming bits or a combination of both. The [receiver example](../README.md#what-else-can-a-prover-do-while-answering-the-verifier) illustrates when that limits the number of private results.

**Composition.** Fix the same gate basis and family $\Omega$ throughout. [Complexity.compose](../Proofs/Complexity.lean) proves

$$
X\xrightarrow{c,k}Y \quad\land\quad Y\xrightarrow{d,b}Z
\quad\Longrightarrow\quad X\xrightarrow{c+d,k+b}Z.
$$

Wire the outputs of the first circuit into the second and concatenate their extra bits. Reading one intermediate bit ten times still uses one producer. These sums are upper bounds. A joint circuit may do better.

In Lean, `X ⟶[eval, Ω, c, k] Y` specifies the gate basis, comparison family, gate budget and extra bits, in that order. The decoder can use exactly the wires in $X$. Write `withConstants X` when both Boolean constants are free. The extra bits may be arbitrary functions of the run. Only the decoder has a gate budget. The wiring, output selection and decoder must stay fixed across $\Omega$.

Write `X ⟶[eval, Ω, c] Y` for direct wiring with zero extra bits. The equivalence with the explicit zero budget is `no_message`. Write `X ↛[eval, Ω, c, k] Y` for the negation.

Restricting $\Omega$ preserves a decoder. With free constants, [a singleton](../Proofs/Complexity.lean) always admits a zero-gate decoder with no extra input. The decoder can wire each output to a constant. In $K_F^c(y)$ the program is fixed before choosing $y$, so that shortcut is unavailable in general.

The unrestricted arrow `X ⟶[∞,0] Y` compares all runs in its domain and requires no encoding. Use the subtype of runs in $\Omega$ to compare the same family. A bounded decoder with zero extra bits implies this arrow. The converse would require assumptions about the available gates and inputs.

For a [worked example](../Proofs/Examples/Tradeoff.lean), suppose the receiver knows two salts $a,b$ and needs $(x,x\oplus a,x\oplus b)$ for all eight choices of the three bits. With XOR available, the arrow holds exactly when $k\ge 1$ and $c+k\ge 3$. Two gates let the receiver generate both salted bits from one incoming bit. Even unlimited gates cannot recover $x$ from the salts. To charge a particular link, also justify the receiver’s starting state, all other inputs and the delivery deadline.

## What each protocol contributes

| Relation | What to inspect |
|---|---|
| [Registration](Protocols/Registration.lean) and [inference policy](Protocols/Policy.lean) | Setup fixes the registered values. The declaration refers to those values. The input limit for each inference block exempts registered primary inputs. |
| [SPOT](Protocols/SPOT.lean) and its child argument | Each sampled block must compute its specified outputs from its specified inputs. The stage-two blocks partition each selected stage-one block and reuse its inputs and outputs. The set of incorrect blocks must be fixed before each challenge. |
| [Correspondence](Correspondence.lean) | Materialization on one run, common sources across inputs and distinct bit functions. |
| [Commitments](Protocols/Commitment.lean) | Binding fixes a value. Charging resources additionally requires locating actual inputs and receipts across runs and justifying a cost. |
| [PoUW](Protocols/PoUW.lean) | Positions and their prerequisite blocks. |
| [PoUS](Protocols/PoUS.lean) | The memory attester checks the response to an address challenge and measures its timing. Inferring prior storage requires a bound on what the prover can fetch before the deadline. |
| [PoUB](Protocols/PoUB.lean) | The starting cache, other inputs and arrivals suffice to compute the required function by the receipt deadline. A lower bound on extra bits or receiver work requires a separate cost argument. |
| [Network accounting](Protocols/Network.lean) | A directed link carries the specified bits at a tick. Extending this to all ingress requires coverage of every incoming route. |

[Hardware](Models/Hardware.lean), [inference](Models/Inference.lean) and [training](Models/Training.lean) illustrate $\mathcal H$, $\mathcal C_+(w)$ and $\mathcal C_-$ respectively. The protocol designer chooses $\mathcal E$. The [enwik8 conjecture](Models/Enwik8.lean) is an empirical hypothesis. The protocol relations apply independently of that choice.

## Check

Run `bash check.sh --definitions` from the directory containing `check.sh` with Lean 4.34.0. The shared sources are [circuit data and evaluation](../../verity/circuits/Description.lean), [bit and message types](../../verity/protocols/Message.lean) and [finite sampling designs](../../verity/protocols/proof/Sampling.lean). This checks that the statements elaborate without loading the runtime, verifier or proofs. It does not prove the stated guarantees.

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

A [computation](../../verity/circuits/Description.lean) pairs a circuit $C$ with a trace $\tau$ assigning one bit to each gate. The circuit lists the wires tested and the wires emitted, in order and with repetitions. A valid trace satisfies each gate equation. [Evaluation](../../verity/circuits/Evaluation.lean) then determines the trace from its inputs. The program history records where delivered inputs came from.

[Period](../Properties/Period.lean) obtains $C$ by replaying $P$ on its inputs, coins and local deliveries. A positive verdict without a matching replay consumes soundness error. [The full claim](../Proofs/Period.lean) also requires that the experiment reproduce every realizable outcome.

For the declared circuit $\hat C$, the [SPOT argument](../README.md#3-spot) uses a partial assignment $\hat\tau$ of values fixed at a given stage. The verifier may see only commitments to these values.

[Coverage](Protocols/SPOT.lean) bounds the probability that sampling succeeds and checks no incorrect child by $\epsilon$ whenever the set of incorrect stage-one blocks satisfies the supplied condition. This includes every possible choice of incorrect children made before the second challenge. [Compute accounting](../Proofs/Accounting/Compute/Sampling.lean) uses the condition that too few positions retain all their prerequisites. [Selected](Protocols/SPOT.lean) requires a successful selection and the stated property at every selected index. A [private declaration](../README.md#private-sampling-designs) must connect these two claims to the same design.

### How evaluating $F(x)$ induces $C$

$U$ specifies the instructions and their costs. $F$ is the [application program](../../verity/circuits/ProgramCode.lean), including any embedded weights. Its binary description has length $|F|$. Write $F(x)$ for the emitted bits. [`F.execute x`](../../verity/circuits/ProgramCode.lean) returns the circuit and trace on success.

1. Start with wires 0 and 1 carrying zero and one. Each read adds one input gate for the next bit of $x$. [These are all the inputs, in order](../Proofs/Unroll.lean).
2. Each executed NAND adds a gate with two earlier sources. A reference reuses a wire. A scan repeats its body with the updated carry.
3. A conditional records the wire it tests and executes the chosen arm. An output records a wire to emit. Neither creates a gate.

[`F.unroll d`](../../verity/circuits/ProgramCode.lean) returns the circuit $C$ along a complete path $d$. Each reached conditional consumes one decision. A scan consumes the decisions of its iterations in order. Missing or trailing decisions cause failure. A path can prescribe inconsistent decisions for the same gate. In that case `Unroll.assign` fails and no trace justifies the path.

[The correspondence theorem](../Proofs/Unroll.lean) characterizes the result of `F.execute x`. A pair $(C,\tau)$ is that result exactly when

1. $\tau$ satisfies every gate equation in $C$.
2. Its input bits in circuit order are zero, one and the bits of $x$.
3. Reading the decision gates from $\tau$ gives a sequence $d$ for which `F.unroll d` returns $C$.

[Work](../Proofs/Program.lean) counts every computation gate and reached test once. The two fixed inputs of this NAND machine are input gates. In the Boolean basis a constant instruction is a computation gate. The complexity bounds below use `History.workWithOutputs`, which adds one per emitted bit, including repeated outputs.

**What determines the wiring?** For two successful runs of the same $F$, [equal decisions imply identical gates, sources, tested wires, output wires, calls and work](../Proofs/Unroll.lean). The values can differ. No complete sequence of decisions is a proper prefix of another. Padding the decisions to $t$ bits therefore preserves their distinctness. [At most $t$ tests allow at most $2^t$ wirings](../Proofs/Accounting/Capacity.lean), regardless of how many wires each choice selects.

For example, [`if b then 1 else 0`](../Proofs/Examples/Scan.lean) tests wire 2 and emits wire 1 or 0. It executes zero NANDs. Each branch emits a constant. Across runs the program outputs $b$. A block’s incoming data wires describe its inputs for the realized wiring. To compare different wirings we also need to account for the choices that distinguish them.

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

[K_le_iff_U](../Proofs/LocalComplexity.lean) proves that a bound on $K$ is equivalent to running the program bits through $U$ and measuring work and outputs on the resulting computation.

## Input complexity of a task

For a declared function $f$, import [`security.Definitions.Declared`](Declared.lean). It defines `Size`, `MinSize`, `SizeLowerBound` and `SourceBound` and imports [`Comm`](Communication.lean) for communication complexity. The [joint cost definitions](Cost.lean) compare attained minima with the same inputs and domain. The [transfer layer](Transfer.lean) adds correspondence, limited reuse with a target function $g$, and [task hardness and joint success](Task.lean). `DistributionalComm` allows an independent seed while preserving the task input and the joint distribution of draws. The [profile equivalence](../Proofs/Transfer/Profile.lean) specializes `Task.Hard` to the following fixed-program experiment.

Fix the following before sampling.

1. A program $F$ shared by every copy. Measure the input bits and work relative to this $F$. Choosing $F$ separately for each answer would allow hardcoding.
2. A finite list of draws, with repetitions for weights. On draw $w$, the rule $x(w)$ supplies a string to each input port. Specify the layout as part of the experiment. Giving the ports a precomputed answer would change the problem. When comparing [two layouts](../README.md#how-do-copies-communicate), specify which permutations the prover can use and what they cost.
3. A task $Q(w,y)$ and a required number $t$ of successes. The answer $y$ may include results kept private by the prover.

**What can vary?** Choose one vector of advice strings before the draw, one string per port. It must work across draws. Extra code must reach copies as input to a program capable of interpreting it. Choices of wiring beyond those fixed in $F$ must be computed or supplied as bits. The execution has no other source of instructions.

1. Number the input ports consecutively. Each starts a copy with the length of its advice, its advice and its external bits. To give a copy its position, supply it in those bits or in a message.
2. Run the least remaining position $i$. The copy reads its accumulated input and emits its contribution to $y$, followed by zero or more pairs $(d,m)$. Append $m$ to the input at position $i+1+d$, creating the destination if necessary. Each offset is relative to the sender. Deliveries to the same position concatenate in emission order.
3. Concatenate the answer contributions in execution order. Finish when no inboxes remain. A failed or unfinished execution earns no success.

The [encoding](InputComplexity.lean) prefixes the answer and each payload with its length. Offsets and lengths use the same [binary code](../../verity/circuits/ProgramCode.lean). The [routing proof](../Proofs/InputComplexity/Delivery.lean) gives the contents of each inbox and the exact cost of each address. The receiving copy sees only the concatenated bits. A protocol that needs the sender, lengths or other metadata must put them in the payload.

**What does it cost?** For copy $i$, let $c_i$ count executed NANDs, reached tests and emitted bits, including offsets and lengths. The queue implements the delivery rule. Its runtime and physical transmission costs are outside this measure. Let $k_i$ count every input bit, including advice frames, external inputs and deliveries. Multiple uses inside one copy add no input. Delivering the same string to two copies charges both.

$$
(c_{\mathrm{loc}}, k_{\mathrm{loc}}, c_{\mathrm{tot}}, k_{\mathrm{tot}})
= (\max_i c_i, \max_i k_i, \sum_i c_i, \sum_i k_i).
$$

The [profile](InputComplexity.lean) contains a budget tuple if **one choice of advice** achieves $Q$ on at least $t$ draws with all four limits satisfied on each of those draws. Bounds apply to the same execution. Taking the best coordinate from each of several strategies can give an unattainable tuple.

[IC_le](InputComplexity.lean) fixes only local work $c$ and total input $K$. This is [exactly](../Proofs/InputComplexity.lean) the profile test at $(c,K,cK,K)$. Every active copy on a successful run reads at least one bit, so there are at most $K$ copies. [Search](../Proofs/InputComplexity/Search.lean) uses this bound to decide membership at any finite tuple. The [CPU example](../../../calibration/learning/README.md#input-complexity-of-a-task) minimizes total input with the other three coordinates fixed.

**Scope.** The input ports are supplied at the start. When [bounding inputs](../README.md#from-forced-work-to-an-input-bound), justify which information is available when. In particular, giving a copy future verifier challenges early can invalidate a forced-work bound.

## Recovery across a family of runs

A draw $w$ specifies one run. The function `inputs` selects the bits available to the circuit on that run. The declared function $f$ specifies the required bits. For each draw in $E$, one fixed circuit must take $\mathrm{inputs}(w)$ to $f(w)$, possibly with extra bits as specified below. The enforced set $\mathcal E$ is a separate choice.

In [Lean’s recovery notation](Complexity.lean), `X` and `Y` stand for the available bits and required bits respectively. Both are functions of the draw. Their roles depend on the [complexity question](../README.md#functions-of-one-draw).

| Question | Available bits `X` | Required bits `Y` |
|---|---|---|
| Compute the declared function $f$ | `inputs` | `f` |
| Compute $f$ and the target function $g$ jointly | `inputs` | `Complexity.joint f g` |
| Compute $g$ given the values of $f$ | `Complexity.joint inputs f` | `g` |

The arrows below express feasibility at a given budget. The [joint cost definitions](../README.md#four-quantities-for-joint-computation) compare minimum gate counts, then introduce a declared circuit and a budget separately. In particular, granting arbitrary extra bits changes the problem. Use zero extra bits for ordinary circuit cost and list any supplied values explicitly.

| Statement | Meaning |
|---|---|
| $\mathrm{inputs}\xrightarrow{c,k}f$ | One fixed circuit with at most $c$ computed gates recovers $f$ using the available inputs and $k$ extra bits per run. |
| $\mathrm{inputs}\xrightarrow{\infty,0}f$ | [Identical inputs](Causality.lean) force identical answers across the family. Recovery is unrestricted, even for histories without a bit encoding. |
| $\mathrm{inputs}\not\xrightarrow{c,k}f$ | No such circuit works on the whole family. |

**Subtraction.** [Supplying required results](../Proofs/Complexity/Subtract.lean) can save gates, incoming bits or a combination of both. The [receiver example](../README.md#what-else-can-a-prover-do-while-answering-the-verifier) illustrates when that limits the number of private results.

**Composition.** Fix the same gate basis and family $E$ throughout. [Complexity.compose](../Proofs/Complexity.lean) proves

$$
\mathrm{inputs}\xrightarrow{c,k}f \quad\land\quad f\xrightarrow{d,b}g
\quad\Longrightarrow\quad \mathrm{inputs}\xrightarrow{c+d,k+b}g.
$$

Wire the outputs of the first circuit into the second and concatenate their extra bits. Reading one intermediate bit ten times still uses one producer. These sums are upper bounds. A joint circuit may do better.

In Lean, `inputs ⟶[eval, E, c, k] f` specifies the gate basis, comparison family, gate budget and extra bits, in that order. The decoder gets the specified input wires and the $k$ extra bits. Write `withConstants inputs` when both Boolean constants are free. The extra bits may be arbitrary functions of the run. Only the decoder has a gate budget. The wiring, output selection and decoder must stay fixed across $E$.

When the extra bits must be chosen earlier, use [Complexity.Prepared](Complexity.lean). The map $h$ specifies exactly what is known then. Given free inputs $X$ and required outputs $f$, [Prepared.iff_function](../Proofs/Complexity/Prepared.lean) gives the equivalent condition

$$
\exists f'\ \text{of circuit size at most }w,\quad
\forall a\;\exists z\in\{0,1\}^b\;\forall u\in E,\quad
h(u)=a \;\Longrightarrow\; f'(z,X(u))=f(u).
$$

Choosing $z$ costs no gates. One string must work for all continuations of the same history. Revealing more information before the choice can only help. Taking $h$ to be the whole run recovers the unrestricted arrow. See [stacked reads](../README.md#stacked-reads) for a case where the timing changes the exact cost.

[Reads.WorkBound](Reads.lean) uses the seed as the history. It bounds the probability that a circuit with $b$ saved bits and fewer than $L$ gates answers correctly for at least $k$ distinct slots. The [public seed example](../README.md#storage-and-work-with-a-public-seed) derives one such bound and combines it with sampling.

For the same public inputs at each challenge, $b$ bits can select at most $2^b$ different response functions ([profiles](../Proofs/Complexity/Prepared.lean)). For exact agreement, a surjective change of variables in the history preserves both budgets when the public inputs and answers are transported along it ([reindex](../Proofs/Complexity/Prepared.lean)). For example, once the seeds are known, a seed-dependent bijection can replace unrestricted plaintexts by encodings. Stacked encodings need not range over all bit strings at a fixed seed.

Write `inputs ⟶[eval, E, c] f` when no extra bits are supplied. The equivalence with the explicit zero budget is `no_message`. Write `inputs ↛[eval, E, c, k] f` for the negation.

Restricting $E$ preserves a decoder. With free constants, [a singleton](../Proofs/Complexity.lean) always admits a zero-gate decoder with no extra input. The decoder can wire each output to a constant. In $K_F^c(y)$ the program is fixed before choosing $y$, so that shortcut is unavailable in general.

The unrestricted arrow `inputs ⟶[∞,0] f` compares all runs in its domain and requires no encoding. Use the subtype of runs in $E$ to compare the same family. A bounded decoder with zero extra bits implies this arrow. The converse would require assumptions about the available gates and inputs.

For a [worked example](../Proofs/Examples/Tradeoff.lean), suppose the receiver knows two salts $a,b$ and needs $(x,x\oplus a,x\oplus b)$ for all eight choices of the three bits. With XOR available, the arrow holds exactly when $k\ge 1$ and $c+k\ge 3$. Two gates let the receiver generate both salted bits from one incoming bit. Even unlimited gates cannot recover $x$ from the salts. To charge a particular link, also justify the receiver’s starting state, all other inputs and the delivery deadline.

## What each protocol contributes

| Relation | What to inspect |
|---|---|
| [Registration](Protocols/Registration.lean) and [inference policy](Protocols/Policy.lean) | Setup fixes the registered values. The declaration refers to those values. The input limit for each inference block exempts registered primary inputs. |
| [SPOT](Protocols/SPOT.lean) and its child argument | Each sampled block must compute its specified outputs from its specified inputs. The stage-two blocks partition each selected stage-one block and reuse its inputs and outputs. The set of incorrect blocks must be fixed before each challenge. |
| [Correspondence](Correspondence.lean) | Materialization on one run, common sources across inputs and distinct bit functions. |
| [Commitments](Protocols/Commitment.lean) | Binding fixes a value. Charging resources additionally requires locating actual inputs and receipts across runs and justifying a cost. |
| [Compute accounting](Protocols/Compute.lean) | Positions whose prerequisites hold throughout a family of runs. |
| [PoUS](Protocols/PoUS.lean) | The memory attester checks the response to an address challenge and measures its timing. Inferring prior storage requires a bound on what the prover can fetch before the deadline. |
| [PoUB](Protocols/PoUB.lean) | The starting cache, other inputs and arrivals suffice to compute the required function by the receipt deadline. A lower bound on extra bits or receiver work requires a separate cost argument. |
| [Network accounting](Protocols/Network.lean) | A directed link carries the specified bits at a tick. Extending this to all ingress requires coverage of every incoming route. |

[Hardware](Models/Hardware.lean), [inference](Models/Inference.lean) and [training](Models/Training.lean) illustrate $\mathcal H$, $\mathcal C_+(w)$ and $\mathcal C_-$ respectively. The protocol designer chooses $\mathcal E$. The [enwik8 conjecture](Models/Enwik8.lean) is an empirical hypothesis. The protocol relations apply independently of that choice.

## Check

Run `bash check.sh --definitions` from the directory containing `check.sh` with Lean 4.34.0. The shared sources are [circuit data and evaluation](../../verity/circuits/Description.lean), [bit and message types](../../verity/protocols/Message.lean) and [finite sampling designs](../../verity/protocols/proof/Sampling.lean). This checks that the statements elaborate without loading the runtime, verifier or proofs. It does not prove the stated guarantees.

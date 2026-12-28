# Verity security definitions

[Goals](Goals.lean) fixes four sets of actual computations before interaction. Within the feasible set $\mathcal H$, the enforced set $\mathcal E$ must contain every permitted computation in $\mathcal C_+(w)$ and exclude every prohibited computation in $\mathcal C_-$. Membership in $\mathcal E$ must be efficiently decidable given the full computation.

* **Soundness** bounds the joint event $\langle P,V\rangle=1$ and $C_P\notin\mathcal E$ for every feasible prover and input. [Exclusion](../Proofs/Composition.lean) transfers that bound to prohibited computation.
* **Completeness and usefulness** require one feasible implementation per workload. On each supported input, the same run must yield a positive verdict and a permitted computation except for the stated error.
* **Privacy** requires one efficient simulator per efficient, possibly malicious auditor. It receives only the public inputs and reproduces the auditor's full view across the same implementations and supported inputs. The verdict and any observable failure are part of the view. Prohibited workloads have no privacy guarantee.

[Composition](Composition.lean) uses a single declaration message $d$. For a check $i$, the claim $R_i(C_P,d)$ relates that message to the actual computation. [SufficientFor](Composition.lean) expresses the obligation for each allowed message. Together these obligations require

$$
\forall C_P\in\mathcal H,\ \forall d,\qquad
\mathrm{policy}(d)=1\ \land\ \bigwedge_i R_i(C_P,d)\ \Longrightarrow\ C_P\in\mathcal E.
$$

In Lean, `one i w c d` means that child $i$ returned one in run $w$ with actual computation $c$ and message $d$. The [period proof](../Proofs/Period.lean) reads $d$ from the transcript. When checks rely on the same private values, their [openings must agree](../Proofs/Protocols/Commitment.lean). The [period theorem](../README.md#composition) explains which errors to count. [Finite](Finite.lean) counts every run, including aborts.

## What ran?

[Computation](Computation.lean) takes a prover program, its initial inputs and a sequence of deliveries and send opportunities. The program can branch on earlier values. Each executed operation adds a gate. At a period boundary, the program can be waiting for its next send or delivery. Unrolling through that boundary yields the actual circuit $C_P(x,\rho)$ and its evaluated trace $\tau$. Here $x$ collects the inputs and $\rho$ the random choices for the run. We write $C_P$ when these are understood and $C$ for a generic circuit. A send opportunity supplies no answer.

For the declared circuit $\hat C$, the [SPOT argument](../README.md#3-spot) uses a partial assignment $\hat\tau$ of values fixed at a given stage. The verifier may see only commitments to these values.

[Coverage](Protocols/SPOT.lean) bounds the probability that sampling succeeds and checks no incorrect child by $\epsilon$ whenever the set of incorrect stage-one blocks is harmful. This includes every possible choice of incorrect children made before the second challenge. The consumer defines harm. In [compute accounting](../Properties/Compute.lean), too few positions retain all their prerequisites. [Selected](Protocols/SPOT.lean) requires a successful selection and the stated property at every selected index. A [private declaration](../README.md#private-sampling-designs) must connect these two claims to the same design.

## Local complexity of one trace

Fix a [Boolean program](Boolean.lean) $F$ before choosing the computation to study. Each call starts with the same two constants and consumes exactly its own input $x$. The program can read one bit at a time. A missing bit, an unused suffix or a request for another input source makes the call undefined. With no end-of-input test, no accepted input is a proper prefix of another.

1. **Trace.** `History.trace` lists all gate values in execution order, including inputs. In a closed Boolean run, decisions and emitted bits each add a copy gate. Each NAND, explicit one-bit selection and copy costs one unit. Inputs and fixed wiring cost zero. [Lean proves](../Proofs/Boolean.lean) that evaluating the resulting circuit gives precisely the trace and output, and that work equals its computed gate count.
2. **Cover.** Each call emits a list of maximal runs of consecutive values. Encode each run as its starting gate, bit count and literal bits. Both integers use [self-delimiting binary](LocalComplexity.lean). Positions are absolute and zero-based. Every position in the target must appear with the correct value. Calls may overlap. Count all input bits each time they are supplied.
3. **Minima.** With at most $c$ units of work per call, [`K`](LocalComplexity.lean) minimizes input length for a specified output string. `B` minimizes total input over covers of the trace. `N` minimizes the number of calls subject to a per-call input cap $k$. Use `K_le`, `B_le` and `N_le` to state finite bounds. The numerical minima use `none` for infinity. These are mathematical definitions. Running a proposed cover gives upper bounds.

[The bounds](../Proofs/LocalComplexity.lean) give $B \le nk$ and $|\tau| \le nc$ for any feasible $n$ calls. `combine` adds call counts for two targets in the same trace. `cap_iff` relates a bound on $N$ to the minimum feasible $k$ at fixed $n$. [A two-bit example](../Proofs/Examples/LocalComplexity.lean) has $B=3$ and still cannot be covered by any number of one-bit calls.

**Scope.** This model uses finite branches and explicit selections. It leaves automatic charging of changed wires at control-flow joins open. The interactive prover records sends as references to existing gates. Applying the closed program's charging rule to that execution requires a separate argument.

## Recovery across a family of runs

Fix a family of runs and the available inputs $X$. [Complexity](Complexity.lean) asks what it takes to recover the entire tuple $Y$.

| Statement | Meaning |
|---|---|
| $X\xrightarrow{c,k}Y$ | One fixed circuit with at most $c$ computed gates recovers $Y$ using $X$ and $k$ extra bits per run. |
| $X\xrightarrow{\infty,0}Y$ | [Equal $X$](Causality.lean) implies equal $Y$ across the family. Recovery is unrestricted, even for histories without a bit encoding. |
| $X\not\xrightarrow{c,k}Y$ | No such circuit works on the whole family. |

**Composition.** Fix the same gate basis and family $\Omega$ throughout. [Complexity.compose](../Proofs/Complexity.lean) proves

$$
X\xrightarrow{c,k}Y \quad\land\quad Y\xrightarrow{d,b}Z
\quad\Longrightarrow\quad X\xrightarrow{c+d,k+b}Z.
$$

Wire the outputs of the first circuit into the second and concatenate their extra bits. Reading one intermediate bit ten times still uses one producer. These sums are upper bounds. A joint circuit may do better.

In Lean, `X ⟶[eval, Ω, c, k] Y` specifies the gate basis, comparison family, gate budget and extra bits, in that order. The decoder can use exactly the wires in $X$. Write `withConstants X` when both Boolean constants are free. The extra bits may be arbitrary functions of the run. Only the decoder has a gate budget. The wiring, output selection and decoder must stay fixed across $\Omega$.

Write `X ⟶[eval, Ω, c] Y` for direct wiring with zero extra bits. The equivalence with the explicit zero budget is `no_message`. Write `X ↛[eval, Ω, c, k] Y` for the negation.

Use $K_c(Y\mid X)$ only when a numerical minimum is needed. [Lean proves](../Proofs/Complexity.lean) that $K_c(Y\mid X)\le k$ exactly when the bounded arrow holds for finite tuples. Restricting $\Omega$ preserves a decoder. **A singleton with free constants always has zero cost** because each output can select one of two constants. Specify $\Omega$ before looking at the verdict.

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

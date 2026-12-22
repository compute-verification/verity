# Verity security definitions

Start with [Goals](Goals.lean). Fix the feasible set $\mathcal H$, the permitted set $\mathcal C_+$ for each workload and the prohibited set $\mathcal C_-$ before the interaction. They need not exhaust the space of computations.

* **Soundness** bounds the event that $\langle P,V\rangle=1$ and the actual computation is prohibited, for every feasible prover.
* **Usefulness** requires a single implementation per workload that, on each valid input, both obtains a positive verdict and performs a permitted computation except for the stated error.
* **Privacy** requires that for each auditor, one efficient simulator reproduce its view across all valid requests using only the authorized disclosure. The experiment specifies the distribution and comparison.

[Composition](Composition.lean) uses a single declaration message $d$. For a proof or accounting check $i$, the claim $R_i(C,d)$ relates that message to the actual computation $C$. The enforced set is

$$\mathcal E=\{C\mid \exists d,\ \mathrm{policy}(d)=1\ \land\ \forall i,\ R_i(C,d)\}.$$

In Lean, `one i w c d` means that child $i$ returned one in run $w$ with actual computation $c$ and message $d$. The [period proof](../Proofs/Period.lean) reads $d$ from the transcript. When checks rely on the same private values, their [openings must agree](../Proofs/Protocols/Commitment.lean).

[SufficientFor](Composition.lean) asks whether all feasible computations satisfying the claims for $d$ lie in the verifier's target. Taking the complement of $\mathcal C_-$ as the target gives exclusion if the condition holds for every allowed $d$. The [period theorem](../README.md#composition) explains which errors to count. [Finite](Finite.lean) counts every run, including aborts.

## What ran?

[Computation](Computation.lean) takes a prover program, its initial inputs and a sequence of deliveries and send opportunities. The program can branch on earlier values. Each executed operation adds a gate. At a period boundary, the program can be waiting for its next send or delivery. Unrolling through that boundary yields the actual circuit $C_P(x,\rho)$ and its evaluated trace $\tau$. Here $x$ collects the inputs and $\rho$ the random choices for the run. We write $C_P$ when these are understood and $C$ for a generic circuit. A send opportunity supplies no answer.

For the declared circuit $\hat C$, the [SPOT argument](../README.md#3-spot) uses a partial assignment $\hat\tau$ of values fixed at a given stage. The verifier may see only commitments to these values.

[Coverage](Protocols/SPOT.lean) asks whether a sampling design detects every harmful set of incorrect stage-one blocks with probability at least $1-\epsilon$. The consumer defines harm. In [compute accounting](../Properties/Compute.lean), too few positions retain all their prerequisites. [Selected](Protocols/SPOT.lean) requires local correctness at the indices chosen by that design on the actual challenge pair. A [private declaration](../README.md#private-sampling-designs) must connect these two claims to the same design.

## One notation for recovery

Fix a family of runs and the available inputs $X$. [Complexity](Complexity.lean) asks what it takes to recover the entire tuple $Y$.

| Statement | Meaning |
|---|---|
| $X\xrightarrow{c,k}Y$ | One fixed circuit with at most $c$ computed gates recovers $Y$ using $X$ and $k$ extra bits per run. |
| $X\xrightarrow{\infty,0}Y$ | [Equal $X$](Causality.lean) implies equal $Y$ across the family. Recovery is unrestricted, even for histories without a bit encoding. |
| $X\not\xrightarrow{c,k}Y$ | No such circuit works on the whole family. |

**Composition.** Fix the same gate basis and family $E$ throughout. [Complexity.compose](../Proofs/Complexity.lean) proves

$$
X\xrightarrow{c,k}Y \quad\land\quad Y\xrightarrow{d,b}Z
\quad\Longrightarrow\quad X\xrightarrow{c+d,k+b}Z.
$$

Wire the outputs of the first circuit into the second and concatenate their extra bits. Reading one intermediate bit ten times still uses one producer. These sums are upper bounds. A joint circuit may do better.

In Lean, `X ⟶[eval, E, c, k] Y` specifies the gate basis, comparison family, gate budget and extra bits, in that order. The decoder can use exactly the wires in $X$. Write `withConstants X` when both Boolean constants are free. The extra bits may be arbitrary functions of the run. Only the decoder has a gate budget. The wiring, output selection and decoder must stay fixed across $E$.

Write `X ⟶[eval, E, c] Y` for direct wiring with zero extra bits. The equivalence with the explicit zero budget is `no_message`. Write `X ↛[eval, E, c, k] Y` for the negation.

Use $K_c(Y\mid X)$ only when a numerical minimum is needed. [Lean proves](../Proofs/Complexity.lean) that $K_c(Y\mid X)\le k$ exactly when the bounded arrow holds for finite tuples. Restricting $E$ preserves a decoder. **A singleton with free constants always has zero cost** because each output can select one of two constants. Specify $E$ before looking at the verdict.

The unrestricted arrow `X ⟶[∞,0] Y` compares all runs in its domain and requires no encoding. Use the subtype of runs in $E$ to compare the same family. A bounded decoder with zero extra bits implies this arrow. The converse would require assumptions about the available gates and inputs.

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

[Hardware](Models/Hardware.lean), [inference](Models/Inference.lean) and [training](Models/Training.lean) instantiate the three sets. The [enwik8 conjecture](Models/Enwik8.lean) is an empirical hypothesis. The protocol relations apply independently of that choice.

## Check

Run `bash check.sh --definitions` from the directory containing `check.sh` with Lean 4.34.0. The shared sources are [circuit data and evaluation](../../verity/circuits/Description.lean), [bit and message types](../../verity/protocols/Message.lean) and [finite sampling designs](../../verity/protocols/proof/Sampling.lean). This checks that the statements elaborate without loading the runtime, verifier or proofs. It does not prove the stated guarantees.

# Verity security definitions

Start with [Goals](Goals.lean). Fix the feasible set $\mathcal H$, the permitted set $\mathcal C_+$ for each workload and the prohibited set $\mathcal C_-$ before the interaction. They need not exhaust the space of computations.

* **Soundness** bounds the event that $\langle P,V\rangle=1$ and the actual computation is prohibited, for every feasible prover.
* **Usefulness** requires a single implementation per workload that, on each valid input, both obtains a positive verdict and performs a permitted computation except for the stated error.
* **Privacy** requires that for each auditor, one efficient simulator reproduce its view across all valid requests using only the authorized disclosure. The experiment specifies the distribution and comparison.

[Composition](Composition.lean) states the conditional soundness claim. All relations must hold for the **same explanation** $e$ of the actual computation $C$.

$$\mathcal E=\{C\mid \exists e,\;\forall i,\;R_i(C,e)\}.$$

If $\mathcal H\cap\mathcal E\cap\mathcal C_-=\varnothing$, the sum of the individual error bounds suffices. [Finite](Finite.lean) counts every trial, including aborts. Exclusion and the individual bounds are premises.

## What ran?

[Computation](Computation.lean) takes a prover program, its initial inputs and a sequence of deliveries and send opportunities. The program can branch on earlier values. Each executed operation adds a gate. At a period boundary, the program can be waiting for its next send or delivery. Unrolling through that boundary yields the actual circuit $C$ and its evaluated trace $\tau$. A send opportunity supplies no answer. The verifier sees messages and the declaration $(\hat C,\hat\tau)$, whose claimed equations can be incorrect.

## One notation for recovery

Fix a family of runs and the available inputs $X$. [Complexity](Complexity.lean) asks what it takes to recover the entire tuple $Y$.

| Statement | Meaning |
|---|---|
| $X\xrightarrow{c,k}Y$ | One fixed circuit with at most $c$ computed gates recovers $Y$ using $X$ and $k$ extra bits per run. |
| $X\xrightarrow{\infty,0}Y$ | Equal $X$ implies equal $Y$ across the family. Recovery is unrestricted, even for histories without a bit encoding. |
| $K_c(Y\mid X)$ | Least $k$ at budget $c$ for a finite target. |

The finite arrow fixes wiring and the gate basis. The extra bits can be arbitrary functions of the run. In Lean, `X ⟶[eval, c, k] Y` uses every input and includes both Boolean constants. For precise control of the available wires, `X ⟶[eval, E, c, k] Y` uses exactly $X$ on runs in $E$. Supply constants explicitly in that form. `X ⟶[∞,0] Y` requires no encoding.

For example, a compact seed may suffice to regenerate a matrix at unrestricted cost. A finite gate budget can force additional bits. To infer that these bits crossed a particular link, one must also specify the receiver's starting state, its other inputs and the deadline.

## What each protocol contributes

| Relation | What to inspect |
|---|---|
| [Registration](Protocols/Registration.lean) and [policy](Protocols/Policy.lean) | Setup fixes the registered values. References select them. The block limit exempts registered primary inputs. |
| [SPOT](Protocols/SPOT.lean) and its child argument | One assignment satisfies the sampled equations and openings. The child must prove the exact request. The sampling bound requires the incorrect set to be fixed before the challenge. |
| [PoUW](Protocols/PoUW.lean) | Materialization on one run, common sources across inputs, and the extra conditions for counting distinct computed gates. |
| [PoUS](Protocols/PoUS.lean) | A fresh read bounds successes across addresses. A space bound needs recovery from the charged state. |
| [PoUB](Protocols/PoUB.lean) | The cache and arrivals suffice for the response. A lower bound on extra bits or receiver work requires a separate cost argument. |
| [Network](Protocols/Network.lean) | A directed link carries the specified bits at a tick. Extending this to all ingress requires coverage of every incoming route. |

[Hardware](Models/Hardware.lean), [inference](Models/Inference.lean) and [training](Models/Training.lean) instantiate the three sets. The numerical training conjecture is an empirical hypothesis. The protocol relations apply independently of that choice.

## Check

Run `bash check.sh --definitions` from the directory containing `check.sh` with Lean 4.34.0. The only shared sources are [circuit data and evaluation](../../verity/Circuit/Basic.lean) and [message and party types](../../verity/Message/Basic.lean). This checks that the statements elaborate, without loading a protocol implementation or any proof file. It does not prove the stated guarantees.

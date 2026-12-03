# Security as sets of computations: design

`security/Definitions/Model` and `security/Definitions/System` state Verity's security in one vocabulary, and this
page is all of it. `Model/DESIGN.md` says why the hardware model has the clauses it has.

## Three sets

A computation `M` is everything the developer's machines did (`Computation`). Every notion of security is a set of
computations.

| Set | Is | Comes from | Lean |
| --- | --- | --- | --- |
| `𝓗`, feasible | what the hardware can run | the data sheet, assumed | `H hw` |
| `ℬ`, prohibited | what the auditor wants not to happen | the goal | `Prohibited F tb Y` |
| `𝒜_p`, admissible | what subprotocol `p` leaves possible | the protocol, proved | `Narrowing.admissible` |

Security is `𝓗 ∩ ⋂_p 𝒜_p ∩ ℬ = ∅`: no feasible computation that every subprotocol admits is prohibited. It is a
statement about sets, with no verdict, coin or probability in it.

## One guarantee

To the argument, a subprotocol at its public parameters is a narrowing (`Verity.Narrowing`): a verdict, an
admissible set at each outcome of the run, and an error. It enforces its admissible set (`Narrowing.Enforces`):
against every developer, the verifier accepts an outcome whose computation it does not admit with probability at
most the error. This is `Verity.Sound`, the tree's one form of soundness, at a claim that is a set of computations.

The argument (`Verity.Guarantees.Argument`): a subprotocol that enforces `𝒜`, where `𝓗 ∩ 𝒜 ∩ ℬ = ∅`, accepts a
feasible and prohibited computation with probability at most its error. Its dual (`Passes`): a developer each
subprotocol rejects with some probability is rejected with at most their sum.

## Four laws

Guarantees are built from guarantees in four ways, and in each the errors add. Every layer is one of them: a layer
is a compiler, which takes a guarantee and returns one.

| Law | Statement | The layers that are it |
| --- | --- | --- |
| Together | `Composed`: a list accepts where each does and admits what all admit | a deployment's subprotocols; a monitoring period's execution phases |
| Behind a verdict | `Stands`: a verdict that is sound for `p`'s verdict enforces what `p` enforces | recursion, an outer proof of inner verdicts; the ZK server's release |
| On a sample | `Sampled`: a check of the sampled units, of a computation fixed before the sample, is a guarantee about every unit | SPOT |
| Weakened | `Verity.Sound.mono`: a stricter verdict, a larger set, a larger error | an amount read off a certificate; a guarantee about a transcript read as one about the machines |

From one session of the argument system to a bound on training:

~~~text
Flock          a block's statement holds of the committed values           the leaf: knowledge soundness
  on a sample  few blocks of the declared circuit are incorrect            Sampled; Spot.Sampling.Sound
  behind       the same at the outer proof's verdict, then at the release  Stands
  weakened     an amount of the declared circuit                           Scheme.AccountingLayer
  weakened     that amount, of the machines' gates                         each audit's own premise
  together     every amount, at every window of every phase                Composed
  argument     no feasible computation with those amounts is prohibited    Argument, at TrainingBounded
~~~

Zero knowledge is a second guarantee, about the verifier's view and not about `M`. The laws leave it alone: it
composes on its own (`Verity.ZkCompiler`, `RecZK`).

## The model is a calculator

For training, the admissible sets give two things: the amounts the audits account for at each window
(`A F x_s x_b x_w y_b`: bits held, bits delivered, work, and a count of the bits that entered) and what a reference
training algorithm shares with the declared circuit (`SharesAtMost F tb sh`). The model's statement is
`TrainingBounded`:

~~~text
M ∈ 𝓗(hw)  ∧  M ∈ 𝒜(x)  ∧  M ∈ SharesAtMost(sh)   →   M ∉ ℬ(Y)      whenever  Y ≥ bound(hw, x, tb, sh)
~~~

`Frame.bound` is the calculator, and each of its inputs is one set's parameter.

| Input | Set | Established by |
| --- | --- | --- |
| the hardware `hw` | `𝓗` | the data sheet |
| the amounts `x` | `𝒜` | the accounting subprotocols |
| the shared amounts `sh` | `SharesAtMost` | the policy |
| the training bound `tb` | | one assumption about machine learning, with its proof (`Training.Holds`) |
| the count `Y` | `ℬ` | the result |

A subprotocol a deployment does not run is not in its list, and its amount is zero. With no attester the count is
the links' capacity (`CountAtCapacity`). With no memory audit every window is missed, and the bound is the work the
hardware's compute leaves beside the work accounted for (`WorkSecure`, which reads nothing of memory, links or a
count). An application is a choice of these parameters, and no statement is about one application.

## The system

| Subprotocol | Admits | Statement | Rests on |
| --- | --- | --- | --- |
| Compute | `WorkAtLeast` | `ComputeWork`, `PouwWork` | Pearl-C's gap per coin; that the audit's adversary costs at most the account's work |
| Memory, held | `HeldAtLeast` | `MemoryHeld` | the capacity audit's per-run guarantee |
| Memory, delivered | `DeliveredAtLeast` | `MemoryDelivered`, `PoubDelivered` | that the run's bandwidth audit is PoUB's |
| Network | `DeliveredAtMost` | `CountDelivered` | the trust in the attester and in where it sits |
| Policy | `Complying` | `PolicyComplies` | that the circuit the developer declares is the computation's declared circuit |

`SystemSecure` is the argument at any list of them: where each enforces its admissible set, and a feasible
computation they all admit has the amounts `x` and the shared amounts `sh`, the verifier accepts a feasible
computation in `ℬ(Y)` with probability at most their errors added. `RunAccounted` and `RunSecure` are the form with
one slot for each amount at each window.

## What no statement gives

- **The policy's link.** No statement takes `Complying policy` into `SharesAtMost F tb sh` at a value of `sh`;
  `SystemSecure` asks it of the list.
- **One tie from a transcript to the machines.** Each audit takes its own premise that what its verdict reads is
  what the machines' gates did (`Audited.induced`, `RealizesPearlCPriced`, `RealizesBandwidth`, PoUS's device
  model).
- **The proof layers in this form.** SPOT's, the recursion's and the ZK server's theorems are about a strategy and
  its extractor, not about a set of computations. `Sampled` and `Stands` are the laws they are instances of, and
  `auditBound_iff_sound` and `getsBack_iff_sound` read the sampling and accounting layers' statements as `Sound`.
- **Amounts by window.** An amount is one number for all the windows its audit covers, so a window whose verdict is
  not yet in, a server with no audit and a period's pooled error are not parameter values.
- **An attester's guarantee.** That an attester enforces its admissible set is assumed (`trusted-device`), not
  derived from its program.
- **Honest amounts.** `Passes` is about verdicts. That an honest developer's amounts are near the hardware's limits
  is shown at one small run.

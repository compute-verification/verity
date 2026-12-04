# Security as sets of computations: design

`security/Definitions/Model` and `security/Definitions/System` state Verity's security in one vocabulary, and this
page is all of it. `Model/DESIGN.md` says why the hardware model has the clauses it has.

## Three sets

A computation `M` is everything the developer's machines did (`Computation`). Every notion of security is a set of
computations.

| Set | Is | Comes from | Lean |
| --- | --- | --- | --- |
| `𝓗`, feasible | what the hardware can run | the data sheet, assumed clause by clause | `H hw` |
| `ℬ`, prohibited | what the auditor wants not to happen | the goal | `TrainingCircuit F k ω q b o Y` |
| `D_p`, enforced | what subprotocol `p` narrows the computation to | the protocol, enforced with an error | `Narrowing.enforced` |

Security is `𝓗 ∩ ⋂_p D_p ∩ ℬ = ∅`: no feasible computation in every subprotocol's set is prohibited. It is a
statement about sets, with no verdict, coin or probability in it. A set is assumed or enforced, and nothing else
tells them apart: a deployment is the clauses of `𝓗` it assumes and the list of subprotocols it runs.

## One guarantee

One run of the protocol is an interaction of three programs, `(y, C, b) ← ⟨P*(z), A, V⟩`: the developer's program
on its input, the attester and the verifier (`Verity.Interaction`). The run's game is the attester's and the
verifier's side: their coins, the messages they take from the developer, and their output, which is all the
verifier has when the run ends. A developer's program plays the game, each message a function of the coins flipped
before it, and computes `C`, which the output does not hold. The verdict `b` is a function of the output.

To the argument, a subprotocol at its public parameters is a narrowing (`Verity.Narrowing`): a verdict and the set
it enforces, both functions of the output, and an error. It enforces its set (`Narrowing.Enforces`): for every
program, `Pr[b_p = 1 ∧ C ∉ D_p] ≤ δ_p`. This is `Verity.Sound`, the tree's one form of soundness, at the run
against each program (`Interaction.run`: the game with the program's messages played). A verdict, a set or an
amount cannot read the computation, since it is not in the output.

The argument (`Verity.Guarantees.Argument`) is the protocol's soundness: a subprotocol that enforces `D`, where
`𝓗 ∩ D ∩ ℬ = ∅`, has `Pr[b = 1 ∧ C ∈ 𝓗 ∩ ℬ] ≤ δ` for every program.

The other four goals are stated beside it (`Model/Goals.lean`), about the prover of a good workload. Completeness
is over the same run: the prover's circuit is feasible and the verifier rejects with probability at most `η`
(`Interaction.Feasible`, `Narrowing.Accepts`), and a program each subprotocol of a list accepts, the list accepts,
with the `η`s added (`Guarantees.Passes`). Non-interference, efficiency and privacy are over the prover against
arbitrary programs of the auditor (`Verity.Honest`, whose messages are the auditor's and whose coins are the
prover's): the developer's output is the workload's; its circuit costs at most `(1 + γ)` times the workload's and
`κ`; and one simulator, given one bit computed from the attester's view, produces the verifier's view of every
workload and input to within `ε` on every event. They are definitions: no statement says a protocol has them.

A claim about the output alone that is sound against every strategy is sound against every program, a program's
play being one strategy.

## Five rules

Guarantees are built from guarantees in five ways, and errors only add. Every layer has the shape of one of them: a
layer is a compiler, which takes a guarantee and returns one.

| Rule | Statement | The layers of its shape |
| --- | --- | --- |
| Together | `Composed`: a list accepts where each does and enforces what all enforce | a deployment's subprotocols; a monitoring period's epochs |
| Behind a verdict | `Stands`: a verdict that is sound for `p`'s verdict enforces what `p` enforces | recursion, an outer proof of inner verdicts; the ZK server's release |
| On a sample | `Sampled`: a check of the sample's units, of values fixed before the sample, is a guarantee about every unit | SPOT |
| At its own coins | `OwnCoins`: a guarantee over one part's coins, at every value of the others', is one over all the run's coins | an epoch in a monitoring period; one audit beside the others |
| Weakened | `Verity.Sound.mono`: a stricter verdict, a larger set, a larger error | an amount read off a certificate |

An amount an audit reports becomes a public parameter by the last rule (`Thresholded`): the verifier compares the
amount with a threshold, and the subprotocol at the threshold enforces one set at every output.

The first three are about one run, and the fourth is how a guarantee proved of a part gets into it, at a developer
who sends no message (`Interaction.coins`). With messages in the run it is `SoundBind`, after any interaction, and
`SoundBatch`, beside any others. `Composed` and `Sound.mono` have instances here; `Stands`, `Sampled` and
`OwnCoins` are proved and have none.

A guarantee stated at a developer fixed before the coins is one over the run (`Fixed`): where the run against each
program is a run of coins alone, the verifier's output and the program's circuit functions of them
(`Interaction.AtCoins`), a guarantee at those coins for every program is the guarantee over the interaction. An
accounting audit is stated at such coins, and `AuditOver` is `Fixed` at it.

What is connected, from an audit's own guarantee to a bound on training:

~~~text
the audit      its guarantee at one audited run, taken as a premise        PoUW's per-run guarantee
  weakened     its amount, of the machines' gates                          ComputeWork
  fixed        the same at the verifier's verdict and amount, in the run   AuditOver; ComputeWorkRun
  weakened     the amount compared with a public threshold                 Thresholded
  together     the audit at each window, and the policy's check of the     Composed
               declared circuit, behind a subprotocol that enforces it
               of the machines' gates but for `B` proof blocks
  argument     no feasible circuit with those is a training circuit        InferenceBounded; RemoteNoTraining
~~~

With devices at the datacenter, a second chain, which reads no declared circuit:

~~~text
memory         at each window, what its server carries across the cut      taken as a premise
               that opens it, outside the registered inputs
the count      at each window, what is delivered to its server             an attester's record, `count`
  weakened     each amount compared with a public threshold                Thresholded
  together     both at every window                                        Composed
  argument     each window is a block that reads at most the two added,    ReadsAccounted; BlocksBounded;
               and no circuit of such blocks is a training circuit         OnsiteNoTraining
~~~

The earlier route connects the three audits' amounts at one audited run (`ComputeWork`, `MemoryHeld`,
`MemoryDelivered`; `Composed` at `RunAccounted`; `Argument` at `Secure`, which is `RunSecure`).

What the other rules are for, which no statement connects to an amount:

~~~text
Flock          a block's statement holds of the committed values           knowledge soundness
  on a sample  few blocks of the declared circuit are incorrect            Sampled
  behind       the same at the outer proof's verdict, then at the release  Stands
  weakened     an amount of the declared circuit                           Scheme.AccountingLayer
  own coins    the same over a monitoring period's coins                   OwnCoins
~~~

Zero knowledge is a second guarantee, about the verifier's view and not about `M`. The rules leave it alone: it
composes on its own (`Verity.ZkCompiler`, `RecZK`).

## The model is a calculator

The sets are predicates on the developer's circuit, what its servers did over one period (the frame `F`), with the
registered inputs its baseline (`Model/Circuits.lean`). Compute is counted in gates.

| Set | Is | Established by |
| --- | --- | --- |
| `InBlocks F k n U` | all but at most `U` computed gates are at most `n` blocks, each reading at most `k` gates outside the registered inputs | either chain below; every chain ends here |
| `Inference F c k n G` | the declared gates, but for at most `G` of them, are at most `n` blocks, each of at most `c` gates reading at most `k` gates outside the registered inputs | the policy and the proofs (`PolicyInference`), at `G = B c` |
| `WorkAtLeast F i j x` | the declared gates do at least `x` work at window `(i, j)` | compute accounting |
| `UndeclaredAtMost F U` | at most `U` computed gates are outside the declared ones | `WorkAccounted`, from `Priced` and the work outside the declared circuit, which `WorkWithin` and the work leave (`OutsideBounded`) |
| `WorkWithin hw` | each server's gates use at most `Φ` units of compute a tick | assumed, the data sheet |
| `Priced` | every computed gate uses at least one unit | assumed |
| `FanInAtMost f` | a gate reads at most `f` gates | assumed |
| `CarriedAtMost F i j s` | across the cut that opens window `(i, j)` its server carries at most `s` bits outside the registered inputs | a memory wipe; or `MemoryAccounted`, from `HeldWithin` and `RegisteredHeldAtLeast`, at `s = m − x_s` |
| `RegisteredHeldAtLeast F i j x` | the server holds at least `x` bits of the registered inputs at that cut | memory accounting |
| `DeliveredAtMost F i j y` | at most `y` bits are delivered to the server in the window, from anywhere outside it | the network attester's count |
| `Causal hw`, `HeldWithin hw` | a gate reads what its server holds or is delivered; a server's state is at most `m` bits | assumed, the data sheet |
| `Boolean` | every gate holds one bit | assumed |
| `TrainingCircuit F k ω q b o Y` | the circuit has a matmul structure of more than `Y` MACs, its operand words in arrays with a price each, each matmul reading two arrays whose prices multiply to at least `q`, no `ω + 1` arrays pairwise read together, operands hard at `k` and the prices, exports wide at `b`, and at most `o` output wires a MAC | the goal |

`BlocksBounded` is the last step of every chain: a circuit in `InBlocks F k n U'` and `FanInAtMost f` is not in
`TrainingCircuit` at any `Y` at least `macBound` at the `R` of `U'`. `InferenceBounded` is it at the declared
blocks: a circuit in `Inference F c k n G` and `UndeclaredAtMost F U` is in `InBlocks F k n (U + G)`, so the bound
is

~~~text
macBound(n, k, ω, q, b, o, R) = ((p + √(p² + 4 (n (k + F α) + R))) / 2)²
  F = √(2 (1 − 1/ω))        p = F (k/2) √(n o / q)        α = ½ √(k³ / (q b))
  R = (1 + f) U' + F (k/2) √(n f U' / (q b))              U' = U + G
  U = Σ over windows of (Φ · ticks − x_w)                 G = B c
~~~

At `R = 0` it is `n μ`, the training slowdown's bound for an inference circuit. `ω = 2` is a circuit whose matmuls
read weights against activations (`F = 1`), and `ω = 3` one that also multiplies its activations with its
gradients, as backpropagation does. The gates in no block, the undeclared gates and the `G` declared gates left
out, are one more block, charged whole: it holds at most `U'` MACs, and it reads at most `f U'` gates, which the
term under the root charges. `G` is what the sampling of proof blocks costs: it leaves at most `B` proof blocks of
the declared circuit that no proof stands for, each inside one inference block of at most `c` gates, and those
inference blocks are left out whole. `macBound` is the calculator: an application is a choice of `hw`, `(c, k, n)`, the thresholds `x_w`, `B`,
`f` and the prices, and no statement is about one application.

`ReadsAccounted` is the other way into `InBlocks`: a circuit in `Causal hw` and `Boolean`, with `CarriedAtMost` at
`s` and `DeliveredAtMost` at `y` at every window, is in `InBlocks F (s + y) (n J) 0`. The blocks are the `n J`
windows, a server between two cuts, and no gate is in none, so `R = 0`, no fan-in is read and the bound is

~~~text
macBound(n J, k_S, ω, q, b, o, 0)        k_S = s + y        s = m − x_s where x_s bits of the registered inputs are held
~~~

`RemoteNoTraining` is the argument over the resources (`Exhausted`, `Model/Resources.lean`) at work. Each window's
work is a resource: its limit is the compute rate, its proof of use an audit that enforces `WorkAtLeast` at the
amount the verifier reads, compared with the threshold `x_w`, and what is left outside the declared circuit is the
limit less the threshold (`OutsideBounded`). Beside the audits runs a subprotocol that enforces `DeclaredBut F d B`,
that the computation's declared gates are the circuit `d` the developer declares, computed as `d` has them but for
`B` of its proof blocks, with the verifier's check of the policy on `d`. What a training circuit needs is
`TrainingNeedsWork`: where the declared circuit is inference blocks, a training circuit of more than `Y` MACs does
more work outside it, at some window, than the limits leave. For every program the verifier accepts while the
circuit is in `WorkWithin hw ∩ Priced ∩ FanInAtMost f` and in `TrainingCircuit` at `Y` with probability at most the
errors added, at `G = B c`. It reads nothing of memory, of the links or of latency.

`OnsiteNoTraining` is the argument at `ReadsAccounted`'s sets: at each window a subprotocol that enforces
`CarriedAtMost` and one that enforces `DeliveredAtMost`, each at the amount the verifier reads, compared with the
thresholds `s` and `y`. For every program the verifier accepts while the circuit is in `Causal hw ∩ Boolean` and
in `TrainingCircuit` at `k_S` and `Y` with probability at most their errors added. It reads no declared circuit,
no work and no compute rate. A deployment that runs both lists has both bounds.

## The earlier route: reference training algorithms

The statements in the lock, and `SystemSecure` and `WorkSecure` beside them, are at an earlier pair of sets:
`Prohibited F tb Y`, the computations that hold a reference training algorithm of more than `Y` counted
multiplications, and `SharesAtMost F tb sh`, those in which such an algorithm shares at most `sh` with the declared
circuit. They read all four limits of the hardware, and memory and the links enter only here.

Each limit of the hardware is paired with the amount a subprotocol accounts for of it. What is unaccounted for is
the limit less the amount, with what a reference training algorithm shares with the declared circuit (`sh`).

| Clause of `𝓗` | Limit | Amount, a clause of `A` | Unaccounted for |
| --- | --- | --- | --- |
| `WorkWithin` | compute, `Φ` a tick | work, `WorkAtLeast` | `Φ·ticks − x_w + o_w` multiplications, at each window |
| `HeldWithin` | memory, `m` | bits held, `HeldAtLeast` | `m − x_s + o_s` bits |
| `DeliveredWithin` | the links, `b` a tick | bits delivered, `DeliveredAtLeast`, of the `y_b` that entered, `DeliveredAtMost` | `min(b·ω, y_b) − x_b + o_b` bits |
| `Causal` | latency | | the order of what a window reads |

A statement assumes the clauses it reads. Each has the form `M ∈ clauses of 𝓗 ∧ M ∈ clauses of 𝒜 ∧
M ∈ SharesAtMost(sh) → M ∉ ℬ(Y)`, and the model has three.

| Statement | Clauses of `𝓗` | Clauses of `A` | About machine learning | `Y` at least |
| --- | --- | --- | --- | --- |
| `WorkBounded` | compute | work | nothing | the unaccounted work |
| `MemoryBounded` | latency, memory, the links | bits held, delivered and entered | the training bound `tb` | `tb`'s count at the unaccounted bits |
| `TrainingBounded` | all four | all | the training bound `tb` | `Frame.bound`: the second over the windows the memory and bandwidth audits cover, the first over those they miss |

`WorkBounded` assumes nothing about machine learning. What it reads in its place is about the pricing, and sits in
`ℬ`: a counted multiplication uses at least one unit of its location's compute (`Trains.load`), so one at a gate
priced zero is not counted. The other two assume one thing, the training bound `tb` (`Training.Holds`), which turns
the bits a window reads into the multiplications it holds. `MemoryBounded` reads nothing of the hardware's compute.
`Frame.bound` is this route's calculator.
Each has witnesses at one small run: its premises hold together, and it is false with one dropped (`Secure`, which
`TrainingBounded` is at the shared amounts, and `WorkBounded` with any one; `MemoryBounded` with the memory clause
or the links').

| Input | Set | Established by |
| --- | --- | --- |
| the hardware `hw` | `𝓗`, by clause | the data sheet |
| the amounts `x` | `A` | the accounting subprotocols |
| the shared amounts `sh` | `SharesAtMost` | the policy |
| the training bound `tb` | | one assumption about machine learning, with its proof |
| the count `Y` | `ℬ` | the result |

A subprotocol a deployment does not run is not in its list, and its amount is zero. With no attester the count is
the links' capacity (`CountAtCapacity`). With no memory audit every window is missed, and the statement is
`WorkBounded`, whose amount of work is by server and window: zero where no verdict is in, which is how the outer
proof's schedule enters. An outer proof adds its own error once, beside the sum of the inner ones (`Stands`); that
a window whose verdict is not in has the amount zero is a choice of `x_w`, which no statement makes.

## The system

| Subprotocol | Enforces | Statement | Rests on |
| --- | --- | --- | --- |
| Compute | `WorkAtLeast` | `ComputeWork`, `ComputeWorkRun`, `PouwWork` | Pearl-C's gap per coin, assumed; that the audit's adversary costs at most the account's work; the op-class labels and their prices |
| Memory, held | `HeldAtLeast` | `MemoryHeld` | the capacity audit's per-run guarantee |
| Memory, delivered | `DeliveredAtLeast` | `MemoryDelivered`, `PoubDelivered` | that the run's bandwidth audit is PoUB's; the links' clause, for where a link ends |
| Network | `DeliveredAtMost` | `CountDelivered`; with no attester `CountAtCapacity` | the trust in the attester and in where it sits; with none, the links' clause |
| Memory, carried | `CarriedAtMost` | none | a memory wipe's guarantee, which is in its own game |
| Policy | `Inference`, at `B c` gates left out | `PolicyInference` | a subprotocol that enforces `DeclaredBut`: the computation's declared gates are the circuit the developer declares, computed as it has them but for `B` proof blocks |

`RemoteNoTraining` is the argument at the policy with the compute audit at each window, and `OnsiteNoTraining` at
what each server carries in with the count at each window. `SystemSecure` is the argument
at any list of them on the earlier route, with `TrainingBounded`: where each enforces its set, and a
feasible computation in all of them has the amounts `x` and the shared amounts `sh`, for every program the verifier
accepts while the computation is feasible and in `ℬ(Y)` with probability at most their errors added. `WorkSecure`
is the argument with `WorkBounded`, for a list that gives work alone, and its only hardware assumption is the
compute rate. `RunAccounted` and `RunSecure`, the statements in the lock, are the same rules at one list, a
subprotocol for each amount at each window, in the stronger form for a computation the output holds, against every
strategy. `RunAccounted` is `Composed` at that list, `RunSecure` is `RunAccounted` weakened by `Secure`, and
`RunComplete` is `Passes` at the four audits.
`RunSecure` takes the shared amounts `sh` as a parameter: it excludes a reference training algorithm that shares at
most `sh` with the declared circuit, and no premise of it gives `sh`.

## What no statement gives

- **Memory and the network in a run with messages.** `AuditOver` takes any audit of an audited run to the run with
  messages, and `ComputeWorkRun` is its one instance. The capacity and bandwidth audits' statements are at the run
  of the audits' coins alone (`Audited.interaction`), where a verdict or an amount that reads the computation is
  not ruled out. `RunAccounted` and `RunSecure` take a computation the output holds.
- **The audited run behind a program.** `AuditOver` asks, of each program, an audited run whose coins are the
  run's, whose computation is the program's circuit, and whose audit accepts wherever the verifier's verdict does.
  An audited run holds its audits' verdicts and the amounts they report as its own fields
  (`ResourceAccounting.Run.accepts`), and a premise of each audit (`RealizesPearlCPriced`, `RealizesBandwidth`) is
  what ties them to a verifier. No statement builds the audited run from a run in which the verdict is computed from
  the developer's messages, and the compute audit's amount subtracts the bits its account read from memory, which
  `ComputeWorkRun` asks the verifier's amount to be below.
- **Compute in gates.** The model counts gates (`Priced`). The compute audit prices a gate by its op class and a
  gate of no class at nothing, so on its device the two agree only where every gate has a class priced at least
  one unit. No statement takes the audit's priced work to `WorkAtLeast` in gates.
- **A memory wipe in the model.** `OnsiteNoTraining` takes a subprotocol that enforces `CarriedAtMost`, and no
  statement derives it. PoUS's guarantee bounds the prior content that survives a wipe in its own game, which has
  the shape of `CarriedAtMost`; none takes it to the machines' gates. `MemoryAccounted` gives `CarriedAtMost` from
  bits of the registered inputs held, which a wipe's fill of seeded labels is not, and the capacity audit's
  `HeldAtLeast` is of the declared gates.
- **Registered inputs that are delivered.** `DeliveredAtMost` counts every bit delivered to a server, so a window
  that takes the registered inputs in after a wipe is charged them in `k_S`. No set counts the bits delivered
  outside the registered inputs.
- **The two chains in one bound.** The chain with devices at the datacenter reads no declared circuit, and the one
  without reads no memory. No statement divides a window into its declared blocks and a remainder that reads at
  most `k_S`.
- **The bandwidth audit on this route.** Its amount, `DeliveredAtLeast`, enters the earlier route alone.
- **The policy's link on the earlier route.** No statement takes the policy's check into `SharesAtMost F tb sh` at
  a value of `sh`; `SystemSecure` asks it of the list.
- **Witnesses of the model's statements.** `InferenceBounded` has its witnesses at a toy matmul of two MACs, which
  is a training circuit: its premises hold together, and it fails without the limit on the undeclared gates and
  without the charge for the declared gates left out. `WorkAccounted`, `MemoryAccounted`, `ReadsAccounted`,
  `PolicyInference`, `TrainingNeedsWork`, `AuditOver`, `ComputeWorkRun`, `RemoteNoTraining` and `OnsiteNoTraining` have no
  instance at which their premises hold together and none at which one is dropped.
- **Prices by word.** A training circuit's prices are one for each array of operand words. The cut bound holds with
  a price for each word, which no statement here states.
- **The other four goals of any protocol.** Completeness, non-interference, efficiency and privacy are defined, and
  the proof layer's own completeness and zero-knowledge statements are not taken to them.
- **One tie from a transcript to the machines.** Each audit takes its own premise that what its verdict reads is
  what the machines' gates did (`Audited.induced`, `RealizesPearlCPriced`, `RealizesBandwidth`, PoUS's device
  model, compute's op-class labels and prices, the policy's declared circuit). They are not one tie. Compute's and
  memory's statements are at the chip with its memory and bandwidth's at the chip, each about the gates of its own
  account, so no instance fills `RunAccounted` with all three amounts (`Model/DESIGN.md`). The declared circuit's
  gates are an account's in the accounting statements and gates of the circuit the developer declares in the
  policy's (`DeclaredBut`).
- **The declared circuit on the machines.** `RemoteNoTraining` takes a subprotocol that enforces `DeclaredBut`,
  and no statement derives it. The proof layer's guarantee is that few proof blocks of the committed values are
  incorrect, which is the shape of `DeclaredBut`'s `B`; but it is about committed values, and none takes a proof
  block that is not incorrect to gates of the machines that read what the block reads, or says that every declared
  gate of the machines is a gate of the declared circuit, which is what keeps the gates that stand for the `B`
  proof blocks within their inference blocks' sizes.
- **The proof layers in this form.** SPOT's, the recursion's and the ZK server's theorems are about a strategy and
  its extractor, not about a set of computations, and none is derived from `Sampled` or `Stands`, the rules of their
  shape. The accounting statements rest on each audit's own guarantee and on none of them.
  `auditBound_iff_sound` and `getsBack_iff_sound` read the sampling and accounting layers' statements as `Sound`.
- **Amounts by window, but for work alone.** `WorkBounded` takes work at each server and window, and a window with
  no verdict has the amount zero. Bits held and delivered are one number for all the windows their audits cover, the
  weakest of the windows' by weakening: the training bound's count is at one number of bits read a window.
- **A frame's audits in one run, on the earlier route.** `RemoteNoTraining` takes an audit at each window of one
  run, each from an audited run whose coins are all of the run's (`ComputeWorkRun`). The memory and network
  statements are at one audited run: one window for each audit, and the audits' coins the run's only coins.
  `SystemSecure` takes its subprotocols in one run.
- **More than one frame.** A count is over one frame's windows, and no statement adds counts over frames.
- **A goal that reads no protocol, on the earlier route.** `Prohibited` reads the audits' frame: its windows, and
  which of them the memory and bandwidth audits miss, and the pricing (`Trains.load`). `TrainingCircuit` reads the
  frame's servers and last tick alone.
- **An attester's guarantee.** That an attester enforces its set is assumed (`trusted-device`), not derived from
  its program.
- **Honest computations.** `Passes` is about verdicts. No statement says an honest developer's amounts are near the
  hardware's limits, which is what makes a bound small.

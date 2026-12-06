# Security as sets of computations: design

`security/Definitions/Model` and `security/Definitions/System` state Verity's security in one vocabulary, and this
page is all of it. `Model/DESIGN.md` says why the hardware model has the clauses it has.

## The objects

The protocol's objects, each with its Lean. They are on two levels, never mixed. The definitions are over every
prover. The workload, its events and how a subprotocol changes what the honest prover runs are the construction's:
no definition here names them. A run is the whole execution over one monitoring period.

| Object | Is | Lean |
| --- | --- | --- |
| Parties | the prover `P`, everything the developer's hardware computes, with its auxiliary input `w`; the verifier `V`, the auditor's, away from the datacenter; the attester `A`, the auditor's devices at the machine's boundary. `V` and `A` are honest, each with random strings and a clock of its own | a prover is a `Program` of an `Interaction`, the honest parties' side its `game`, the attester an `Interaction.Attester` |
| Public parameters `pp` | what is fixed before the first round: the hardware, the monitoring period and its windows, and the subprotocols that are enabled, each with its parameters. A configuration is a value of them | `Parameters`: the enabled subprotocols, a list of layers, the feasible computations and the prohibited ones. A configuration builds them from a hardware (`ResourceAccounting.Hardware`), the windows (`Frame`) and its subprotocols' parameters: `remote`, `onsite` |
| Run | `t ← ⟨P*, A, V⟩(pp; r)`: `r` is the honest parties' random strings, uniform, and nothing else is random. The prover's own randomness and its auxiliary input are part of the prover | `Interaction`; against a prover, `Interaction.run` |
| Transcript `t` | the run's one outcome: everything the honest parties hold when it ends, the messages, the random strings, the timestamps and the attester's records. The verifier's outputs, bits and amounts, are functions of it | the output of `Interaction.game` |
| Declared circuit `D` | some of the transcript's messages: the developer's own record of its computation, declared part by part, registered data first | as a message, the circuit the transcript holds (`RegisteredCircuit`), θ sent before any coin (`Interaction.registerFirst`); in `M`, the gates `Computation.declared` and the input gates `Computation.registered` |
| Actual computation `M` | everything the developer's hardware computes in the run. It is read off the prover, and the transcript does not hold it | `Computation`; `Interaction.circuit` |
| Attester | it observes the actual computation at the boundary where it sits and writes its record in the transcript. It is honest: its record is what it observed | `Interaction.Attester`; the protocol is sound, with no error, for the computations of which the record is the observation (`Guarantees.Attested`, proved) |
| Protocol specification | the rounds a subprotocol adds: each a prover's and a verifier's randomness space and function, a deadline and a `sent_at`. Its functions read the transcript of the protocol beneath | `Specification`; the verifier's side is derived from it (`Specification.game`: every message it sends is the random string it sampled), with its outputs (`Specification.outputs`), whether a transcript is on time (`Specification.onTime`) and the honest prover (`Specification.honest`) |
| Subprotocol | a compiler of protocols: it takes a protocol and gives one that does everything the one beneath does and adds rounds, with an enforced set `𝓔` and an error `δ` | `ProtocolCompiler`; applied to a protocol, `ProtocolCompiler.after`. The protocol is the subprotocols `pp` enables applied in order to the protocol with no rounds (`ProtocolCompiler.Stack`) |
| A subprotocol in a run | what soundness reads of it: its verdict, its enforced set at each transcript, its error | `Layer`; `ProtocolCompiler.layer` gives it |
| Soundness | `Pr_r[V(t_r) = 1 ∧ M_r ∉ 𝓔(t_r)] ≤ δ`, for every prover | `Layer.Enforces`, which is `Verity.Sound` at the run against each prover |
| Sound layer | the same for layer `j`, among the runs where `M` is in every set beneath it | `Layer.SoundOver` |
| Composition claim | a stack of sound layers is sound for `𝓔_1 ∩ … ∩ 𝓔_k` with error `δ_1 + … + δ_k` | `Guarantees.Composed`, proved (`sound_stack`) |
| The one statement | at every `pp`: where the subprotocols it enables are each sound on the ones before it (`Layer.SoundIn`) and no feasible computation in all their sets is prohibited (`Parameters.Excludes`), `Pr_r[V(t_r) = 1 ∧ M_r ∈ 𝓗 ∩ 𝓑(t_r)] ≤ δ_1 + … + δ_n` for every prover (`Parameters.Secure`) | `Guarantees.Secure`, proved: `Composed`, then `Argument`. Every configuration's statement is it at a value of `pp` |
| Completeness | `Pr_{r,ρ}[V(t_{r,ρ}) = 1] ≥ 1 − η` at every auxiliary input `w`, `ρ` the honest prover's own randomness | `Layer.Complete`, which is `Layer.Accepts` at the honest prover of each `ρ`, averaged; `Guarantees.Complete` adds the `η`s (proved, from `Guarantees.Passes`) |
| Recursion | the auditor reads an outer proof of the verifier's outputs in place of them | `Layer.behind`, `Guarantees.Stands`; that the outer verdict stands for the inner one is the premise `ReleaseStands` |

The declared circuit by the end of interval `e` is the registered compiler's output on θ and the advice so far
(`RegisteredCircuit.upTo`), and it only grows: `D_e` contains `D_(e-1)` (`DeclaredGrows`, proved). `D_0` is the
registered compiler's output at setup; that it has no computed gate is not required of it.

A specification lists its rounds, and both sides are read off it. A round has the prover's and the verifier's
randomness spaces and functions, which read contents and never a timestamp, and two times, the deadline of its
message and the `sent_at` of its random string, which read the public parameters and the verifier's earlier
timestamps and never a content. In each round the verifier takes a message and writes its `received_at`, outputs
its function of the messages so far, and sends the random string it samples, writing its `sent_at`. A subprotocol
accepts a transcript whose outputs accept and whose messages each met their deadline (`ProtocolCompiler.accepted`). The
shape is static: the number of rounds, the randomness spaces, the kinds of message and the rules for the times
depend on no message.

A subprotocol's own guarantee is about its own game, against every strategy. One game runs another (`Game.Extends`)
where whatever a prover brings about in the second's transcript while it plays the first, a prover that plays the
second alone brings about. A protocol with rounds after it or beside it is still run, and rounds after a protocol
run their own game at its transcript (`Game.extends_beneath`, `Game.extends_beside`, `Game.extends_after`). So the
protocol that is subprotocols applied in order runs each one's game, by construction, and each one's guarantee
with its step from the transcript to the actual computation (`ProtocolCompiler.Stack.Tied`) gives the protocol's
soundness for all their sets (`Guarantees.StackSound`, proved).

Four things are not there yet. No subprotocol of `Definitions.System` is given by a specification: each is a
`Layer` whose verdict is a predicate on the transcript, and the game its own guarantee is stated in is written by
hand. A guarantee that reads the prover and not the transcript alone, an extractor's or a count of queries, does
not pass through `Game.Extends`: it reaches the run by its tie (`Interaction.Plays`), which assumes that the run
is that game. A specification's messages are the prover's and the verifier's: the attester's record is a message
of the run's game, with the attester's honesty beside it. And completeness is not stated over time: the honest
prover is given the ticks at which its messages reach the verifier, and no subprotocol is shown complete.

Every notion of security is a set of computations.

| Set | Is | Comes from | Lean |
| --- | --- | --- | --- |
| `𝓗`, feasible | what the hardware can run | the data sheet, assumed clause by clause | `H hw` |
| `ℬ`, prohibited | what the auditor wants not to happen: training | the goal | `TrainingCircuit F k ω q b o Y` |
| `𝓔_p`, enforced | layer `p`'s set at a transcript | the protocol, sound with an error; it reads no capacity | `Layer.enforced` |

Security is `𝓗 ∩ ⋂_p 𝓔_p ∩ ℬ = ∅`: no feasible computation in every layer's set is prohibited. It is a statement
about sets, with no verdict, coin or probability in it, and the one place the feasible set meets the enforced
sets. The argument (`Guarantees.Argument`) takes it to the run: where the protocol is sound for `𝓔` and
`𝓗 ∩ 𝓔 ∩ ℬ = ∅` at every transcript the verifier accepts, `Pr_r[V(t_r) = 1 ∧ M_r ∈ 𝓗 ∩ ℬ] ≤ δ` for every prover.
A configuration is a value of the public parameters (`Parameters`): the clauses of `𝓗` it assumes, the
subprotocols it enables and the prohibited set. The statement is one, over every value (`Guarantees.Secure`): the
verifier accepts at the verdict of every enabled subprotocol, and the error is theirs added. What a value owes is
its two premises: that its subprotocols are a stack of sound layers, and its fact about sets.

## Soundness is composed

A layer's proof may use the transcript and the sets of the layers beneath it, and nothing above it (`Layer.SoundOver`).
The composition claim closes a stack: its layers each sound, the protocol is sound for the intersection of their
sets with the errors added. A layer that is sound alone is sound in every stack (`Layer.Enforces.soundOver`), and
one whose set follows from the sets beneath it is sound on them with no error (`Layer.soundOver_of_subset`): the
policy on the proof layer is one (`PolicySound`). `Composed_nontrivial` is a layer sound on the one beneath it and
not alone.

Guarantees are built from guarantees in five more ways, and errors only add.

| Rule | Statement | Where |
| --- | --- | --- |
| Behind a verdict | `Stands`: a verdict that is sound for `p`'s verdict is sound for `p`'s set | compilation: recursion, the ZK server's release |
| On a sample | `Sampled`: a check of the sample's units, of values fixed before the sample, is a guarantee about every unit | SPOT |
| At its own coins | `OwnCoins`: a guarantee over one part's coins, at every value of the others', is one over all the run's coins | an epoch in a monitoring period |
| Weakened | `Verity.Sound.mono`: a stricter verdict, a larger set, a larger error; `Layer.check`: a check the verifier adds to a layer's verdict, an amount an audit reports compared with a public threshold | an amount read off a certificate |
| As one | `Layer.over`: a finite family of layers, one at each window, is one layer, its verdict and its set all of theirs and its error theirs added | the audits at a frame's windows |

A subprotocol's own guarantee is in a game of its own. It reaches the run by its tie (`Interaction.Plays`): against
every prover the run is the other parts' coins and then that game, and `M` is in a set the game fixes. `Played`
takes the game's guarantee to the layer's soundness. A guarantee at a prover fixed before the coins is one over the
run (`Fixed`, `Interaction.AtCoins`; `AuditOver` is it at an accounting audit), and one at a public registration
is one about the prover who chooses it (`RegisteredFirst`). `Stands` has one instance, `ReleaseDeclared`; `Sampled`
and `OwnCoins` are proved and have none.

The other four goals are stated beside soundness (`Model/Goals.lean`) and no statement says a protocol has them:
completeness over the same run at every auxiliary input, and non-interference, efficiency and privacy over the
honest prover against arbitrary programs of the auditor (`Verity.Honest`). Zero knowledge composes on its own
(`Verity.ZkCompiler`, `RecZK`).

## Open points of the inner protocol, where the code meets them

| Open point | In the code |
| --- | --- |
| From the transcript to `M` | each subprotocol's tie, one named premise that is a set of computations: `CommittedComputed`, `PearlCAudited`, `PoubAudited`, `WipeAtMachine`, PoUS's `PousRegisteredAudited`; none is derived |
| Registered data in `M` | a registered input read over a link is still registered: within the links a gate reads an input at another leaf (`DeliveredWithin`), PoUB's set is the registered inputs delivered (`RegisteredDeliveredAtLeast`), and what the links' capacity leaves beside them is delivered outside them (`LinksAccounted`) |
| Compilation | `ReleaseStands` is a premise no theorem gives, and the verifier refuses the recursive form by name |
| Reusing a layer's proof | the tie's form: the run against a prover of the whole stack is the other parts' coins and then the layer's own game. It is assumed for each layer, not derived |
| Auditor-trusted devices | the attester is a party (`Interaction.Attester`): its record is in the transcript, and that it is what the device observed is its honesty (`trusted-device`), from which its layer's soundness follows with no error (`Attested`). The on-site statements take the network attester (`NetworkAttester`), whose record is each window's count: the count takes no premise and adds no error (`CountAttested`) |
| Arrival times | a specification's verifier writes a `received_at` and a `sent_at` in each round, and a subprotocol accepts no message past its deadline; no subprotocol of `Definitions.System` is given so, and PoUS's deadline is in its tie's device model |
| Outputs a set depends on | both: a set reads the transcript (`Layer.enforced`), and `Layer.check` compares an amount with a public threshold |
| Private values | no statement |
| "Session", "interval" | not decided: the Glossary says a run of a subprotocol and an epoch, the model's prose "interval" |

## Three resources

The hardware limits three resources, and each is stated once, as a quantity at one piece of the machine
(`Quantity`, `Model/Resources.lean`): a charge on each gate of a computation, added over a set of gates.

| Resource | Quantity, at a location `X` | A gate's charge | The hardware's limit (`Limits`) |
| --- | --- | --- | --- |
| Work | `Quantity.work X a b` | its price, if it is placed in `X` during `[a, b)` | `X`'s compute a tick times the ticks (`WorkWithin`) |
| Space | `Quantity.held X t`; `Quantity.carried X t`, the held bits read again | its width, if `X` holds it at the tick `t` | `X`'s memory (`HeldWithin`) |
| Bandwidth | `Quantity.delivered X a b` | its width, at each tick of `[a, b)` at which a gate in `X` reads it from outside | the capacity of the links across `X`'s boundary times the ticks (`DeliveredWithin`) |

A proof of resource use is about a part of the computation (`Part`), the gates it accounts for: the declared
circuit's gates, or the registered inputs. A quantity `q` and a part `S` give three sets: `q.AtMost Y`, the whole
computation uses at most `Y`; `q.AtLeast S X`, the part's gates use at least `X`; and `q.OutsideAtMost S Z`, the
gates outside the part use at most `Z`. `OutsideBounded` is the one lemma of leftover: a computation in the first
two is in the third at `Z = Y − X`.

That bounds what the gates outside the part use, and not what they compute: they read the part's gates. So what a
limit and an amount exclude is a property of the prohibited computations and the part together (`Needs`): every
prohibited computation uses, outside the part, more than `Z` of some resource. A computation whose declared circuit
itself computes what makes it prohibited uses nothing outside it, and no limit and amount exclude it; the policy
on the declared circuit does.

`Exhausted` is the argument over the resources, a fact about sets, for any resources and any prohibited set. Each
resource has a part, a limit `Y` that every computation among those considered meets, and a threshold `X`. Where
the prohibited computations need more than `Y − X` outside the parts, no computation within the limits whose parts
each use the threshold is prohibited. It is what a configuration's subprotocols exclude (`Parameters.Excludes`)
where their sets are proofs of use, and the one statement takes it to the run. Its witnesses are at one small run
(`Model/Witness.lean`): with every gate the declared circuit's, each resource is at its limit; with none, the run
is feasible and does the server's work outside the declared circuit.

The prohibited set is training, and what training needs is two lemmas, each an instance of `Needs`:

| Lemma | Part | Among | A training circuit of more than `Y` MACs needs |
| --- | --- | --- | --- |
| `TrainingNeedsWork` | the declared circuit | circuits of priced gates of bounded fan-in whose declared gates are inference blocks | more work outside the declared circuit, at some window, than `Z` |
| `TrainingNeedsReads` | the registered inputs | circuits within the latencies, of one-bit gates | more than `s` bits carried into some window outside the registered inputs, or more than `y` delivered |

What a training circuit shares with the part is in each bound, not assumed away: `n` inference blocks hold at most
`macBound n k ω q b o 0` of its MACs, and the registered inputs are read freely. The amounts
(`Model/Amounts.lean`) are these sets at a frame's servers and windows. `remote`'s fact about sets
(`remote_excludes`) is `Exhausted` at each window's work. `onsite`'s (`onsite_excludes`) is `Needs` itself, since
its subprotocols' sets are bounds outside the registered inputs already: `MemoryAccounted` is `OutsideBounded` at
a server's memory and the registered bits it holds, `LinksAccounted` at its links' capacity and the registered
bits delivered, the count bounds everything delivered, and `TrainingNeedsReads` is the `Needs`.

## The two chains

Each configuration is a chain from each enabled subprotocol's own guarantee to a bound on training. `remote`, with
no device at the datacenter:

~~~text
the proof layer   few proof blocks of the committed transcript are         the sampling layer's theorem;
                  incorrect                                                Flock's knowledge soundness
  the machines    the declared gates are the declared circuit, computed    CommittedComputed, a premise;
                  as it has them but for `B` proof blocks                  ProofsDeclared
  the policy      its verdict, at blocks the proof blocks lie inside;      CompliesNested;
                  so they are inference blocks, but for `B c` gates        PolicyInference
PoUW              a program of Pearl-C's machine is accepted at a cost     Pearl-C's gap per coin, assumed;
                  below the certificate with at most Pearl-C's error       PearlCStopEndToEndPerRun
  the machines    the run is that game, and the declared gates do at       PearlCAudited, a premise;
                  least the program's cost in work at the window           PouwWorkRun
  weakened        the amount compared with a public threshold              Layer.check
together          the proof layer, the policy on it, the audits            remote_soundIn; PolicySound
exhausted         a training circuit needs more work outside the declared  TrainingNeedsWork; Exhausted;
                  circuit than the compute rate less the thresholds leave  remote_excludes
the one statement at `remote`                                              Secure; RemoteSecure
at Flock          the knowledge error is Flock's own theorem's             FlockDeclared; RemoteFlockSecure
at Pearl-C        each window's audit's error is Pearl-C's own             RemoteFlockPearlCSecure
behind a release  the verdict the auditor reads stands for the audit's     ReleaseStands, a premise;
                                                                           ReleaseDeclared; RemoteReleaseSecure
registration      the declared circuit is the one the prover registers     RegisteredFirst;
                  before any coin, and the verifier checks the             RemoteRegisteredSecure
                  registration
~~~

`onsite`, with devices at the datacenter, which reads no declared circuit:

~~~text
PoUS              the server holds `x` bits of the registered inputs at    RegisteredAudited, a premise;
                  the cut that opens each window                           MemoryRegisteredRun
  at tick 0       no tick of the run comes before the cut, so that the     RegisteredHeldAudited
                  audit enforces the bits held there is a premise
  at its period   the run against each program is PoUS's period on a       PousRegisteredAudited, a premise;
                  device under its device model, at a certificate that     PousRegisteredRun;
                  fits; the audit's error is PoUS's own                    OnsitePousSecure
  over a period   at all but `m` windows, those no session audits and      PousPooledAudited, a premise;
                  `M − 1` more, at PoUS's one error for the period         PousPooledRun
  the limit       so it carries at most its memory less `x` outside them   MemoryAccounted
  or the wipe     it carries at most `s` bits outside them across the cut  WipeAtMachine, a premise; WipeCarried
the attester      its record is what its own links delivered               NetworkAttester, a party;
                                                                           CountAttested
  its coverage    the hardware description passes the check on site, so    SiteCovered;
                  every link into the developer's hardware has an          CoverageEnters
                  auditor's device at an end, and what enters, enters on
                  those links
  together        so the record bounds what entered                        CoveredCount
  weakened        each amount compared with a public threshold             Layer.check
together          both at every window                                     onsite_soundIn
exhausted         a training circuit carries in or is delivered more than  TrainingNeedsReads; ReadsAccounted;
                  the thresholds allow outside the registered inputs       onsite_excludes
  over a period   the `m` windows not accounted for are charged whole,     ReadsAccountedBut;
                  each at most the gates a server computes in a window     onsite_excludes_pooled
the one statement at `onsite`                                              Secure; OnsiteSecure,
                                                                           OnsiteWipeSecure at the wipe,
                                                                           OnsitePousPooledSecure over a period
at PoUB's chip    the links deliver `x` bits of the registered inputs,     PoubAudited, a premise;
                  so at most their capacity less `x` outside them          LinksAccounted
at a log          the coverage's verdict the log's check, the frame's one  OnsiteLogSecure,
                  server the developer's leaves                            OnsiteWipeLogSecure at the wipe
~~~

## The model is a calculator

The sets are predicates on the developer's circuit, what its servers did over one period (the frame `F`), with the
registered inputs its baseline (`Model/Circuits.lean`). Compute is counted in gates.

| Set | Is | Established by |
| --- | --- | --- |
| `InBlocks F k n U` | all but at most `U` computed gates are at most `n` blocks, each reading at most `k` gates outside the registered inputs | either chain; every chain ends here |
| `Inference F c k n G` | the declared gates, but for at most `G` of them, are at most `n` blocks, each of at most `c` gates reading at most `k` gates outside the registered inputs | the policy and the proofs (`PolicyInference`), at `G = B c` |
| `WorkAtLeast F i j x` | the declared gates do at least `x` work at window `(i, j)` | PoUW |
| `UndeclaredAtMost F U` | at most `U` computed gates are outside the declared ones | `WorkAccounted`, from `Priced` and the work outside the declared circuit, which `WorkWithin` and the work leave (`OutsideBounded`) |
| `WorkWithin hw` | each server's gates use at most its compute a tick | assumed, the data sheet |
| `Priced` | every computed gate uses at least one unit | assumed |
| `FanInAtMost f` | a gate reads at most `f` gates | assumed |
| `CarriedAtMost F i j s` | across the cut that opens window `(i, j)` its server carries at most `s` bits outside the registered inputs; `CarriedAtMostBut F s m` is it at all but `m` windows | the wipe (`WipeCarried`); or `MemoryAccounted`, from `HeldWithin` and `RegisteredHeldAtLeast`, at `s` the server's memory less the bits held |
| `RegisteredHeldAtLeast F i j x` | the server holds at least `x` bits of the registered inputs at that cut; `RegisteredHeldAtLeastBut F x m` is it at all but `m` windows | PoUS, at a window and over a period |
| `DeliveredAtMost F i j y` | at most `y` bits are delivered to the server in the window, from anywhere outside it | the count on the auditor's devices' links, with the coverage's set (`EntersAttested`) |
| `Causal hw`, `HeldWithin hw`, `DeliveredWithin hw` | a gate reads what its server holds or is delivered; a server's state is within its memory; its links deliver within their capacity | assumed, the data sheet |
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
  U = Σ over windows of (compute a tick · ticks − x_w)    G = B c
~~~

At `R = 0` it is `n μ`, the training slowdown's bound for an inference circuit. `ω = 2` is a circuit whose matmuls
read weights against activations (`F = 1`), and `ω = 3` one that also multiplies its activations with its
gradients, as backpropagation does. The gates in no block, the undeclared gates and the `G` declared gates left
out, are one more block, charged whole: it holds at most `U'` MACs, and it reads at most `f U'` gates, which the
term under the root charges. `G` is what the sampling of proof blocks costs: it leaves at most `B` proof blocks of
the declared circuit that no proof stands for, each inside one inference block of at most `c` gates, and those
inference blocks are left out whole. `macBound` is the calculator: an application is a choice of `hw`,
`(c, k, n)`, the thresholds `x_w`, `B`, `f` and the prices, and no statement is about one application.

`ReadsAccounted` is the other way into `InBlocks`: a circuit in `Causal hw` and `Boolean`, which at every window
carries at most `s` bits outside the registered inputs and is delivered at most `y` outside them, is in
`InBlocks F (s + y) (n J) 0`. The blocks are the `n J` windows, a server between two cuts, and no gate is in none,
so `R = 0`, no fan-in is read and the bound is

~~~text
macBound(n J, k_S, ω, q, b, o, 0)        k_S = s + y        s = the server's memory less the registered bits held
~~~

`ReadsAccountedBut` is it where some windows are not accounted for: the windows that are, are the blocks, and the
gates of the other `m`, at most `W` each, are in none, so the circuit is in `InBlocks F (s + y) (n J) (m W)` and
the bound is at `R` of `U' = m W`, which reads the fan-in. `W` is at least what a server computes in a window
(`WorkWithin`, `Priced`).

## The system

Each subprotocol is one layer of the one run, with one statement that the protocol is sound for its set, or that
the layer is sound on those beneath it, and one proof from the subprotocol's own guarantee. Where no proof ties a
subprotocol to the machines, the tie is one named premise. Registration is no layer: θ is the prover's first
message.

The proof layer's tie, PoUW's, PoUB's and the wipe's have one form (`Interaction.Plays`). The subprotocol's
guarantee is in a game of its own, about a prover of that game. The tie says the run is that game, against a prover
its guarantee covers, and that the program's circuit is in a set of circuits the game fixes at that prover and
outcome: the circuits that compute the proof blocks correct in the prover's committed transcript, the circuits
whose declared gates do the prover's cost in work, the circuits whose links deliver the device's ingress, the
circuits that carry more than `s` bits only where the prover keeps the prior content. `Played` takes the game's
guarantee to the run, once for the four. PoUS's ties are stated at an audited run (`Audited`, `AuditOver`): its
guarantee is over a joint run of the audits, not a game of its own.

| Subprotocol | Enforces | Statement | Rests on |
| --- | --- | --- | --- |
| The proof layer: SPOT over an argument system | `DeclaredBut F d B`: the declared gates are the declared circuit `d`'s, computed as it has them but for `B` proof blocks | `ProofsDeclared` | the argument system's knowledge and binding errors at a sampled proof block; `CommittedComputed`, a premise: what the audit commits is what the machines computed |
| Flock | the same, at Flock's session of several tables | `FlockDeclared` | Flock's knowledge soundness, proved, at a bound on its knowledge term; the lowering of each sampled proof block to its table; the binding error, named |
| Recursion, the ZK server | the same, at the verdict the auditor reads | `ReleaseDeclared` | `ReleaseStands`, a premise about two verdicts and no set of computations: the verdict the auditor reads stands for the audit's. No theorem gives it: the verifier refuses the recursive form by name, and the recursion's knowledge soundness is stated and not proved |
| The policy | `Inference F c k n (B c)`, on the proof layer's `DeclaredBut F d B` | `PolicySound`, with no error, from `PolicyInference` | the policy's own verdict on `d`, at most `n` blocks of a `(c, k)`-partition (`InferenceOnly.CompliesAtMost`), at blocks each proof block lies inside (`CompliesNested`); what remote's acceptance establishes of the policy's case (`Properties.Remote.PolicyHeld`) gives it at the policy's `Γ` and `α`, at every `d` the registered program lays out (`compliesNested_of_policyHeld`): of a Boolean `d` itself at `(Γ, ⌊αΓ⌋)`, and of a `d` of gates at most `W` bits wide at the bit level (`RegisteredCircuit.bits`) at `(ΓW, ⌊αΓW⌋)`, where a deployment reads every row at `d.bits` |
| PoUW | `WorkAtLeast F i j x` at Pearl-C's certificate, `x = ⌈(1 − g) (1 − ε_s) Σ W_ref⌉` | `PouwWorkRun` | Pearl-C's own guarantee in its game (`PearlCStopEndToEndPerRun`), from the gap per coin, assumed; `PearlCAudited`, a premise: the run is Pearl-C's game against a program of its machine within the oracle calls, and the declared gates do at least that program's cost in work at the window |
| PoUS, the bits held | `RegisteredHeldAtLeast F i j x`; `HeldAtLeast` of the declared gates; over a period, `RegisteredHeldAtLeastBut F x m` | `PousRegisteredRun` and `PousHeldRun`, at PoUS's period; `PousPooledRun`, over a period of sessions (`PousPooledAudited`); `MemoryRegisteredRun` and `MemoryHeldRun`, at any audit of capacity with the per-run guarantee (`RegisteredAudited`, `CapacityAudited`) | P2's security in the ring model (`P2RingAuditSecure`), assumed; `PousRegisteredAudited` and `PousAudited`, premises that hold no guarantee: the run against each program is an audited run whose capacity audit is PoUS's period (`Pous.Period.Realizes`), the device running a strategy under PoUS's device model and instantiation, at a certificate that fits the state bound, the verdict the verifier's whole decision outside a break; on site `PousRegisteredHeldAudited`: that at a cut a tick of the run comes before, and at a cut at tick 0 that the audit enforces the set, a premise. They are stated in the properties tree (`Properties/System/Accounting/Memory/Pous.lean`), where PoUS's period is |
| PoUS, the wipe | `CarriedAtMost F i j s` | `WipeCarried` | the wipe game's bound and the labels' PRF; `WipeAtMachine`, a premise: the run is the wipe's game against a prover within the advantage against the labels' PRF, and a server that carries more keeps the prior content |
| PoUB | `RegisteredDeliveredAtLeast F i j x` at PoUB's certificate, `x = k b − S − c − G b − λ` | `PoubDeliveredRun` | PoUB's own guarantee in its game (`Remote.AuditRO`), proved; `PoubAudited`, a premise that holds no guarantee: the run is PoUB's game against a device of the game, within `S` bits of state on the chip, `c` on the side channels, `G` regenerations and `q` oracle queries, and the links deliver the window's server at least that device's ingress in registered inputs |
| The network attester, its count | its record is what its links delivered (`countOn`) | `CountAttested`, with no error: the attester is a party of the run (`NetworkAttester`) and its record is in the transcript; with the coverage's set the record bounds what entered (`DeliveredAtMost`); with no attester `CountAtCapacity` | the attester's honesty (`trusted-device`), a field of the party, and no premise of the count's |
| The network attester, its coverage | `EntersAttested F hw cert`: what is delivered to a server is delivered on a link with an end at an auditor's device, with no error | `CoverageEnters`, at the developer's hardware as one server; `SiteCovered` | the verifier's check of the hardware description on site (`Registration.Valid` of the log the Lean folds it from), proved; no boundary link unmediated (`Site.Mediated`), part of the verdict; the hardware's links are the description's, assumed |
| Registration | at each registration `θ` the check passes, the set the subprotocol at `θ` enforces | `RegisteredFirst`, at any family of subprotocols; `RemoteRegisteredSecure` at `remote`'s | the order alone: the registration is sent before any coin (`Interaction.registerFirst`); the check is any predicate of the registration |
| `run` at `remote` | no training circuit of more than `Y` MACs | `RemoteSecure`, the one statement at `remote`; of the prover who registers the declared circuit, `RemoteRegisteredSecure`; at Flock's session, `RemoteFlockSecure`, and with each window's audit Pearl-C's, `RemoteFlockPearlCSecure`; behind a release, `RemoteReleaseSecure` | the proof layer, the policy and an audit of work at each window, PoUW's at Pearl-C; `WorkWithin`, `Priced` and `FanInAtMost`, assumed; behind a release, `ReleaseStands` |
| `run` at `onsite` | the same | `OnsiteSecure`, the one statement at `onsite` at the bits held, and with each window's audit PoUS's period, `OnsitePousSecure`; over a period of PoUS's sessions, `OnsitePousPooledSecure`; `OnsiteWipeSecure` at the wipe; at a registration log, the developer's hardware as one server, `OnsiteLogSecure` and `OnsiteWipeLogSecure` | PoUS at each window and the network attester, a party, with the attesters' coverage of the wires, PoUS at a cut at tick 0 a premise; `Causal`, `Boolean` and `DeliveredWithin`, assumed, and `HeldWithin` and `Frame.On` at the bits held |
| `run`'s compiled verifier | the circuits in every subprotocol's set, at the sets its subprotocols' claims put the circuit in | `VerdictEnforces`; `Vocab.enforces` at a composite's compiled verifier; the one statement at the configuration that enables it alone (`Parameters.ofClaims`), `Vocab.secure`, and at the two lists `Vocab.remote_secure` and `Vocab.onsite_secure` | the composite's soundness in its own game (`Vocab.SoundnessAt`, from its subprotocols' targets); `ClaimsComputed`, a premise: a claim that holds of a play holds of what the machines computed |

`RemoteSecure` and `OnsiteSecure` are the one statement (`Secure`) at the two configurations, `remote` and `onsite`,
the two lists of protocols `run` accepts. Each is its enabled subprotocols, a stack of sound layers (`remote_soundIn`,
`onsite_soundIn`), and its fact about sets (`remote_excludes`, `onsite_excludes`): `remote` enables the proof layer,
the policy on it and the audit of work at each window; `onsite` the coverage, the bits held or the wipe, and the
count, at each window. For every prover, the verifier accepts while the computation is feasible and is a training
circuit with probability at most the errors added, `miss(B + 1) + ε_ks + ε_bind + Σ ε` over the windows' audits
remote, and `Σ ε` over the windows' audits on site, the count adding none, with the wipe's error for `ε` at the wipe.
`RemoteSecure` reads the audit's own verdict, the form the verifier accepts, and `RemoteFlockSecure` is it at Flock's
session, where Flock's theorem gives the knowledge error. `RemoteReleaseSecure` reads the verdict the auditor reads in
the audit's place, an outer proof's or the ZK server's release, with that verdict's error `κ` added, and has no
instance. `RemoteFlockPearlCSecure` is `RemoteFlockSecure` with each window's audit Pearl-C's, where the gap per coin
gives the audits' errors, `∑ ((1 − ε_s)^t + δ(q, N))` in place of `∑ ε`, and the threshold at each window is Pearl-C's
certificate, so the statement takes no audit's guarantee. `OnsitePousSecure` is `OnsiteSecure` with each window's
capacity audit PoUS's period, where PoUS's theorem gives the audit's error under P2's security in the ring model,
`δ_PoUS + ε_max` in place of `ε`, so at a cut a tick of the run comes before the statement takes no audit's guarantee.
`OnsitePousPooledSecure` is the statement over a monitoring period: memory is one subprotocol for the whole frame, its
sessions each auditing one window's cut, and PoUS's pooled bound gives that fewer than `M` sessions are accepted short
but with probability `δ'`, so the error is `δ' + Σ δ` and the `m` windows no session audits or accepted short are
charged in `Y`. `RemoteSecure` is at a public declared circuit, and `RemoteRegisteredSecure` is it of the prover who
registers the circuit before any coin, the verifier checking the registration and the policy on the circuit it
declares. `OnsiteSecure` takes the coverage's layer at its frame; at the frame whose one server is the developer's
leaves the log's check gives it, and `OnsiteLogSecure` and `OnsiteWipeLogSecure` take nothing of the coverage. A
developer who runs both configurations is bounded by both.

## What no statement gives

- **Each subprotocol's tie to the machines.** `CommittedComputed`, `PearlCAudited`, `PoubAudited`,
  `PousRegisteredAudited` and `PousAudited` (`RegisteredAudited` and `CapacityAudited` at PoUS's period,
  `registeredAudited_of_pous`, `capacityAudited_of_pous`) and `WipeAtMachine` are premises, one for each
  subprotocol, and none is derived. Each is about every program of the developer: the run against it is that
  subprotocol's own game, and what its verdict reads is what the machines' gates did. So a configuration's statement
  covers the developers its premises hold of. A developer who commits a transcript its machines did not compute in
  the period is outside `CommittedComputed`, and what is to exclude it, PoUW's credit on the committed operands
  and the certified inputs, is in no statement.
- **Which ties hold a guarantee.** `PearlCAudited`, `PoubAudited`, `PousRegisteredAudited`, `PousAudited` and
  `CommittedComputed` hold no guarantee, and `WipeAtMachine` only the bound on the prover's advantage against the
  labels' PRF. `RegisteredAudited` and `CapacityAudited` take an audit's per-run guarantee at every program's
  audited run; PoUS's ties give them, and a statement at them alone assumes its audit's error. On site, at a cut
  at tick 0, PoUS's error is still assumed (below).
- **A computation on the hardware as a prover of a subprotocol's game.** `PearlCAudited` asks, of every program of
  the developer, for a program of Pearl-C's machine whose tickets the audit checks and whose cost there the
  declared gates' work at the window covers, within `q` oracle calls, a bound the premise takes and no statement
  derives from the compute rate; Pearl-C's gap per coin is about that machine's programs.
  `PoubAudited` asks for a device of PoUB's game whose ingress the links deliver, which no statement derives from
  what the machines read, within a state on the chip, a capacity of the side channels, a number of regenerations
  and of oracle queries that the premise takes and no statement derives from the hardware; the certificate is zero
  where those bounds reach `k b`. `PousRegisteredAudited` asks for a session's audits and a prover strategy the
  device runs under PoUS's device model (`DeviceModel`: its state at each round
  boundary within what the capacity account holds beside the chip and the side channels, each on-time answer within
  the ring budget) and its instantiation (`Instantiates`: on a certified session the strategy answers the
  challenged blocks in the ring model), PoUS's named assumptions `pous-ring-device`, `pous-ring-speed` and
  `pous-ring-instantiation` at the run. No statement takes the machines' gates to a program, a device or a
  strategy. Each of the three has an instance: Pearl-C's (`PouwWorkRun_honest`), PoUB's (`PoubDeliveredRun_honest`)
  and PoUS's (`PousRegisteredRun_honest`).
- **Work for the whole of what Pearl-C charges.** `PearlCAudited` asks the declared gates' work to cover the
  program's whole cost in Pearl-C's cost model. A cost model that prices a word fetched from device memory (W1 with
  fetches priced) charges it in that cost, so the premise asks work for the fetches too, and no statement charges
  them to what the memory link delivers.
- **One set of declared gates.** The proof layer's premise and PoUW's are about the same declared gates of the
  computation: the first that they are the declared circuit's, the second that they do the work Pearl-C charges.
  So together they assume the gates PoUW credits are the declared circuit's. No statement derives it.
- **PoUS at the cut that opens the period.** The capacity audit's tick is the one before the cut it audits, and a
  frame's first window opens at tick 0, which no tick of the run comes before. So at a cut at tick 0 `OnsiteSecure`,
  `OnsitePousSecure` and `OnsiteLogSecure` take that PoUS's audit enforces the registered inputs held as a premise
  (`RegisteredHeldAudited`, `PousRegisteredHeldAudited`): it is the audit that closed the monitoring period before,
  and no statement takes one period's last audit to the next period's first cut. The wipe names no tick.
  `OnsitePousPooledSecure` takes no such premise: a window no session audits is charged whole.
- **PoUS's window is one tick.** `PousRegisteredAudited` and `PousPooledAudited` put the capacity audit's window
  at the one tick before the cut, as `RegisteredAudited` does, and PoUS's period asks that the window holds the
  whole session. No statement takes a session of many ticks to the bits held at its last.
- **PoUS's error over windows.** The argument adds its subprotocols' errors, and PoUS's is `1% + 2^-128` a window,
  so `OnsitePousSecure`'s bound is below one only at fewer than a hundred windows over all servers.
  `OnsitePousPooledSecure` does not add: PoUS's statement over a period bounds how many sessions are accepted short
  (`Pous.Period.PooledShortLog`), at one error `δ'`. It is the weaker of the two at few windows, where the count
  `M` is most of them.
- **What the pooled statement concedes.** A window no session audits, or accepted short, is charged every gate its
  server can compute in it, and what those gates read, `(1 + f) m W` and the root's term in `R`. No statement bounds
  a short window by what it was short. `PousPooledAudited` asks that each session's audit and its run read only
  the sessions' coins before its own (`FixedBefore`), which is assumed of the machines, and that the one circuit is
  each session's audited run's.
- **What PoUS charges.** `PousRegisteredAudited` asks, as `RegisteredAudited` does, that the gates the capacity
  audit charges are registered inputs. PoUS's fill of seeded labels is not registered information, and no statement
  takes the labels to the registered inputs or charges them apart. PoUB reads the same store, and `PoubAudited`
  asks the same of the bits it counts.
- **`WipeAtMachine` is close to what it gives.** It asks that a server carrying more than `s` bits outside the
  registered inputs is a prover that keeps the prior content. The wipe game's prior content is uniform, and the
  model counts what a server carries by its gates' widths; no statement connects the two.
- **Premises that hold together, at the two configurations.** Their premises hold together at small runs the verifier
  accepts (`Proofs/System/Run/Witness.lean`): `RemoteSecure`'s at the toy matmul's run, with an ideal session that
  rejects a sampled incorrect proof block and an ideal audit of work, and `RemoteRegisteredSecure`'s there with the
  example's remote log the registration; `OnsiteSecure`'s at the model's witness run over two windows, with an ideal
  capacity audit at the second and a network attester whose record is what its links delivered; `OnsiteWipeSecure`'s
  there with the wipe's game against its honest server; `OnsiteLogSecure`'s and `OnsiteWipeLogSecure`'s at the
  example's log on site and one registered input on its host over one window, which computes nothing. Each of the six
  fails at the verifier that accepts everything, and each tie has an instance at an ideal audit of one of these runs.
  At the deployed checks: PoUS's tie (`PousRegisteredRun_honest`) at a server of one leaf holding `C`'s bits as
  registered inputs, at the deployed budget and the certificate `S₀`, where nothing ties the session's store to the
  values the server's gates hold; `OnsitePousSecure`'s premises at that run over two windows
  (`OnsitePousSecure_honest`), which computes and reads nothing, so its counts are 0; PoUS's tie over a period
  (`PousPooledRun_honest`) and `OnsitePousPooledSecure`'s premises at `10,080` sessions, where `M = 210` meets the
  count at `δ' = 2^-64` (`OnsitePousPooledSecure_honest`); PoUB's tie (`PoubDeliveredRun_honest`) at a store of `N`
  blocks of `b` bits on a leaf outside the server, read by one gate of the server, against the game's honest device,
  where the store's bits are not the game's store; PoUW's tie (`PouwWorkRun_honest`, `pouwWork_honest`) at the toy run
  against Pearl-C's honest program on one unit of shape `1 × 1024 × 128`, at rev1's protocol at the H100 record with
  no noise, where the cost model has two programs, the honest reference and the one that commits nothing, so the gap
  property per coin holds with no failure and says nothing of a program that skips work, and the gates' values are not
  the unit's products. No configuration's honest lemma is at Flock or Pearl-C, so no instance shows
  `CommittedComputed` at a deployed argument system, `RemoteFlockPearlCSecure` has no honest lemma of its own, and the
  statements behind a release have no instance. `Exhausted`, `InferenceBounded`, `SiteCovered`, `RegisteredFirst` and
  `VerdictEnforces` have their witnesses, `remote`'s subprotocols' premises hold together at the toy run
  (`remote_honest`) and the limits' leftovers at one run (`accounted_honest`); the other lemmas between have none. The
  configurations' witnesses state the checks of the verdict one by one, and not as `Parameters.protocol`'s verdict.
- **Flock's two errors as numbers.** `FlockDeclared` takes a bound on Flock's knowledge term at every state of the
  developer and a binding error. The first holds a collision finder's advantage and the second is named; no
  statement here gives either a value.
- **Recursion and the ZK server.** `ReleaseDeclared` takes that the verdict the auditor reads stands for the
  audit's (`ReleaseStands`), and no theorem gives it. The verifier refuses the recursive form by name
  (`Flock.RecSetup.RECURSION_REFUSED`), so no accepted run is behind a release; the recursion's knowledge soundness
  is stated (`Flock.Guarantees.RecursiveKS`) and not proved; and the ZK server's own theorems are about zero
  knowledge and its order of release, which narrow nothing.
- **`run`'s compiled verdict.** `VerdictEnforces` makes a composite's compiled verifier one layer, at whatever sets
  its subprotocols' claims put the circuit in (`ClaimsComputed`). With that premise, and where no feasible computation
  in every set is prohibited, the one statement holds at the configuration that enables the compiled verifier of each
  list alone (`Parameters.ofClaims`; `Vocab.remote_secure`, `Vocab.onsite_secure`). No statement gives the premise at
  the configurations' sets: the compiled claims are on the committed files (the share of units unbound in the
  extractor's transcript, MACs on the run's tiles, bits held on average), and the sets are on the machines' gates at
  the frame's windows. So `RemoteSecure` and `OnsiteSecure` read each subprotocol's verdict and threshold off the
  output, and no statement says the compiled verifier accepts only where they hold. The compiled errors are functions
  of the strategy's cost, and the configurations' are numbers.
- **Coverage, one server at a time.** The check of the hardware description asks for an auditor's device on every
  link into the developer's hardware, and for none on a link between two of its hosts. So `CoverageEnters` is at
  the frame whose one server is all of the developer's leaves, where the bound's `n` is one and its `k_S` is the
  whole hardware's, and so are `OnsiteLogSecure` and `OnsiteWipeLogSecure`. `OnsiteSecure` at a frame of more
  servers takes the coverage's layer at that frame as a hypothesis, which no check of the description gives.
- **Unmediated links.** The check admits a boundary link that says why no network attester splits it, and nothing
  bounds what such a link delivers. `CoverageEnters` reads `Site.Mediated` in its verdict, so a description with
  one is outside it: `SiteCovered_nontrivial` has a log the check accepts on site with one, which is not covered.
- **The memory attester's links.** A memory attester's link to a host crosses the developer's boundary, so the
  coverage's set is at the network attesters' and the memory attesters' leaves together (`Site.auditors`), and the
  count on site is one record of what both devices' links deliver. No statement divides it between them.
- **The hardware from the log.** The hardware is a public parameter of `run`, and the Lean folds its description
  from the registration log (`Site.ofLog`). `CoverageEnters` takes a hardware whose links are the description's. No
  statement builds the rest of it (compute, memory, latencies, capacities, `Frame.On`) from the description, and
  that the machines have no link it lacks is assumed with `DeliveredWithin`.
- **What registration's check gives.** `RegisteredFirst` takes the check as any predicate of the registration and
  the declared circuit as any function of it. That the tree's check of the log (`Registration.Valid`) makes the
  log's θ and its declared circuit the ones the statements read is `Verity.Guarantees.RegistrationSound`, that a
  log the check accepts holds every registered fact of its view, which is not proved. `SiteCovered` proves the part
  the coverage reads.
- **The order at the compiled `run`.** `Interaction.registerFirst` sends θ before any coin by its definition, and
  `RegisteredFirst_nontrivial` has a run that sends it after one coin, where the bound fails. No statement takes
  the compiled `run`, where a registration is day one's log, to the interaction that sends it first.
- **Registration in the other statements.** `RemoteRegisteredSecure` is `RemoteSecure` alone at the
  registration. The statements behind a release and on site are at public parameters: `RegisteredFirst` applies to
  each as it stands, and none is stated at it. On site the statements read no declared circuit; what they read of
  the registration is the registered inputs, which are a mark on the computation's gates
  (`Computation.registered`), and no statement says the gates so marked hold θ's values.
- **An attester's guarantee.** That an attester's record is what it observed is its honesty (`trusted-device`),
  a field of the party (`Interaction.Attester.honest`), not derived from its program. The memory attester is no
  party of a statement: PoUS's tie takes its device model as a premise.
- **PoUB at its own frame.** PoUB counts the link from a chip's memory to the chip, which is inside the server PoUS
  audits. A frame of chips, where PoUB's amount bounds what is delivered, beside one of chips with their memory,
  where PoUS's bounds what is carried, is a value of the public parameters, which the one statement covers: its
  enabled subprotocols are both frames', and its prohibited set a training circuit at either. No configuration is
  that value, and `onsite`, at the second frame, enables no PoUB. The gates `PoubAudited`
  counts are the registered inputs' own: a copy of the store that a leaf computes is not registered.
- **The wipe and the bits held in one statement.** `OnsiteSecure` takes PoUS's audit of the registered inputs held
  at every window and `OnsiteWipeSecure` the wipe at every window. No statement takes one at some windows and the
  other at the rest.
- **Every window audited.** The two configurations take an audit at every window of the frame. `remote` allows a
  window with none, the audit that accepts every transcript with no error, at the threshold zero; no statement
  takes an outer proof's schedule to which windows have one.
- **Registered inputs that are delivered.** The attester's count is of every bit that entered, so a window that
  takes the registered inputs in is charged them in `k_S`, though `ReadsAccounted` reads only what is delivered
  outside them.
- **The two chains in one bound.** The chain with devices at the datacenter reads no declared circuit, and the one
  without reads no memory. No statement divides a window into its declared blocks and a remainder that reads at
  most `k_S`.
- **Compute in gates.** The model counts gates (`Priced`). PoUW prices a gate by its op class and a gate of no
  class at nothing, so on its device the two agree only where every gate has a class priced at least one unit.
- **Prices by word.** A training circuit's prices are one for each array of operand words. The cut bound holds with
  a price for each word, which no statement here states.
- **What the registration's data was.** A training circuit reads the registered inputs freely, so every bound is
  on training beyond them. They are input gates of the run (`Computation.registered_input`), so nothing the machines
  compute in the frame is among them, and the policy's check holds each one to the first entry of the deployment's
  registration log. That the data that entry registers was public, and not computed off the books before the
  deployment, is assumed, and no statement reads it.
- **More than one frame.** A count is over one frame's windows, and no statement adds counts over frames or over a
  monitoring period's epochs (`OwnCoins` has no instance).
- **The other four goals of any protocol.** Completeness, non-interference, efficiency and privacy are defined, and
  the proof layer's own completeness and zero-knowledge statements are not taken to them.
- **Honest computations.** `Passes` is about verdicts. No statement says an honest developer's amounts are near the
  hardware's limits, which is what makes a bound small.

# The hardware model: design

`security/Definitions/Model` holds the sets of the security argument: the feasible computations `H`
(`Hardware.lean`), the three resources as quantities (`Resources.lean`), the amounts a subprotocol accounts for
(`Amounts.lean`), and the prohibited set, a training circuit (`Circuits.lean`). `../DESIGN.md` is the architecture
on one page. This file says why the hardware model `H` has the clauses it has, what the three resources are, how
an audit's own guarantee becomes an amount, what bound the sets give on training, what the model takes from an
H100's card, and what it does not give.

## The computation and the hardware

A computation (`Computation`) is a run of the actual-circuit model (`ResourceAccounting.Actual.Run`): a circuit with
every gate at a leaf and a tick, each gate's value, and what each leaf holds at each tick. With it come what each gate
uses of its location's compute (a pricing), the link each wire between two leaves runs on, the registered inputs, and
the gates of the declared circuit.

The hardware (`ResourceAccounting.Hardware`) is leaves and links, six fields, all of which `H` reads: the latency
between two leaves, its locations (sets of leaves), each location's compute a tick and its memory, and each link's ends
and capacity. A machine is a choice of leaves and links. `Hardware.ofLeaves` gives every set of leaves the sum of
its leaves' limits, and `server n` is `n` GPUs (a die and a device memory each), the host, the switch between the
GPUs and the world outside. More GPUs, the host's compute and a switch are more leaves of the one model.

## `H`: four clauses

| Clause | Statement | Lean | Read by |
| --- | --- | --- | --- |
| Latency | a gate reads only gates placed no later than the latency between their leaves allows | `Causal` | `ReadsAccounted`, of which it reads the order of the two gates alone |
| Work | at the computation's pricing, the gates at a location over an interval of ticks cost at most its compute a tick | `WorkWithin` | `remote`'s fact about sets (`remote_excludes`), at each window's work |
| Memory | at every tick a location's leaves hold, with what is in flight between them, at most its memory | `HeldWithin` | `MemoryAccounted`, at the cut that opens each window |
| Bandwidth | each link delivers at most its capacity a tick, each way | `DeliveredWithin` | `CoveredCount`, of which it reads where each link ends and that a link of no capacity delivers nothing; `CountAtCapacity` |

`Limits` is the three limits as sets in the quantities: at a location and ticks, a computation within the compute
rate does at most the location's compute over the ticks, one within memory holds at most its memory, and to one
within the links they deliver at most their capacity over the ticks. `H` is a set at the hardware alone: every
audit's amount is about the same `H`, whatever frame the audit covers.

`ReadsAccounted` reads of the latency clause only that a gate reads no gate placed after it. The latency itself is
what a timed audit's deadline rests on: PoUS bounds what a location computes before a challenge's answer is due by
the ticks its ring's multiplications take to answer (`ResourceAccounting.RingResponder`), which is a latency between
the location and its oracle locations. No theorem reads that from `H`: `pous_slot` takes the audit's device model at
its deadline as a premise.

`H` leaves out sequential speed (`Placed.SequentialSpeed`), a latency ceiling (`Placed.LatencyAtMost`) and a bound on
depth a tick, which no claim over `H` reads. Dropping a clause enlarges `H`, so the statement holds of more
computations. The attesters' leaves, buckets, jitter and record cells are protocol structure, not hardware: the
premises that read them (`Covered`, `TrustedUnits`) take them as their own parameters.

## Choices the proofs forced

- **Memory is bits held**, read again or not (`Computation.holds`), not the bits a later gate reads. A storage audit
  certifies what a device holds, so the limit and the audited amount are in one unit.
- **A load is a gate at the destination** whose wire crosses a link. One rule covers the memory link, PCIe, NVLink
  and the network, and an input that arrives at a tick is a wire from a leaf outside.
- **Bandwidth counts a bit at each tick it is read** (`Computation.delivered`), the unit of a link's capacity and of
  the bandwidth audit's certificate.
- **One limit on a priced sum**, not a count of each kind of functional unit. The claims read what a gate costs,
  not what it computes, and a limit for each op class gives the one limit (`computeRate_of_classes`).
- **Limits are per leaf and add over a set of leaves.** A value in device memory that the die reads is in neither
  leaf's state alone; it is in the state of the two together.
- **The count is an "at most".** Where the declared circuit does not exhaust a link, an "at least" alone leaves the
  link's whole capacity unaccounted for, so what entered a server is counted (`DeliveredAtMost`).
- **The run is cut into windows.** A window is a server between two cuts, and each chain's blocks are windows or
  the declared circuit's inference blocks within them.

## Three resources

The hardware limits three resources, and each is stated once, as a quantity at one piece of the machine
(`Quantity`, `Resources.lean`): a charge on each gate of a computation, added over a set of gates.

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
(`Witness.lean`): with every gate the declared circuit's, each resource is at its limit; with none, the run
is feasible and does the server's work outside the declared circuit.

The prohibited set is training, and what training needs is two lemmas, each an instance of `Needs`:

| Lemma | Part | Among | A training circuit of more than `Y` MACs needs |
| --- | --- | --- | --- |
| `TrainingNeedsWork` | the declared circuit | circuits of priced gates of bounded fan-in whose declared gates are inference blocks | more work outside the declared circuit, at some window, than `Z` |
| `TrainingNeedsReads` | the registered inputs | circuits within the latencies, of one-bit gates | more than `s` bits carried into some window outside the registered inputs, or more than `y` delivered |

What a training circuit shares with the part is in each bound, not assumed away: `n` inference blocks hold at most
`macBound n k ω q b o 0` of its MACs, and the registered inputs are read freely. The amounts
(`Amounts.lean`) are these sets at a frame's servers and windows. `remote`'s fact about sets
(`remote_excludes`) is `Exhausted` at each window's work. `onsite`'s (`onsite_excludes`) is `Needs` itself, since
its subprotocols' sets are bounds outside the registered inputs already: `MemoryAccounted` is `OutsideBounded` at
a server's memory and the registered bits it holds, `LinksAccounted` at its links' capacity and the registered
bits delivered, the count bounds everything delivered, and `TrainingNeedsReads` is the `Needs`.

## From an audit's guarantee to an amount

Work's amount is PoUW's and bandwidth's is PoUB's, each stated in its scheme's own game and taken to the run by
its tie (`PearlCAudited`, `PouwWorkRun`; `PoubAudited`, `PoubDeliveredRun`; `../DESIGN.md`, the system's table).

The capacity audit's own guarantee is at one audited run: the audits' coins, one uniform coin, with a computation
at each coin whose schedule on the audit's device is the one the run induces (`Audited`). Its slot
(`security/Proofs/System/Accounting/Slots.lean`) is that guarantee as soundness for memory's amount of the
machines' gates, at any frame with a window that is the audit's window on the audit's device:

| Amount | Slot | From | At the audit |
| --- | --- | --- | --- |
| Memory (`HeldAtLeast`) | `held_slot` | the capacity audit's per-run guarantee over one tick | `pous_slot`, PoUS's period |

An amount's unit is bits of wire width or priced work, the unit of the hardware's limit.

`AuditOver` takes the slot to the run with messages: where the run against each program is an audited run whose
audit accepts wherever the verifier's verdict does (`CapacityAudited`, `RegisteredAudited`), the audit enforces its
amount at the verifier's verdict. At PoUS's period P2's security in the ring model gives `RegisteredAudited` and
`CapacityAudited` (`PousRegisteredAudited`, `PousAudited`). The capacity audit's tick is the one before the cut it
audits, so no run is audited at a cut at tick 0 (`RegisteredHeldAudited`).

## The model is a calculator

The sets are predicates on the developer's circuit, what its servers did over one period (the frame `F`), with the
registered inputs its baseline (`Circuits.lean`). Compute is counted in gates.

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

## The H100's parameters

One tick is one period of the SM clock. The figures are `calibration/hardware/cards/h100-sxm-80gb.toml`'s, each with
its source there. `calibration/tensor_duty/` and `calibration/bandwidth/` measure them on a card.

| Clause | Parameter | Card rows | Standing |
| --- | --- | --- | --- |
| Work | each pipe's rate | `rate` × `sm.count` × `clock.sm` | A ceiling for each pipe a SM-clock. The clause needs one ceiling on the priced sum at the certificate's prices, and the card states none: the sum of the pipes' ceilings is the only one it gives. |
| | the tick | `clock.sm` | The data sheet's boost clock. A ceiling a tick holds while the clock stays at or below it, and no row states that of the clock around tensor work. |
| Memory | the die | `sm.count` × (4 × (`store.reg` + `store.reg_extra`) + `store.smem`) + `store.l2` | Leaves out the instruction and constant caches, which the RTX PRO's card has rows for (`store.l15`, `store.l1i`, `store.l0i`, `store.const_l0`) and this card does not. |
| | device memory | `store.dram_installed` | What a program can address. |
| Bandwidth | die to device memory | `memory.bandwidth` | A ceiling for each direction; `memory.read` is a placeholder. |
| | die to host (PCIe), die to switch (NVLink) | none | No GPU's card has a row for either. |
| Side compute | the host | `calibration/hardware/cards/xeon-platinum-8468-2s.toml` | The host's own card. |

PCIe and NVLink end at the die, not at device memory: a kernel can read a peer GPU's memory directly (CUDA's
peer-to-peer memory access), so the die computes on bits that never sit in its own device memory. `server`'s `bus`
and `peer` links therefore join the host and the switch to the die.

Outside the model: the engines no row prices (the video and JPEG decoders, the copy engines, the on-board
processors), the sideband buses, and the limits the firmware sets (the clocks, the SMs and the cache it disables).

## What the model does not give

- **Work.** `PouwWorkRun` takes Pearl-C's gap property per coin, which is not proved, and the compute rate at the
  audit's prices is one ceiling on a priced sum, where the card gives no ceiling but the sum of its pipes'.
- **A GPU's ingress.** At a frame of one GPU the boundary is PCIe and NVLink, which no attester counts. At a frame
  of a whole server the network attester counts the boundary, and the host's memory and disks are inside it, which
  no storage audit covers.
- **Bandwidth.** PoUB's certificate is about the memory link, so the server of `PoubDeliveredRun`'s window is the
  die alone. PCIe and NVLink end at the die too, and no audit counts them: at a frame of dies `LinksAccounted`
  charges their capacity whole, beside what the certificate leaves of the memory link's.
- **Three audits, two frames.** Work and memory are at the device (the die and its device memory), bandwidth at the
  die. A frame of dies beside a frame of devices, bandwidth's amount at the one and memory's at the other, is a
  value of the public parameters (`Parameters`), which the one statement covers; no statement takes work with
  them, and no configuration is at the two frames.
- **The audits' premises.** Memory's slot takes that the audit's schedule is the one the run induces on the
  device, and the premises of the audit's own guarantee, among them its device model at its deadline, which is not
  derived from `H`'s latency. Work's tie and bandwidth's take a prover of the scheme's game, within its bounds,
  which no statement derives from `H`.
- **Units.** `HeldAtLeast` counts bits held, and a wipe's guarantee bounds the information that survives it.
- **Honest acceptance.** That an honest developer's computation is feasible with each resource at its limit is
  shown at one small run (`Exhausted_honest`), not at a served workload.

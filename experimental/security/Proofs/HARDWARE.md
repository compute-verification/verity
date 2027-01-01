# Hardware accounting on the actual circuit

[The one-period receiver proof](ENFORCEMENT.md) connects the measured deliveries to the sampled equations and derives a bound without supplying an independent declaration.

Give each gate of the actual unrolled circuit C a device and a tick. Select the computed gates on devices X during [a,b). Call this block S. Its wires tell us which values it depends on. The evaluated trace τ supplies those values.

The growing declared circuit Ĉ and its claimed trace τ̂ describe what the prover asks the verifier to check. Policy blocks, SPOT samples and compute nominations address Ĉ. A hardware claim needs an argument about C. A valid declaration can be far smaller than the activity of the machine.

[Explore the chip and server example](Blocks.html) · [Lean definitions](Accounting/Blocks.lean) · [Full standalone checks](../../check.sh)

## Place the circuit once

[Placement.block](../Definitions/Models/Hardware.lean) returns a predicate on gates. Write S = p.block X [a,b). The [circuit operations](Accounting/Cut.lean) take S directly. For example, C.work S price adds the price of each gate in S, C.enters S identifies its incoming sources and C.values S τ restricts the trace to its gates. A different way of choosing S gives the same answers whenever it selects those same gates.

Use one placement p through all periods of a run. Fixed-circuit comparisons keep this placement across trials. [Input-dependent unrolling](PROGRAM.md) permits different placements across trials and compares what the receiver can observe.

| Object | Meaning |
|---|---|
| p(g) = (device(g), tick(g)) | Where an operation produces its value, or where and when a primary input becomes available |
| g → h | A use of g by h. It requires tick(g) ≤ tick(h). Gate order resolves dependencies within a tick. |
| S | Computed gates g with device(g) ∈ X and a ≤ tick(g) < b |
| τ restricted to S | The vector of their actual values |
| ∂S | Distinct source gates outside S with a wire to an operation in S |

Choose the devices at the resolution the argument needs. A server can be the union of its chips, memories and controllers. A particular chip can be a singleton. An input arriving exactly at b is unavailable to earlier gates. A first operation at b belongs to the next window. For a long operation, place the steps in which resources are consumed or justify the cost assigned to a single event.

A placement describes the unrolling. **Feasibility 𝓗** supplies any stronger constraints on it, such as propagation delays, available cells, simultaneous activity, power, memory capacity and link rates. The reference definition permits two gates at the same device and tick. It cannot certify that a physical machine could run them together. Fixed circuitry may use enables, multiplexers and addresses to select activity. If control, routing or the placement itself varies across inputs, account for those choices in the unrolling or bound the extra alternatives separately.

## Read the boundary

Follow each wire back one step from an operation in S. Ignore an internal source. [boundary_iff and exclusive](Accounting/Blocks.lean) prove that every remaining source belongs to exactly one class.

| Where the source lies | Interpretation |
|---|---|
| In X, before a | **Carried** into the window. This includes a local value still in flight. |
| Outside X, at any earlier or equal tick | **Ingress dependency** on another location. |
| In X, first available during [a,b) | **Supplied** primary input, such as a local random bit. |

A wire g → h specifies a dependency. Its endpoints constrain the time in which a value could have moved. A remote dependency may already be cached at X. A local value may leave and return. A stored value can occupy a slot without ever being read. These distinctions matter when translating ∂S into resource costs.

## Pebbling

For a physical feasibility claim, require a **single** [legal pebbling](../Definitions/Models/Hardware.lean) of the placed circuit satisfying both the storage and the directed link limits. Use that same schedule for every observation. A schedule witnessing the minimum memory and a different schedule witnessing the minimum traffic may be incompatible.

* At the beginning of tick t, a pebble (x,g) means that device x holds the bit τ(g). Start empty and introduce initial data at input gates.
* At tick t a device can use a bit held there, produced there, or delivered there during t. A delivery (x,y,g) requires g at x at the start or produced at x during t. Copies can fan out. A relay of that same gate value needs another tick. Gate order resolves local dependencies.
* Every input of each operation must be available at its device and tick. Any available bit may be retained at that device for the next tick. Dropping it is free. Recomputing it requires a new gate in C.
* Count resident copies at each device at tick boundaries and count ordered deliveries on each directed link at each tick. Both counts include repetitions. Rate zero excludes a route. A device with no persistent storage can still compute and deliver within a tick.

This is a model of retention and movement on one unrolling. Tick duration, within-tick workspace, address storage, positive propagation delays and shared buses require extra feasibility constraints when relevant. Encode in-flight state explicitly if it survives a cut. A lower bound for all possible recomputations would have to range over the allowed unrollings.

[The boundary theorem](Accounting/Pebbling.lean) follows a use backwards through retained copies and internal moves. Every source in ∂S was resident at the start, entered X during the window, or was locally supplied as a primary input. Several of these may hold together.

[Work](Accounting/Cut.lean) is the sum of a chosen price over S. A run-dependent price can distinguish active from idle operations if the physical model justifies it. For disjoint sets of operations, work adds. To join two adjacent time windows or two groups of devices, take the union of the incoming sources and remove producers now inside. Shared sources appear once. Overlapping audits do not license adding their costs.

### One bit, two periods

**A block alone cannot tell us how much traffic crossed a device boundary.** [same_block](Examples/Pebbling.lean) proves that selecting the chip and selecting the whole server during [1,3) give exactly the same two XOR gates. With one fetch and a cached copy, one bit enters the chip and zero bits enter the server. The same copy moved between devices inside the server.

[The checked example](Examples/Blocks.lean) places the two-period computation in [SharedWork](Examples/SharedWork.lean).

| Tick | Memory | Chip |
|---|---|---|
| 0 | gate 0 supplies x | |
| 1 | | gate 1 supplies challenge u, gate 2 computes x XOR u |
| 2 | | gate 3 supplies challenge v, gate 4 computes x XOR v |

Over [1,3) both chip operations use x. For the whole server, x is carried state. Split the window at tick 2 and each interval requires x. With the challenges fixed, the joint results have at most two possibilities. A record containing just the challenges fails the coverage condition.

[Two legal pebblings](Examples/Pebbling.lean) use the same placement and capacities. Fetching x at tick 1 and keeping it on the chip takes one delivery. Fetching it again takes two.

The [general bound](Accounting/Probes.lean) applies to every legal pebbling. Suppose the same $n$ distinct external sources are used in two successive intervals and at most $s$ copies are present at the cut. At least $n + \max(0,n-s)$ bits must enter across the two intervals. Count from tick zero to include prefetches.

For these two XORs, [`two_reads_iff`](Examples/Pebbling.lean) proves the exact minimum. With one memory slot and a link carrying at most one bit per tick, the chip needs two incoming bits with no persistent storage and one with at least one slot. This statement fixes the gates, their sources, devices and ticks. The external protocol alone does not imply the bound.

The first result is fixed before tick 2. [Placement.before](Accounting/Hardware.lean) proves this generally. Take all devices from tick zero to the earliest release of a challenge. If the earlier inputs are fixed by the prior history, every value produced strictly before release is fixed by that history. A message derived from these values inherits this property. No particular prover implementation is assumed. A simultaneous send needs an ordering rule or finer-grained ticks. Freshness of the challenge and the correspondence of gate times to observed clocks still need justification.

## Comparing runs

For a fixed circuit, [the boundary argument](Accounting/Hardware.lean) follows the same wires on every run. When P chooses the next operation using an input, match observations across runs instead. [The one-tick argument](PROGRAM.md#when-the-circuit-depends-on-the-inputs) specifies the extra hardware condition and gives a two-tick example.

## One information bound

Compare runs in an event E on that one placed circuit. A record **covers** S if equal records force equal values at every source in ∂S on E. The record can encode those values jointly. [The cut lemma](Accounting/Cut.lean) follows the gate equations in order. Equal incoming values imply equal values throughout S. The same argument works over any gate alphabet.

Use s bits for initial state, at most 2^b distinguishable incoming histories, and k bits for additional help. State includes queues, caches, prior periods and controllers. Histories include any observable choices of payloads, lengths, timing, silence, order and routes. Fixed public facts cost zero bits in that comparison.

```text
# possible records                          ≤ 2^(s+b+k)
# possible vectors of values inside S    ≤ # possible records
```

[Accounting.block_bound](Accounting/Hardware.lean) proves the bound. [Accounting.together](Accounting/Hardware.lean) extends it to any family of blocks covered by one record. This includes overlapping windows. A bound on an entire history cannot establish what was available at an earlier deadline. Truncate at that deadline and prove coverage there.

**A security consequence requires a task.** If a record and one of A corrections identify the registered data, and the same record plus the data identify another target, [pairing and counting the possibilities](Finite.lean) bounds the number of distinct successful pairs by 2^(s+b+k) × A. Uniform independent r-bit data and x-bit targets give 2^(r+x) possible pairs. Restricted or correlated inputs need their own count. A single known string carries no such lower bound. Even a tight information bound needs a separate argument connecting it to efficient training.

## What each intervention establishes

| Intervention | Block or object | Mathematical consequence | Additional premise for a hardware claim |
|---|---|---|---|
| Policy, registration | Ĉ and registered values | The inference blocks meet the policy limits. The checked entries equal the registered values. | Tie any claimed physical use to C. Exempting a gate name alone cannot fix its value. |
| SPOT and its child proof | Sampled blocks of Ĉ | Checked equations on a common assignment. A sampling bound controls missed incorrect blocks M. | Binding before sampling, the challenge distribution and the child proof guarantee. |
| Compute accounting | Actual operations in S | Identified actual sources carry the declared tuple. | Fix the observed positions. A work credit needs a common computed source across the comparison family and a rule against duplicate credits. |
| PoUS | Server at a cut, through its reply deadline | Sufficiently many correct answers restrict how little joint information could be available. | Charge a common state and description of all address-dependent help. |
| PoUB | Chip from seed release through receipt | The receipt constrains information available by the deadline. | Bound prior cache and all other help before inferring new ingress. |
| Network | A receiver on a directed link over observed windows | A verified grid constrains possible incoming histories. | Authenticate observations, align clocks and account for every other path. |

### Compute

[Accounting.compute](Accounting/Compute/Block.lean) assumes each credited bit comes from a fixed computed gate in S across the comparison family. Each pair of credited bits must differ on some run in the family. They therefore require different gates. Replace those sources by supplied values. Lean proves that the same replacement reproduces the trace, reduces the local unit count by at least the number of credited bits and gives a [conditional complexity witness](Accounting/Compute/Conditional.lean) for the entire output. This prices Boolean operations. It gives no direct estimate of spare GPU cycles.

In the [two-period example](Examples/SharedWork.lean) eight declared product positions use only two actual XOR gates. [Bound](Accounting/Compute/Bound.lean) accounts for the cost of the remaining task. A proved product equation alone provides no fixed source in the actual computation.

### Storage and memory bandwidth

Use **one legal pebbling of C**. For PoUS select the server through the reply deadline. For PoUB select the chip from seed release through the receipt deadline. A memory-to-chip transfer stays inside the server and enters the chip. Moving the boundary changes what is charged. Both proofs use the same [counting lemma](Accounting/Probes.lean).

| Quantity | What is counted on X during the selected interval |
|---|---|
| s | Number of resident bit copies at the start |
| b | Number of incoming bit deliveries before the deadline, including repeats |
| ℓ | Among those b, the number whose source gate was produced at or after the start |
| k | Bits of additional information needed to determine the fresh local inputs, given the probe |

All comparisons use one fixed circuit and placement. A probe can affect inputs from the start of the window. The earlier primary inputs must agree across choices of probe for a given store. A source produced before the cut has the same value for every probe, even if the delivery happens later. [Pebbling.resident_before](Accounting/Pebbling.lean) proves that each resident value has this property.

To describe the results for n ≥ 1 possible probes, record the s resident bits and b delivered bits for the first probe. For each other probe, only the ℓ deliveries produced late enough to depend on it may need new values. Add k bits once for any additional input rule. The resulting budget is

```text
b_total = s + b + (n−1)ℓ + k  ≤  s + n b + k.
```

[Pebbling.probes](Accounting/Probes.lean) proves that at most 2^(b_total) different **vectors of local computations across all probes** are possible. This counts alternatives. Only one continuation needs to run. All responses under consideration must come from the named block by the relevant deadline.

**Why the counting proof works even when schedules vary.** Pick any legal schedule for this wiring. Its lists of gate addresses cover the fixed boundary. Read the values of those same gates in every comparison trace. This describes everything the fixed circuit could compute inside the block. The addresses are part of a mathematical description, and can differ from what another run transmitted. To infer a result from a *particular measured bit stream*, we still need the correspondence between transmitted bits and sources. See the [address example](Examples/Pebbling.lean). If different inputs can change the actual circuit, its placement, the local output rule or the choice of ports, include the selectors as explicit inputs or bound the additional alternatives separately.

#### When the circuit varies

Imagine an eight-byte store and an eight-bit cache. For each address, keep exactly the requested byte and discard the others. Every individual read works with no later traffic. Could the device prepare this cache before seeing the address? [Lean proves it cannot](../../evidence/Proofs/Examples/Cache.lean), even if it has the entire store at the preceding tick. The separate schedules are legal. They disagree about the contents of a single cache before the probe.

Across runs with different unrollings, compare what a device can observe using [one common step rule](PROGRAM.md#when-the-circuit-depends-on-the-inputs). A list of exactly s bits has at most 2^s possible values. If the receiver also observes a variable length between zero and s, the bound is

    V(s) = 1 + 2 + … + 2^s = 2^(s+1) − 1.

One optional bit really can leave three distinct states. [Examples.Local](Examples/Local.lean) realizes silence, zero and one. Slot identity, ordering instructions, bypass traffic and control that convey more than the ordered bit lists belong among the other inputs.

For a device holding at most s bits, a single incoming link carrying up to b bits per tick and a window of t ticks, let H count possibilities for all other inputs across the alternatives jointly. [The variable-circuit bounds](../../evidence/Proofs/Accounting/Memory.lean) give two necessary conditions for the eight-byte example.

| Claim on all stores | Necessary condition | What stays fixed |
|---|---|---|
| PoUS answers every possible address | 2^64 ≤ V(s) H V(b)^(8t) | One state before the address. Each probe can cause different later arrivals. |
| PoUB supplies a receipt with both valid openings | 2^16 ≤ V(s) H V(b)^t | One seed and one receipt before the position. Later openings may fetch data. |

The exponent 8t compares eight alternative executions. Only the selected address runs. For example, if the cache is empty, H = 1 and b = 1, five ticks per address give at most 3^40 alternatives, fewer than 2^64. Six ticks clear this counting test. That alone gives no construction. The receipt needs at least eleven ticks in the same example.

[Accounting.alternatives](Accounting/Capacity.lean) also accepts a joint count for the traffic. Use that sharper result when some of the deliveries are shared. A hardware argument must bind these ticks and the production of the response to the actual deadline. The attester clock alone does not specify that mapping.

#### PoUS

[Store.all_reads](../../evidence/Proofs/Accounting/Memory.lean) proves that a device answering **every address on every eight-byte store** satisfies

```text
64 ≤ s + b + 7ℓ + k.
```

A server with no incoming traffic or other help must hold at least 64 bits at the cut. A server receiving eight bits computed in response to the requested address may hold none. In [remote_help](Examples/Pebbling.lean) an outside device supplies just the selected bit of an eight-bit table. The chip starts empty. Its one delivered bit answers any address. The eight replies together can identify the table.

For imperfect success, [Accounting.storage](Accounting/Memory.lean) counts all choices of a fresh uniform address, including refusals. Vary the data and a second target across N distinct equally weighted pairs. When the target is recoverable as specified in the theorem, with q possible word values and 0 ≤ e < n, the joint success probability is bounded by

```text
(n−e−1)/n + ((e+1)/n) × min(1, 2^(b_total) × (nq+1)^e / N).
```

[Storage.correction](Accounting/Storage.lean) reconstructs a store with at most e missed answers using e address and replacement pairs. [Storage.fresh](Accounting/Space.lean) translates the resulting count to a single random address. For eight uniform bytes and b_total = 48, at most 2049/65536 of stores can have seven or more correct answers.

#### PoUB

Hold the seed fixed. First the prover sends one receipt. Only then is a position chosen. The window ends at receipt, so n = 1 and b_total = s + b + k. A later opening may fetch more information. [Store.receipts_fixed](../../evidence/Proofs/Accounting/Bandwidth.lean) proves that if both continuations work for the same receipt, that receipt contains both registered sketches. [Store.sketch_identifies](../../evidence/Proofs/Accounting/Sketch.lean) recovers one byte per position from the sketch given the other three.

[Store.all_receipts](../../evidence/Proofs/Accounting/Memory.lean) proves the [PoUB relation](../README.md#6-poub) for the early table. Applying [Requires.traffic](Protocols/PoUB.lean) shows that supporting both openings for **every eight-byte store** requires

```text
16 ≤ s + b + k.
```

This is a lower bound. The sketch may carry more information. With at most eight resident bits and no other help, at least eight deliveries are necessary. With a four-tick deadline the aggregate ingress limit must be at least two bits per tick. [Pebbling.delivered_le and required](Accounting/Probes.lean) derive b ≤ duration × rate for an aggregate limit, and the corresponding capacity bound for a device with one ingress. A physical deployment must justify the clocks and the mapping from elapsed time to ticks. [warm_cache](../../evidence/Proofs/Accounting/Consequences.lean) exhibits a prover answering from a resident copy with no fresh transfer.

[Accounting.bandwidth](../../evidence/Proofs/Accounting/Consequences.lean) gives the following probability bound for a fresh uniform position, uniform stores and an independent x-bit target recoverable by the receipt deadline given the store.

```text
min(1, 1/2 + 2^(b_total−16−x)/2).
```

At twelve available bits and no extra target this gives 17/32. If every store and target succeeds on both positions, [Store.necessary](../../evidence/Proofs/Accounting/Window.lean) gives b_total ≥ 16+x.

#### What the executable reference measures

The [fixed audit](../../evidence/Examples/Matrix/Memory.lean) reads addresses 1 and 6, uses seed 37 and always opens the four bytes at addresses 4, 5, 6 and 7. The [joint proof](../../evidence/Proofs/Accounting/Enforced.lean) assumes successful local memory checks and a readout of the replies from the actual block.

[Store.selected_eq and five_required](../../evidence/Proofs/Accounting/Fixed.lean) show that the two reads and the opening together reveal five distinct bytes. A block supplying these replies through the **last opening** for every store requires at least 40 bits of combined starting state, deliveries and other information. Byte 6 appears twice. [Store.five_suffice](../../evidence/Proofs/Accounting/Fixed.lean) proves that retaining these five bytes and filling the rest with zeros suffices for all three reply checks with on-time clocks. [The executable check](../../evidence/memory.lean) exercises the composed protocol on one store and flips a bit at each address in turn.

This 40-bit statement is about the joint information needed by the last reply. It gives no 40-bit residency requirement, no charge for earlier bandwidth and no full-period guarantee about the separate arithmetic prover. The stronger experiments above require fresh challenges. Use the appropriate bound for each window and avoid summing overlapping costs.

### Network

**Claim.** For the reference matrix period, select the devices X on the **receiving** side of a directed link over 32 ticks. Under the assumptions below, the successful local report check forces their incoming bits to be exactly the sixteen 16-bit commitments selected by [the network labels](../../evidence/Constructions/Link.lean), each at its specified tick. The mathematical connection is equality of ordered bit strings. It gives no identification of the gate that computed a commitment, the operation that used it or the developer’s internal route to the port.

| Step | Evidence or assumption | What follows in Lean |
|---|---|---|
| 1. Check the report | The local check succeeds on the report generated from the real observation for the same declaration. | [Link.measured](../../evidence/Constructions/Link.lean) gives the release grid and excludes overflow. Authentic delivery of that report is an assumption. |
| 2. Recover arrivals | The FIFO starts empty, serves one frame per tick when available, and latches overflow. Each occupied slot is followed by an empty slot. | [Link.exact](../../evidence/Proofs/Accounting/Release.lean) recovers the batches offered to the FIFO. Ticks 0,2,…,30 each carry one declared frame. The odd ticks carry none. The FIFO ends empty. |
| 3. Relate to C | [Matrix.sees](../../evidence/Proofs/Accounting/Network.lean) says the bit copies on the named link, in order at the receiving port, are exactly the batches observed before queuing. The hardware and attester use the same tick origin and resolution. | [Matrix.volume](../../evidence/Proofs/Accounting/Network.lean) counts 256 bits in the observed frames. This observation premise is a physical assumption. The attester and verifier remain external to C. |
| 4. Account for all incoming transfers | The chosen link is the only positive-capacity route entering X, and the schedule obeys its capacities. | [Pebbling.all_incoming](Accounting/Coverage.lean) and [Matrix.of_checks](../../evidence/Proofs/Accounting/Enforced.lean) prove the per-tick equality for the entire cut and count exactly 256 delivered bits, including repeats. |
| 5. Bound information | Use the same registration over n consecutive periods. Bound resident memory by s bits. Supply k bits describing any remaining input and address choices. | [Matrix.traffic_bound and receiver](../../evidence/Proofs/Accounting/Traffic.lean) bound the incoming bits and then the computed values in the receiving block. [Pebbling.coverage](Accounting/Coverage.lean) derives coverage from the legal moves and the address and input condition. |

**Several incoming routes.** If total ingress to X is bounded independently by B(t) bits in tick t, [Matrix.residual](../../evidence/Proofs/Accounting/Network.lean) gives

```text
bits entering through all other links in tick t + bits measured in tick t ≤ B(t).
```

For a shared limit of 24 bits per tick, a declared frame leaves room for at most eight other incoming bits in an even tick. A silent odd tick leaves all 24 available. The bound applies to physical volume. To count alternative histories one must also account for the choices of link, timing and lengths. An independent limit on the measured link alone gives no budget for another link.

At the port, the sixteen frames each contain one byte and eight blinding bits in a transparent reference encoding. Four of the sixteen frames are fixed by the same registration. The twelve remaining frames contribute at most 192 bits of variation per period, including the blinds. If registration has at most 2^r possible values over the comparison family, the bounds are

```text
payload delivered in the measured direction          256n bits
number of possible ordered incoming bit histories   ≤ 2^(r + 192n)
number of possible computed value vectors in S   ≤ 2^(s + r + 192n + k)
```

For two periods the payload is 512 bits. The exponent for incoming histories is 384 with fixed registration, 416 with [the reference constructor](../../evidence/Proofs/Accounting/Network.lean) that pads four bytes with zeros, or 448 with arbitrary 64-bit registration. These are upper bounds. A changing registration must be charged again. [An explicit port](../../evidence/Proofs/Examples/Port.lean) uses 256 source bits and 256 receiving gates, one link, no initial state and no side information. Lean proves the schedule legal for every payload and recovers the payload at the outputs.

### Where the argument stops

* **Timing.** [Link.backlog](../../evidence/Proofs/Accounting/Release.lean) gives two different arrival histories with identical releases for consecutive occupied slots. A frame can wait in the queue. The alternating schedule lets us infer arrivals here. The observation says nothing about sub-tick timing or earlier transmission at a remote sender.
* **Addresses.** In [Order.same_payload and different_results](Examples/Pebbling.lean) the sender holds (0,1) in one run and (1,0) in another. It sends the smaller bit first. Both runs deliver (0,1) on the only link and begin with empty receiver memory. The receiver uses the first *source* and gets different results. Selecting which source a bit supplies can itself convey information. Fix the correspondence, derive it from observations or charge it to k. The example isolates this issue in a two-bit channel.
* **Scope.** An outgoing declaration report cannot bound traffic coming into the developer's server. A second ingress, local random bits, queues at the start, unrecorded metadata or control decisions require explicit accounting. A measurement of just one port has a valid claim about that port even when the whole-block inference fails.
* **Meaning.** Equality with the declared payload establishes the observed communication. Any claim that a particular operation of C produced that payload for a particular purpose needs another argument. Proving a task bound still requires relating the receiver's possible values to what the task demands.

## How the claims compose

Fix the experiment, the feasible set 𝓗, the permitted sets 𝒞₊(w), the enforced set 𝓔, the prohibited set 𝒞₋ and each claim before interaction. Use one actual trace, one placement and one declaration message d per run. A correct sampled block can discharge a premise of another claim when both checks refer to the same block of Ĉ and the same inputs and outputs. For private declarations, [binding](Protocols/Commitment.lean) can establish that agreement.

[Security.composition](Composition.lean) gives the [combined bound](../../README.md#the-argument). Claims about an earlier challenge still require evidence fixed at the corresponding point in the history.

## Reproduce

Run `bash check.sh --proofs` with Lean 4.34.0 for the proof audit. Run `bash check.sh` for [the full check](../../check.sh), including the two-period and compiled matrix experiments. The [diagram](Blocks.html) uses the six selections in [Examples/Blocks.lean](Examples/Blocks.lean). See [the CPU checks](../../evidence/README.md#spot-with-the-plain-flock-verifier) for optional Flock interoperability experiments.

## When can a transfer replace computation?

The [two-period circuit](Examples/Tradeoff.lean) has one bit $x$ in memory. The chip receives two local salts $a,b$ over time. Its required tuple is

$$Z=(x, x\oplus a, x\oplus b).$$

Vary all three inputs independently. The same circuit must work on all eight choices. Fixing $a,b$ leaves two possible tuples, so one bit of new information suffices. Computing the tuple also costs work.

| Bits transferred | Minimum receiver gates with unrestricted messages | Minimum receiver gates with messages fixed by $x$ alone |
|---:|---:|---:|
| 0 | Impossible | Impossible |
| 1 | 2 | 2 |
| 2 | 1 | 2 |
| 3 | 0 | 2 |

**Unrestricted messages.** Send $x$ and as many of the XOR results as fit. The receiver computes the rest. Three distinct functions are missing from the local input wires, so every plan uses at least three deliveries and gates combined. With zero deliveries, the receiver cannot distinguish the two values of $x$. Lean proves the lower bounds and constructs all three feasible circuits. This comparison gives the sender the salts for free and ignores internal deadlines.

**Messages fixed by $x$.** Hold $x$ fixed and change a salt. Its XOR changes while every transmitted bit stays fixed. Neither XOR can be supplied directly, and two distinct functions require two gates. Sending $x$ once and computing both results attains the bound. Extra copies do not help. The [actual schedules](Examples/Pebbling.lean) either retain $x$ or fetch it again. Both obey the stronger bound even though the second delivery can happen later. What matters is what it can depend on.

**A receipt can cost less than its contents.** Suppose the receiver needs only a one-bit receipt $x\oplus a$. The sender can supply that bit directly if it knows $a$. Together with $a,b$ the receipt fixes all of $Z$. Yet one delivery and one gate cannot produce the entire tuple. [Lean checks](Examples/Tradeoff.lean) both facts in `receipt`. A claim about the cost of $Z$ must locate $Z$ or account for the work of recovering it.

**Mixed timing.** If only $h$ delivery positions can depend on the salts, [salted_work](Examples/Tradeoff.lean) proves $w+h\ge 2$ for receiver work $w$. For example, two copies of $x$ plus one salted answer still leave at least one gate. The same argument applies when the receiver already has $x$ and gets no new information about it. The unrestricted curve and the timing bound constrain the same gates. Take the stronger bound, never their sum.

**Hardware limits.** [Pebbling.deadline](Accounting/Tradeoff.lean) sums the per-tick operation and delivery limits over the same window. [The two schedules](Examples/Tradeoff.lean) both fit one gate and one incoming bit per tick. The bound forces a positive link rate even with unlimited local work. At one bit per tick over two ticks it also forces positive local work.

**Scope.** [Pebbling.receiver](Accounting/Tradeoff.lean) uses one circuit, placement and delivery schedule across runs. Count every input, including control and any other route. A claim about HBM specifically needs that boundary justified. For adaptive schedules, account for what the choices communicate and justify a common receiving algorithm. A proof about a short receipt alone does not locate its intermediate values. The proof here gives no production resealing price or conversion from Boolean gates to GPU time.

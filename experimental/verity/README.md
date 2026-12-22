# Verity Core

[One period](protocols/Verity.lean) publishes and checks a declaration, then runs a proof and a list of resource accounting protocols in parallel. Each receives a reference to the same declaration. The verifier combines their checks into one verdict.

## How circuits compose

A [circuit](circuits/Description.lean) computes outputs from inputs. [Composition](circuits/Composition.lean) wires values from one circuit into the next and returns the second circuit's outputs. For a block computing `y = B(x)`, connect `x` and `y` to a commitment circuit. The resulting circuit takes private inputs and randomness. Its requested outputs are the two public commitments. The proof system can treat it like any other circuit.

The [two-stage example](../evidence/Examples/SPOT.lean) uses the same commitment circuit twice. The prover evaluates it to send a message. The verifier later asks for a proof about a circuit containing that operation. The protocol fixes **which** commitments the proof must match and **when** they must be sent. Any computation the prover performs to make a commitment is part of its actual circuit $C_P$. The [security argument](../security/README.md#4-pouw) must justify claims about the device, timing or resources used.

For PoUW a salt can arrive as a protocol message and feed a calculation on a nominated product. For PoUB the prover sends a receipt before the attester chooses a position. A circuit can check consistency with that receipt. The order of the two messages and the attester’s clock reading still matter even if the circuit is correct.

## How parties compose

A protocol function builds a schedule before any private inputs arrive. Each entry specifies a round, sender, recipients, width and source. A source either computes a message from the sender’s input and earlier messages or requests fresh bits from that sender. A computed message can signal an abort on its route.

For example, a [proof of useful space](protocols/accounting/memory/PoUS.lean) with one read has three messages.

1. The memory attester sends the prover an address challenge.
2. The prover sends the requested word back to the memory attester.
3. The memory attester checks the response and its timing, then sends the verifier a one-bit report.

The verifier sees only the report. A [check](protocols/Spec.lean) contributes to the verdict without sending a message.

**Composition.** The default is sequential. Each message takes one round. Add a network report after the three messages above and the sequence takes four rounds. If the report is independent, the parent can use [`parallel`](protocols/Composition.lean) to schedule it alongside the address challenge. The same four messages now take three rounds.

Use `parallelAll` for a list of independent protocols. Use `parallelWith f a b` when the parent needs both results. It starts `a` and `b` together, combines the expressions they return with the pure function `f`, and resumes at the later finish. Combining expressions adds no message.

**Visibility.** All sends in a round happen before any receives. The prover can use the address only in a later round. Of the earlier messages, each function can read only those it explicitly references. Validation checks that its sender had access to each one.

**Periods.** A checkpoint closes a period. Place it after the parallel composition so the verdict covers all children. The compiler rejects a checkpoint inside either child. The next period can refer to earlier messages explicitly. Round numbers describe communication order. Measuring elapsed time requires a clock.

### What the compiler does

A [protocol function](protocols/Spec.lean) takes the schedule built so far and returns a result and the updated schedule. Ordinary function application supplies the constructions, parameters and parties. Sequential composition passes the result to the next function. For example, a parent can pass a reference to a commitment into two children without sending any more bits.

| Operation | Effect |
|---|---|
| Append a message | Allocate an address, record the route and source, advance one round and return a reference. `message?` and `challenge` choose the two kinds of source. |
| `advance` | Move to the next round. Appending a message does this automatically. Recursion also uses it to preserve an empty round. |
| `parallelWith` | Start two children together, give them distinct addresses and continue when both finish. |
| `check` | Conjoin a local test with the verifier’s other tests for this period. |
| `checkpoint` | Record when the verifier evaluates those tests and begin a new period. |

[`checkedMessage`](protocols/Composition.lean) sends a message to the verifier, adds a check and returns the reference. The declaration, PoUW opening and attester reports use this same pattern. Each construction supplies its own test. The [runtime laws](runtime/Laws.lean) show that the test and any later consumer read the same address.

[`build`](protocols/Composition.lean) closes the last period. After any optional rewrites, [`compile`](runtime/Runtime.lean) validates the schedule and extracts one party’s algorithm. The four familiar party names are [Verity defaults](protocols/Verity.lean). Each construction chooses its roles when it builds the schedule.

### How SPOT samples blocks

The parent gives [SPOT](protocols/proof/SPOT.lean) the commitments to the inputs and outputs of the stage-one blocks. Each stage has a sampling design. A design maps a random challenge to a subset of the eligible blocks.

1. The first challenge selects stage-one blocks. The prover commits to the remaining inputs and outputs of the stage-two blocks inside them.
2. A fresh challenge selects stage-two blocks for proof. The verifier derives the requested circuits and their public outputs from the fixed commitments and the two challenges.

The request is a local expression. Passing it to the base argument adds no message. `spotWith` passes the two challenges separately so the prover can select its witness without reading the verifier’s request. A malformed request fails the check. The [local correctness theorem](../security/README.md#3-spot) explains why each stage-two block must use the original commitment wherever it shares a value with its parent.

### Sharing a commitment

The parent can send a commitment once and pass its expression to each check. Each party using the expression must have sent or received every message it reads.

When two children send the same message, the parent can apply [`share`](protocols/Sharing.lean) to their joint schedule. Each pass can remove one computed message. Both sends must have the same round, sender, recipient list, width and dependencies. Lean must also prove the entries equal after erasing their own addresses. All readers of the duplicate then read the retained message. Fresh challenges stay separate, even with identical routes and widths. Losing the shared packet affects both uses.

The [SPOT and PoUW example](../evidence/Examples/Composition.lean) finds the pair automatically. The search leaves user functions folded. If sharing one pair makes a second pair equal, the parent can supply the [equality proof](../evidence/Examples/Exchange.lean) for the next pass. Compile each party and construct its challenge tape from the final schedule. If the parent kept a result `e` from `buildWith`, use `e.rename choice.address` after `share choice`. The [sharing laws](../security/Proofs/Protocols/Sharing.lean) cover these results as well as the scheduled checks.

In the [matrix example](../evidence/Examples/Shared.lean), SPOT selects a row and then a tile. PoUW samples a first-column tile independently. PoUB checks a timed pass over the store.

| What gets fixed | When | Who uses it |
|---|---|---|
| The registered right operand | The verifier sends its existing commitments before either challenge sequence | SPOT and PoUW check the same operand positions. The memory attester compares them with its registered store. |
| The results and both first-column products before peeling | After the work salt, before SPOT and PoUW sample | SPOT checks the selected tile. PoUW reuses the first-column commitments. |
| The second-column product before peeling in the selected row | Between SPOT challenges | SPOT alone |
| The pass receipt | After the memory seed, before the opening challenge and by the deadline | PoUB alone |

Fix a shared value by the earliest deadline any check imposes. If a required input arrives later, that schedule is impossible. Also check that each recipient may learn the commitment and any link between its uses. If two constructions encode the value differently, the parent must establish that both encodings refer to the same value. The [joint example](../evidence/joint/Products.lean) checks the conversion from opened BF16 rows to FP32 operands and the padded bytes used for storage.

## What each component supplies

| Component | What the protocol does | What the caller supplies |
|---|---|---|
| [Declaration](protocols/Verity.lean) | The prover publishes one declaration. The verifier checks it against setup. | The declaration and the check that binds its references to registered values |
| [Inference policy](protocols/policy/Inference.lean) | Counts operations and distinct charged sources per inference block | The partition, limits and registered primary inputs |
| [Proof of useful work (PoUW)](protocols/accounting/compute/PoUW.lean) | The prover sends an opening. The parent can check nominations with `checkNominations`. | Which subcircuits qualify, any salt and commitments, and how to verify the opening |
| [Proof of useful space (PoUS)](protocols/accounting/memory/PoUS.lean) | Repeats the address challenge and response, then reports one bit | Address selection, response algorithm and timed check |
| [Proof of useful bandwidth (PoUB)](protocols/accounting/memory/PoUB.lean) | The memory attester sends a seed, receives a pass receipt, selects a position with an opening challenge, checks the opening and reports one bit | How to compute each message and check the pass, including the receipt deadline |
| [Network accounting](../evidence/Constructions/Accounting/Network.lean) | The network attester reports observed traffic to the verifier | How to encode the observation and check it against declared traffic |

The inference policy and SPOT can partition the same circuit differently. A PoUW **nomination** identifies a subcircuit by its path in the declaration, independently of either partition.

### Recursion

[Recursion](protocols/proof/Recursion.lean) takes a two-party protocol with public verifier challenges and one decision. It preserves the rounds and replaces each prover reply with a [commitment](commitments/Commitment.lean). A reply can depend on challenges from earlier rounds only.

The parent supplies the outer parties. The outer verifier issues each fresh challenge directly. The inner verifier sees it at the corresponding inner address. [A simultaneous guess and challenge](../security/Proofs/Examples/Program.lean) illustrates why the prover can use only challenges from earlier rounds. Private exchanges with an attester can run alongside this proof.

The outer argument receives two functions.

* **Verifier.** Given the issued challenges and commitments, check that every supplied reply opens its commitment. Evaluate the inner decision on those challenges and replies. The witness can supply bits only at the committed addresses.
* **Reference prover.** Replay the inner prover with the input it had in each round. For a fixed witness, return the same input at each index. For a stream, the caller must retain or reconstruct the inputs used so far. A developer can supply the replies another way.

In the [changing-input example](../evidence/Examples/Composition.lean), the prover sends a bit in round 0, waits one round and sends another bit in round 2. Replaying with the latest bit twice would fail to open the first commitment whenever those bits differ. The test checks all four input pairs.

The [test argument](../evidence/Constructions/Recursion.lean) discloses the replies. A private construction still needs a proof system for this check and its own security argument.

## What runs

[Projection](protocols/Spec.lean) selects one party's outgoing functions, incoming routes and local decisions. [Local execution](runtime/Local.lean) defines how that party sends, receives and decides. The [runtime](runtime/Runtime.lean) supplies local inputs, fresh bits and transport. In Lean, a `ScheduledMessage` is one entry in the schedule and a `Packet` records its delivery or an explicit abort. The transport must authenticate messages, separate sessions and enforce deadlines.

At boundary $t$, the verifier has processed rounds $0$ through $t-1$. It decides using its last input before reading the next one. A check with no preceding rounds uses the setup input at zero. Checks within one period share the same verifier input at its boundary.

An explicit abort goes to that message's recipients. A missing or malformed delivery records a local fault. An independent memory check can finish even if the proof aborts. At each checkpoint the verifier records a positive, negative or incomplete verdict. Only a positive verdict counts as ⟨P,V⟩ = 1.

## Where to look next

* [Circuit descriptions](circuits/README.md) define what the parties can name and how a declaration grows.
* [Messages](protocols/Message.lean) carry fixed-width bits. [Encoding](protocols/Encoding.lean) packs words and bytes.
* The [routing laws](runtime/Laws.lean) establish which inputs can affect a response. The [security properties](../security/Properties/Period.lean) connect the verifier's decision to the [security argument](../security/README.md).
* [Concrete examples](../evidence/README.md) supply proof formats and device checks. The [matrix example](../evidence/Examples/Matrix/Period.lean) uses transparent proofs for testing.

Run `bash check.sh --review` from `experimental/` with Lean 4.34.0. For the space and bandwidth derivations, keep `evidence/` in the checkout and run `bash check.sh --accounting`.

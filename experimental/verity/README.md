# Verity Core

Read [one period](protocols/Verity.lean) from top to bottom. **Registration** fixes values at setup. The prover then sends a **declaration** for the period. SPOT, compute accounting and network accounting use that same message. The memory attester can proceed independently. At the end of the period the verifier combines the checks into one **verdict**.

## How parties compose

Write a protocol as a sequence of messages. Each message has a sender, recipients and a pure function that computes its contents from available inputs, including any fresh randomness. The construction fixes the order and widths. The parties supply their own inputs when they run.

For example, a [proof of useful space](protocols/accounting/memory/PoUS.lean) with one read has three messages.

1. The memory attester sends the prover an address challenge.
2. The prover sends the requested word back to the memory attester.
3. The memory attester checks the response and its timing, then sends the verifier a one-bit report.

The verifier sees only the report. A [check](protocols/Spec.lean) contributes to the verdict without sending a message.

**Composition.** The default is sequential. Each message takes one round. Add a network report after the three messages above and the sequence takes four rounds. If the report is independent, the parent can use [`parallel`](protocols/Composition.lean) to schedule it alongside the address challenge. The same four messages now take three rounds.

**Visibility.** All sends in a round happen before any receives. The prover can use the address only in a later round. Of the earlier messages, each function can read only those it explicitly references. Validation checks that its sender had access to each one.

**Periods.** A checkpoint closes a period. The next period can refer to earlier messages explicitly. Round numbers describe communication order. Measuring elapsed time requires a clock.

### How SPOT samples blocks

Each [SPOT](protocols/proof/SPOT.lean) stage has a partition into blocks and a sampling design. Each stage-two block lies inside a single stage-one block. Before sampling, the prover commits to the values at the boundaries of all stage-one blocks.

1. **Stage one.** The verifier sends a random challenge that selects stage-one blocks. Within those blocks, the prover commits to the remaining boundary values of the stage-two blocks.
2. **Stage two.** A fresh challenge selects stage-two blocks within the sampled stage-one blocks. The proof must establish that their outputs follow from their inputs and that the boundary values agree with the commitments.

The parent supplies the initial commitment and the function that derives the proof request from the declaration, both challenges and the intervening commitment. Passing the request to the proof protocol adds no message.

## What each component supplies

| Component | What the protocol does | What the caller supplies |
|---|---|---|
| [Declaration](protocols/Declaration.lean) | The prover publishes one declaration. The verifier checks it against setup. | The declaration and the check that binds its references to registered values |
| [Inference policy](protocols/policy/Inference.lean) | Counts operations and distinct charged sources per inference block | The partition, limits and registered primary inputs |
| [Proof of useful work (PoUW)](protocols/accounting/compute/PoUW.lean) | The prover sends an opening. The parent can check nominations with `checkNominations`. | Which subcircuits qualify, any salt and commitments, and how to verify the opening |
| [Proof of useful space (PoUS)](protocols/accounting/memory/PoUS.lean) | Repeats the address challenge and response, then reports one bit | Address selection, response algorithm and timed check |
| [Proof of useful bandwidth (PoUB)](protocols/accounting/memory/PoUB.lean) | The memory attester sends a seed, receives a pass receipt, selects a position with an opening challenge, checks the opening and reports one bit | How to compute each message and check the pass, including the receipt deadline |
| [Network accounting](protocols/accounting/network/Network.lean) | The network attester reports observed traffic to the verifier | How to encode the observation and check it against declared traffic |

The inference policy and SPOT can partition the same circuit differently. A PoUW **nomination** identifies a subcircuit by its path in the declaration, independently of either partition.

[Recursion](protocols/proof/Recursion.lean) transforms a two-party protocol with public verifier challenges and one decision. It replaces each inner prover response with a [commitment](commitments/Commitment.lean). The outer argument must check the openings and the inner decision. Only this transformation requires the reference prover to reproduce its private responses.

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

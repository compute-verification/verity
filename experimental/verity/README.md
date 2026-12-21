# Verity Core

Start with [one period](protocols/Verity.lean). The prover publishes a declaration once. The verifier checks it against its setup information. SPOT, compute accounting and network accounting all refer to that same message. The memory attester can run independently. The protocol functions live in the Lean namespace `Exchange`.

A construction is a function. Its arguments choose the other constructions and fix public parameters such as message widths. Building the protocol produces a schedule of pure message functions, their routes and the verifier's checks. Each party supplies its own inputs when it runs.

## How parties compose

[The protocol specification](protocols/Spec.lean) assigns each message an index, a width, a round, a sender and recipients. A function can read just the earlier messages referenced by its expression. Validation checks both timing and visibility. To give another party a private result, the parent must arrange a message to that party.

[Composition](protocols/Composition.lean) appends rounds in sequence or starts two children at the same round with distinct indices. In each round, all parties send before any party receives. The next step begins when the longer child ends. A checkpoint closes a period. A subsequent period can refer to earlier messages explicitly.

### How SPOT samples blocks

Each [SPOT](protocols/proof/SPOT.lean) stage has a partition into blocks and a sampling design. Each stage-two block lies inside a single stage-one block. Before sampling, the prover commits to the values at the boundaries of all stage-one blocks.

1. **Stage one.** The verifier sends a random challenge that selects stage-one blocks. Within those blocks, the prover commits to the remaining boundary values of the stage-two blocks.
2. **Stage two.** A fresh challenge selects stage-two blocks within the sampled stage-one blocks. The proof must establish that their outputs follow from their inputs and that the boundary values agree with the commitments.

The parent supplies the initial commitment and the function that derives the proof request from the declaration, both challenges and the intervening commitment. Passing the request to the proof protocol adds no message.

## What each component supplies

| Component | What the code fixes | What the caller supplies |
|---|---|---|
| [Registration](protocols/Registration.lean) | One declaration and a check against the verifier's input | The setup information and the check that binds the declaration to it |
| [Inference policy](protocols/policy/Inference.lean) | How to count operations and distinct charged inputs per block | Registration, partition and limits |
| [Proof of useful work](protocols/accounting/compute/PoUW.lean) | A check on nominated subcircuits and a protocol for an opening | Which operations qualify and how to verify the opening |
| [Proof of useful space](protocols/accounting/memory/PoUS.lean) | The memory attester challenges the prover and reports one bit | The queries, response algorithm and timed check |
| [Proof of useful bandwidth](protocols/accounting/memory/PoUB.lean) | Seed, commitment, challenge, opening and one bit from the memory attester | How to compute each message and check the data and timing |
| [Network accounting](protocols/accounting/network/Network.lean) | The network attester reports to the verifier | The observation and the check against the declared traffic |

[Recursion](protocols/proof/Recursion.lean) transforms a two-party protocol with public verifier challenges and one decision. It replaces inner replies with [commitments](commitments/Commitment.lean). The outer argument must check the openings and the inner decision. Only this transformation requires the reference prover to reproduce its private replies.

## What runs

[Projection](protocols/Spec.lean) selects one party's outgoing functions, incoming routes and local decisions. [Local execution](runtime/Local.lean) defines how that party sends, receives and decides. The [runtime](runtime/Runtime.lean) supplies local inputs, fresh bits and transport. The transport must authenticate messages, separate sessions and enforce deadlines.

At boundary $t$, the verifier has processed rounds $0$ through $t-1$. It decides using its last input before reading the next one. A check with no preceding rounds uses the setup input at zero. Checks within one period share the same verifier input at its boundary.

An explicit abort goes to that message's recipients. A missing or malformed delivery records a local fault. An independent memory audit can finish even if the proof aborts. At each checkpoint the verifier distinguishes an incomplete decision, a negative decision and a positive one. Only the last counts as ⟨P,V⟩ = 1.

## Where to look next

* [Circuit descriptions](circuits/README.md) define what the parties can name and how a declaration grows.
* [Messages](protocols/Message.lean) carry fixed-width bits. [Encoding](protocols/Encoding.lean) packs words and bytes.
* The [routing laws](runtime/Laws.lean) establish which inputs can affect a response. The [security properties](../security/Properties/Period.lean) connect the verifier's decision to the [security argument](../security/README.md).
* [Concrete examples](../evidence/README.md) supply proof formats and device checks. The [matrix example](../evidence/Examples/Matrix/Period.lean) uses transparent proofs for testing.

Run `bash check.sh --review` from `experimental/` with Lean 4.34.0. For the space and bandwidth derivations, keep `evidence/` in the checkout and run `bash check.sh --accounting`.

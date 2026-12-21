# Verity Core

Read [Protocols](Exchange/Protocols.lean) first. A construction is a function. Supply the other constructions and public parameters to obtain a fixed sequence of pure message functions, their routes and the verifier's checks. Each party supplies its local inputs when it runs.

## How parties compose

Here is one way to assemble a period. The parent publishes one declaration and checks registration and policy against the verifier’s setup input. The sampling, work and network protocols refer to the same message. An independent memory audit uses its own inputs.

```lean
import verity.Exchange.Protocols
open Exchange Verity

def period {I : Inputs} {S : Type} {w a n b : Nat}
    (declare : I prover → Message w)
    (valid : Bits w → I verifier → Bool)
    (commit : Bits w → Bits a → I prover → Message n)
    (derive : Bits w → Bits a → Bits n → Bits b → Option S)
    (prove : Expr (Option S) → Script I Unit)
    (work link : Expr (Bits w) → Script I Unit)
    (storage : Script I Unit) : Script I Unit := do
  let d ← publish (pure declare)
  check (valid <$> d)
  let audit : Script I Unit := do
    let request ← spot a b (commit <$> d) (derive <$> d)
    prove request
  parallel audit (parallel (work d) (parallel (link d) storage))
```

`I` gives the input type for each party. `S` is the statement requested from the proof protocol. The natural numbers fix message widths. The public parameters and supplied functions fix the schedule before anybody sees private inputs. This ordering is one choice. A protocol that needs a salt before the declaration can issue the challenge first.

1. The verifier sends random bits. The prover uses them to select a group and sends a commitment. The verifier sends fresh bits for the second selection.
2. Both stages and the intervening commitment feed one expression for the request. The parent chooses the earlier information available to `derive`. Passing the expression adds no message.
3. The supplied proof protocol contributes its own messages and checks against that request. Its number of replies and their encoding are its own choices. SPOT checks that a request exists.

[Schedule](Exchange/Schedule.lean) assigns each message an index, width, round, sender and recipients. A reference is local to one build. An expression records exactly which earlier messages its function can read. Validation checks both timing and visibility. To give another party a private result, the parent must explicitly send it.

Sequential composition appends rounds. Parallel children start at the same round and use distinct indices. Both send before either receives. The next step begins when the longer child ends. A checkpoint records a verifier decision. The next period can refer explicitly to earlier messages.

## What runs

[Projection](Exchange/Schedule.lean) selects one party's outgoing functions, incoming routes and local decisions. [Runtime](Exchange/Runtime.lean) supplies local inputs, fresh bits and transport. Authentication, session separation and deadlines are transport obligations.

An explicit abort goes to that message's recipients. A missing or malformed delivery records a local fault. A memory audit with independent inputs can finish even if the proof aborts. At a checkpoint the verifier distinguishes an incomplete decision, a negative decision and a positive one. Only the last counts as ⟨P,V⟩ = 1.

[Recursion](Exchange/Recursion.lean) transforms a two-party protocol with public verifier challenges and one decision. It replaces inner replies with commitments and passes the opening and decision checks to an outer argument. Replay is specific to this transformation.

## What to review

| Question | Where to look |
|---|---|
| Which inputs can affect a response? | [Routing laws](Exchange/Laws.lean) |
| What does a message contain? | [Bits and messages](Message/Basic.lean) |
| How do protocols refer to the same computation? | [Circuit descriptions](Circuit/Basic.lean), [queries](Circuit/Query.lean) and [growth](Circuit/Growth.lean) |
| What connects the verifier to its claims? | [Policy](../security/Properties/Policy.lean) and [SPOT](../security/Properties/SPOT.lean) |
| How can a developer supply a different prover? | [Program](../security/Definitions/Computation.lean) and [realization of a complete exchange](../security/Properties/Computation.lean) with [causality proof](../security/Proofs/Computation.lean) |

The [security definitions](../security/Definitions/README.md) state the obligations. In particular, passing a statement into a proof protocol leaves the cryptographic proof of that statement as a separate obligation.

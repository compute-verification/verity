# Exchange

Use [Verity Core](../verity/README.md) for new protocols. This directory preserves the scheduler used by the following callers.

* [Prover replay](../security/Properties/Computation.lean) and the [period theorem](../security/Proofs/Period.lean) use packet delivery, simultaneous sends and checkpoint decisions. The round model releases a message at its use. Moving this argument requires checking what an arbitrary prover knows before each output.
* [SPOT](../security/Properties/SPOT.lean) and the [sharing laws](../security/Proofs/Protocols/Sharing.lean) refer to expressions and packet addresses in this scheduler. Core shares a declaration by passing one message to several children.
* The [integration checks](../evidence/README.md) still use Exchange for their fixed-width packet formats and explicit recipients. The [four-party example](../evidence/Examples/Rounds/Period.lean) exercises the current implementation independently.

The full check builds both sets of callers. The Core build has no dependency on this directory.

## Sharing a commitment

The [sharing pass](Sharing.lean) removes a duplicate computed message only when sender, recipients, width, timing and dependencies agree and Lean proves equality after erasing the messages' own addresses. The [example](../evidence/Examples/Composition.lean) exercises this with SPOT and PoUW. Fresh challenges remain independent.

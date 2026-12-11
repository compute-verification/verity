module

public import Properties.Spec.Sound
public import Properties.Composition
public import CoreOnsite

/-!
# PoUB's spec is sound for PoUB's run

`Bandwidth.spec` is PoUB's P2 run by its own rounds (`Poub.P2RunSpec.spec`) under PoUB's check
(`Poub.P2Protocol.protocol`), as on site's list holds it (`Core.Onsite.bandwidth`). `Bandwidth.RunHeld`: the verifier
holds a message at each of its places of the order (`VerifierAt`), the run's id it flipped, the evidence the prover
relayed and the memory attester's commitment to its coins and openings of them; the case the last round reads off them
(`Poub.P2RunSpec.case` at `heldOf`) decodes under PoUB's decoders to what PoUB's check accepts
(`Properties.Composition.DecodedAccepted`), and what the check publishes is the statement at a span within the
statement's (`Poub.P2RunSpec.within`). It says the check accepted and what it published, and no more. `Bandwidth.Holds`:
the spec is sound at 0 for `RunHeld` of its run up to its bit, at every parameters, statement, device family and fuel.
`Bandwidth.OnsiteHolds`: so is on site's spec, which says the list's statement first, for PoUB's run inside the list's
run inside it, at the parameters PoUB's entry takes from that statement and on the outputs it states for PoUB. Each
holds on every device, so it says nothing of who signed the session, of time on a real clock, or that the store's bytes
were read.
-/

@[expose] public section

namespace Properties.Onsite.Bandwidth

open Core Core.Spec
open Lean (Json)
open _root_.Poub

/-- **PoUB's run as a spec**, under PoUB's check. -/
abbrev spec : Spec := P2RunSpec.spec P2Protocol.protocol

/-- The verifier's places of PoUB's order at `pp`: the run's id, which it flips, the evidence, which the prover
relays to it, and the memory attester's commitment to its coins and its openings of them, which it sends it. -/
def VerifierAt (pp : P2RunSpec.Params) (k : Nat) : Prop :=
  match (P2RunSpec.layout pp.auditor)[k]? with
  | some .id | some .commit | some .evidence | some .opened => True
  | _ => False

instance decidableVerifierAt (pp : P2RunSpec.Params) (k : Nat) : Decidable (VerifierAt pp k) := by
  unfold VerifierAt
  split <;> infer_instance

/-- What the verifier holds of the log `L` at the places of PoUB's order at `pp`: the message at each of its places
(`VerifierAt`), nothing at the others. -/
def heldOf (pp : P2RunSpec.Params) (L : Log) : Held :=
  (Array.range (P2RunSpec.layout pp.auditor).size).map fun k =>
    if VerifierAt pp k then (L.message k).map fun e => ⟨e.bytes, e.time⟩ else none

/-- **What PoUB's run establishes**: the verifier holds a message of `run` at each of its places (`VerifierAt`); the
case the last round reads off them (`P2RunSpec.case` at `heldOf`) is the check's parameters, the registration and the
evidence, which decode under PoUB's decoders to what PoUB's check accepts; and what the check publishes on them is the
statement `x` at a span within the statement's (`P2RunSpec.within`). -/
def RunHeld (pp : P2RunSpec.Params) (x : Json) (run : Run) : Prop :=
  (∀ k, VerifierAt pp k → ∃ e, (run.log.of .verifier).message k = some e) ∧
    ∃ params registration evidence : ByteArray,
      P2RunSpec.case pp (heldOf pp (run.log.of .verifier)) = .ok (params, registration, evidence) ∧
      Properties.Composition.DecodedAccepted P2Protocol.protocol params registration evidence ∧
      P2RunSpec.within (P2Protocol.protocol.answer params registration evidence).protocol
        (Core.Protocol.outputs (P2Protocol.protocol.answer params registration evidence)) x = .ok ()

/-- **PoUB's spec is sound at 0** for `RunHeld` of its run up to its bit, on every device family and for every
fuel. -/
def Holds : Prop :=
  ∀ (pp : P2RunSpec.Params) (x : Json) (device : Party → Nat → Capabilities) (fuel : Nat),
    spec.SoundFor pp x device fuel (fun run => RunHeld pp x (resultOf run.log)) 0

/-- **What on site's run establishes of PoUB**: the verifier holds the statement `x` the prover said, read at place 0,
PoUB's parameters are `pp` with what they take from `x` (`Core.Composition.Entry.paramsIn`), and `RunHeld` at them, on
the outputs `x` states for PoUB, holds of what the run holds inside the list's run, at place 2, inside PoUB's, at
place 4. -/
def OnsiteHeld (pp : Json) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.ListStatement.read e.bytes = .ok x ∧
    ∃ q, Core.Onsite.bandwidth.paramsIn pp (x.stated Core.Onsite.bandwidth.hosted.spec.id) = .ok q ∧
      RunHeld q (x.stated Core.Onsite.bandwidth.hosted.spec.id).outputs { log := (run.log.inside 2).inside 4 }

/-- **On site's spec is sound at 0** for `OnsiteHeld` of its run, on every device family and for every fuel. -/
def OnsiteHolds : Prop :=
  ∀ (pp : Core.Onsite.list.spec.Params) (x : Core.Onsite.list.spec.Statement) (device : Party → Nat → Capabilities)
    (fuel : Nat),
    Core.Onsite.list.spec.SoundFor pp x device fuel (fun run => OnsiteHeld pp.2.2.2.2.1 run) 0

end Properties.Onsite.Bandwidth

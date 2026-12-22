import evidence.legacy.Constructions.Flock.Protocol
import evidence.legacy.Runtime
import security.Definitions.Composition

namespace Verity.Properties
open Exchange

/-- Appending Flock preserves every earlier check. Both proof frames
    must verify against the parent's request on this same history. -/
def Flock {I : Exchange.Inputs} {S : Type} {n : Nat} {v : Party} (sender : Party)
    (frame : Fin 2 → I sender → Option (Bits n))
    (verify : S → Bits n → Bits n → Bool) (request : Expr (Option S))
    (prior : Exchange.Builder I v) : Prop :=
  let p := ((Exchange.flock sender frame verify request).run prior).2
  ∀ h x, (p.pending.run h).any (· x) = true →
    (prior.pending.run h).any (· x) = true ∧
    ∃ s a b, request.run h = some (some s) ∧
      lookup h ⟨prior.messages.size,n⟩ = some a ∧
      lookup h ⟨prior.messages.size + 1,n⟩ = some b ∧ verify s a b = true

/-- Close the period immediately after Flock. Soundness of the supplied
    verifier on these two frames remains an explicit premise. -/
def FlockAtCheckpoint {I : Exchange.Inputs} {S : Type} {n : Nat} {v : Party} (sender : Party)
    (frame : Fin 2 → I sender → Option (Bits n))
    (verify : S → Bits n → Bits n → Bool) (request : Expr (Option S))
    (prior : Exchange.Builder I v) (claim : S → Prop) : Prop :=
  let p := ((Exchange.flock sender frame verify request).run prior).2
  let endpoint := (checkpoint.run p).2.toProtocol.project v
  ∀ (state : State) (x : I v),
    (∀ s a b, lookup state.history ⟨prior.messages.size,n⟩ = some a →
      lookup state.history ⟨prior.messages.size + 1,n⟩ = some b →
      verify s a b = true → claim s) →
    Security.Proves (request.run state.history).join claim
      ((endpoint.decide p.rounds x state).verdict = some true)

end Verity.Properties

import evidence.Constructions.Flock.Protocol
import verity.Exchange.Runtime
import security.Definitions.Protocols.SPOT

namespace Verity.Properties
open Exchange

/-- Appending Flock preserves every earlier check. Both proof frames
    must verify against the parent's request on this same history. -/
def Flock {I : Exchange.Inputs} {S : Type} {n : Nat}
    (frame : Fin 2 → I prover → Option (Bits n))
    (verify : S → Bits n → Bits n → Bool) (request : Expr (Option S))
    (prior : Exchange.Builder I verifier) : Prop :=
  let p := ((Exchange.flock frame verify request).run prior).2
  ∀ h x, (p.pending.run h).any (· x) = true →
    (prior.pending.run h).any (· x) = true ∧
    ∃ s a b, request.run h = some (some s) ∧
      lookup h ⟨prior.messages.size,n⟩ = some a ∧
      lookup h ⟨prior.messages.size + 1,n⟩ = some b ∧ verify s a b = true

/-- Close the period immediately after Flock. Soundness of the supplied
    verifier on these two frames remains an explicit premise. -/
def FlockAtCheckpoint {I : Exchange.Inputs} {S : Type} {n : Nat}
    (frame : Fin 2 → I prover → Option (Bits n))
    (verify : S → Bits n → Bits n → Bool) (request : Expr (Option S))
    (prior : Exchange.Builder I verifier) (claim : S → Prop) : Prop :=
  let p := ((Exchange.flock frame verify request).run prior).2
  let v := (checkpoint.run p).2.toProtocol.project verifier
  ∀ (state : State) (x : I verifier),
    (∀ s a b, lookup state.history ⟨prior.messages.size,n⟩ = some a →
      lookup state.history ⟨prior.messages.size + 1,n⟩ = some b →
      verify s a b = true → claim s) →
    Security.Proves (request.run state.history).join claim
      ((v.decide p.rounds x state).verdict = some true)

end Verity.Properties

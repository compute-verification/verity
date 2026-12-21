import verity.Semantics.Parties
namespace Verity
open Party

/-- The memory verifier's session identifier is one send. The transport
    must deliver the same payload to both recipients. -/
theorem session (n : Nat) (m : Message n) :
    let s := Schedule.send verifier [attester 0, prover] n
    s.visible prover m = m.get ∧ s.visible (attester 0) m = m.get ∧ s.visible (attester 1) m = () := by
  exact ⟨rfl,rfl,rfl⟩

namespace Parties
variable {O : Inputs} {S W V I Key Value : Type}

/-- If both parties derive s, the child gets exactly s and its selected witness. -/
theorem projected (project : S → W → V) (b : Protocol O (Parties S V) Done)
    (s : S) (w : W) (t : b.order.Tape O) :
    (prove project b).play (inputs (some s) w) t =
      b.play (inputs s (project s w)) t := by
  unfold Protocol.play
  apply congrArg (fun f => b.order.play f t)
  funext p
  cases p <;> rfl

/-- For the same statement and observations, changing unrequested data
    changes no message of the proof. Repeated addresses are allowed. -/
theorem scope (address : S → I → Key) (b : Protocol O (Parties S (I → Value)) Done)
    (s : S) (x y : Key → Value) (t : b.order.Tape O)
    (same : ∀ i, x (address s i) = y (address s i)) :
    let child := prove (fun st w => w ∘ address st) b
    child.play (inputs (some s) x) t =
      child.play (inputs (some s) y) t := by
  let project : S → (Key → Value) → I → Value := fun st w => w ∘ address st
  have h : project s x = project s y := funext same
  exact (projected project b s x t).trans (by rw [h]; exact (projected project b s y t).symm)

end Parties
end Verity

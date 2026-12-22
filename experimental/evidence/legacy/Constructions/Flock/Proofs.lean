import evidence.legacy.Laws
import evidence.legacy.Constructions.Flock.Properties

namespace Verity.Properties
open Exchange
variable {I : Exchange.Inputs} {S : Type} {n : Nat} {v : Party} (sender : Party)
    (frame : Fin 2 → I sender → Option (Bits n))
    (verify : S → Bits n → Bits n → Bool) (request : Expr (Option S))
    (prior : Exchange.Builder I v)

theorem flock : Flock sender frame verify request prior := by
  intro h x yes
  let one := (message? sender [v] (pure (frame 0))).run prior
  let two := (message? sender [v] (pure (frame 1))).run one.2
  let test := ((fun s a b (_ : I v) => verifyFlock verify s a b) <$> request <*> one.1 <*> two.1)
  obtain ⟨before,ok⟩ := (check_iff two.2 test h x).mp yes
  refine ⟨before,?_⟩
  dsimp only [test] at ok
  rw [Expr.run_apply,Expr.run_apply,Expr.run_map] at ok
  have left : one.1.run h = lookup h ⟨prior.messages.size,n⟩ := rfl
  have right : two.1.run h = lookup h ⟨prior.messages.size + 1,n⟩ := by
    change lookup h ⟨(prior.messages.push _).size,n⟩ = _
    rw [Array.size_push]
  rw [left,right] at ok
  cases e : request.run h with
  | none => simp_all
  | some s =>
    cases s <;> cases a : lookup h ⟨prior.messages.size,n⟩ <;>
      cases b : lookup h ⟨prior.messages.size + 1,n⟩ <;> simp_all [verifyFlock]

theorem flock_at_checkpoint (claim : S → Prop) :
    FlockAtCheckpoint sender frame verify request prior claim := by
  intro state x sound yes
  have ok := at_checkpoint _ _ _ yes
  obtain ⟨_,s,a,b,chosen,left,right,checked⟩ :=
    flock sender frame verify request prior state.history x ok
  exact ⟨s, by rw [chosen]; rfl, sound s a b left right checked⟩

end Verity.Properties

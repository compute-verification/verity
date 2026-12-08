module

public import Properties.Spec.Entry
public import Proofs.Properties.Spec.Walk

/-!
# A spec on another statement, and with a last round that also holds more: the proofs

`S.on S.id each` is `S` at the statement `each` gives, in its game too (`onSound`). The verifier's walk of `O.also`
is that of `O` but at the last round, whose check accepts only where `O`'s does (`walk_also`); that is `alsoAccepted`.
-/

@[expose] public section

namespace Core.Spec

open Properties.Spec.Loop

theorem onSound : OnSound := fun _ _ _ _ _ _ _ _ _ h => h

/-- Where the verifier's walk of `O.also extra` accepts, its walk of `O` accepts at the same place. -/
theorem walk_also (d : Device) (extra : View Unit → Flock.V Unit) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (place : Nat),
      (O.also extra).walk .verifier d id parties () M h w = .output [] place (.ok ()) →
        O.walk .verifier d id parties () M h w = .output [] place (.ok ()) := by
  induction O with
  | round m next ih =>
    intro id parties M h w place hw
    rw [Order.also, walk_round] at hw
    rw [walk_round]
    by_cases hh : m.holds .verifier
    · simp only [hh, Bool.not_true, Bool.false_eq_true, ite_false] at hw ⊢
      rcases w with _ | ⟨wake, senders⟩
      · cases hs : m.step .verifier d id parties () M h with
        | move mv => simp only [hs] at hw ⊢; exact hw
        | on read L H => simp only [hs] at hw ⊢; exact ih read _ _ _ _ _ _ hw
      · exact hw
    · simp only [hh, Bool.not_false, ite_true] at hw ⊢
      exact ih none _ _ _ _ _ _ hw
  | run rid input rparties inner next _ ihn =>
    intro id parties M h w place hw
    rw [Order.also, walk_run] at hw
    rw [walk_run]
    cases hi : innerOf d rid rparties inner (M.inside h.size) <;> simp only [hi] at hw ⊢
    all_goals first | exact hw | exact ihn _ _ _ _ _ _ hw
  | last check =>
    intro id parties M h w place hw
    rw [Order.also, walk_last] at hw
    rw [walk_last]
    rcases w with _ | ⟨wake, senders⟩
    · simp only [lastMove_verifier] at hw ⊢
      split at hw
      · exact hw
      · simp only [Move.output.injEq, true_and] at hw ⊢
        obtain ⟨hp, hw⟩ := hw
        refine ⟨hp, ?_⟩
        split at hw
        · exact hw
        · cases hc : check { given := (), held := h, randomness := .empty, now := d.now, kept := d.kept id } with
          | error _ => rw [hc] at hw; cases hw
          | ok u => rfl
    · exact hw

theorem alsoAccepted : AlsoAccepted := by
  intro S extra pp x log ⟨held, d, place, τ, hheld, hb⟩
  exact ⟨held, d, place, τ, hheld, walk_also d _ (S.order pp x) _ _ _ _ _ _ hb⟩

end Core.Spec

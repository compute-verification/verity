import constructions.Break.Collision
import security.Proofs.Finite

/-! The one counting lemma: an event on which the finder returns a break happens at most as often as
    the finder succeeds. COUNT over any sequence of runs. Mathlib-free. -/
set_option autoImplicit false
namespace Constructions.Break
open Verity

variable {Run B : Type}

/-- **The bad accepted runs are at most the runs on which the finder succeeds.** COUNT over `runs`. If
    every accepted run with `bad` makes the finder return a break, then `accepted ∧ bad` holds on at
    most as many runs as the finder succeeds on. No assumption. -/
theorem Finder.count (f : Finder Run B) (runs : List Run) (accepted bad : Run → Prop)
    (returns : ∀ w ∈ runs, accepted w → bad w → f.Finds w) :
    hits runs (fun w => accepted w ∧ bad w) ≤ hits runs f.Finds := by
  rw [hits.restrict runs (fun w => accepted w ∧ bad w)]
  exact hits.mono runs fun w ⟨mem, yes, b⟩ => returns w mem yes b

/-- **With a number**: if the finder succeeds on at most κ of the runs, so does `accepted ∧ bad`.
    COUNT; break returned, bounded by the finder's success κ. -/
theorem Finder.count_le (f : Finder Run B) (runs : List Run) (accepted bad : Run → Prop) {κ : Nat}
    (returns : ∀ w ∈ runs, accepted w → bad w → f.Finds w) (succeeds : hits runs f.Finds ≤ κ) :
    hits runs (fun w => accepted w ∧ bad w) ≤ κ :=
  Nat.le_trans (f.count runs accepted bad returns) succeeds

/-- **A count that excludes a break gains the finder's κ as its error term.** COUNT. Whatever bounds the
    runs of `event` on which the finder returns nothing bounds every run of `event`, plus the runs on
    which it succeeds. -/
theorem Finder.charge (f : Finder Run B) (runs : List Run) (event : Run → Prop) {k κ : Nat}
    (clean : hits runs (fun w => event w ∧ ¬f.Finds w) ≤ k) (succeeds : hits runs f.Finds ≤ κ) :
    hits runs event ≤ k + κ :=
  Nat.le_trans (hits.split runs (b := fun w => event w ∧ ¬f.Finds w) (c := f.Finds)
    fun w yes => (Classical.em (f.Finds w)).elim .inr fun no => .inl ⟨yes, no⟩) (Nat.add_le_add clean succeeds)

/-- A finder through a reduction succeeds at most as often as the finder it reduces. COUNT. -/
theorem Finder.map_le {B' : Type} (f : Finder Run B) (reduce : B → Option B') (runs : List Run) :
    hits runs (f.map reduce).Finds ≤ hits runs f.Finds :=
  hits.mono runs fun w found => by
    simp only [Finder.Finds, Finder.map] at found ⊢
    cases h : f w <;> simp_all

end Constructions.Break

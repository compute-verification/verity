import Proofs.Core.Game.Flip
import constructions.Common.Break

/-!
# A construction's finder is the deployed tree's

`constructions/Common/Break.lean` returns a break as data, from a finder over one sequence of runs, and counts how often
it succeeds. Here a finder whose breaks are collisions of a hash that SHA-512 factors through, played on a
uniformly drawn run, is a `Claims.Finder` (`Finder.claims`), and its share of the runs is its `F.Pr H`
(`pr_claims`). So a library's κ, a bound on `hits runs (Finder.Finds f)`, is `runs.length` times the quantity
`Claims.StrictBirthday`, `Claims.ExpectedCR` and Flock's `FindersBelow` bound.
-/

namespace Verity.Constructions

open Constructions.Common

variable {Run α β : Type}

open Classical in
/-- Core's count of an event over a sequence of runs is the sum of its indicator over their positions. -/
theorem hits_eq_sum (runs : List Run) (p : Run → Prop) :
    hits runs p = ∑ i : Fin runs.length, if p runs[i] then 1 else 0 := by
  classical
  induction runs with
  | nil => simp [hits]
  | cons a l ih =>
    simp only [hits] at ih ⊢
    rw [List.countP_cons, ih]
    change _ = ∑ i : Fin (l.length + 1), if p (a :: l)[i] then 1 else 0
    rw [Fin.sum_univ_succ]
    simp only [decide_eq_true_eq]
    rw [add_comm]
    rfl

/-- **The finder on a uniformly drawn run**, as the deployed tree's finder: its coin a position of `runs`, its
    output the two colliding inputs encoded as messages, and its SHA-512 calls `cost` of that run. -/
def Finder.claims {hash : α → β} (f : Finder Run (HashCollision hash)) (runs : List Run) (nonempty : runs ≠ [])
    (enc : α → Claims.Msg) (cost : Run → ℕ) : Claims.Finder where
  S := Fin runs.length
  ne := ⟨⟨0, List.length_pos_iff.mpr nonempty⟩⟩
  out i := (f runs[i]).map fun c => (enc c.left, enc c.right)
  cost i := cost runs[i]

/-- **Its probability of a collision of `H` is the share of the runs on which it succeeds**, where SHA-512 `H`
    factors through `hash` on the encoded inputs and the encoding is injective. -/
theorem pr_claims (H : Claims.Msg → Claims.Msg) {hash : α → β} (f : Finder Run (HashCollision hash))
    (runs : List Run) (nonempty : runs ≠ []) (enc : α → Claims.Msg) (cost : Run → ℕ)
    (inj : Function.Injective enc) (factor : ∀ a b, hash a = hash b → H (enc a) = H (enc b)) :
    (Finder.claims f runs nonempty enc cost).Pr H = (hits runs (Finder.Finds f) : ℝ) / runs.length := by
  classical
  have event : ∀ i : Fin runs.length, (∃ u v, (Finder.claims f runs nonempty enc cost).out i = some (u, v) ∧
      Claims.Collision H u v) ↔ f.Finds runs[i] := by
    intro i
    simp only [Finder.claims, Finder.Finds]
    cases h : f runs[i] with
    | none => simp
    | some c =>
      simp only [Option.isSome_some, iff_true]
      exact ⟨enc c.left, enc c.right, by simp, fun e => c.differ (inj e), factor _ _ c.same⟩
  unfold Claims.Finder.Pr Claims.Pr Claims.prUniform
  have card : (Finset.univ.filter fun s : Fin runs.length => ∃ u v,
      (Finder.claims f runs nonempty enc cost).out s = some (u, v) ∧ Claims.Collision H u v).card =
      hits runs (Finder.Finds f) := by
    rw [hits_eq_sum, Finset.card_filter]
    exact Finset.sum_congr rfl fun i _ => if_congr (event i) rfl rfl
  change ((Finset.univ.filter fun s : Fin runs.length => ∃ u v,
      (Finder.claims f runs nonempty enc cost).out s = some (u, v) ∧ Claims.Collision H u v).card : ℝ) /
      Fintype.card (Fin runs.length) = _
  rw [card, Fintype.card_fin]

/-- **A library's κ bounds the deployed finder's probability**: at most κ of the runs give a collision, so the
    finder finds one with probability at most `κ / runs.length`. -/
theorem pr_claims_le (H : Claims.Msg → Claims.Msg) {hash : α → β} (f : Finder Run (HashCollision hash))
    (runs : List Run) (nonempty : runs ≠ []) (enc : α → Claims.Msg) (cost : Run → ℕ)
    (inj : Function.Injective enc) (factor : ∀ a b, hash a = hash b → H (enc a) = H (enc b)) {κ : ℕ}
    (succeeds : hits runs (Finder.Finds f) ≤ κ) :
    (Finder.claims f runs nonempty enc cost).Pr H ≤ κ / runs.length := by
  rw [pr_claims H f runs nonempty enc cost inj factor]
  exact div_le_div_of_nonneg_right (by exact_mod_cast succeeds) (Nat.cast_nonneg _)

end Verity.Constructions

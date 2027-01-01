module

public import Proofs.Constructions.FlockTyped.OpeningRing
public import Proofs.Constructions.FlockTyped.ZerocheckPhase

/-! The opening's lane rounds' law, at a field of characteristic 2: the check's rounds on the honest messages leave the
claim and the message of the front the rounds leave (`rounds_correct`, the library's `RoundsCorrect`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F]

/-- A lane round in characteristic 2: q(r) from q(0), the claim q(0) + q(1) and the leading coefficient. -/
theorem lane_eq (claim : Wide F) (m : Said F) (r : Wide F) :
    lane (A := F) claim m r = m.2 * (r * r) + (claim + m.2) * r + m.1 := by
  simp only [lane, update]
  linear_combination (claim + m.1 * r + r * claim) * wide_two (F := F)

/-- One lane round on a front of even size: the check's claim at the coin is the halved front's. -/
theorem lane_halve (f : Front F) (r : Wide F) (h2 : 2 ∣ f.size) :
    lane (A := F) f.inner f.message r = (f.halve r).inner := by
  obtain ⟨h, hh⟩ := h2
  rw [lane_eq, inner_eq, inner_eq, message_eq]
  simp only [Front.halve, hh, Nat.mul_div_cancel_left _ two_pos, sum_pairs, halveLow, Finset.sum_mul,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  linear_combination (r * f.word (2 * i + 1) * f.weight (2 * i + 1)) * wide_two (F := F)

/-- The split keeps the front's claim. -/
theorem split_inner (f : Front F) : f.split.inner = f.inner := by
  rw [inner_eq, inner_eq]
  simp only [Front.split, sum_pairs]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h0 : 2 * i % 2 = 0 := by omega
  have h1 : (2 * i + 1) % 2 = 1 := by omega
  have d0 : 2 * i / 2 = i := by omega
  have d1 : (2 * i + 1) / 2 = i := by omega
  simp only [Function.comp, splitOf, h0, h1, d0, d1, ↓reduceIte, one_ne_zero]
  conv_rhs => rw [wide_eta (f.word i)]
  ring

/-- **The lane rounds' law** (`RoundsCorrect`). -/
theorem rounds_correct : RoundsCorrect (E := F) := by
  intro split f coins
  induction coins generalizing f with
  | nil => intro _; simp [Front.rounds_nil, lanes]
  | cons r rs ih =>
    intro hd
    have h2 : 2 ∣ f.size := Nat.dvd_trans (Dvd.intro_left _ (pow_succ 2 rs.length).symm) hd
    simp only [Front.rounds_cons]
    rw [lanes, lane_halve f r h2]
    split_ifs with hs
    · have : rs = [] := (by simpa using hs : split = true ∧ rs = []).2
      subst this
      rw [← split_inner]
      exact ih _ (by simp)
    · apply ih
      obtain ⟨t, ht⟩ := hd
      refine ⟨t, ?_⟩
      simp only [Front.halve, List.length_cons] at ht ⊢
      rw [ht, pow_succ, mul_comm (2 ^ rs.length) 2, mul_assoc, Nat.mul_div_cancel_left _ two_pos]

end Constructions.FlockTyped

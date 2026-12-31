module

public import Proofs.Constructions.FlockTyped.RingSwitchPhase
public import Proofs.Constructions.FlockTyped.LincheckEvents

/-! The ring switch's coins for any prover, each counted for the slices fixed before it: a claim's seven coins, at
which wrong slices transpose to the true β; the batch coins, at which β's that are not all true batch to the true
total; and the cover, from a false claim in to one of the events.

Over `elements` of size q, a claim's seven coins hit on at most 7·q^6 of their q^7 draws and the batch coins on at most
q^(n−1) of their q^n, n the claims: the phase's error is at most n·7/q + 1/q of its coins' draws. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset Verity

variable {F : Type} [Field F]

/-- A claim's β: its slices transposed, column u Σ_v (bit u of s(v))·basis(v), weighed by eq(r, u). -/
def beta (p : Packing F) (s : Fin 128 → F) (r : Fin 7 → F) : F :=
  ∑ u : Fin 128, (∑ v, p.coordinate u (s v) * p.basis v) * eqAt r u.val

theorem total_eq (p : Packing F) (S : Constraints) (m : RingSwitchResponse F S) (c : RingSwitchCoins F S) :
    switchTotal p S m c = ∑ k, beta p (m.slices k) (c.points k) * c.batch k := by
  simp only [switchTotal, finRange_foldl, zero_add, beta]

/-! ## The seven coins -/

/-- **A claim's seven coins.** If the slices s differ from s', their β's agree on at most 7·|elements|^6 of the
    |elements|^7 draws of the coins. -/
theorem point_apart [CharP F 2] (p : Packing F) (facts : PackingFacts p) (elements : List F) (nodup : elements.Nodup)
    (s s' : Fin 128 → F) (ne : s ≠ s') :
    hits (draws elements 7) (fun r => beta p s r = beta p s' r) ≤ 7 * elements.length ^ 6 := by
  classical
  have h2 : (2 : F) = 0 := CharP.cast_eq_zero F 2
  have two : ∀ a : F, a + a = 0 := fun a => by rw [← two_mul, h2, zero_mul]
  obtain ⟨v₀, hv₀⟩ := Function.ne_iff.mp ne
  have hne : s v₀ + s' v₀ ≠ 0 := fun h => hv₀ (by linear_combination h - s' v₀ * h2)
  obtain ⟨u₀, hu₀⟩ : ∃ u, p.bit (s v₀ + s' v₀) u = true := by
    by_contra h
    push Not at h
    refine hne ?_
    rw [← facts.pack_bit (s v₀ + s' v₀), pack_eq]
    exact Finset.sum_eq_zero fun v _ => by simp [h v]
  let D : Fin 128 → F := fun u => ∑ v, p.coordinate u (s v + s' v) * p.basis v
  have hD : D u₀ ≠ 0 := by
    have : D u₀ = p.pack fun v => p.bit (s v + s' v) u₀ := by
      rw [pack_eq]
      exact Finset.sum_congr rfl fun v _ => by simp only [Packing.coordinate]; split <;> simp
    intro h
    have hb := facts.bit_pack (fun v => p.bit (s v + s' v) u₀) v₀
    rw [← this, h, bit_zero p facts] at hb
    rw [← hb] at hu₀
    exact absurd hu₀ (by decide)
  let d : ℕ → F := fun u => if h : u < 128 then D ⟨u, h⟩ else 0
  refine Nat.le_trans (hits.mono _ fun r h => ?_) (hits_eqAt elements nodup 7 d u₀.val (by simp [u₀.isLt])
    (by simpa [d, u₀.isLt] using hD))
  rw [show (2 : ℕ) ^ 7 = 128 by rfl, ← Fin.sum_univ_eq_sum_range]
  simp only [d, Fin.is_lt, ↓reduceDIte, Fin.eta, D]
  simp only [beta] at h
  have split : ∀ u : Fin 128, (∑ v, p.coordinate u (s v + s' v) * p.basis v) =
      (∑ v, p.coordinate u (s v) * p.basis v) + ∑ v, p.coordinate u (s' v) * p.basis v := fun u => by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun v _ => by
      rw [show p.coordinate u (s v + s' v) = p.coordinate u (s v) + p.coordinate u (s' v) from
        map_add (coordinateHom p facts u) _ _]
      ring
  simp only [split, mul_add, Finset.sum_add_distrib]
  rw [show (∑ u : Fin 128, eqAt r u.val * ∑ v, p.coordinate u (s v) * p.basis v) =
      ∑ u : Fin 128, (∑ v, p.coordinate u (s v) * p.basis v) * eqAt r u.val from
      Finset.sum_congr rfl fun _ _ => mul_comm _ _, h,
    show (∑ u : Fin 128, eqAt r u.val * ∑ v, p.coordinate u (s' v) * p.basis v) =
      ∑ u : Fin 128, (∑ v, p.coordinate u (s' v) * p.basis v) * eqAt r u.val from
      Finset.sum_congr rfl fun _ _ => mul_comm _ _, two]

/-! ## The batch coins -/

/-! ## The cover -/

/-- **The ring switch's events**, for a table z, any slices and any coins: some claim's slices are not the honest ones
and their β is the honest one (`point_apart`), or the β's are not all the honest ones and they batch to the honest total
(`hits_linear`, a = β − β*). -/
def RingSwitchEvent (p : Packing F) (S : Constraints) (z : Table S) (cs : Fin S.claims → Claim F F S)
    (m : RingSwitchResponse F S) (c : RingSwitchCoins F S) : Prop :=
  let honest := (ringSwitch p S z cs c).2.slices
  (∃ k, m.slices k ≠ honest k ∧ beta p (m.slices k) (c.points k) = beta p (honest k) (c.points k)) ∨
    ((∃ k, beta p (m.slices k) (c.points k) ≠ beta p (honest k) (c.points k)) ∧
      ∑ k, (beta p (m.slices k) (c.points k) - beta p (honest k) (c.points k)) * c.batch k = 0)

/-- **The ring switch's cover**, for a fixed table and any slices at any coins. If a claim in is false of the table,
    every claim's equation holds and the batched claim out is true of the table, then one of the events happened. -/
theorem ringSwitch_cover [CharP F 2] (p : Packing F) (facts : PackingFacts p) (S : Constraints) (z : Table S)
    (cs : Fin S.claims → Claim F F S) (m : RingSwitchResponse F S) (c : RingSwitchCoins F S)
    (wrong : ∃ k, ¬ (cs k).Holds z) (holds : Hold (checkRingSwitch p S cs m c).2)
    (out : (checkRingSwitch p S cs m c).1.Holds p.pack z) :
    RingSwitchEvent p S z cs m c := by
  unfold RingSwitchEvent
  intro honest
  obtain ⟨k, hk⟩ := wrong
  have differ : m.slices k ≠ honest k := by
    intro e
    rw [checkRingSwitch_eq] at holds
    have eq := holds _ (List.mem_map.mpr ⟨k, List.mem_finRange k, rfl⟩)
    simp only [e] at eq
    exact hk ((honest_equation p S z cs c k).symm.trans eq)
  by_cases hb : beta p (m.slices k) (c.points k) = beta p (honest k) (c.points k)
  · exact .inl ⟨k, differ, hb⟩
  refine .inr ⟨⟨k, hb⟩, ?_⟩
  have truth := ringSwitch_holds p facts S z cs c
  simp only [Batched.Holds, checkRingSwitch_eq, ringSwitch_eq] at out truth
  have same := out.symm.trans truth
  rw [total_eq, total_eq, sent_zero, zero_add] at same
  have e : ∑ k, (beta p (m.slices k) (c.points k) - beta p (honest k) (c.points k)) * c.batch k =
      (∑ k, beta p (m.slices k) (c.points k) * c.batch k) - ∑ k, beta p (honest k) (c.points k) * c.batch k := by
    simp only [sub_mul, Finset.sum_sub_distrib]
  rw [e, sub_eq_zero, show honest = _ from congrArg (fun r => r.2.slices) (ringSwitch_eq p S z cs c)]
  exact same

end Constructions.FlockTyped

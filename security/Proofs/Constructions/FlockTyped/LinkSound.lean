import Proofs.Constructions.FlockTyped.SoundSkeleton
import Proofs.Constructions.FlockTyped.LinkPhase
import Proofs.Constructions.FlockTyped.Counts.Apart
import Proofs.Constructions.FlockTyped.DeployedOpeningRounds

/-! The link's count (`LinkSound`), at a field of characteristic 2: a region's claim at a link point is a multilinear
form of the point's free and block coordinates, nonzero where the region fails, so few link points make it true. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset Verity

variable {F : Type} [Field F]

/-! ## A region's claim at a link point -/

section region
variable {kLog bl : ℕ} (R : Region kLog bl)

omit [Field F] in
/-- An address that is the region's i-th position is its position i. -/
theorem Region.at_pos {c : Fin (2 ^ kLog)} {i : Fin (2 ^ R.free.length)} (h : R.At c i) : c = R.pos i := by
  refine Fin.ext (Nat.eq_of_testBit_eq fun j => ?_)
  by_cases hj : j < kLog
  · rw [h ⟨j, hj⟩, R.pos_bit i ⟨j, hj⟩]
  · rw [Nat.testBit_lt_two_pow (lt_of_lt_of_le c.isLt (Nat.pow_le_pow_right (by norm_num) (by omega))),
      Nat.testBit_lt_two_pow (lt_of_lt_of_le (R.pos i).isLt (Nat.pow_le_pow_right (by norm_num) (by omega)))]

end region

variable [CharP F 2]

/-- The free coordinates of a link point: the first ones. -/
def freeCoords (S : Constraints) (R : Region S.kLog S.blocksLog) (r : Fin (24 + S.blocksLog) → F) :
    Fin R.free.length → F := fun t => r ⟨t.val, by have := R.few; omega⟩

/-- The block coordinates of a link point: from 24 on. -/
def blockCoords (S : Constraints) (r : Fin (24 + S.blocksLog) → F) : Fin S.blocksLog → F :=
  fun o => r ⟨24 + o.val, by omega⟩

/-- **A region's claim, read on any table**: its extension is Σ_o eq(r₂₄…, o)·Σ_i eq(r₀…, i)·z(o, position i), the
    table at the region's positions in place of its bits. -/
theorem region_extension (S : Constraints) (R : Region S.kLog S.blocksLog) (r : Fin (24 + S.blocksLog) → F)
    (z : Table S) :
    extension (m := S.m) (regionClaim S R r).skip (regionClaim S R r).point (bit z) =
      ∑ o : Fin (2 ^ S.blocksLog), eqAt (blockCoords S r) o.val *
        ∑ i : Fin (2 ^ R.free.length), if z o (R.pos i) then eqAt (freeCoords S R r) i.val else 0 := by
  have six := S.six
  simp only [regionClaim]
  let rf := freeCoords S R r
  let q : Fin S.kLog → F := fun j => regionPoint S R r ⟨j.val, by unfold Constraints.m; omega⟩
  have inner : q = R.inner rf := by
    funext j
    simp only [q, regionPoint, j.isLt, ↓reduceDIte, Region.inner]
    rfl
  have outer : (S.outer fun j : Fin (S.m - 6) => regionPoint S R r ⟨6 + j.val, by omega⟩) = blockCoords S r := by
    funext o
    simp only [Constraints.outer, regionPoint, blockCoords]
    rw [dite_eq_right (by omega)]
    exact congrArg r (Fin.ext (by simp only; omega))
  rw [extension_blocks, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun o _ => ?_
  rw [← Fin.sum_univ_eq_sum_range,
    ← block_sum R (z o) (fun i => z o (R.pos i)) (fun c i h => by rw [R.at_pos h]) rf, Finset.mul_sum]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [bit_at S z o.isLt c.isLt, outer]
  have key := (eqAt_six S.kLog (S.kLog - 6) (by omega) q c.val).trans (congrArg (fun q => eqAt q c.val) inner)
  simp only [Fin.eta]
  split
  · rw [← key]
    simp only [q]
    rw [← mul_assoc, mul_comm]
    rfl
  · simp

omit [CharP F 2] in
/-- A region's value at a link point, as a sum. -/
theorem regionValue_eq (S : Constraints) (R : Region S.kLog S.blocksLog) (r : Fin (24 + S.blocksLog) → F) :
    regionValue S R r = ∑ o : Fin (2 ^ S.blocksLog), eqAt (blockCoords S r) o.val *
      ∑ i : Fin (2 ^ R.free.length), if R.bits o i then eqAt (freeCoords S R r) i.val else 0 := by
  rw [regionValue, finRange_foldl, zero_add]
  refine Finset.sum_congr rfl fun o _ => ?_
  rw [finRange_foldl_ite, zero_add]
  rfl

/-- **A failing region's claim**: if the table differs from the region's bits at one of its positions, the link points
    at which the region's claim is true of the table number at most (24 + blocksLog)·|elements|^(23 + blocksLog). -/
theorem region_sound (elements : List F) (nodup : elements.Nodup) (S : Constraints) (R : Region S.kLog S.blocksLog)
    (z : Table S) (o₀ : Fin (2 ^ S.blocksLog)) (c₀ : Fin (2 ^ S.kLog)) (i₀ : Fin (2 ^ R.free.length))
    (at₀ : R.At c₀ i₀) (ne : z o₀ c₀ ≠ R.bits o₀ i₀) :
    hits (draws elements (24 + S.blocksLog)) (fun r => (regionClaim S R r).Holds z) ≤
      (24 + S.blocksLog) * elements.length ^ (23 + S.blocksLog) := by
  have few := R.few
  let d : Fin (2 ^ R.free.length) → Fin (2 ^ S.blocksLog) → F := fun i o =>
    (if z o (R.pos i) then 1 else 0) + if R.bits o i then 1 else 0
  have nz : d i₀ o₀ ≠ 0 := by
    simp only [d, ← R.at_pos at₀]
    cases hz : z o₀ c₀ <;> cases hb : R.bits o₀ i₀ <;> simp_all
  refine (hits.mono _ fun r hr => ?_).trans
    ((hits_eqAt_apart elements nodup few rfl d i₀ o₀ nz).trans (le_of_eq (by rw [show 24 + S.blocksLog - 1 = 23 + S.blocksLog by omega])))
  simp only [Claim.Holds, region_extension] at hr
  dsimp only [regionClaim] at hr
  rw [regionValue_eq] at hr
  have two : ∀ x : F, x + x = 0 := fun x => CharTwo.add_self_eq_zero x
  calc _ = (∑ o : Fin (2 ^ S.blocksLog), eqAt (blockCoords S r) o.val *
        ∑ i : Fin (2 ^ R.free.length), if z o (R.pos i) then eqAt (freeCoords S R r) i.val else 0) +
      ∑ o : Fin (2 ^ S.blocksLog), eqAt (blockCoords S r) o.val *
        ∑ i : Fin (2 ^ R.free.length), if R.bits o i then eqAt (freeCoords S R r) i.val else 0 := by
        simp only [mul_sum, ← sum_add_distrib]
        refine sum_congr rfl fun o _ => sum_congr rfl fun i _ => ?_
        unfold freeCoords blockCoords
        simp only [d]
        split_ifs <;> ring
    _ = 0 := by rw [hr, two]

/-! ## The count -/

/-- **The link's count**: over every pair of link points with coordinates from a duplicate-free list, on a table some
    region of which fails, the pairs at which every link claim is true of the table number at most
    (24 + blocksLog)·|elements|^(23 + blocksLog) times the |elements|^(24 + blocksLog) of the other point: a share
    (24 + blocksLog)/|elements|. -/
theorem link_sound (elements : List F) (nodup : elements.Nodup) [Extension F] (S : Constraints) :
    LinkSound (E := F) S (draws (draws elements (24 + S.blocksLog)) 2)
      ((24 + S.blocksLog) * elements.length ^ (23 + S.blocksLog) * elements.length ^ (24 + S.blocksLog)) := by
  intro z fails
  simp only [RegionsFail, not_forall] at fails
  obtain ⟨R, mem, o₀, c₀, i₀, at₀, ne⟩ := fails
  obtain ⟨k, rfl⟩ := List.get_of_mem mem
  have kl := k.isLt
  have hk : 2 * k.val < 2 * S.regions.length := by omega
  refine (hits.mono _ (b := fun p => (regionClaim S (S.regions.get k) (p 0)).Holds z) fun p hp => ?_).trans ?_
  · have h := hp ⟨2 * k.val, hk⟩
    simp only [link] at h
    have e₁ : (⟨2 * k.val / 2, by omega⟩ : Fin S.regions.length) = k :=
      Fin.ext (Nat.mul_div_cancel_left _ (by norm_num))
    have e₂ : (⟨2 * k.val % 2, by omega⟩ : Fin 2) = 0 := Fin.ext (Nat.mul_mod_right 2 _)
    rwa [e₁, e₂] at h
  · have count := hits_coin (draws elements (24 + S.blocksLog)) ((24 + S.blocksLog) * elements.length ^ (23 + S.blocksLog))
      2 0 (fun _ (r : Fin (24 + S.blocksLog) → F) => (regionClaim S (S.regions.get k) r).Holds z) (fun _ _ _ => rfl)
      (fun _ => region_sound elements nodup S _ z o₀ c₀ i₀ at₀ ne)
    rw [length_draws, show 2 - 1 = 1 from rfl, pow_one] at count
    exact count

/-- **The link's count at the deployed field**, F128 with its extension: a share (24 + blocksLog)/|elements| of the
    pairs of link points, 2^-128·(24 + blocksLog) over every element. -/
theorem link_sound_deployed (elements : List _root_.Flock.F128) (nodup : elements.Nodup) (S : Constraints) :
    LinkSound (E := _root_.Flock.F128) S (draws (draws elements (24 + S.blocksLog)) 2)
      ((24 + S.blocksLog) * elements.length ^ (23 + S.blocksLog) * elements.length ^ (24 + S.blocksLog)) :=
  link_sound elements nodup S

end Constructions.FlockTyped

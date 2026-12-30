import Proofs.Constructions.FlockTyped.SoundSkeleton
import Proofs.Constructions.FlockTyped.LinkPhase
import Proofs.Constructions.FlockTyped.Counts.Vanishing
import Proofs.Constructions.FlockTyped.DeployedOpeningRounds

/-! The link's count (`LinkSound`), at a field of characteristic 2: a region's claim at a link point is a multilinear
form of the point's free and block coordinates, nonzero where the region fails, so few link points make it true. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset Verity

variable {F : Type} [Field F]

/-! ## A multilinear form of two blocks of coordinates -/

/-- **A form of two blocks of a draw's coordinates.** The sum Σ_o Σ_i eq(r₀…, i)·eq(r_s…, o)·d(i, o), over the first a
    coordinates and the b from s on, with d nonzero somewhere, vanishes on at most n·|elements|^(n−1) of the draws of
    n = s + b coordinates. -/
theorem hits_eqAt_apart (elements : List F) (nodup : elements.Nodup) {a s b n : ℕ} (ha : a ≤ s) (hn : s + b = n)
    (d : Fin (2 ^ a) → Fin (2 ^ b) → F) (i₀ : Fin (2 ^ a)) (o₀ : Fin (2 ^ b)) (nz : d i₀ o₀ ≠ 0) :
    hits (draws elements n) (fun r => ∑ o : Fin (2 ^ b), ∑ i : Fin (2 ^ a),
      eqAt (fun j : Fin a => r ⟨j.val, by omega⟩) i.val * eqAt (fun j : Fin b => r ⟨s + j.val, by omega⟩) o.val *
        d i o = 0) ≤ n * elements.length ^ (n - 1) := by
  classical
  have hM : 2 ^ a ≤ 2 ^ s := Nat.pow_le_pow_right (by norm_num) ha
  let φ : Fin (2 ^ a) × Fin (2 ^ b) → ℕ := fun x => x.1.val + 2 ^ s * x.2.val
  have mod : ∀ x, φ x % 2 ^ s = x.1.val := fun x => by
    simp only [φ]; rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (lt_of_lt_of_le x.1.isLt hM)]
  have div : ∀ x, φ x / 2 ^ s = x.2.val := fun x => by
    simp only [φ]
    rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos s), Nat.div_eq_of_lt (lt_of_lt_of_le x.1.isLt hM), zero_add]
  have lt : ∀ x, φ x < 2 ^ n := fun x => by
    have h1 : x.1.val + 2 ^ s * x.2.val < 2 ^ s * (x.2.val + 1) := by
      have := lt_of_lt_of_le x.1.isLt hM; rw [Nat.mul_succ]; omega
    have h2 : 2 ^ s * (x.2.val + 1) ≤ 2 ^ s * 2 ^ b := Nat.mul_le_mul_left _ x.2.isLt
    rw [← hn, pow_add]; exact lt_of_lt_of_le h1 h2
  let D : ℕ → F := fun u => if h : u % 2 ^ s < 2 ^ a ∧ u / 2 ^ s < 2 ^ b then d ⟨_, h.1⟩ ⟨_, h.2⟩ else 0
  have Dφ : ∀ x, D (φ x) = d x.1 x.2 := fun x => by
    have h : φ x % 2 ^ s < 2 ^ a ∧ φ x / 2 ^ s < 2 ^ b := by rw [mod, div]; exact ⟨x.1.isLt, x.2.isLt⟩
    simp only [D, dif_pos h]
    congr 1 <;> exact Fin.ext (by simp [mod, div])
  have off : ∀ (r : Fin n → F), ∀ u ∈ range (2 ^ n), u ∉ univ.image φ → eqAt r u * D u = 0 := by
    intro r u _ hu
    simp only [D]
    split
    · next h =>
      exact absurd (mem_image.mpr ⟨(⟨_, h.1⟩, ⟨_, h.2⟩), mem_univ _, by simp only [φ]; exact Nat.mod_add_div u _⟩) hu
    · exact mul_zero _
  refine (hits.mono _ fun r hr => ?_).trans
    (hits_eqAt elements nodup n D (φ (i₀, o₀)) (lt _) (by rw [Dφ]; exact nz))
  have sub : univ.image φ ⊆ range (2 ^ n) := fun u hu => by
    obtain ⟨x, _, rfl⟩ := mem_image.mp hu; exact mem_range.mpr (lt x)
  have inj : Set.InjOn φ ↑(univ : Finset (Fin (2 ^ a) × Fin (2 ^ b))) := fun x _ y _ h =>
    Prod.ext (Fin.ext (by rw [← mod x, ← mod y, h])) (Fin.ext (by rw [← div x, ← div y, h]))
  have split : ∀ x, eqAt r (φ x) = eqAt (fun j : Fin a => r ⟨j.val, by omega⟩) x.1.val *
      eqAt (fun j : Fin (s - a) => r ⟨a + j.val, by omega⟩) 0 *
        eqAt (fun j : Fin b => r ⟨s + j.val, by omega⟩) x.2.val := fun x => by
    rw [eqAt_add hn.symm r (lt_of_lt_of_le x.1.isLt hM),
      ← Nat.add_zero x.1.val, ← Nat.mul_zero (2 ^ a), eqAt_add (Nat.add_sub_cancel' ha).symm _ x.1.isLt 0]
    simp only [Nat.mul_zero, Nat.add_zero]
  rw [← sum_subset sub (off r), sum_image inj, ← univ_product_univ, sum_product, sum_comm]
  simp only [split, Dφ]
  calc _ = eqAt (fun j : Fin (s - a) => r ⟨a + j.val, by omega⟩) 0 * ∑ o : Fin (2 ^ b), ∑ i : Fin (2 ^ a),
        eqAt (fun j : Fin a => r ⟨j.val, by omega⟩) i.val * eqAt (fun j : Fin b => r ⟨s + j.val, by omega⟩) o.val *
          d i o := by
        rw [mul_sum]; refine sum_congr rfl fun o _ => ?_; rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
    _ = 0 := by rw [hr, mul_zero]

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
    rw [dif_neg (by omega)]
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
    ((hits_eqAt_apart elements nodup few rfl d i₀ o₀ nz).trans (le_of_eq (by congr 2)))
  simp only [Claim.Holds, region_extension] at hr
  rw [regionClaim, regionValue_eq] at hr
  have two : ∀ x : F, x + x = 0 := fun x => CharTwo.add_self_eq_zero x
  calc _ = (∑ o : Fin (2 ^ S.blocksLog), eqAt (blockCoords S r) o.val *
        ∑ i : Fin (2 ^ R.free.length), if z o (R.pos i) then eqAt (freeCoords S R r) i.val else 0) +
      ∑ o : Fin (2 ^ S.blocksLog), eqAt (blockCoords S r) o.val *
        ∑ i : Fin (2 ^ R.free.length), if R.bits o i then eqAt (freeCoords S R r) i.val else 0 := by
        simp only [mul_sum, ← sum_add_distrib]
        refine sum_congr rfl fun o _ => sum_congr rfl fun i _ => ?_
        simp only [d, freeCoords, blockCoords]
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
  have hk : 2 * k.val < 2 * S.regions.length := by omega
  refine (hits.mono _ fun p hp => (?_ : (regionClaim S (S.regions.get k) (p 0)).Holds z)).trans ?_
  · have h := hp ⟨2 * k.val, hk⟩
    simp only [link] at h
    have e₁ : (⟨2 * k.val / 2, by omega⟩ : Fin S.regions.length) = k := Fin.ext (by omega)
    have e₂ : (⟨2 * k.val % 2, by omega⟩ : Fin 2) = 0 := Fin.ext (by omega)
    rwa [e₁, e₂] at h
  · have count := hits_coin (draws elements (24 + S.blocksLog)) ((24 + S.blocksLog) * elements.length ^ (23 + S.blocksLog))
      2 0 (fun _ r => (regionClaim S (S.regions.get k) r).Holds z) (fun _ _ _ => rfl)
      (fun _ => region_sound elements nodup S _ z o₀ c₀ i₀ at₀ ne)
    rwa [length_draws] at count

/-- **The link's count at the deployed field**, F128 with its extension: a share (24 + blocksLog)/|elements| of the
    pairs of link points, 2^-128·(24 + blocksLog) over every element. -/
theorem link_sound_deployed (elements : List F128) (nodup : elements.Nodup) (S : Constraints) :
    LinkSound (E := F128) S (draws (draws elements (24 + S.blocksLog)) 2)
      ((24 + S.blocksLog) * elements.length ^ (23 + S.blocksLog) * elements.length ^ (24 + S.blocksLog)) :=
  link_sound elements nodup S

end Constructions.FlockTyped

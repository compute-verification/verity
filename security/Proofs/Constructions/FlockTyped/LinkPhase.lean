import Proofs.Constructions.FlockTyped.RingSwitchPhase

/-! The link's law, at a field of characteristic 2: on a table that satisfies its constraints, each link claim is true.
The fixed bits' coordinates are 0 or 1, so the extension at a region's point reads only the region's positions, and
there the table is the region's public bits. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F]

/-! ## The region's positions -/

section region
variable {kLog bl : ℕ} (R : Region kLog bl)

/-- The region's i-th position. -/
def Region.pos (i : Fin (2 ^ R.free.length)) : Fin (2 ^ kLog) :=
  finFunctionFinEquiv fun j => if R.bitAt i.val j then 1 else 0

/-- The index of the position c among the region's: its free bits, in order. -/
def Region.index (c : Fin (2 ^ kLog)) : Fin (2 ^ R.free.length) :=
  finFunctionFinEquiv fun t => if c.val.testBit (R.free[t.val]).val then 1 else 0

theorem testBit_equiv {k : ℕ} (f : Fin k → Fin 2) (j : Fin k) :
    (finFunctionFinEquiv f : Fin (2 ^ k)).val.testBit j.val = decide (f j = 1) := by
  have h := finFunctionFinEquiv_symm_apply_val (finFunctionFinEquiv f) j
  rw [Equiv.symm_apply_apply] at h
  rw [Nat.testBit_eq_decide_div_mod_eq, ← h]
  exact decide_eq_decide.mpr ⟨fun e => Fin.ext e, fun e => congrArg Fin.val e⟩

theorem Region.pos_bit (i : Fin (2 ^ R.free.length)) (j : Fin kLog) : (R.pos i).val.testBit j.val = R.bitAt i.val j := by
  rw [Region.pos, testBit_equiv]
  cases R.bitAt i.val j <;> decide

theorem Region.index_bit (c : Fin (2 ^ kLog)) (t : Fin R.free.length) :
    (R.index c).val.testBit t.val = c.val.testBit (R.free[t.val]).val := by
  rw [Region.index, testBit_equiv]
  cases c.val.testBit (R.free[t.val]).val <;> decide

theorem Region.idxOf_get (t : Fin R.free.length) : R.free.idxOf R.free[t.val] = t.val := by
  have lt : R.free.idxOf R.free[t.val] < R.free.length := List.idxOf_lt_length_of_mem (List.getElem_mem _)
  exact (R.distinct.getElem_inj_iff (hi := lt)).mp (List.getElem_idxOf lt)

theorem Region.pos_at (i : Fin (2 ^ R.free.length)) : R.At (R.pos i) i := fun j => R.pos_bit i j

theorem Region.pos_injective : Function.Injective R.pos := by
  intro i i' h
  refine Fin.ext (Nat.eq_of_testBit_eq fun t => ?_)
  by_cases ht : t < R.free.length
  · have e := R.pos_bit i R.free[t]
    rw [h, R.pos_bit i' R.free[t]] at e
    simp only [Region.bitAt, List.getElem_mem, ↓reduceIte, R.idxOf_get ⟨t, ht⟩] at e
    exact e.symm
  · rw [Nat.testBit_lt_two_pow (lt_of_lt_of_le i.isLt (Nat.pow_le_pow_right (by norm_num) (by omega))),
      Nat.testBit_lt_two_pow (lt_of_lt_of_le i'.isLt (Nat.pow_le_pow_right (by norm_num) (by omega)))]

/-- A position whose bits off the free ones are the fixed bits is the region's position at its index. -/
theorem Region.pos_index (c : Fin (2 ^ kLog)) (agree : ∀ j : Fin kLog, j ∉ R.free → c.val.testBit j.val = R.fixed.testBit j.val) :
    R.pos (R.index c) = c := by
  refine Fin.ext (Nat.eq_of_testBit_eq fun j => ?_)
  by_cases hj : j < kLog
  · rw [R.pos_bit _ ⟨j, hj⟩]
    unfold Region.bitAt
    split
    · next hm =>
      have lt := List.idxOf_lt_length_of_mem hm
      rw [R.index_bit c ⟨_, lt⟩]
      simp only [List.getElem_idxOf lt]
    · next hm => exact (agree ⟨j, hj⟩ hm).symm
  · rw [Nat.testBit_lt_two_pow (lt_of_lt_of_le (R.pos _).isLt (Nat.pow_le_pow_right (by norm_num) (by omega))),
      Nat.testBit_lt_two_pow (lt_of_lt_of_le c.isLt (Nat.pow_le_pow_right (by norm_num) (by omega)))]

/-- The in-block point of a region: the free bits' coordinates, then the fixed bits' 0 or 1. -/
def Region.inner (r : Fin R.free.length → F) (j : Fin kLog) : F :=
  if hf : j ∈ R.free then r ⟨R.free.idxOf j, List.idxOf_lt_length_of_mem hf⟩ else if R.fixed.testBit j.val then 1 else 0

variable [CharP F 2]

/-- Off the region's positions, eq at its point is zero. -/
theorem eqAt_off (r : Fin R.free.length → F) (c : Fin (2 ^ kLog)) (off : c ∉ Finset.univ.image R.pos) :
    eqAt (R.inner r) c.val = 0 := by
  have two : (1 : F) + 1 = 0 := by rw [← two_mul, mul_one]; exact CharP.cast_eq_zero F 2
  obtain ⟨j, hj, ne⟩ : ∃ j : Fin kLog, j ∉ R.free ∧ c.val.testBit j.val ≠ R.fixed.testBit j.val := by
    by_contra h
    refine off (Finset.mem_image.mpr ⟨R.index c, Finset.mem_univ _, R.pos_index c fun j hj => ?_⟩)
    by_contra ne
    exact h ⟨j, hj, ne⟩
  rw [eqAt_prod]
  refine Finset.prod_eq_zero (Finset.mem_univ j) ?_
  simp only [Region.inner, hj, ↓reduceDIte]
  cases e : c.val.testBit j.val <;> cases f : R.fixed.testBit j.val <;> simp_all

/-- At the region's i-th position, eq at its point is eq at its free coordinates of i. -/
theorem eqAt_pos (r : Fin R.free.length → F) (i : Fin (2 ^ R.free.length)) :
    eqAt (R.inner r) (R.pos i).val = eqAt r i.val := by
  classical
  have two : (1 : F) + 1 = 0 := by rw [← two_mul, mul_one]; exact CharP.cast_eq_zero F 2
  rw [eqAt_prod, eqAt_prod]
  let get : Fin R.free.length → Fin kLog := fun t => R.free[t.val]
  have inj : Set.InjOn get ↑(Finset.univ : Finset (Fin R.free.length)) := fun t _ t' _ h =>
    Fin.ext ((R.distinct.getElem_inj_iff).mp h)
  have outside : ∀ j ∈ (Finset.univ : Finset (Fin kLog)), j ∉ Finset.univ.image get →
      (if (R.pos i).val.testBit j.val then R.inner r j else 1 + R.inner r j) = 1 := by
    intro j _ hj
    have hm : j ∉ R.free := fun hm => hj (Finset.mem_image.mpr ⟨⟨R.free.idxOf j, List.idxOf_lt_length_of_mem hm⟩,
      Finset.mem_univ _, by simp only [get, List.getElem_idxOf]⟩)
    rw [R.pos_bit i j]
    simp only [Region.bitAt, Region.inner, hm, ↓reduceIte, ↓reduceDIte]
    cases R.fixed.testBit j.val <;> simp [two]
  rw [← Finset.prod_subset (Finset.subset_univ _) outside, Finset.prod_image inj]
  refine Finset.prod_congr rfl fun t _ => ?_
  have mem : get t ∈ R.free := List.getElem_mem _
  have idx : R.free.idxOf (get t) = t.val := R.idxOf_get t
  rw [R.pos_bit i (get t)]
  simp only [Region.bitAt, Region.inner, mem, ↓reduceIte, ↓reduceDIte, idx, Fin.eta]

/-- **A block's part of a region's claim**: Σ_c z(c)·eq(point, c) over the block is Σ_i bits(i)·eq(r, i). -/
theorem block_sum (x : Fin (2 ^ kLog) → Bool) (b : Fin (2 ^ R.free.length) → Bool) (holds : ∀ c i, R.At c i → x c = b i)
    (r : Fin R.free.length → F) :
    ∑ c : Fin (2 ^ kLog), (if x c then eqAt (R.inner r) c.val else 0) =
      ∑ i : Fin (2 ^ R.free.length), if b i then eqAt r i.val else 0 := by
  classical
  rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.image R.pos)) fun c _ off => by
    rw [eqAt_off R r c off]; simp, Finset.sum_image fun i _ i' _ h => R.pos_injective h]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [holds _ i (R.pos_at i), eqAt_pos]

end region

/-! ## The law -/

/-- The six skip coordinates and the rest of a point combine into eq at the whole point. -/
theorem eqAt_six (k t : ℕ) (ht : 6 + t = k) (q : Fin k → F) (c : ℕ) :
    eqAt (fun j : Fin 6 => q ⟨j.val, by omega⟩) (c % 64) * eqAt (fun j : Fin t => q ⟨6 + j.val, by omega⟩) (c / 64) =
      eqAt q c := by
  subst ht
  rw [eqAt_prod, eqAt_prod, eqAt_prod, Fin.prod_univ_add]
  congr 1
  · refine Finset.prod_congr rfl fun j _ => ?_
    have : (c % 64).testBit j.val = c.testBit j.val := by
      rw [show (64 : ℕ) = 2 ^ 6 by rfl, Nat.testBit_mod_two_pow]; simp [j.isLt]
    rw [this]; rfl
  · refine Finset.prod_congr rfl fun j _ => ?_
    have : (c / 64).testBit j.val = c.testBit (6 + j.val) := by
      rw [show (64 : ℕ) = 2 ^ 6 by rfl, Nat.testBit_div_two_pow, Nat.add_comm]
    rw [this]; rfl

/-- **The link's law**: on a table that satisfies its constraints, every link claim is true. -/
theorem link_correct [CharP F 2] : LinkCorrect (E := F) := by
  intro S z points i hz
  have six := S.six
  have mem : S.regions.get ⟨i.val / 2, by omega⟩ ∈ S.regions := List.get_mem _ _
  simp only [Claim.Holds, link, regionClaim]
  generalize S.regions.get ⟨i.val / 2, by omega⟩ = R at mem ⊢
  generalize points ⟨i.val % 2, by omega⟩ = r
  let rf : Fin R.free.length → F := fun t => r ⟨t.val, by have := R.few; omega⟩
  let q : Fin S.kLog → F := fun j => regionPoint S R r ⟨j.val, by unfold Constraints.m; omega⟩
  have inner : q = R.inner rf := by
    funext j
    simp only [q, regionPoint, j.isLt, ↓reduceDIte, Region.inner]
    rfl
  have outer : (S.outer fun j : Fin (S.m - 6) => regionPoint S R r ⟨6 + j.val, by omega⟩) =
      fun o : Fin S.blocksLog => r ⟨24 + o.val, by omega⟩ := by
    funext o
    simp only [Constraints.outer, regionPoint]
    rw [dif_neg (by omega)]
    exact congrArg r (Fin.ext (by simp only; omega))
  rw [extension_blocks, ← Fin.sum_univ_eq_sum_range, regionValue, finRange_foldl, zero_add]
  refine Finset.sum_congr rfl fun o _ => ?_
  rw [← Fin.sum_univ_eq_sum_range, finRange_foldl_ite, zero_add,
    ← block_sum R (z o) (R.bits o) (fun c i h => hz.2.2 R mem o c i h) rf, Finset.mul_sum]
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

end Constructions.FlockTyped

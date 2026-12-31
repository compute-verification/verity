module

public import Proofs.Constructions.FlockTyped.OpeningQueryWeight

/-! The query count for an arbitrary fixed value at each position. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F]

/-- The verifier's weighted sum, for arbitrary rows at the positions
in the query. Repeated positions contribute once per occurrence. -/
theorem enforced_positions (packing : Packing F) (rounds : List (Wide F)) (alpha : List F)
    (pos : List ℕ) (word : ℕ → List Word) :
    Wide.lift (A := F) (enforced packing.pack rounds alpha (pos.map word)) =
      ∑ j ∈ range pos.length, rowFold packing rounds (word (pos.getD j 0)) * Wide.ofE (eqList alpha j) := by
  have hlift : ∀ a : Wide F, Wide.lift (A := F) a = a := fun a => by ext <;> simp [Wide.lift, Sent.zero]
  simp only [hlift, enforced_range, List.length_map]
  refine sum_congr rfl fun j hj => ?_
  have hj' := mem_range.mp hj
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hj',
    List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj']
  rfl

/-- Count passes against a distant codeword. A malformed row is always
a mismatch. The value at each position must be fixed before sampling,
but may include the pair and padding chosen before the queries. -/
theorem kept_sum (ω : ℕ → F) (low : F → ℕ) (elements : List F) (nodup : elements.Nodup)
    (lv : Level) (radius : ℕ) (width : ℕ) (word : ℕ → List Word)
    (value : ℕ → Wide F) (g : ℕ → F)
    (far : radius < hits (List.range (2 ^ lv.d)) fun p =>
      (word p).length ≠ width ∨ value p ≠ encodeAt ω lv g p)
    (uniform : ∀ t ≤ lv.d, ∀ v < 2 ^ t, hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (K : ℕ) (hK : (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length ≤ 2 ^ K)
    (read : (Fin (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length → F) → (Fin K → F) → Wide F)
    (hread : ∀ x α, read x α = ∑ j ∈ range (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length,
      value ((positions low lv (List.ofFn x)).getD j 0) * Wide.ofE (eqList (List.ofFn α) j))
    (C : (Fin (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length → F) → (Fin K → F) → Wide F)
    (hC : ∀ x α, C x α = ∑ j ∈ range (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length,
      encodeAt ω lv g ((positions low lv (List.ofFn x)).getD j 0) * Wide.ofE (eqList (List.ofFn α) j)) :
    let Q := (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length
    hits (draws elements (Q + K)) (fun r =>
      (∀ j < Q, (word ((positions low lv (List.ofFn fun i : Fin Q => r ⟨i.val, by omega⟩)).getD j 0)).length =
        width) ∧
      read (fun i => r ⟨i.val, by omega⟩) (fun j => r ⟨Q + j.val, by omega⟩) =
          C (fun i => r ⟨i.val, by omega⟩) (fun j => r ⟨Q + j.val, by omega⟩)) ≤
      (elements.length * (2 ^ lv.d - (radius + 1))) ^ Q / (2 ^ lv.d) ^ Q * elements.length ^ K +
        elements.length ^ Q * (K * elements.length ^ (K - 1)) := by
  intro Q
  let slots := lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)
  let pos := fun q : Fin Q → F => positions low lv (List.ofFn q)
  let mism := fun p => (word p).length ≠ width ∨ value p ≠ encodeAt ω lv g p
  classical
  let D := (range (2 ^ lv.d)).filter mism
  have hD : D ⊆ range (2 ^ lv.d) := fun x hx => (mem_filter.mp hx).1
  have hcard : radius + 1 ≤ D.card := by
    have hh := hits_range_card mism (2 ^ lv.d)
    have far' : radius < hits (List.range (2 ^ lv.d)) mism := far
    simp only [D]; omega
  let a := fun (x : Fin Q → F) (u : ℕ) => if h : u < Q then
    value ((pos x).getD u 0) - encodeAt ω lv g ((pos x).getD u 0) else 0
  refine le_trans (hits.mono _ ?_) (le_trans (hits_far elements nodup low lv.d lv.strata
    (strataOf_le lv.d lv.queries lv.queries) D hD uniform slots rfl K hK a) ?_)
  · rintro r ⟨hgood, heq⟩
    refine ⟨fun j hj => ?_, ?_⟩
    · rw [← positions_getD low lv (fun i => r ⟨i.val, by omega⟩) j] at hj
      simp only [D, mem_filter, mism] at hj
      rcases hj.2 with h | h
      · exact absurd (hgood j j.isLt) h
      · simp only [a]; simp only [show (j : ℕ) < Q from j.isLt, ↓reduceDIte]
        exact sub_ne_zero.mpr h
    · let x := fun i : Fin Q => r ⟨i.val, by omega⟩
      let α := fun j : Fin K => r ⟨Q + j.val, by omega⟩
      have he : read x α = ∑ j ∈ range Q, value ((pos x).getD j 0) *
          Wide.ofE (eqList (List.ofFn α) j) := hread x α
      have hcon : C x α = ∑ j ∈ range Q, encodeAt ω lv g ((pos x).getD j 0) *
          Wide.ofE (eqList (List.ofFn α) j) := by
        rw [hC]
      have hsum : ∑ u ∈ range (2 ^ K), a x u * eqAt α u = ∑ j ∈ range Q,
          (value ((pos x).getD j 0) - encodeAt ω lv g ((pos x).getD j 0)) *
            Wide.ofE (eqList (List.ofFn α) j) := by
        rw [← sum_subset (range_mono hK) fun u _ hu => by
          simp only [a, show ¬ u < Q from fun h => hu (mem_range.mpr h), ↓reduceDIte, smul_ofE, zero_mul]]
        refine sum_congr rfl fun u hu => ?_
        simp only [a, show u < Q from mem_range.mp hu, ↓reduceDIte, eqList_ofFn, smul_ofE]
      show ∑ u ∈ range (2 ^ K), a x u * eqAt α u = 0
      rw [hsum]
      simp only [sub_mul, sum_sub_distrib, ← he, ← hcon]
      exact sub_eq_zero.mpr heq
  · exact Nat.add_le_add_right (Nat.mul_le_mul_right _ (Nat.div_le_div_right
      (Nat.pow_le_pow_left (Nat.mul_le_mul_left _ (by omega)) _))) _


end Constructions.FlockTyped

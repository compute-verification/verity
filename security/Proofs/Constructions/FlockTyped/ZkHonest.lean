module

public import Proofs.Constructions.FlockTyped.ZkLevels
public import Proofs.Constructions.FlockTyped.OpeningHiddenAsk
public import Proofs.Constructions.FlockTyped.ZkPositions

/-! The honest masked prover's answer against `assemble` of the core's real view: the inner argument's τ is the core's
⟨λ, μ⟩ (`padDot_core`) and its Y the core's Y₁ ‖ Y₂ (`zipWith_core`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

section inner
variable {F : Type} [Field F] (S : Constraints)

/-- **τ in the core's order**: ⟨a, μ⟩ over the deployed pads is Σ_i a(i)·μ(i) over the core's. -/
theorem padDot_core (a : Fin (padCount S) → F) (μ : FlockSoundness.ZK.PadIdx (exposedCount S) → F) :
    padDot a (List.ofFn fun j => μ (toPadIdx S j)) = ∑ i, a ⟨padNat S i, padNat_lt S i⟩ * μ i := by
  simp only [padDot]
  rw [foldr_finRange]
  rw [← (padEquiv S).sum_comp]
  refine Finset.sum_congr rfl fun i _ => ?_
  have li : toPadIdx S ⟨padNat S i, padNat_lt S i⟩ = i := (padEquiv S).left_inv i
  show a ⟨padNat S i, padNat_lt S i⟩ * (List.ofFn fun j => μ (toPadIdx S j)).getD (padNat S i) 0 = _
  rw [List.getD_eq_getElem?_getD, List.getElem?_ofFn]
  simp [padNat_lt S i, li]

/-- **Y in the core's order**: the pads and their padding plus β times the mask and its. -/
theorem zipWith_core (h μ : Fin (padCount S) → F) (hPad μPad : Fin innerPadding → F) (β : F) :
    List.zipWith (fun u v => u + β * v) (withPadding h hPad) (withPadding μ μPad) =
      List.ofFn (fun i => h i + β * μ i) ++ List.ofFn fun j => hPad j + β * μPad j := by
  have z : ∀ {k : ℕ} (u v : Fin k → F), List.zipWith (fun u v => u + β * v) (List.ofFn u) (List.ofFn v) =
      List.ofFn fun i => u i + β * v i := fun u v => by
    apply List.ext_getElem
    · rw [List.length_zipWith, List.length_ofFn, List.length_ofFn, List.length_ofFn, Nat.min_self]
    · intro n h₁ h₂
      rw [List.getElem_zipWith, List.getElem_ofFn, List.getElem_ofFn, List.getElem_ofFn]
  rw [withPadding, withPadding, List.zipWith_append (by rw [List.length_ofFn, List.length_ofFn]), z, z]

/-- Horner's rule: the code at x is Σ_i y_i·x^i. -/
theorem codeAt_ofFn : ∀ {n : ℕ} (v : Fin n → F) (x : F), codeAt (List.ofFn v) x = ∑ i, v i * x ^ i.val
  | 0, v, x => by simp [codeAt]
  | n + 1, v, x => by
    rw [List.ofFn_succ, show codeAt (v 0 :: List.ofFn fun i => v i.succ) x =
      codeAt (List.ofFn fun i => v i.succ) x * x + v 0 from rfl, codeAt_ofFn, Fin.sum_univ_succ, Finset.sum_mul]
    simp only [Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ]
    rw [add_comm]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    ring

theorem codeAt_append : ∀ (l₁ l₂ : List F) (x : F), codeAt (l₁ ++ l₂) x = codeAt l₁ x + x ^ l₁.length * codeAt l₂ x
  | [], l₂, x => by simp [codeAt]
  | a :: l₁, l₂, x => by
    rw [List.cons_append, show codeAt (a :: (l₁ ++ l₂)) x = codeAt (l₁ ++ l₂) x * x + a from rfl, codeAt_append,
      show codeAt (a :: l₁) x = codeAt l₁ x * x + a from rfl, List.length_cons, pow_succ]
    ring

/-- **The pads code at the column whose point is x**, in the core's order: Σ_i x^i·h_i over the pads, then the
    padding's at x^(k + j). -/
theorem codeAt_core (h : Fin (padCount S) → F) (hPad : Fin innerPadding → F) (x : F)
    (hf : FlockSoundness.ZK.PadIdx (exposedCount S) → F) (hh : ∀ j, h j = hf (toPadIdx S j)) :
    codeAt (withPadding h hPad) x =
      ∑ i, x ^ padNat S i * hf i + ∑ j, x ^ (padCount S + j.val) * hPad j := by
  rw [withPadding, codeAt_append, codeAt_ofFn, codeAt_ofFn, List.length_ofFn, Finset.mul_sum]
  congr 1
  · rw [← (padEquiv S).sum_comp]
    refine Finset.sum_congr rfl fun i _ => ?_
    have li : toPadIdx S ⟨padNat S i, padNat_lt S i⟩ = i := (padEquiv S).left_inv i
    show h ⟨padNat S i, padNat_lt S i⟩ * x ^ padNat S i = _
    rw [hh, li, mul_comm]
  · refine Finset.sum_congr rfl fun j _ => ?_
    rw [pow_add]
    ring

end inner

section rows
variable {F : Type} [Field F] (ω : ℕ → F) (padding : F) (packing : Packing F) (S : Constraints)

/-- Level 0's row p, value by value, in the core's form: each lane's message words at the code's coefficients plus
    its padding's, the table's lanes then the pairs' extra lanes. -/
def rowValues (g : ℕ → F) (vis : VisAt (F := F) S) (p : ℕ) :
    (Fin (lanes0 S) → F) × (Fin 2 → Fin 2 → F) :=
  (fun l => ∑ col : Fin (words0 S), g (col.val * lanes0 S + l.val) * code0 ω S p col.val +
      ∑ j : Fin (pad0 S), vis.1 l j * padCode0 ω padding S p j.val,
    fun r i => ∑ col : Fin (words0 S), vis.2.1 r i col * code0 ω S p col.val +
      ∑ j : Fin (pad0 S), vis.2.2 r i j * padCode0 ω padding S p j.val)

/-- **Level 0's hidden row p is the core's column**: each word the bits of its lane's value in the core's form. -/
theorem hiddenRow_core (g : ℕ → F) (vis : VisAt (F := F) S) (p : ℕ) :
    hiddenRow ω padding packing.bit (hiddenLevel0 S.m) (blindsAt S vis) g p =
      column0 packing (rowValues ω padding S g vis p) := by
  set lv := hiddenLevel0 S.m
  have hlen : (codeRow ω id lv g p ++ codeRow ω id { lv with lanes := 2 } (blindsAt S vis).table p).length =
      lanes0 S + extraLanes := by simp [codeRow_length, extraLanes, lanes0, lv]
  have padv : ∀ l, padAt ω (0 : F) padding lv.cols ((blindsAt S vis).lane lv l) p =
      ∑ j : Fin (pad0 S), (blindsAt S vis).pad l j.val * padCode0 ω padding S p j.val := by
    intro l
    rw [Blinds.lane, padAt_range ω padding id (fun _ _ => rfl), Finset.sum_mul, ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [id, padCode0, padBasis, padFactor, lv]
    ring
  apply List.ext_getElem
  · simp [hiddenRow_eq, hlen, column0, extraLanes]
  intro l h₁ h₂
  have hl : l < lanes0 S + extraLanes := by simpa [hiddenRow_eq, hlen] using h₁
  simp only [hiddenRow_eq, column0, List.getElem_map, List.getElem_zipIdx, Nat.zero_add]
  congr 1
  rw [padv]
  by_cases h : l < lanes0 S
  · have := codeRow_getElem ω id lv g p (show l < 2 ^ lv.lanes from h)
    rw [List.getElem_append_left (by rw [codeRow_length]; exact h)]
    rw [List.getElem?_eq_getElem (show l < (codeRow ω id lv g p).length by rw [codeRow_length]; exact h)] at this
    simp only [Option.some.injEq, id] at this
    rw [this, List.getElem_append_left (by simpa using h), List.getElem_ofFn]
    simp only [rowValues, encAt]
    congr 1
    · rw [← Fin.sum_univ_eq_sum_range (fun cc => g (cc * 2 ^ lv.lanes + l) * _)]
      rfl
    · refine Finset.sum_congr rfl fun j _ => ?_
      have hb := blindsAt_pad_lane S vis ⟨l, h⟩ j
      simp only at hb
      rw [hb]
  · obtain ⟨e, rfl⟩ : ∃ e, l = lanes0 S + e := ⟨l - lanes0 S, by omega⟩
    have he : e < 4 := by simp only [extraLanes] at hl; omega
    have := codeRow_getElem ω id { lv with lanes := 2 } (blindsAt S vis).table p
      (Nat.lt_of_lt_of_eq he (rfl : 4 = 2 ^ ({ lv with lanes := 2 } : Level).lanes))
    rw [List.getElem_append_right (by rw [codeRow_length]; simp [lanes0, lv])]
    simp only [codeRow_length, show lanes0 S + e - 2 ^ lv.lanes = e by simp [lanes0, lv]] at this ⊢
    rw [List.getElem?_eq_getElem (by rw [codeRow_length]; exact Nat.lt_of_lt_of_eq he rfl)] at this
    simp only [Option.some.injEq, id] at this
    rw [this, List.getElem_append_right (by simp)]
    simp only [List.length_ofFn, Nat.add_sub_cancel_left]
    have ex : ∀ cc : Fin (words0 S), (blindsAt S vis).table (cc.val * 2 ^ 2 + e) =
        vis.2.1 ⟨e / 2, by omega⟩ ⟨e % 2, by omega⟩ cc := fun cc => by
      have hc := cc.isLt
      simp only [Blinds.table, blindsAt, extendFin, extraLanes,
        show (cc.val * 2 ^ 2 + e) % 4 = e by omega, show (cc.val * 2 ^ 2 + e) / 4 = cc.val by omega, he, hc,
        ↓reduceDIte]
    have pd : ∀ j : Fin (pad0 S), (blindsAt S vis).pad (lanes0 S + e) j.val =
        vis.2.2 ⟨e / 2, by omega⟩ ⟨e % 2, by omega⟩ j := fun j => by
      simp only [blindsAt, extendFin, extraLanes, show lanes0 S + e < lanes0 S + 4 by omega, j.isLt, ↓reduceDIte,
        show ¬ (lanes0 S + e < lanes0 S) by omega, Nat.add_sub_cancel_left]
    have enc : encAt ω { lv with lanes := 2 } (fun cc => (blindsAt S vis).table (cc * 2 ^ 2 + e)) p =
        ∑ col : Fin (words0 S), vis.2.1 ⟨e / 2, by omega⟩ ⟨e % 2, by omega⟩ col * code0 ω S p col.val := by
      simp only [encAt]
      rw [← Fin.sum_univ_eq_sum_range (fun cc => (blindsAt S vis).table (cc * 2 ^ 2 + e) * _)]
      refine Finset.sum_congr rfl fun cc _ => ?_
      rw [ex cc]
      rfl
    rw [enc]
    simp only [pd]
    rcases (by omega : e = 0 ∨ e = 1 ∨ e = 2 ∨ e = 3) with rfl | rfl | rfl | rfl <;> rfl

/-- **Level 0's leaves, rebuilt by position**: where the opened leaves and the others are the hidden rows' leaves
    under the tape's salts, the leaves `assemble` lays out are the commitment's. -/
theorem level0_leaves {Digest : Type} [Inhabited Digest] (leaf : List Word → List Bool → Digest) (g : ℕ → F)
    (vis : VisAt (F := F) S) (opened : List ℕ) {n n' : ℕ} (hn : opened.length = n)
    (hn' : (others (hiddenLevel0 S.m).d opened).length = n') (ss : List (List Bool)) (σ : ℕ → List Bool)
    (hss : ∀ p < 2 ^ (hiddenLevel0 S.m).d, ss.getD p [] = σ p) (a : Fin n → Digest) (b : Fin n' → Digest)
    (ha : ∀ k : Fin n, a k = leaf (column0 packing (rowValues ω padding S g vis (opened.getD k.val 0)))
      (σ (opened.getD k.val 0)))
    (hb : ∀ k : Fin n', b k = leaf (column0 packing (rowValues ω padding S g vis
      ((others (hiddenLevel0 S.m).d opened).getD k.val 0))) (σ ((others (hiddenLevel0 S.m).d opened).getD k.val 0))) :
    (List.range (2 ^ (hiddenLevel0 S.m).d)).map (fun p =>
        leaf (((List.range (2 ^ (hiddenLevel0 S.m).d)).map
          (hiddenRow ω padding packing.bit (hiddenLevel0 S.m) (blindsAt S vis) g)).getD p []) (ss.getD p [])) =
      (List.range (2 ^ (hiddenLevel0 S.m).d)).map (byPosition opened (others (hiddenLevel0 S.m).d opened) a b) := by
  refine List.map_congr_left fun p hp => ?_
  have hp := List.mem_range.mp hp
  rw [byPosition_eq _ opened hn hn' a b (fun p => leaf (column0 packing (rowValues ω padding S g vis p)) (σ p)) ha hb p hp,
    hss p hp, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hp, Option.map_some,
    Option.getD_some, hiddenRow_core]

end rows

end Constructions.FlockTyped

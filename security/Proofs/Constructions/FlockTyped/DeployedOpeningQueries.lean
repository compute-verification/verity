module

public import Proofs.Constructions.FlockTyped.DeployedOpeningRounds
public import Proofs.Flock.Soundness.Refine.ExecLM

/-! The sum a level's queries enforce against the deployed one (`Flock.queryLevel`'s e, `Refine.consE`): the typed
weights `eqList` are the deployed tables `eqTable` and `eqTableK` entry by entry, below their sizes (`eqList_table`,
`eqList_tableK`), so the two sums are the same on rows of the level's width. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 eqTableK)
open FlockSoundness.Refine (gOf gOf_add gOf_mul gOf_one fOf fOf_add fOf_mul fOf_one fOf_injective consE)

/-- eq at a point is the product of its coordinates' factors, through any map that respects + , · and 1. -/
theorem eqList_map {W R : Type} [Add W] [Mul W] [OfNat W 0] [OfNat W 1] [CommRing R] (φ : W → R)
    (hadd : ∀ a b, φ (a + b) = φ a + φ b) (hmul : ∀ a b, φ (a * b) = φ a * φ b) (hone : φ 1 = 1) (point : List W)
    (u : ℕ) : φ (eqList point u) = FlockSoundness.Model.eqList (point.map φ) u := by
  rw [FlockSoundness.Refine.eqList_eq]
  unfold eqList eqAt
  have key : ∀ (l : List (Fin point.length)) (a : W),
      φ (l.foldl (fun acc j => acc * if u.testBit j.val then point.get j else 1 + point.get j) a) =
        φ a * (l.map fun j => if u.testBit j.val then φ (point.get j) else 1 + φ (point.get j)).prod := by
    intro l
    induction l with
    | nil => intro a; simp
    | cons j l ih =>
      intro a
      rw [List.foldl_cons, ih, hmul, List.map_cons, List.prod_cons]
      split_ifs <;> (try simp only [hadd, hone]) <;> ring
  rw [key, hone, one_mul, ← List.ofFn_eq_map, List.prod_ofFn, List.length_map, ← Fin.prod_univ_eq_prod_range]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [List.getD_eq_getElem _ _ (by simp), List.getElem_map]
  rfl

/-- The typed eq over F is the deployed table, below its size. -/
theorem eqList_table (alpha : List F128) (j : ℕ) (hj : j < 2 ^ alpha.length) :
    eqList alpha j = (_root_.Flock.eqTable alpha.toArray)[j]! := by
  apply fOf_injective
  rw [FlockSoundness.Refine.eqTable_eqList _ j (by simpa using hj), eqList_map fOf fOf_add fOf_mul fOf_one]

/-- The typed eq over K is the deployed table, below its size. -/
theorem eqList_tableK (fold : List (Wide F128)) (l : ℕ) (hl : l < 2 ^ fold.length) :
    wide (eqList fold l) = (eqTableK (fold.toArray.map wide))[l]! := by
  apply gOf_inj
  rw [FlockSoundness.Refine.eqTableK_eqList _ l (by simpa using hl)]
  rw [show gOf (wide (eqList fold l)) = (gOf ∘ wide) (eqList fold l) from rfl,
    eqList_map (gOf ∘ wide) (fun a b => by simp [wide_add, gOf_add]) (fun a b => by simp [wide_mul, gOf_mul])
      (by simp [wide_one, gOf_one])]
  simp

theorem zipIdx_eq {α : Type} [Inhabited α] (l : List α) : l.zipIdx = (List.range l.length).map fun j => (l[j]!, j) := by
  refine List.ext_getElem (by simp) fun i h1 h2 => ?_
  simp only [List.getElem_zipIdx, List.getElem_map, List.getElem_range, Nat.zero_add]
  rw [getElem!_pos l i (by simpa using h1)]

/-- A sum mapped term by term. -/
theorem foldl_hom {W V : Type} [Add W] [Add V] (φ : W → V) (hadd : ∀ a b, φ (a + b) = φ a + φ b) (G : ℕ → W)
    (G' : ℕ → V) : ∀ (l : List ℕ) (a : W), (∀ j ∈ l, φ (G j) = G' j) →
      φ (l.foldl (fun e j => e + G j) a) = l.foldl (fun e j => e + G' j) (φ a)
  | [], _, _ => rfl
  | j :: l, a, h => by
    rw [List.foldl_cons, List.foldl_cons, foldl_hom φ hadd G G' l _ fun i hi => h i (List.mem_cons_of_mem j hi), hadd,
      h j (List.mem_cons_self ..)]

/-- **The queries' sum is the deployed one**: on q rows of the level's width, read as words that `pack` undoes, and
consistency coins enough for q, `enforced` is the deployed e. -/
theorem enforced_deployed (pack : Word → F128) (word : F128 → Word) (hpw : ∀ x, pack (word x) = x)
    (fold : List (Wide F128)) (alpha : List F128) (rows : Array (Array F128)) (q : ℕ) (hq : rows.size = q)
    (hrows : ∀ j < q, rows[j]!.size = 2 ^ fold.length) (halpha : q ≤ 2 ^ alpha.length) :
    wide (enforced pack fold alpha (rows.toList.map (·.toList.map word))) =
      consE rows q alpha.toArray (fold.toArray.map wide) := by
  unfold enforced consE
  rw [zipIdx_eq, List.foldl_map]
  simp only [List.length_map, Array.length_toList, hq]
  refine (foldl_hom wide wide_add _ _ _ _ fun j hj => ?_).trans rfl
  have hj : j < q := List.mem_range.mp hj
  have hrow : (rows.toList.map (·.toList.map word))[j]! = rows[j]!.toList.map word := by
    rw [getElem!_pos _ j (by simp; omega), List.getElem_map, Array.getElem_toList, getElem!_pos rows j (by omega)]
  simp only [hrow]
  rw [wide_smul, eqList_table alpha j (by omega), zipIdx_eq, List.foldl_map]
  congr 1
  simp only [List.length_map, Array.length_toList]
  refine (foldl_hom wide wide_add _ _ _ _ fun l hl => ?_).trans rfl
  have hl : l < rows[j]!.size := List.mem_range.mp hl
  rw [getElem!_pos _ l (by simp; omega), List.getElem_map, Array.getElem_toList, hpw, wide_smul,
    eqList_tableK fold l (by rw [← hrows j hj]; exact hl), getElem!_pos rows[j]! l hl]

end Constructions.FlockTyped.Deployed

namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256)
open FlockSoundness.Refine (gOf gOf_mul lhsE)

theorem getD_zero (yr : Array F128) (i : ℕ) : yr.toList.getD i (Sent.zero F128 : F128) = yr[i]! := by
  rw [List.getD_eq_getElem?_getD, Array.getElem?_toList, getElem!_def]
  cases yr[i]? <;> rfl

/-- **The last equation is the deployed final check**, on weights that are the deployed residual's: the word against
its weight is the claim exactly when the deployed left-hand side is the deployed sum. -/
theorem lastEquation_deployed (ext : ℕ) (weight : ℕ → Wide F128) (res : Array F256)
    (hres : ∀ y < 2 ^ ext, res[y]! = wide (weight y)) (yr : Array F128) (claim : Wide F128) :
    Hold (lastEquation ext weight yr.toList claim) ↔ lhsE yr ext res = wide claim := by
  have hl : wide ((List.range (2 ^ ext)).foldl (fun acc y =>
      acc + (⟨yr.toList.getD (2 * y) (Sent.zero F128), yr.toList.getD (2 * y + 1) (Sent.zero F128)⟩ : Wide F128) *
        weight y) ⟨Sent.zero F128, Sent.zero F128⟩) = lhsE yr ext res := by
    unfold lhsE
    rw [← Array.foldl_toList, Array.toList_range]
    refine (foldl_hom wide wide_add _ _ _ _ fun y hy => ?_).trans rfl
    rw [wide_mul, getD_zero, getD_zero, hres y (List.mem_range.mp hy)]
    apply gOf_inj
    rw [gOf_mul, gOf_mul, mul_comm]
    rfl
  unfold lastEquation Hold
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
  rw [← hl]
  constructor
  · rintro ⟨h0, h1⟩
    exact congrArg₂ (fun a b => (⟨a, b⟩ : F256)) h0 h1
  · intro h
    exact ⟨congrArg F256.c0 h, congrArg F256.c1 h⟩

end Constructions.FlockTyped.Deployed

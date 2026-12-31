module

public import Proofs.Constructions.FlockTyped.ZkPositions
public import Proofs.Constructions.FlockTyped.ZkTable
public import Mathlib.Logic.Equiv.Fin.Basic
public import Mathlib.Data.ZMod.Defs

/-! The relabellings the prover's window is built from: a bit of GF(2) as a Boolean (`boolZMod`), a block of functions
as one flat function (`flatEquiv`, read by `flat_ofFn`), and the positions below 2^d as those a list holds and its
others (`posEquiv`, read by `byPosition_posEquiv`), with salts at them (`posBitsEquiv`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- A bit of GF(2) as a Boolean. -/
def boolZMod : ZMod 2 ≃ Bool where
  toFun y := decide (y = 1)
  invFun b := if b then 1 else 0
  left_inv y := by fin_cases y <;> rfl
  right_inv b := by cases b <;> rfl

/-- A salt's bits as Booleans. -/
def bitsEquiv (k : ℕ) : (Fin k → ZMod 2) ≃ (Fin k → Bool) := Equiv.arrowCongr (Equiv.refl _) boolZMod

theorem ofFn_bitsEquiv {k : ℕ} (y : Fin k → ZMod 2) : List.ofFn (bitsEquiv k y) = SaltBits.bits y := rfl

/-- m blocks of k entries as one function of m·k entries, block p at p·k. -/
def flatEquiv {α : Type} (m k : ℕ) : (Fin m → Fin k → α) ≃ (Fin (m * k) → α) where
  toFun f i := f ⟨i.val / k, Nat.div_lt_of_lt_mul (by simp [Nat.mul_comm, i.isLt])⟩
    ⟨i.val % k, Nat.mod_lt _ (Nat.pos_of_ne_zero fun h => by have := i.isLt; simp [h] at this)⟩
  invFun g p j := g ⟨p.val * k + j.val, by
    calc p.val * k + j.val < p.val * k + k := by omega
      _ = (p.val + 1) * k := by ring
      _ ≤ m * k := Nat.mul_le_mul_right _ p.isLt⟩
  left_inv f := by
    funext p j
    have hk : 0 < k := Nat.pos_of_ne_zero fun h => by have := j.isLt; omega
    have h1 : (p.val * k + j.val) / k = p.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hk, Nat.div_eq_of_lt j.isLt, Nat.zero_add]
    have h2 : (p.val * k + j.val) % k = j.val := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt j.isLt]
    exact congrArg₂ f (Fin.ext h1) (Fin.ext h2)
  right_inv g := by
    funext i
    exact congrArg g (Fin.ext (Nat.div_add_mod' i.val k))

/-- The flat function's entries, block by block. -/
theorem flat_ofFn {α : Type} (m k : ℕ) (f : Fin m → Fin k → α) :
    List.ofFn (flatEquiv m k f) = (List.finRange m).flatMap fun p => List.ofFn (f p) := by
  rw [List.ofFn_mul, List.flatMap_def, ← List.ofFn_eq_map]
  congr 1
  apply List.ofFn_inj.mpr
  funext p
  apply List.ofFn_inj.mpr
  funext j
  have hk : 0 < k := Nat.pos_of_ne_zero fun h => by have := j.isLt; omega
  have h1 : (p.val * k + j.val) / k = p.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hk, Nat.div_eq_of_lt j.isLt, Nat.zero_add]
  have h2 : (p.val * k + j.val) % k = j.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt j.isLt]
  exact congrArg₂ f (Fin.ext h1) (Fin.ext h2)

section positions
variable (d : ℕ) (l hid : List ℕ) (nd : l.Nodup) (ndh : hid.Nodup) (lt : ∀ p ∈ l, p < 2 ^ d)
  (mem : ∀ p, p ∈ hid ↔ p < 2 ^ d ∧ p ∉ l) {n n' : ℕ} (hn : l.length = n) (hn' : hid.length = n')

/-- **The positions below 2^d** as those l holds, by their place in l, and the others, hid, by theirs. -/
def posEquiv : Fin n ⊕ Fin n' ≃ Fin (2 ^ d) where
  toFun
    | .inl q => ⟨l[q.val]'(hn ▸ q.isLt), lt _ (List.getElem_mem _)⟩
    | .inr q => ⟨hid[q.val]'(hn' ▸ q.isLt), ((mem _).mp (List.getElem_mem _)).1⟩
  invFun p := if h : p.val ∈ l then .inl ⟨l.idxOf p.val, hn ▸ List.idxOf_lt_length_iff.mpr h⟩
    else .inr ⟨hid.idxOf p.val, hn' ▸ List.idxOf_lt_length_iff.mpr ((mem _).mpr ⟨p.isLt, h⟩)⟩
  left_inv q := by
    rcases q with q | q
    · have hq : q.val < l.length := hn ▸ q.isLt
      simp only [List.getElem_mem, ↓reduceDIte, Sum.inl.injEq]
      apply Fin.ext
      simpa using List.get_idxOf nd ⟨q.val, hq⟩
    · have hq : q.val < hid.length := hn' ▸ q.isLt
      have nm : hid[q.val] ∉ l := ((mem _).mp (List.getElem_mem hq)).2
      simp only [nm, ↓reduceDIte, Sum.inr.injEq]
      apply Fin.ext
      simpa using List.get_idxOf ndh ⟨q.val, hq⟩
  right_inv p := by
    by_cases h : p.val ∈ l
    · simp only [h, ↓reduceDIte]
      apply Fin.ext
      simp
    · simp only [h, ↓reduceDIte]
      apply Fin.ext
      simp

/-- A leaf by position is the leaf of its side of `posEquiv`. -/
theorem byPosition_posEquiv {α : Type} [Inhabited α] (a : Fin n → α) (b : Fin n' → α) (p : Fin (2 ^ d)) :
    byPosition l hid a b p.val = Sum.elim a b ((posEquiv d l hid nd ndh lt mem hn hn').symm p) := by
  unfold byPosition
  by_cases h : p.val ∈ l
  · have hi : l.idxOf p.val < n := hn ▸ List.idxOf_lt_length_iff.mpr h
    simp [posEquiv, h, atIdx, hi]
  · have m : p.val ∈ hid := (mem _).mpr ⟨p.isLt, h⟩
    have hi : hid.idxOf p.val < n' := hn' ▸ List.idxOf_lt_length_iff.mpr m
    simp [posEquiv, h, atIdx, hi]

include lt mem hn' in
/-- No leaf past 2^d. -/
theorem byPosition_past {α : Type} [Inhabited α] (a : Fin n → α) (b : Fin n' → α) (p : ℕ) (hp : 2 ^ d ≤ p) :
    byPosition l hid a b p = default := by
  have h : p ∉ l := fun m => absurd (lt p m) (by omega)
  have h' : p ∉ hid := fun m => absurd ((mem p).mp m).1 (by omega)
  have hi : ¬ hid.idxOf p < n' := by rw [← hn', List.idxOf_lt_length_iff]; exact h'
  simp [byPosition, h, atIdx, hi]

/-- Salts by position: those of the positions l holds, by their place in l, and those of the others. -/
def posBitsEquiv (sb : ℕ) : (Fin n → SaltBits sb) × (Fin n' → SaltBits sb) ≃ (Fin (2 ^ d) → Fin sb → Bool) :=
  (Equiv.sumArrowEquivProdArrow _ _ _).symm.trans
    (Equiv.arrowCongr (posEquiv d l hid nd ndh lt mem hn hn') (bitsEquiv sb))

theorem posBits_byPosition (sb : ℕ) (a : Fin n → SaltBits sb) (b : Fin n' → SaltBits sb) (p : Fin (2 ^ d)) :
    List.ofFn (posBitsEquiv d l hid nd ndh lt mem hn hn' sb (a, b) p) =
      byPosition l hid (fun q => (a q).bits) (fun q => (b q).bits) p.val := by
  rw [byPosition_posEquiv d l hid nd ndh lt mem hn hn']
  show List.ofFn (bitsEquiv sb (Sum.elim a b ((posEquiv d l hid nd ndh lt mem hn hn').symm p))) = _
  rcases (posEquiv d l hid nd ndh lt mem hn hn').symm p with q | q <;> rfl

/-- The salts by position, every position past 2^d empty. -/
theorem posBits_extend (sb : ℕ) (a : Fin n → SaltBits sb) (b : Fin n' → SaltBits sb) :
    extendFin [] (fun j => List.ofFn (posBitsEquiv d l hid nd ndh lt mem hn hn' sb (a, b) j)) =
      byPosition l hid (fun q => (a q).bits) (fun q => (b q).bits) := by
  funext p
  unfold extendFin
  by_cases hp : p < 2 ^ d
  · simp only [hp, ↓reduceDIte]
    exact posBits_byPosition d l hid nd ndh lt mem hn hn' sb a b ⟨p, hp⟩
  · simp only [hp, ↓reduceDIte]
    rw [byPosition_past d l hid lt mem hn' _ _ p (by omega)]
    rfl

/-- The salts by position, flat. -/
theorem posBits_flat (sb : ℕ) (a : Fin n → SaltBits sb) (b : Fin n' → SaltBits sb) :
    List.ofFn (flatEquiv _ sb (posBitsEquiv d l hid nd ndh lt mem hn hn' sb (a, b))) =
      (List.range (2 ^ d)).flatMap (byPosition l hid (fun q => (a q).bits) (fun q => (b q).bits)) := by
  have e : List.range (2 ^ d) = (List.finRange (2 ^ d)).map Fin.val :=
    List.ext_getElem (by simp) fun i _ _ => by simp
  rw [flat_ofFn, e, List.flatMap_map]
  exact List.flatMap_congr fun p _ => posBits_byPosition d l hid nd ndh lt mem hn hn' sb a b p

end positions

end Constructions.FlockTyped

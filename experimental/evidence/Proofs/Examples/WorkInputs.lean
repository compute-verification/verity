module

import all Init.Data.Array.Basic
public import verity.circuits.Evaluation
public import security.Proofs.Complexity.Trace
public import evidence.Examples.Rounds.Matrix
public import security.Proofs.Examples.Boolean

/-! Vary a matrix operand and a private input while holding both
    circuits and the salt support fixed. The measured circuit is
    an arithmetic fragment. It excludes communication and proofs. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Example.WorkInputs
open Binary

/-- One salt bit changes the factor for the first row. -/
def salt (s : Bool) : Bits 8 := fun i => s && i == 0

/-- Rows of A are (1,0) and (2y,0). Both B columns are (1,0).
    The last eight bytes are formed and peeled products respectively. -/
def declared (y s : Bool) : Matrix.Trace := fun g =>
  if g.val = 2 then (if y then 2 else 0)
  else if g.val < 8 then (if g.val % 2 = 0 then 1 else 0)
  else if g.val < 10 then (if s then 8 else 5)
  else if g.val < 12 then (if y then 7 else 3)
  else if g.val < 14 then 1 else if y then 2 else 0

theorem tiles : Matrix.validTiles [0,1,2,3] = true ∧ Matrix.policy 4 2 = true ∧
    ∀ y s t, Pearl.checkTile (salt s) t (declared y s ∘ Matrix.ports t) = true := by
  decide

theorem equations (y s : Bool) (t : Fin 4) : Matrix.correct (salt s) t (declared y s) :=
  (Matrix.check_iff ..).mp (tiles.2.2 y s t)

/-- Inputs are two private data bits, a salt and the constant one.
    Gate 4 supplies the changed low bit of both formed products.
    Gates 5 and 6 retain a data parity and its salted version. -/
def actual : CircuitDescription Op where
  size := 7
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => .input
    | ⟨4,_⟩ => .apply .add (fun i => if i = 0 then 2 else 3)
    | ⟨5,_⟩ => .apply .add (fun i => if i = 0 then 0 else 1)
    | ⟨6,_⟩ => .apply .add (fun i => if i = 0 then 5 else 2)
  outputCount := 1
  output _ := 4

local instance : NeZero actual.size := ⟨by decide⟩

abbrev Data := Bool × Bool
abbrev Run := Data × Bool

def input (w : Run) (i : Fin 3) : Bool :=
  if i = 0 then w.1.1 else if i = 1 then w.1.2 else w.2

def raw (w : Run) (i : actual.Gate) :=
  if h : i.val < 3 then input w ⟨i.val,h⟩ else true

def τ (w : Run) : actual.Trace := fun g =>
  if g.val < 4 then raw w g else if g.val = 4 then w.2 ^^ true
  else if g.val = 5 then w.1.1 ^^ w.1.2 else (w.1.1 ^^ w.1.2) ^^ w.2

theorem evaluated (w : Run) : actual.evaluate eval (raw w) = τ w := by
  apply actual.evaluate_eq
  · intro i
    match i with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => trivial
    | ⟨4,_⟩ | ⟨5,_⟩ | ⟨6,_⟩ => rfl
  · intro i h
    match i with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl
    | ⟨4,_⟩ | ⟨5,_⟩ | ⟨6,_⟩ => contradiction

abbrev Bit := Matrix.Gate × Fin 8
def bit (y s : Bool) (p : Bit) := (declared y s p.1).toNat.testBit p.2

/-- The decoder gets constants, the raw inputs and every declared bit. -/
abbrev Index := Bool ⊕ Fin 3 ⊕ Bit
def available (w : Run) : Index → Bool := Sum.elim id (Sum.elim (input w) (bit w.1.2 w.2))
def low : Index := .inr (.inr (Matrix.raw 0,0))

theorem low_bit (w : Run) : available w low = τ w 4 := by
  obtain ⟨⟨_,y⟩,s⟩ := w
  change bit y s (Matrix.raw 0,0) = (s ^^ true)
  cases y <;> cases s <;> decide

/-- Every declared bit is a constant, y, s or the complement of s.
    There is one fixed position for each, even when both inputs vary. -/
theorem bit_functions (p : Bit) :
    (∃ b, ∀ y s, bit y s p = b) ∨ (∀ y s, bit y s p = y) ∨
      (∀ y s, bit y s p = s) ∨ (∀ y s, bit y s p = (s ^^ true)) := by
  obtain ⟨g,i⟩ := p
  revert g i
  decide

private theorem valid (w : Run) (g : actual.Gate) : actual.correctAt eval (τ w) g := by
  rw [← evaluated]
  exact actual.evaluate_correct eval (raw w) g

def initial (w : Run) : Bool ⊕ Fin 3 → Bool := Sum.elim id (input w)

/-- The low bit of the first formed product saves one gate throughout.
    To show it is new, it suffices to vary the salt at x = y = 0. -/
theorem stable :
    let bits := fun (w : Run) => bit w.1.2 w.2
    (Complexity.missing actual (fun _ => True) (fun w => Sum.elim (initial w) (bits w)) τ).length + 1 ≤
      (Complexity.missing actual (fun _ => True) initial τ).length := by
  apply Complexity.across_inputs actual _ _ _ _ (fun w => w.1 = (false,false))
    (fun _ _ => trivial) [(Matrix.raw 0,0)]
  · intro j hj
    refine ⟨4,trivial,fun w _ => ?_⟩
    obtain rfl : j = (Matrix.raw 0,0) := by simpa using hj
    exact (low_bit w).symm
  · intro j hj
    obtain rfl : j = (Matrix.raw 0,0) := by simpa using hj
    simp only [Prod.forall,Sum.exists]
    decide
  · exact List.pairwise_singleton _ _

/-- Price the exact same trace with raw inputs alone and then with
    the entire declaration. Each list names the first gate producing
    each missing function. No gate is needed for its later copies. -/
theorem each (d : Data) {u : Nat} :
    (initial ⟶[eval, (fun w => w.1 = d), u] τ ↔ 1 ≤ u) ∧
    (available ⟶[eval, (fun w => w.1 = d), u] τ ↔ 0 ≤ u) := by
  constructor
  · apply Complexity.price actual _ _ _ eval (fun w _ => valid w) _ [4] (by decide)
    all_goals
      obtain ⟨x,y⟩ := d
      revert x y
      simp only [Prod.forall,Sum.exists] <;> decide
  · apply Complexity.price actual _ _ _ eval (fun w _ => valid w) _ [] (by decide)
    all_goals
      obtain ⟨x,y⟩ := d
      revert x y
      simp only [Prod.forall,Prod.exists,Sum.exists] <;> decide

theorem operand {u : Nat} :
    (initial ⟶[eval, (fun w => w.1.1 = false), u] τ ↔ 2 ≤ u) ∧
    (available ⟶[eval, (fun w => w.1.1 = false), u] τ ↔ 1 ≤ u) := by
  constructor
  · apply Complexity.price actual _ _ _ eval (fun w _ => valid w) _ [4,6] (by decide)
    all_goals simp only [Prod.forall,Sum.exists] <;> decide
  · apply Complexity.price actual _ _ _ eval (fun w _ => valid w) _ [6] (by decide)
    all_goals simp only [Prod.forall,Prod.exists,Sum.exists] <;> decide

theorem joint {u : Nat} :
    (initial ⟶[eval, (fun _ => True), u] τ ↔ 3 ≤ u) ∧
    (available ⟶[eval, (fun _ => True), u] τ ↔ 2 ≤ u) := by
  constructor
  · apply Complexity.price actual _ _ _ eval (fun w _ => valid w) _ [4,5,6] (by decide)
    all_goals simp only [Prod.forall,Sum.exists] <;> decide
  · apply Complexity.price actual _ _ _ eval (fun w _ => valid w) _ [5,6] (by decide)
    all_goals simp only [Prod.forall,Prod.exists,Sum.exists] <;> decide

end Verity.Example.WorkInputs

namespace Verity.Example.ResultBits
open Rounds.Examples.Matrix

-- The low result bit in each of the four published rows.
def low (x : Store.Data) (i : Fin 4) : Bool :=
  (roots x)[128 + 16*i.val]'(by have size : (roots x).length = 192 := rfl; omega)

def isolate (i : Fin 4) : Store.Data := fun j =>
  bits (if j == Pearl.inputs i 0 || j == Pearl.inputs i 2 then 1 else 0)

/-- The four commitments have different addresses. With these operands
the four low bits are all one, independently of the product salt. -/
theorem fixed : ∀ i, low data i = true := by decide +kernel

theorem salt_only : ¬ DistinctOn (fun _ : Bits 8 => True) (fun _ => low data) batch.positions := by
  intro h
  change List.Pairwise _ ((0 : Fin 4) :: [1,2,3]) at h
  obtain ⟨_,_,ne⟩ := (List.pairwise_cons.mp h).1 1 (by simp)
  exact ne ((fixed 0).trans (fixed 1).symm)

/-- Varying both operands lets one product differ from all others.
This verifies separation alone. It does not locate computed gates. -/
theorem varying_operands : DistinctOn (fun _ : Store.Data => True) low batch.positions := by
  have sep : ∀ i j : Fin 4, i ≠ j → low (isolate i) i ≠ low (isolate i) j := by decide +kernel
  have nodup : batch.positions.Nodup := List.nodup_finRange _
  exact List.Pairwise.imp (fun {i j} h => ⟨isolate i,trivial,sep i j h⟩) nodup

end Verity.Example.ResultBits

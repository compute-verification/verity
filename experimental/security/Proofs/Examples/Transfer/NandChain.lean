module

public import security.Proofs.Transfer.LeafTests
public import security.Proofs.Examples.Transfer.Wires

/-! A chain uses d NANDs for d+1 inputs. For position j, set every
    future input to one and the immediately preceding input to zero.
    This makes the final answer sensitive to j. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.NandChain
open Verity Program Classical
open FullHash (Listed width wires nand_two nand raw)
variable {d m h : Nat}

def state (u : Bits (d+1)) : Nat → Bool
  | 0 => u 0
  | k+1 => if h : k < d then nand (state u k) (u ⟨k+1,by omega⟩) else state u k

def test (j : Fin (d+1)) (b : Bool) : Bits (d+1) := fun k =>
  if k = j then b else decide (k.val = 0 ∨ k.val+1 ≠ j.val)

theorem stable (j : Fin (d+1)) (b c : Bool) (k) (ne : k ≠ j) :
    test j b k = test j c k := by simp [test,ne]

theorem sensitive (j : Fin (d+1)) (b c : Bool)
    (same : state (test j b) d = state (test j c) d) : b = c := by
  have before (k : Nat) (h : k+1 = j.val) (v : Bool) : state (test j v) k = true := by
    cases k with
    | zero =>
      have ne : (0 : Fin (d+1)) ≠ j := fun e => Nat.zero_ne_one
        ((congrArg Fin.val e).trans h.symm)
      simp [state,test,ne,← h]
    | succ k =>
      have ne : (⟨k+1,by omega⟩ : Fin (d+1)) ≠ j := fun eq =>
        (show k+1 ≠ j.val by omega) (congrArg Fin.val eq)
      rw [state]
      simp [show k < d by omega,test,ne,h,nand]
  have at_j (h : state (test j b) j.val = state (test j c) j.val) : b = c := by
    cases e : j.val with
    | zero => simpa [state,test,show j = 0 from Fin.ext e] using h
    | succ k =>
      rw [e,state,state] at h
      have a : (⟨k+1,by omega⟩ : Fin (d+1)) = j := Fin.ext e.symm
      simpa [show k < d by omega,before k e.symm,a,test,nand] using h
  have step (k : Nat) (le : k ≤ d) (from_j : j.val ≤ k)
      (eq : state (test j b) k = state (test j c) k) : b = c := by
    induction k with
    | zero => exact at_j (by rwa [show j.val = 0 by omega])
    | succ k ih =>
      by_cases e : j.val = k+1
      · exact at_j (by rwa [e])
      have ne : (⟨k+1,by omega⟩ : Fin (d+1)) ≠ j := fun eq =>
        (show k+1 ≠ j.val by omega) (congrArg Fin.val eq)
      apply ih (by omega) (by omega)
      rw [state,state] at eq
      simpa [show k < d by omega,test,ne,show k+1+1 ≠ j.val by omega,nand] using eq
  exact step d (Nat.le_refl _) (by omega) same

abbrev Leaf (m d : Nat) := Fin m × Fin (d+1)

/-- Starting partway down a chain is useful for comparison with
    uniform inputs. Taking start = 0 gives the ordinary evaluator. -/
def suffix (start : Fin (d+1)) (u : Bits (d+1)) : Nat → Bool
  | 0 => u start
  | k+1 => if h : start.val+k < d then
      nand (suffix start u k) (u ⟨start.val+k+1,by omega⟩) else suffix start u k

theorem full (u : Bits (d+1)) (k : Nat) : suffix 0 u k = state u k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [suffix,state,ih]

abbrev Input (h m d : Nat) := (Fin h ⊕ Bool) ⊕ Leaf m d

theorem evaluate {W : Type} (X : W → Input h m d → Bool) (start : Fin (d+1))
    (k : Nat) (fits : start.val+k ≤ d) :
    X ⟶[BitOp.eval,fun _ => True,k*m] (fun w i =>
      suffix start (fun j => X w (.inr (i,j))) k) := by
  induction k with
  | zero => rw [Nat.zero_mul]; exact wires X (fun i => .inr (i,start))
  | succ k ih =>
    let j : Fin (d+1) := ⟨start.val+k+1,by omega⟩
    obtain ⟨C,le,f,r,ok⟩ := nand_two (ih (by omega)) (wires X (fun i => .inr (i,j)))
    rw [show width (Fin m) = m from List.length_finRange,Nat.add_zero] at le
    refine ⟨C,by rw [Nat.succ_mul]; exact le,f,r,?_⟩
    intro w _
    rw [ok w trivial]
    funext i
    simp [suffix,show start.val+k < d by omega,j]

theorem exact_cost {W : Type} (X : W → Input h m d → Bool) :
    X ⟶[BitOp.eval,fun _ => True,d*m] (fun w i =>
      state (fun j => X w (.inr (i,j))) d) := by
  simpa only [full] using evaluate X 0 d (by simp)

end Verity.Transfer.NandChain

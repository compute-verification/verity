module

public import security.Proofs.Examples.Transfer.LongCircuit

/-! Recover the declared binary matrix product. The cost of computing
    the correction is separate from the cost of supplying the table. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity
open FullHash (raw)

variable {t m n h : Nat}
variable (port : Layout t m n h) (x : Bits h) (r : Tape t m n) (i : Cell t m)

def A (k : Fin n) := raw x (port (i.1,false,i.2.1,k))
def B (k : Fin n) := raw x (port (i.1,true,i.2.2,k))

def dot : Nat → Bool
  | 0 => false
  | l+1 => if h : l < n then
      dot l ^^ (A port x i ⟨l,h⟩ && B port x i ⟨l,h⟩)
    else dot l

def correction : Nat → Bool
  | 0 => r (bias i)
  | l+1 => if h : l < n then
      let a := r (left i ⟨l,h⟩)
      let b := r (right i ⟨l,h⟩)
      correction l ^^ true ^^ (A port x i ⟨l,h⟩ && b) ^^ (a && B port x i ⟨l,h⟩) ^^ (a && b)
    else correction l

private theorem cancel_term : ∀ a b u v y z : Bool,
    (y ^^ (!((a ^^ u) && (b ^^ v))) ^^ (z ^^ true ^^ (a && v) ^^ (u && b) ^^ (u && v))) =
      (y ^^ z ^^ (a && b)) := by decide

theorem unmask (l : Nat) (le : l ≤ n) :
    (state (applyMask port x r) i l ^^ correction port x r i l) = dot port x i l := by
  induction l with
  | zero => simp [state,sum,applyMask,bias,correction,dot]
  | succ l ih =>
    rw [next _ _ ⟨l,le⟩,correction,dot,dite_eq_left (show l < n from le),
      dite_eq_left (show l < n from le),← ih (by omega)]
    exact cancel_term (A port x i ⟨l,le⟩) (B port x i ⟨l,le⟩)
      (r (left i ⟨l,le⟩)) (r (right i ⟨l,le⟩)) _ _

theorem recover (k : Fin n) :
    (T port (x,r) (i,k,4) ^^ correction port x r i (k.val+1)) = dot port x i (k.val+1) := by
  simp only [T,table,last]
  exact unmask port x r i _ k.isLt

end Verity.Transfer.LongDot

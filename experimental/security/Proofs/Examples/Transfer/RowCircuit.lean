import security.Proofs.Examples.Transfer.RowCorrect
import security.Proofs.Examples.Transfer.Wires

/-! Count the cost of expanding the masks, applying them to the
    actual operands and evaluating the four banks of corrections.
    The masked operands are computed once and retained for both
    the checked table and the correction. -/
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared
open Verity Program Classical
open FullHash (Listed width select nand wires nand_two xor_two retain)
open EdgeProducts (X Ports)
variable {t m n b h : Nat}
variable (code : Code m b) (port : Layout t m n h)

abbrev Input (t m n b h : Nat) := Ports (Source t m n b) h
abbrev Bank (t m n b h : Nat) := Coin t m n ⊕ Input t m n b h
abbrev Line (t m n : Nat) := Fin t × Operand m n

def masked (w : Event t m n b h) := tape code port w.1 w.2
def bank := Complexity.joint (masked code port) X

theorem prepare : X ⟶[BitOp.eval,fun _ => True,8*width (Line t m n)] bank code port := by
  let seed (d : Bool) (p : Line t m n) : Input t m n b h :=
    .inr (p.1,.inl (p.2.1,d,code p.2.2.1 d,p.2.2.2))
  let a (p : Line t m n) : Input t m n b h := .inl (port p)
  let pick (v : Coin t m n) : Line t m n ⊕ Input t m n b h :=
    Sum.elim (fun p => .inl (v.1,p)) (fun ij => .inr (.inr (v.1,.inr ij))) v.2
  have base := xor_two (wires X (seed false)) (wires X (seed true))
  have work := select (retain (xor_two (wires X a) base)) pick
  apply retain
  obtain ⟨C,size,f,r,ok⟩ := work
  refine ⟨C,by omega,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext v
  rcases v with ⟨r,⟨s,i,k⟩|ij⟩ <;> rfl

def core (w : Event t m n b h) :=
  Sum.elim (output code port w) (fun i => state (masked code port w) i n)

theorem main : bank code port ⟶[BitOp.eval,fun _ => True,n*(5*width (Cell t m))]
    core code port := by
  have start : bank code port ⟶[BitOp.eval,fun _ => True,0] masked code port :=
    wires _ Sum.inl
  have h := Complexity.compose_direct BitOp.eval _ start (evaluate (masked code port))
  rw [Nat.zero_add] at h
  exact h

def corrections (w : Event t m n b h) :=
  Sum.elim (fun p => aux code port w p n) (fun i : Cell t m => w.2 (i.1,.inr i.2))

theorem correct : bank code port ⟶[BitOp.eval,fun _ => True,n*(5*width (Row t m b))]
    corrections code port := by
  let D := bank code port
  let first (p : Row t m b) : Bank t m n b h := .inr (.inl (.inr (initial n p)))
  let side (k : Fin n) (p : Row t m b) : Bank t m n b h :=
    .inr (.inr (p.1,.inl (p.2.1,p.2.2.1,p.2.2.2.2,k)))
  let arg (k : Fin n) (p : Row t m b) : Bank t m n b h :=
    if p.2.1 then .inr (.inl (port (p.1,false,p.2.2.2.1,k)))
    else .inl (p.1,.inl (true,p.2.2.2.1,k))
  have read (w : Event t m n b h) (k : Fin n) (p : Row t m b) :
      D w (arg k p) = operand code port w p k := by
    unfold operand arg
    split <;> rfl
  have claim (l : Nat) (le : l ≤ n) :
      D ⟶[BitOp.eval,fun _ => True,l*(5*width (Row t m b))]
        (fun w p => aux code port w p l) := by
    induction l with
    | zero =>
      rw [Nat.zero_mul]
      exact wires D first
    | succ l ih =>
      let k : Fin n := ⟨l,le⟩
      have one := nand_two (wires D (side k)) (wires D (arg k))
      obtain ⟨C,size,f,r,ok⟩ := xor_two (ih (by omega)) one
      refine ⟨C,by rw [Nat.succ_mul]; omega,f,r,?_⟩
      intro w _
      rw [ok w trivial]
      funext p
      simp only [Function.comp_apply,read,aux,show l < n from le,dite_true]
      rfl
  let biasPort (i : Cell t m) : Bank t m n b h := .inr (.inr (i.1,.inr i.2))
  exact Complexity.together BitOp.eval _ (claim n (Nat.le_refl n)) (wires D biasPort)

end Verity.Transfer.LongDot.Shared

module

public import security.Proofs.Examples.Transfer.Wires
public import security.Proofs.Examples.Transfer.LongDot
public import security.Proofs.Examples.Transfer.EdgeProducts

/-! The reference circuit XORs a private data bit or literal into each
    operand once. Bias bits enter directly. The report gives every NAND
    in each dot product, excluding the gates used to mask the operands. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program Classical
open FullHash (width Listed xorLayer xor_last select raw stages parallel appendNand nand)
open EdgeProducts (Draw X Ports)

variable {t m n h : Nat}
abbrev Layout (t m n h : Nat) := Fin t × Operand m n → Fin h ⊕ Bool
abbrev Work (t m n : Nat) := Coin t m n ⊕ Cell t m ⊕ (Cell t m × Slot n)

variable (port : Layout t m n h)
def applyMask (x : Bits h) (r : Tape t m n) : Tape t m n :=
  fun v => Sum.elim (fun u => raw x (port (v.1,u)) ^^ r v) (fun _ => r v) v.2

theorem cancel (x : Bits h) (r : Tape t m n) :
    applyMask port x (applyMask port x r) = r := by
  funext v
  rcases v with ⟨j,u|u⟩ <;> simp [applyMask]

def T (w : Draw (Coin t m n) h) := table (applyMask port w.1 w.2)

private def buffer (k : Nat) (z : Tape t m n) : Work t m n → Bool :=
  Sum.elim z (Sum.elim (fun i => state z i k)
    (fun p => if p.2.1.val < k then table z p else z (bias p.1)))

theorem start : (@X (Coin t m n) h)
    ⟶[BitOp.eval,fun _ => True,4*width (Fin t × Operand m n)]
      (fun w => applyMask port w.1 w.2) := by
  let a (i : Fin t × Operand m n) : Ports (Coin t m n) h := .inl (port i)
  let b (i : Fin t × Operand m n) : Ports (Coin t m n) h := .inr (i.1,.inl i.2)
  let pick (v : Coin t m n) : ((Fin t × Operand m n) × Fin 4) ⊕ Ports (Coin t m n) h :=
    Sum.elim (fun u => .inl ((v.1,u),3)) (fun _ => .inr (.inr v)) v.2
  obtain ⟨C,size,f,r,ok⟩ := select (xorLayer X a b) pick
  refine ⟨C,size,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext v
  rcases v with ⟨i,u|u⟩ <;> simp [pick,stages,a,b,X,xor_last,applyMask]

private theorem step (k : Fin n) :
    (@buffer t m n k.val) ⟶[BitOp.eval,fun _ => True,5*width (Cell t m)] buffer (k.val+1) := by
  let l (i : Cell t m) : Work t m n := .inl (left i k)
  let r (i : Cell t m) : Work t m n := .inl (right i k)
  let a (i : Cell t m) : Cell t m ⊕ Work t m n := .inr (.inr (.inl i))
  let b (i : Cell t m) : Cell t m ⊕ Work t m n := .inl i
  have add := Complexity.compose_direct BitOp.eval _ (parallel (buffer k.val) l r)
    (xorLayer _ a b)
  let pick : Work t m n → (Cell t m × Fin 4) ⊕ Cell t m ⊕ Work t m n :=
    Sum.elim (fun v => .inr (.inr (.inl v))) (Sum.elim (fun i => .inl (i,3))
      (fun p => if p.2.1 = k then
        if h : p.2.2.val = 0 then .inr (.inl p.1) else .inl (p.1,⟨p.2.2.val-1,by omega⟩)
        else .inr (.inr (.inr (.inr p)))))
  obtain ⟨C,size,f,out,ok⟩ := select add pick
  refine ⟨C,by omega,f,out,?_⟩
  intro z _
  rw [ok z trivial]
  funext v
  rcases v with v|i|⟨i,j,c⟩
  · rfl
  · simp [buffer,pick,stages,appendNand,a,b,l,r,nand,xor_last,next,prod]
  by_cases eq : j = k
  · subst j
    simp [buffer,pick,table,value,gate]
    split <;> simp [stages,appendNand,a,b,l,r,buffer,nand,prod]
  have same : j.val < k.val+1 ↔ j.val < k.val := by omega
  simp [buffer,pick,eq,stages,appendNand,same]

/-- From the effective operands, compute the checked table and the
    final accumulators together. All uses share the same NANDs. -/
theorem evaluate {W : Type} (z : W → Tape t m n) :
    z ⟶[BitOp.eval,fun _ => True,n*(5*width (Cell t m))]
      Complexity.joint (table ∘ z) (fun w i => state (z w) i n) := by
  have upto (k : Nat) (le : k ≤ n) :
      z ⟶[BitOp.eval,fun _ => True,k*(5*width (Cell t m))] (fun w => buffer k (z w)) := by
    induction k with
    | zero =>
      let init : Work t m n → Coin t m n :=
        Sum.elim id (Sum.elim bias (fun p => bias p.1))
      rw [Nat.zero_mul]
      obtain ⟨C,size,f,r,ok⟩ := FullHash.wires z init
      refine ⟨C,size,f,r,?_⟩
      intro w _
      rw [ok w trivial]
      funext p
      rcases p with v|i|p <;> simp [init,buffer,state,sum]
    | succ k ih =>
      rw [Nat.succ_mul k]
      obtain ⟨C,size,f,r,ok⟩ := step (t := t) (m := m) (n := n) ⟨k,le⟩
      apply Complexity.compose_direct BitOp.eval _ (ih (by omega))
      exact ⟨C,size,f,r,fun w _ => ok (z w) trivial⟩
  obtain ⟨C,size,f,r,ok⟩ := select (upto n (Nat.le_refl n))
    (Sum.elim (fun p => .inr (.inr p)) (fun i => .inr (.inl i)))
  refine ⟨C,size,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext p
  rcases p with p|i <;> simp [buffer,Complexity.joint]

/-- Work for all checked values. Publishing a commitment to the table
    and recovering the unsalted product would require additional work. -/
theorem honest : (@X (Coin t m n) h)
    ⟶[BitOp.eval,fun _ => True,4*(t*(2*(m*n)))+n*(5*(t*(m*m)))] T port := by
  have inputs : width (Fin t × Operand m n) = t*(2*(m*n)) := by
    change (pairs (List.finRange t) (pairs FullHash.bits
      (pairs (List.finRange m) (List.finRange n)))).length = _
    simp [show FullHash.bits.length = 2 by decide]
  have cells : width (Cell t m) = t*(m*m) := by
    change (pairs (List.finRange t) (pairs (List.finRange m) (List.finRange m))).length = _
    simp
  rw [← inputs,← cells]
  let z := fun w : Draw (Coin t m n) h => applyMask port w.1 w.2
  have base : (@X (Coin t m n) h) ⟶[BitOp.eval,fun _ => True,4*width (Fin t × Operand m n)] z :=
    start port
  exact select (Complexity.compose_direct BitOp.eval _ base (evaluate z)) Sum.inl

end Verity.Transfer.LongDot

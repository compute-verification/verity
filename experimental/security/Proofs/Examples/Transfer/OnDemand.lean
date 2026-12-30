module

public import security.Proofs.Examples.Transfer.RowBatch

/-! If the inspection is known when wiring the circuit, compute just
    the requested cells. The circuit still works on all operands and
    all masking coins. This does not model online address selection. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared
open Verity Program Classical
open FullHash (Listed width wires xor_two select)
open EdgeProducts (X)

variable {t n m b h q : Nat} (code : Code m b) (port : Layout t m n h)
  (pick : Fin q → Cell t m)

/-- One independent 1-by-1 product per requested cell. Its operands
    and bias are obtained by selecting four input bits per position. -/
private def small (w : Event t n b h) : Tape q 1 n :=
  fun i => let j := pick i.1
    tape code port w.1 w.2 (j.1,match i.2 with
    | .inl (s,_,k) => .inl (s,axis j s,k)
    | .inr _ => .inr j.2)

private theorem collect : (@X (Source t n b) h)
    ⟶[BitOp.eval,fun _ => True,12*(q*(2*n+1))] small code port pick := by
  let wire (d e : Bool) (i : Coin q 1 n) : Input t n b h :=
    let j := pick i.1
    match i.2 with
    | .inl (s,_,k) =>
      if d then .inr (j.1,s,e,code (axis j s) e,.inl k)
      else if e then .inl (.inr false) else .inl (port (j.1,s,axis j s,k))
    | .inr _ => .inr (j.1,d,e,code (axis j d) e,.inr ())
  have half (d : Bool) := xor_two (wires X (wire d false)) (wires X (wire d true))
  obtain ⟨C,size,f,r,ok⟩ := xor_two (half false) (half true)
  have len : width (Coin q 1 n) = q*(2*n+1) := by
    change (pairs (List.finRange q)
      (((pairs FullHash.bits (pairs (List.finRange 1) (List.finRange n))).map Sum.inl) ++
       (pairs (List.finRange 1) (List.finRange 1)).map Sum.inr)).length = _
    simp [show FullHash.bits.length = 2 by decide]
  refine ⟨C,by rw [len] at size; omega,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext i
  rcases i with ⟨i,⟨s,j,k⟩|p⟩
  · simp [X,wire,FullHash.raw,small,tape,applyMask,expand,line]
  · rfl

def queryCost (n q : Nat) := 12*(q*(2*n+1)) + n*(5*q)

theorem on_demand : X ⟶[BitOp.eval,fun _ => True,queryCost n q]
    (fun w (p : Fin q × Slot n) => output code port w (pick p.1,p.2)) := by
  let z := small code port pick
  have h₁ := Complexity.compose_direct BitOp.eval _ (collect code port pick) (evaluate z)
  obtain ⟨C,size,f,r,ok⟩ := select h₁ (fun p : Fin q × Slot n => .inl ((p.1,0,0),p.2))
  have len : width (Cell q 1) = q := by
    change (pairs (List.finRange q) (pairs (List.finRange 1) (List.finRange 1))).length = _
    simp
  refine ⟨C,by rw [len] at size; exact size,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext p
  have eq (l : Nat) : sum (z w) (p.1,0,0) l =
      sum (tape code port w.1 w.2) (pick p.1) l := by
    induction l with
    | zero => rfl
    | succ l ih =>
      rw [sum,sum,ih]
      split <;> rfl
  change value (z w) _ _ = value (tape code port w.1 w.2) _ _
  unfold value state
  rw [eq]
  rfl

end Verity.Transfer.LongDot.Shared

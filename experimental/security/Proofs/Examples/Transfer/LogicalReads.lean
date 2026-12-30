module

public import security.Proofs.Examples.Transfer.Matrix
public import security.Proofs.Examples.Transfer.Honest
public import security.Proofs.Transfer.Declared

/-! A logical read at a fixed address per challenge bit.
This example measures NAND gates only. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Read
open Verity Program
open EdgeProducts (Draw Ports X)
open FullHash (nand raw)
variable {m n : Nat} (addr : Fin n → Fin m)

def declared (w : Draw (Fin n) m) (i : Fin n) := nand (w.1 (addr i)) (w.2 i)

-- Repeated addresses still give different functions of the challenge.
theorem sources {C : CircuitDescription BitOp} {feed : C.Gate → Ports (Fin n) m}
    {pin : Fin n → C.Gate} (ok : ∀ w, trace C feed X w ∘ pin = declared addr w) :
    n ≤ (used C pin).length := by
  have nd := List.nodup_finRange n
  suffices (List.finRange n).length ≤ (used C pin).length by simpa using this
  refine count_sources (C:=C) (feed:=feed) (pin:=pin) (X:=X) (T:=declared addr)
    (E:=fun _ => True) (F:=fun _ => True) (fun w _ => ok w)
    (fun _ _ => trivial) _ nd ?_ ?_
  · intro i _ j _ same
    apply Classical.byContradiction
    intro ne
    have := same (fun _ => true, fun k => decide (i = k)) trivial
    simp [declared,nand,ne] at this
  · rintro i _ ((j|b)|j) same
    · have := same (fun _ => false,fun _ => false) trivial
      contradiction
    · have h := same (fun _ => false,fun _ => false) trivial
      have k := same (fun _ => true,fun _ => true) trivial
      cases b <;> contradiction
    · have := same (fun _ => false,fun _ => false) trivial
      contradiction

theorem exact : MinSize X (declared addr) n := by
  constructor
  · have h := FullHash.select (FullHash.parallel (@X (Fin n) m)
      (fun i => Sum.inl (Sum.inl (addr i))) Sum.inr) Sum.inl
    rw [show FullHash.width (Fin n) = n from List.length_finRange] at h
    exact h
  · rintro a ⟨C,l,feed,p,ok⟩
    exact Nat.le_trans (sources addr (C:=C) (feed:=feed) (pin:=p) (fun w => ok w trivial))
      (Nat.le_trans (List.length_filter_le _ _) l)

end Verity.Transfer.Read

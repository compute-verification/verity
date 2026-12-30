module

public import security.Proofs.Examples.Transfer.Honest
public import security.Proofs.Examples.Transfer.Parity

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

set_option autoImplicit false
namespace Verity.Transfer.FullHash
open Verity Program
variable {k w : Nat}

private def partialParity (js : List (Fin w)) (x : Bits (w*k)) : Fin k ⊕ (Fin (w*k) ⊕ Bool) → Bool :=
  Sum.elim (fun i => (js.countP (fun j => x (addr i j))) % 2 == 1) (raw x)

private theorem foldParity (js : List (Fin w)) :
    raw ⟶[BitOp.eval,fun _ => True,js.length * (4*k)] (@partialParity k w js) := by
  induction js with
  | nil =>
    have h := make (n := 0) Fin.elim0 Fin.elim0 (@raw (w*k)) Listed.items Listed.all
    let pick : Fin k ⊕ (Fin (w*k) ⊕ Bool) → Fin 0 ⊕ (Fin (w*k) ⊕ Bool) :=
      Sum.elim (fun _ => .inr (.inr false)) Sum.inr
    obtain ⟨C,sz,f,r,ok⟩ := select h pick
    refine ⟨C,by simpa using sz,f,r,?_⟩
    intro x _
    rw [ok x trivial]
    funext p
    cases p <;> rfl
  | cons j js ih =>
    have h := xorLayer (@partialParity k w js) (Sum.inl (α := Fin k))
      (fun i => .inr (.inl (addr i j)))
    let pick : Fin k ⊕ (Fin (w*k) ⊕ Bool) → (Fin k × Fin 4) ⊕ (Fin k ⊕ (Fin (w*k) ⊕ Bool)) :=
      Sum.elim (fun i => .inl (i,3)) (fun p => .inr (.inr p))
    obtain ⟨C,sz,f,r,ok⟩ := select (Complexity.compose_direct BitOp.eval _ ih h) pick
    refine ⟨C,?_,f,r,?_⟩
    · have e : width (Fin k) = k := List.length_finRange
      simpa only [List.length_cons,Nat.succ_mul,e] using sz
    intro x _
    rw [ok x trivial]
    funext p
    rcases p with i|p
    · simp only [Function.comp_apply,pick,Sum.elim_inl,stages,xor_last,partialParity,
        Sum.elim_inr,raw,List.countP_cons]
      generalize js.countP (fun b => x (addr i b)) = v
      cases x (addr i j) <;> apply Bool.eq_iff_iff.mpr <;> simp <;> omega
    · rfl

theorem parity_alone (w k : Nat) :
    raw ⟶[BitOp.eval,fun _ => True,w * (4*k)] parity w k := by
  have h := select (foldParity (k := k) (List.finRange w)) Sum.inl
  rw [List.length_finRange] at h
  exact h

end Verity.Transfer.FullHash

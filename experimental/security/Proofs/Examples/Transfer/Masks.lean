module

public import security.Proofs.Examples.Transfer.Builder

/-! Recover the original mask bits by selecting a literal. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.FullHash
open Verity Program Classical
variable {t m n : Nat} {C : CircuitDescription BitOp} {Y : Type}

abbrev Literal (t n : Nat) := Fin t ⊕ Fin t ⊕ (Fin n ⊕ Bool)
def literals (row : Row t n) (x : Bits n) : Literal t n → Bool :=
  Sum.elim (fun i => !x (row i true)) (Sum.elim (fun i => !x (row i false)) (raw x))

theorem negations (row : Row t n) (E : Bits n → Prop) :
    raw ⟶[BitOp.eval,E,2*t] literals row := by
  let l := (List.finRange n).map (Sum.inl (β := Bool)) ++ [.inr false,.inr true]
  have all : ∀ i, i ∈ l := by
    rintro (i|b)
    · exact List.mem_append_left _ (List.mem_map_of_mem (List.mem_finRange _))
    · cases b <;> simp [l]
  let p := fun i => Sum.inl (β := Bool) (row i false)
  let q := fun i => Sum.inr (α := Fin t) (Sum.inl (β := Bool) (row i true))
  have a := make p p raw l all
  have b := make q q (layer p p raw)
    ((List.finRange t).map Sum.inl ++ l.map Sum.inr) (by
      rintro (i|j)
      · exact List.mem_append_left _ (List.mem_map_of_mem (List.mem_finRange _))
      · exact List.mem_append_right _ (List.mem_map_of_mem (all _)))
  obtain ⟨D,sz,f,r,ok⟩ := Complexity.compose_direct BitOp.eval _ a b
  refine ⟨D,by omega,f,r,?_⟩
  intro x _
  rw [ok x trivial]
  funext i
  rcases i with i|i|i <;> simp [literals,layer,p,q,raw]

end Verity.Transfer.FullHash

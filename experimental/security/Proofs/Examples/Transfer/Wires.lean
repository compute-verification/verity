module

public import security.Proofs.Examples.Transfer.Honest

/-! Build a circuit out of wires, parallel NAND and parallel XOR.
    Both inputs start from one fixed set of wires X. Compose the
    resulting circuit with the circuit for X to share its cost. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.FullHash
open Verity Program
variable {W I J : Type} {X : W → I → Bool}
    {Y Z : W → J → Bool} {u v : Nat}

theorem wires [Listed I] (X : W → I → Bool) (pick : J → I) :
    X ⟶[BitOp.eval,fun _ => True,0] (fun w => X w ∘ pick) := by
  have h := make (n := 0) Fin.elim0 Fin.elim0 X Listed.items Listed.all
  exact select h (Sum.inr ∘ pick)

theorem retain [Listed I] (first : X ⟶[BitOp.eval,fun _ => True,u] Y) :
    X ⟶[BitOp.eval,fun _ => True,u] Complexity.joint Y X :=
  Complexity.together BitOp.eval _ first (wires X id)

theorem nand_two [Listed J] (y : X ⟶[BitOp.eval,fun _ => True,u] Y)
    (z : X ⟶[BitOp.eval,fun _ => True,v] Z) :
    X ⟶[BitOp.eval,fun _ => True,u+v+width J] (fun w j => nand (Y w j) (Z w j)) :=
  Complexity.compose_direct BitOp.eval _ (Complexity.together BitOp.eval _ y z)
    (select (parallel (Complexity.joint Y Z) Sum.inl Sum.inr) Sum.inl)

theorem xor_two [Listed J] (y : X ⟶[BitOp.eval,fun _ => True,u] Y)
    (z : X ⟶[BitOp.eval,fun _ => True,v] Z) :
    X ⟶[BitOp.eval,fun _ => True,u+v+4*width J] (fun w j => Y w j ^^ Z w j) := by
  have a := select (xorLayer (Complexity.joint Y Z) Sum.inl Sum.inr)
    (fun j => Sum.inl (j,3))
  have eq : (fun w j => stages (Complexity.joint Y Z) Sum.inl Sum.inr w (.inl (j,3))) =
      fun w j => Y w j ^^ Z w j := by
    funext w j
    exact xor_last _ _
  apply Complexity.compose_direct BitOp.eval _ (Complexity.together BitOp.eval _ y z)
  rw [← eq]
  exact a

end Verity.Transfer.FullHash

module

public import verity.Named
public import verity.Layout
public import security.Proofs.Dataflow

/-! Proofs of local programs written with named bundles. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Dataflow.Program
universe u
variable {G : Type → Type → Type u} {Tag : Type}

/-- Use the result of one call in the rest of a program. For a pair of
    named arguments it suffices to check wiring on each summand. -/
theorem run_call {I O X Y : Type} {eval : ∀ {I O}, G I O → (I → Bool) → O → Bool}
    {p : Program G Tag X Y} {args : X → I} {rest : Program G Tag (I ⊕ Y) O}
    {state : I → Bool} {x : X → Bool} {y : Y → Bool} {out : O → Bool}
    (call : p.run (m := Id) eval id x = y)
    (next : rest.run (m := Id) eval id (Sum.elim state y) = out)
    (wires : state ∘ args = x := by funext i; cases i <;> rfl) :
    (Program.let p args rest).run (m := Id) eval id state = out := by
  rw [Program.run_let, wires, call]
  exact next

end Verity.Dataflow.Program

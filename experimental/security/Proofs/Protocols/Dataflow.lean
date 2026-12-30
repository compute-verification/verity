module

public import verity.runtime.Runtime
public import security.Proofs.Dataflow

@[expose] public section

set_option autoImplicit false
namespace Rounds
universe u
open Verity
variable {m : Type → Type} [Monad m]

-- The choice delivers the selector to the original participants and
-- executes precisely the chosen arm, even for a stateful interpreter.
theorem interactFlow_branch {Op : Nat → Type u} {I O : Type} {A : Inputs}
    (action : ∀ {k}, Op k → Local A k)
    (reply : ∀ {k}, Local A k → Option (List Message) → m (Option Message))
    (deliver : List Party → Option Bool → m Unit)
    (test : I) (yes no : Dataflow.Program (Instruction Op WireFn) Empty I O) (x : I → Option Message) :
    interactFlow (Dataflow.Program.branch test yes no) action reply deliver x = (do
      let b := selectorBit (x test)
      deliver (participants action (yes.actions ++ no.actions)) b
      match b with
      | some true => interactFlow yes action reply deliver x
      | some false => interactFlow no action reply deliver x
      | none => pure fun _ => none) := by
  simp only [interactFlow, Dataflow.Program.foldActions_branch, Rounds.branch]
  cases selectorBit (x test) with
  | none => rfl
  | some b => cases b <;> rfl

end Rounds

module

public import verity.runtime.Runtime
public import security.Proofs.Dataflow

@[expose] public section

set_option autoImplicit false
namespace Rounds
universe u
open Verity
variable {I : Inputs} {X Y Z : Type} {m : Type → Type} [Monad m]
    (p : Party) (supply : LocalProvider I p m) (port : Channel m)

/-- A remote action cannot consult this party's private inputs or channel. -/
theorem Local.runAt_other {n : Nat} (a : Local I n) (h : a.party ≠ p) :
    a.runAt p supply port = pure () := by simp [Local.runAt, h]

/-- Changing addresses is exclusively the router's job. Given the same
    deliveries the party program is identical. -/
theorem runParty_rewire [LawfulMonad m] (g : Protocol (Local I) X Y) (f : X → Z) :
    runParty (g.rewire f) p supply port = runParty g p supply port := by
  simp only [runParty, Dataflow.Program.foldActions_rewire, Function.comp_def]

variable [LawfulMonad m]

theorem Local.runAt_skip {n : Nat} (a : Local I n) (h : port.receive n = pure none) :
    a.runAt p supply port = pure () := by
  unfold Local.runAt
  split <;> simp [h]

/-- Composition at the graph level is ordinary sequencing at each endpoint. -/
theorem runParty_comp (g : Protocol (Local I) X Y) (k : Protocol (Local I) Y Z) :
    runParty (k.comp g) p supply port = (do runParty g p supply port; runParty k p supply port) := by
  simp only [runParty, Dataflow.Program.foldActions_comp, bind_assoc, pure_bind]

theorem runParty_comp_withInput (g : Protocol (Local I) X Y) (k : Protocol (Local I) (X ⊕ Y) Z) :
    runParty (k.comp g.withInput) p supply port = (do runParty g p supply port; runParty k p supply port) := by
  simp only [runParty, Dataflow.Program.foldActions_comp_withInput, bind_assoc, pure_bind]

-- The choice delivers the selector to the original participants and
-- executes precisely the chosen arm, even for a stateful interpreter.
omit [LawfulMonad m] in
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

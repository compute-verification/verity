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
theorem Action.runAt_other {n : Nat} (a : Action I n) (h : a.party ≠ p) :
    a.runAt p supply port = pure () := by simp [Action.runAt, h]

/-- Changing addresses is exclusively the router's job. Given the same
    deliveries the party program is identical. -/
theorem runParty_rewire (g : Dataflow (Instruction (Action I) WireFn) X Y) (f : X → Z) :
    runParty (g.rewire f) p supply port = runParty g p supply port := by
  simp only [runParty, Dataflow.foldActions_rewire, Function.comp_def]

variable [LawfulMonad m]

theorem Action.runAt_skip {n : Nat} (a : Action I n) (h : port.receive n = pure none) :
    a.runAt p supply port = pure () := by
  unfold Action.runAt
  split <;> simp [h]

/-- Composition at the graph level is ordinary sequencing at each endpoint. -/
theorem runParty_comp (g : Dataflow (Instruction (Action I) WireFn) X Y) (k : Dataflow (Instruction (Action I) WireFn) Y Z) :
    runParty (k.comp g) p supply port = (do runParty g p supply port; runParty k p supply port) := by
  simp only [runParty, Dataflow.foldActions_comp, bind_assoc, pure_bind]

theorem runParty_comp_withInput (g : Dataflow (Instruction (Action I) WireFn) X Y) (k : Dataflow (Instruction (Action I) WireFn) (X ⊕ Y) Z) :
    runParty (k.comp g.withInput) p supply port = (do runParty g p supply port; runParty k p supply port) := by
  simp only [runParty, Dataflow.foldActions_comp_withInput, bind_assoc, pure_bind]

/-- Expanding a loop leaves every party's requests and channel effects unchanged. -/
theorem runParty_unroll (g : Dataflow (Instruction (Action I) WireFn) X Y) :
    runParty g.unrollLoops p supply port = runParty g p supply port := by
  simp only [runParty, Dataflow.foldActions_unrollLoops]

-- The choice delivers the selector to the original participants and
-- executes precisely the chosen arm, even for a stateful interpreter.
theorem interactFlow_branch {Op : Nat → Type u} {I O : Type} [n : Dataflow.Numbering O] {A : Inputs}
    (action : ∀ {k}, Op k → Action A k)
    (reply : ∀ {k}, Action A k → Option (List Message) → m (Option Message))
    (deliver : List Party → Option Bool → m Unit)
    (test : I) (yes no : Dataflow (Instruction Op WireFn) I O) (x : I → Option Message) :
    interactFlow (Dataflow.branch test yes no) action reply deliver x = (do
      let b := selectorBit (x test)
      deliver (participants action (yes.actions ++ no.actions)) b
      match b with
      | some true => interactFlow yes action reply deliver x
      | some false => interactFlow no action reply deliver x
      | none => pure fun _ => none) := by
  simp only [Dataflow.branch, interactFlow, Dataflow.foldActions_cond, Rounds.branch,
    Dataflow.actions_comp, Dataflow.actions_ret, List.append_nil, Dataflow.foldActions_comp,
    Dataflow.foldActions_ret, bind_assoc]
  cases selectorBit (x test) with
  | none => simp only [pure_bind]; rfl
  | some b =>
    have restore (y : O → Option Message) :
        Sum.elim x (y ∘ n.name) ∘ Sum.inr ∘ n.index = y := by
      funext o
      exact congrArg y (n.name_index o)
    cases b <;> simp only [bind_assoc, Dataflow.foldActions_ret, pure_bind, restore, bind_pure]

end Rounds

module

public import security.Proofs.Protocols.Execution

/-! Lemmas on Core's execution that more than one construction reads. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds.Execution
open Verity
variable {I : Inputs}

/-- A numbered step's turn: it reads its arguments in the scope, and the
    rest runs in the scope with its reply appended. -/
theorem played_step {a : Answers I} {i n : Nat} {O : Type} {op : Action I n} {args : Vector (Fin i) n}
    {rest : Dataflow (Instruction (Action I) WireFn) (Fin (i + 1)) O} {x : Fin i → Option Message} {h : Log}
    {y : O → Option Message} (ran : Played a (Dataflow.step op args rest) x h y) :
    ∃ j tail, h = .turn j op.party ((List.ofFn (x ∘ args.get)).mapM id)
        (answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) :: tail ∧
      Played a rest (fun k => if lt : k.val < i then x ⟨k.val, lt⟩
        else answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) tail y := by
  obtain ⟨j, tail, rfl, r⟩ := Played.step.mp ran
  refine ⟨j, tail, rfl, ?_⟩
  have r := Played.rewire.mp r
  have e : ((Sum.elim x fun _ => answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) ∘ fun k : Fin (i + 1) =>
      if lt : k.val < i then Sum.inl ⟨k.val, lt⟩ else Sum.inr ()) = fun k => if lt : k.val < i then x ⟨k.val, lt⟩
        else answer a j op ((List.ofFn (x ∘ args.get)).mapM id) := by
    funext k
    simp only [Function.comp]
    split <;> rfl
  exact e ▸ r

end Rounds.Execution

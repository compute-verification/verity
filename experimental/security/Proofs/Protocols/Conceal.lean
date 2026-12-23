import security.Proofs.Protocols.Normalize
import verity.protocols.proof.Recursion

set_option autoImplicit false
namespace Rounds.Recursion
variable {I : Inputs} {p v : Party} {n : Nat} {commit : Commit}

/-- Concealment exposes exactly the opening check on the normalized graph. -/
theorem check_graph {a : Normalized I p v n} {coins : Nat → I p Message}
    {b : Graph.Concealed I p v n} (built : a.conceal coins commit = .ok b) :
    b.check = fun s w => (a.openTranscript commit s w).any a.decide := by
  simp only [Normalized.conceal,Bind.bind,Except.bind,pure,Except.pure] at built
  repeat' first | contradiction | split at built
  all_goals cases built; rfl

/-- Exactly the relation the outer proof must establish. Reconstruct the
    transcript from the public statement and private openings. Replay
    then consumes precisely the active messages of the original graph. -/
theorem relation_iff (g : Interaction I p v (Fin n) Unit) (c : Commit) (s w : List Message)
    {coins : Nat → I p Message} {b : Graph.Concealed I p v n}
    (built : (normalize g).conceal coins c = .ok b) :
    let a := normalize g
    b.check s w = true ↔
      ∃ xs, a.openTranscript c s w = some xs ∧ a.canonical xs = true ∧
        (Normalize.replay g (fun i => xs[i.val]?.getD [])).run (a.project xs) =
          some ((fun _ => [true]),[]) := by
  intro a
  rw [check_graph built]
  simp only [Option.any_eq_true]
  apply exists_congr
  intro xs
  apply and_congr_right
  intro _
  exact ⟨fun h => let ok := a.canonical_of_decide xs h
                  ⟨ok,(Normalize.replay_iff g xs ok).mp h⟩,
    fun h => (Normalize.replay_iff g xs h.1).mpr h.2⟩

end Rounds.Recursion

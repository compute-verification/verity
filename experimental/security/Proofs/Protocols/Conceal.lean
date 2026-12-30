module

public import security.Proofs.Protocols.Padding
public import security.Proofs.Protocols.Normalize
public import verity.protocols.proof.Recursion

@[expose] public section

set_option autoImplicit false
namespace Rounds.Recursion
variable {I : Inputs} {p v : Party} {n : Nat} {commit : Commit}

/-- Concealment exposes exactly the opening check on the normalized graph. -/
theorem check_graph {a : Normalized I p v n} {blinding : Nat → I p Message}
    {b : Protocol.Concealed I p v n} (built : a.conceal blinding commit = .ok b) :
    b.check = fun s w => (a.openTranscript commit s w).any a.decide := by
  simp only [Normalized.conceal,Bind.bind,Except.bind,pure,Except.pure] at built
  repeat' first | contradiction | split at built
  all_goals cases built; rfl

/-- Exactly the relation the outer proof must establish. Reconstruct the
    transcript from the public statement and private openings. Replay
    then consumes precisely the active messages of the original graph. -/
theorem relation_iff (g : Protocol I (Fin n) Unit (.publicCoin p v)) (c : Commit) (s w : List Message)
    {blinding : Nat → I p Message} {b : Protocol.Concealed I p v n}
    (built : (Normalize.schedule g).conceal blinding c = .ok b) :
    let a := Normalize.schedule g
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

open Verity

/-- For a false public input, bound an arbitrary outer acceptance event.
    Fix the prover, auxiliary inputs and any other tapes first. The two
    exceptions are failure to obtain a checked opening and disagreement
    with one online padded strategy on the actual challenge tape. The
    latter strategy only sees its past, even on inactive slots. Binding
    alone need not supply an efficient strategy of this kind. -/
theorem sound_conceal {source : Protocol I (Fin n) Unit (.publicCoin p v)}
    {blinding : Nat → I p Message} {a : Protocol.Concealed I p v n}
    (built : (Normalize.schedule source).conceal blinding commit = .ok a)
    (inputs : Fin n → Message) (samples : Nat → List Message)
    (available : ∀ w, samples w ≠ [])
    (reply : List Message → Option Message)
    (accept : Normalized.Tape → Prop) (statement : Normalized.Tape → List Message)
    (extract : Normalized.Tape → Option (List Message))
    (outerError onlineError innerError : Nat) :
    let b := Normalize.schedule source
    let ts := Normalized.tapes samples b.slots
    let args := List.ofFn inputs
    let checked := fun rs w => extract rs = some w ∧ a.check (statement rs) w = true
    let mismatch := fun rs => ∃ w xs, checked rs w ∧
      b.openTranscript commit (statement rs) w = some xs ∧
      Normalized.fill reply b.slots args rs rs ≠ some xs
    hits ts (fun rs => accept rs ∧ ¬ ∃ w, checked rs w) ≤ outerError →
    hits ts (fun rs => accept rs ∧ mismatch rs) ≤ onlineError →
    (∀ ds ∈ ts, hits ts (fun rs => ∃ xs,
      Normalized.fill reply b.slots args rs ds = some xs ∧
      (Normalize.replay source inputs).run (b.project xs) =
        some ((fun _ => [true]),[])) ≤ innerError) →
    hits ts accept ≤ outerError + (onlineError + innerError) := by
  intro b ts args checked mismatch outer online inner
  obtain ⟨ds,mem,bound⟩ := Normalized.simulate_padded samples reply source args
    (List.length_ofFn (f := inputs)) available (fun _ => True)
  refine Nat.le_trans (hits.split ts (b := fun rs => accept rs ∧ ¬ ∃ w, checked rs w)
    (c := fun rs => accept rs ∧ ∃ w, checked rs w) ?_) (Nat.add_le_add outer ?_)
  · intro rs ha
    by_cases h : ∃ w, checked rs w
    · exact .inr ⟨ha,h⟩
    · exact .inl ⟨ha,h⟩
  refine Nat.le_trans (hits.split ts (b := fun rs => accept rs ∧ mismatch rs)
    (c := fun rs => ∃ xs, Normalized.fill reply b.slots args rs rs = some xs ∧
      b.canonical xs = true ∧ b.decide xs = true ∧ True) ?_)
    (Nat.add_le_add online (Nat.le_trans bound (Nat.le_trans (hits.mono ts ?_) (inner ds mem))))
  · rintro rs ⟨ha,w,hw⟩
    have h := hw.2
    rw [check_graph built,Option.any_eq_true] at h
    obtain ⟨xs,opened,ok⟩ := h
    by_cases eq : Normalized.fill reply b.slots args rs rs = some xs
    · exact .inr ⟨xs,eq,b.canonical_of_decide xs ok,ok,trivial⟩
    · exact .inl ⟨ha,w,xs,hw,opened,eq⟩
  · rintro rs ⟨xs,eq,ok,_⟩
    have publicInputs : (fun i : Fin n => args[i.val]?.getD []) = inputs := by
      funext i
      simp [args]
    rw [publicInputs] at ok
    exact ⟨xs,eq,ok⟩

end Rounds.Recursion

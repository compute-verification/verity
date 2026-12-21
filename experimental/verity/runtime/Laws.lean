import verity.protocols.Composition
import verity.runtime.Runtime

namespace Exchange
variable {I : Inputs} {v : Party}

/-- Erasing the bodies of the projected sends leaves exactly the routes
    obtained by filtering on the sender, in the same order. -/
theorem sends (s : Protocol I v) (p : Party) :
    (s.project p).outgoing.map (·.toRoute) =
      (s.messages.toList.filter (·.sender == p)).map (·.toRoute) := by
  unfold Protocol.project
  dsimp only
  induction s.messages.toList with
  | nil => rfl
  | cons m ms ih =>
    by_cases e : m.sender = p <;> simp [e,ih]

theorem privateDecision (s : Protocol I v) (p : Party) (h : v ≠ p) :
    (s.project p).decisions = [] := by simp [Protocol.project,h]

theorem Expr.depends (f : Expr α) (h h' : History)
    (same : ∀ k ∈ f.needs, lookup h k = lookup h' k) : f.run h = f.run h' := by
  apply congrArg f.eval
  funext k hk
  exact same k hk

/-- Changing any other part of the history has no effect on a reply
    when the local input, issued words and declared dependencies agree. -/
theorem response (m : ScheduledMessage I) (x : I m.sender) (fresh : Fresh) (h h' : History)
    (same : ∀ k ∈ m.source.needs, lookup h k = lookup h' k) :
    m.run x fresh h = m.run x fresh h' := by
  unfold ScheduledMessage.run ScheduledMessage.produce
  cases eq : m.source with
  | challenge => rfl
  | compute f =>
    rw [eq] at same
    simp only [Expr.depends f h h' same]

theorem Expr.run_map (f : α → β) (a : Expr α) (h : History) :
    (f <$> a).run h = (a.run h).map f := rfl

theorem Expr.run_apply (f : Expr (α → β)) (a : Expr α) (h : History) :
    (f <*> a).run h = (f.run h).bind fun g => (a.run h).bind fun x => some (g x) := rfl

/-- Adding a verifier check requires both checks on the same inputs. -/
theorem check_iff (s : Builder I v) (test : Expr (I v → Bool)) (h : History) (x : I v) :
    (((check test).run s).2.pending.run h).any (· x) = true ↔
      (s.pending.run h).any (· x) = true ∧ (test.run h).any (· x) = true := by
  change (((fun f g x => f x && g x) <$> s.pending <*> test : Expr (I v → Bool)).run h).any (· x) = true ↔ _
  rw [Expr.run_apply,Expr.run_map]
  cases s.pending.run h <;> cases test.run h <;> simp

/-- A positive decision requires the previous decision, if any, and
    every test at this boundary, including simultaneous checkpoints. -/
theorem decision {X : Type} (a : Local X) (t : Nat) (x : X) (s : State)
    (yes : (a.decide t x s).verdict = some true) :
    (s.decisions = #[] ∨ s.verdict = some true) ∧
    ∀ d ∈ a.decisions, d.before = t → (d.test.run s.history).any (· x) = true := by
  rcases a with ⟨out,inc,ds,n⟩
  induction ds generalizing s with
  | nil => exact ⟨.inr yes,by simp⟩
  | cons d ds ih =>
    by_cases atCut : d.before = t
    · let next := (⟨out,inc,[d],n⟩ : Local X).decide t x s
      have step := ih next (by simpa [next,Local.decide,atCut] using yes)
      have ok := step.1
      simp [next,Local.decide,atCut,State.verdict] at ok
      have prior : (s.decisions = #[] ∨ s.verdict = some true) ∧
          (d.test.run s.history).any (· x) = true := by
        unfold State.verdict
        split at ok <;> simp [Option.bind_eq_some_iff,Option.any_eq_true] at * <;> grind
      refine ⟨prior.1,?_⟩
      intro e he h
      rcases List.mem_cons.mp he with rfl | later
      · exact prior.2
      · have same : next.history = s.history := by simp [next,Local.decide,atCut]
        rw [← same]
        exact step.2 e later h
    · have step := ih s (by simpa [Local.decide,atCut] using yes)
      exact ⟨step.1,fun e he h => step.2 e (by simp at he; grind) h⟩

/-- Close any period, including a continuation of an earlier protocol. -/
theorem at_checkpoint (s : Builder I v) (x : I v) (state : State)
    (yes : (((checkpoint.run s).2.toProtocol.project v).decide s.rounds x state).verdict = some true) :
    (s.pending.run state.history).any (· x) = true := by
  apply (decision _ _ _ _ yes).2 ⟨s.rounds,s.pending⟩ _ rfl
  simp only [Protocol.project]
  change _ ∈ (s.decisions ++ [⟨s.rounds,s.pending⟩])
  simp

end Exchange

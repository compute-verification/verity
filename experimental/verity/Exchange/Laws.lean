import verity.Exchange.Runtime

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
theorem response (m : Round I) (x : I m.sender) (fresh : Fresh) (h h' : History)
    (same : ∀ k ∈ m.source.needs, lookup h k = lookup h' k) :
    m.run x fresh h = m.run x fresh h' := by
  unfold Round.run Round.produce
  cases eq : m.source with
  | challenge => rfl
  | compute f =>
    rw [eq] at same
    simp only [Expr.depends f h h' same]

end Exchange

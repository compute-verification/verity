module

public import security.Proofs.Protocols.Policy

/-!
# What an accepted policy check establishes

Core's relation `Security.Within`, as a proposition on a statement (a described circuit, its registered gates and
the two budgets) and a witness (the division into inference blocks).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.Policy

/-- **The statement**: a circuit in Core's gate language, the gates whose values are registered, and the most
operations and fresh sources of an inference block. -/
structure Statement where
  Op : Nat → Type
  D : CircuitDescription Op
  registered : D.Gate → Bool
  ops : Nat
  fresh : Nat

/-- **The witness**: a division of the gates into finitely many inference blocks. -/
abbrev Statement.Witness (s : Statement) := (n : Nat) × (s.D.Gate → Fin n)

/-- **The relation**: Core's `Security.Within`. -/
def Statement.Holds (s : Statement) (w : s.Witness) : Prop :=
  Security.Within s.D (fun g => s.registered g = true) w.2 s.ops s.fresh

/-- The relation is Core's executable policy: the hypothesis `Security.policy` takes. -/
theorem Statement.holds_iff (s : Statement) (w : s.Witness) :
    s.Holds w ↔ s.D.policy s.registered w.2 s.ops s.fresh = true := by
  refine ⟨fun h => (s.D.policy_iff ..).2 fun j => ?_, Properties.policy s.D s.registered w.2 s.ops s.fresh⟩
  obtain ⟨size, charged, -, few, uses⟩ := h j
  refine ⟨size, Nat.le_trans ((s.D.chargedSources_nodup ..).length_le_of_subset fun g hg => ?_) few⟩
  obtain ⟨⟨r, inside, read⟩, paid⟩ := (s.D.mem_chargedSources ..).1 hg
  rcases uses r inside g read with ⟨op, same⟩ | listed | ⟨input, reg⟩
  · simp [op, same] at paid
  · exact listed
  · simp [input, reg] at paid

end Verity.Constructions.Policy

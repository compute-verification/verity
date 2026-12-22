import security.Definitions.Protocols.Circuit
import security.Definitions.Protocols.SPOT
import security.Definitions.Protocols.Commitment
import verity.circuits.Evaluation

/-! What the circuit relation gives its callers. -/
set_option autoImplicit false
namespace Verity.Security.CircuitStatement
variable {Op : Nat → Type} {Blind : Type} {width : Nat} {commit : Commitment Blind width}
  {D : CircuitDescription Op} {s s' : CircuitStatement D commit}
  {eval : ∀ {n}, Op n → Bits n → Bool}

/-- Witnesses of two statements that share a port and its commitment,
    reading it differently, are a collision. Sharing the commitment is
    what makes one proof speak about another's values. -/
def Holds.collision {u : s.Witness} {w : s'.Witness} (hu : s.Holds eval u) (hw : s'.Holds eval w)
    (i : Fin s.ports.length) (j : Fin s'.ports.length) (shared : s.ports.get i = s'.ports.get j)
    (differ : (s.ports.get i).1.read u.trace ≠ (s.ports.get i).1.read w.trace) : Collision commit where
  slot := (s.ports.get i).1.slot
  size := _
  left := (s.ports.get i).1.read u.trace
  right := (s.ports.get i).1.read w.trace
  blindLeft := u.blind i
  blindRight := w.blind j
  differ := differ
  same := (hu.2 i).trans (by rw [shared]; exact (hw.2 j).symm)

/-- A witness that follows the reference shows SPOT's local correctness
    at the reference's values, once every boundary gate is in a port. -/
theorem Holds.locally_correct {w : s.Witness} (h : s.Holds eval w) {reference : D.Trace}
    (follows : s.Follows w reference)
    (ported : ∀ g, D.boundary s.inside g → ∃ i : Fin s.ports.length, g ∈ (s.ports.get i).1.gates) :
    LocallyCorrect D eval (fun g => some (reference g)) s.inside := by
  refine ⟨w.trace, fun g edge => ?_, h.1⟩
  obtain ⟨i, mem⟩ := ported g edge
  obtain ⟨k, rfl⟩ := List.get_of_mem mem
  exact congrArg some (congrFun (follows i) k).symm

/-- When every gate is claimed, the trace is the circuit evaluated on its
    own inputs. In particular the committed outputs are that evaluation. -/
theorem Holds.evaluates {w : s.Witness} (h : s.Holds eval w) (all : ∀ g, s.inside g) :
    D.evaluate eval w.trace = w.trace :=
  D.evaluate_eq eval _ _ (fun g => h.1 g (all g)) fun _ _ => rfl

/-- If every gate is claimed and every input gate is in a port, two
    witnesses that read the ports alike have the same trace. Otherwise
    `Holds.collision` applies to the port they read differently. -/
theorem Holds.unique {u w : s.Witness} (hu : s.Holds eval u) (hw : s.Holds eval w)
    (alike : s.Follows u w.trace) (all : ∀ g, s.inside g)
    (inputs : ∀ g, D.computed g = false → ∃ i : Fin s.ports.length, g ∈ (s.ports.get i).1.gates) :
    u.trace = w.trace := by
  rw [← hu.evaluates all, ← hw.evaluates all]
  refine D.evaluate_congr eval _ _ fun g hg => ?_
  obtain ⟨i, mem⟩ := inputs g hg
  obtain ⟨k, rfl⟩ := List.get_of_mem mem
  exact congrFun (alike i) k

end Verity.Security.CircuitStatement

namespace Verity.Security
variable {Blind : Type} {width : Nat} {commit : Commitment Blind width}

/-- A collision refutes binding of the induced opening relation. -/
theorem Collision.not_binding (c : Collision commit) : ¬Verity.Commitment.Binding (Commitment.opens commit) :=
  fun binding => c.differ (eq_of_heq (Sigma.mk.inj (binding (c.slot, commit c.slot c.left c.blindLeft)
    ⟨c.size, c.left⟩ ⟨c.size, c.right⟩ ⟨c.blindLeft, rfl⟩ ⟨c.blindRight, c.same.symm⟩)).2)

/-- Where the induced opening relation is binding there is no collision. -/
theorem Collision.none (binding : Verity.Commitment.Binding (Commitment.opens commit)) :
    ¬Nonempty (Collision commit) :=
  fun ⟨c⟩ => c.not_binding binding

end Verity.Security

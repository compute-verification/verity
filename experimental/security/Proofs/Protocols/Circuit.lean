import security.Definitions.Protocols.Circuit
import security.Definitions.Protocols.SPOT
import verity.circuits.Evaluation

/-! What the circuit relation gives its callers. -/
set_option autoImplicit false
namespace Verity.Security.CircuitStatement
variable {Op : Nat → Type} {Blind : Type} {width : Nat}
  {s : CircuitStatement Op Blind width} {eval : ∀ {n}, Op n → Bits n → Bool}

/-- SPOT's local correctness of the claimed gates, at the witness's values. -/
theorem Holds.locally_correct {w : s.Witness} (h : s.Holds eval w) :
    LocallyCorrect s.circuit eval (fun g => some (w.trace g)) s.inside :=
  ⟨w.trace, fun _ _ => rfl, h.1⟩

/-- Two witnesses of one statement agree on every committed gate, unless
    together they open one commitment to two values. -/
theorem Holds.agree {u w : s.Witness} (hu : s.Holds eval u) (hw : s.Holds eval w) :
    Collision s.commit ∨
      ∀ i : Fin s.ports.length, ∀ g ∈ (s.ports.get i).1.gates, u.trace g = w.trace g := by
  by_cases same : ∀ i : Fin s.ports.length, (s.ports.get i).1.read u.trace = (s.ports.get i).1.read w.trace
  · right
    intro i g mem
    obtain ⟨k, rfl⟩ := List.get_of_mem mem
    exact congrFun (same i) k
  · left
    obtain ⟨i, differ⟩ := Classical.not_forall.mp same
    exact ⟨_, _, _, _, u.blind i, w.blind i, differ, (hu.2 i).trans (hw.2 i).symm⟩

/-- When every gate is claimed, the trace is the circuit evaluated on its
    own inputs. In particular the committed outputs are that evaluation. -/
theorem Holds.evaluates {w : s.Witness} (h : s.Holds eval w) (all : ∀ g, s.inside g) :
    s.circuit.evaluate eval w.trace = w.trace :=
  s.circuit.evaluate_eq eval _ _ (fun g => h.1 g (all g)) fun _ _ => rfl

/-- If every gate is claimed and every input gate is committed, the
    commitments determine the whole trace up to a collision. -/
theorem Holds.unique {u w : s.Witness} (hu : s.Holds eval u) (hw : s.Holds eval w)
    (all : ∀ g, s.inside g)
    (inputs : ∀ g, s.circuit.computed g = false → ∃ i : Fin s.ports.length, g ∈ (s.ports.get i).1.gates) :
    Collision s.commit ∨ u.trace = w.trace := by
  rcases hu.agree hw with broken | same
  · exact Or.inl broken
  · right
    rw [← hu.evaluates all, ← hw.evaluates all]
    exact s.circuit.evaluate_congr eval _ _ fun g hg =>
      let ⟨i, mem⟩ := inputs g hg
      same i g mem

end Verity.Security.CircuitStatement

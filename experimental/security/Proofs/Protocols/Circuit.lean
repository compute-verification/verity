module

public import security.Definitions.Protocols.Circuit
public import security.Definitions.Protocols.SPOT
public import security.Definitions.Protocols.Commitment
public import verity.circuits.Evaluation

/-! What the circuit relation gives its callers. -/

@[expose] public section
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
    (follows : s.Reads w reference)
    (ported : ∀ g, D.boundary s.inside g → ∃ i : Fin s.ports.length, g ∈ (s.ports.get i).1.gates) :
    D.LocallyCorrect eval (fun g => some (reference g)) s.inside := by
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
    (alike : s.Reads u w.trace) (all : ∀ g, s.inside g)
    (inputs : ∀ g, D.computed g = false → ∃ i : Fin s.ports.length, g ∈ (s.ports.get i).1.gates) :
    u.trace = w.trace := by
  rw [← hu.evaluates all, ← hw.evaluates all]
  refine D.evaluate_congr eval _ _ fun g hg => ?_
  obtain ⟨i, mem⟩ := inputs g hg
  obtain ⟨k, rfl⟩ := List.get_of_mem mem
  exact congrFun (alike i) k

end Verity.Security.CircuitStatement

/-! ## Ports under Core's binding

    Proofs that compose statements read a port through `Entry.opens` and
    `Verity.Commitment.Binding`. Where binding holds, every witness reads
    an entry alike. Where two witnesses differ, they are a collision. -/
namespace Verity.Security
variable {Op : Nat → Type} {Blind : Type} {width : Nat} {commit : Commitment Blind width}
  {D : CircuitDescription Op} {s s' : CircuitStatement D commit} {eval : ∀ {n}, Op n → Bits n → Bool}

/-- A witness opens every entry its statement lists to what it reads. -/
theorem CircuitStatement.Holds.opens {u : s.Witness} (hu : s.Holds eval u) {e : Entry D.Gate width}
    (he : e ∈ s.ports) : Entry.opens commit e ⟨_, e.1.read u.trace⟩ := by
  obtain ⟨i, rfl⟩ := List.get_of_mem he
  exact ⟨u.blind i, hu.2 i⟩

theorem Port.read_ne {G : Type} {p : Port G} {u v : G → Bool} (differ : p.gates.map u ≠ p.gates.map v) :
    p.read u ≠ p.read v := fun same => differ (List.map_eq_map_iff.mpr fun g mem => by
  obtain ⟨k, rfl⟩ := List.get_of_mem mem
  exact congrFun same k)

/-- **Port agreement.** Under any binding opening relation that holds the
    openings of an entry, all of them read the entry alike. Witnesses of
    one statement or of two that list the entry are the case
    `opens := Entry.opens commit`, by `Holds.opens`. -/
theorem Port.agree {G M : Type} {opens : M → ((n : Nat) × Bits n) → Prop} (binding : Verity.Commitment.Binding opens)
    {m : M} {p : Port G} {u v : G → Bool} (hu : opens m ⟨_, p.read u⟩) (hv : opens m ⟨_, p.read v⟩) :
    p.gates.map u = p.gates.map v :=
  Classical.byContradiction fun differ => Port.read_ne differ (eq_of_heq (Sigma.mk.inj (binding m _ _ hu hv)).2)

/-- The exceptional event as data: witnesses of two statements that list
    one entry and read it differently are a collision. -/
noncomputable def CircuitStatement.Holds.entry_collision {u : s.Witness} {w : s'.Witness}
    (hu : s.Holds eval u) (hw : s'.Holds eval w) {e : Entry D.Gate width} (he : e ∈ s.ports) (he' : e ∈ s'.ports)
    (differ : e.1.gates.map u.trace ≠ e.1.gates.map w.trace) : Collision commit :=
  hu.collision hw (List.get_of_mem he).choose (List.get_of_mem he').choose
    ((List.get_of_mem he).choose_spec.trans (List.get_of_mem he').choose_spec.symm)
    (by rw [(List.get_of_mem he).choose_spec]; exact Port.read_ne differ)

/-- A collision refutes binding of the induced opening relation. -/
theorem Collision.not_binding (c : Collision commit) :
    ¬Verity.Commitment.Binding (Entry.opens (G := Unit) commit) :=
  fun binding => c.differ (eq_of_heq (Sigma.mk.inj (binding (⟨c.slot, []⟩, commit c.slot c.left c.blindLeft)
    ⟨c.size, c.left⟩ ⟨c.size, c.right⟩ ⟨c.blindLeft, rfl⟩ ⟨c.blindRight, c.same.symm⟩)).2)

end Verity.Security

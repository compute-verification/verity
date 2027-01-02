module

public import verity.circuits.Evaluation
public import verity.math.Determination

/-! A subcircuit retains the ambient gate names, functions and ordered
    predecessors. A gate computed outside it can serve as an input. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.CircuitDescription
variable {Op : Nat → Type} {V : Type} (C : CircuitDescription Op)

/-- Restrict a trace without renumbering its gates. -/
def values (S : C.Gate → Prop) (τ : C.Trace V) (g : {g // S g}) := τ g.val

structure Subcircuit where
  computes : C.Gate → Prop
  inputs : C.Gate → Prop
  outputs : C.Gate → Prop
  computed : ∀ g, computes g → C.computed g = true
  disjoint : ∀ g, inputs g → ¬computes g
  supplied : ∀ g, C.enters computes g → inputs g
  exposed : ∀ g, C.exits computes g → outputs g
  present : ∀ g, outputs g → computes g ∨ inputs g

/-- C[H]. Allowing extra inputs or outputs is useful when composing circuits. -/
def minimal (H : C.Gate → Prop) (ops : ∀ g, H g → C.computed g = true) : C.Subcircuit where
  computes := H
  inputs := C.enters H
  outputs := C.exits H
  computed := ops
  disjoint g entry hg := entry.elim (fun e => by simp [ops g hg] at e) (fun e => e.1 hg)
  supplied _ := id
  exposed _ := id
  present _ h := .inl h.1

/-- Preserve all inputs and outputs of the whole circuit, including an
    input returned directly. Such a gate need not occur in any equation. -/
def whole : C.Subcircuit where
  computes g := C.computed g = true
  inputs g := C.computed g = false
  outputs g := ∃ i, C.output i = g
  computed _ := id
  disjoint _ h := by simp [h]
  supplied g h := h.elim And.right fun k => by simpa using k.left
  exposed g h := h.2.elim id fun ⟨k, unused, edge⟩ => by
    have : C.computed k = true := by
      unfold sources at edge
      unfold computed
      cases e : C.gate k <;> simp [e] at *
    exact (unused this).elim
  present g _ := by cases C.computed g <;> simp

namespace Subcircuit
variable {C} (S : C.Subcircuit)

/-- Both subcircuits inherit equations from C. Edges leaving S already
    force outputs, so only the additional outputs of T need checking. -/
def Within (T : C.Subcircuit) : Prop :=
  (∀ g, S.computes g → T.computes g) ∧
  (∀ g, S.inputs g → T.computes g ∨ T.inputs g) ∧
  ∀ g, S.computes g → T.outputs g → S.outputs g

theorem within_self : S.Within S :=
  ⟨fun _ => id, fun _ => Or.inr, fun _ _ => id⟩

theorem within_whole : S.Within C.whole :=
  ⟨S.computed, fun g _ => by simp only [whole]; cases C.computed g <;> simp,
    fun g hg out => S.exposed g ⟨hg, .inl out⟩⟩

theorem Within.trans {S T U : C.Subcircuit} (st : S.Within T) (tu : T.Within U) :
    S.Within U :=
  ⟨fun g hg => tu.1 g (st.1 g hg),
   fun g hg => (st.2.1 g hg).elim (fun h => .inl (tu.1 g h)) (tu.2.1 g),
   fun g hg out => st.2.2 g hg (tu.2.2 g (st.1 g hg) out)⟩

theorem minimal_le (g : C.Gate) :
    ((C.minimal S.computes S.computed).inputs g → S.inputs g) ∧
    ((C.minimal S.computes S.computed).outputs g → S.outputs g) :=
  ⟨S.supplied g,S.exposed g⟩

/-- Once the three sets of gates are fixed, there is no choice left
    about the equations or their wiring. -/
theorem eq_minimal
    (inputs : ∀ g, S.inputs g → C.enters S.computes g)
    (outputs : ∀ g, S.outputs g → C.exits S.computes g) :
    S = C.minimal S.computes S.computed := by
  have hi : S.inputs = C.enters S.computes := funext fun g => propext ⟨inputs g, S.supplied g⟩
  have ho : S.outputs = C.exits S.computes := funext fun g => propext ⟨outputs g, S.exposed g⟩
  cases S
  simp only at hi ho
  subst_vars
  rfl

/-- The boundary of K inside S. When S is minimal, restricting twice
    gives the same outputs as restricting the original circuit once. -/
theorem exits_minimal {H K : C.Gate → Prop} (ops : ∀ g, H g → C.computed g = true)
    (subset : ∀ g, K g → H g) (g : C.Gate) :
    (K g ∧ ((C.minimal H ops).outputs g ∨ ∃ h, H h ∧ ¬K h ∧ g ∈ C.sources h)) ↔
      C.exits K g := by
  simp only [minimal,exits]
  grind

end Subcircuit

variable (eval : ∀ {n}, Op n → (Fin n → V) → V)

/-- Given the same block inputs, computing a gate or copying its correct
    value yields the same assignment. This also verifies the copied gates. -/
theorem agree_or_copy (inside : C.Gate → Prop) (a w : C.Trace V)
    (inputs : ∀ g, C.enters inside g → a g = w g)
    (step : ∀ g, inside g → C.correctAt eval a g ∨ a g = w g)
    (valid : ∀ g, inside g → C.correctAt eval w g)
    (g : C.Gate) (hg : inside g) : a g = w g ∧ C.correctAt eval a g := by
  induction g using (measure (fun i : C.Gate => i.val)).wf.induction with
  | h g ih =>
    have eq := valid g hg
    have choice := step g hg
    unfold correctAt at eq choice ⊢
    cases gate : C.gate g with
    | input => exact ⟨inputs g (.inl ⟨hg,by simp [computed,gate]⟩),trivial⟩
    | apply op src =>
      rw [gate] at eq choice
      have rhs : w g = eval op (fun i => a ((src i).castLE (Nat.le_of_lt g.isLt))) := by
        rw [eq]
        apply congrArg (eval op)
        funext i
        let s := (src i).castLE (Nat.le_of_lt g.isLt)
        by_cases hs : inside s
        · exact (ih s (src i).isLt hs).1.symm
        · exact (inputs s (.inr ⟨hs,g,hg,by
            simp only [sources,gate,List.mem_ofFn]
            exact ⟨i,rfl⟩⟩)).symm
      have e : a g = w g := choice.elim (fun h => Eq.trans h rhs.symm) id
      exact ⟨e,e.trans rhs⟩

/-- Gate equations inside a selection and agreement on its inputs suffice.
    Neither trace need be correct anywhere else. -/
theorem agree_on (H : C.Gate → Prop) {x y : C.Trace V}
    (hx : ∀ g, H g → C.correctAt eval x g)
    (hy : ∀ g, H g → C.correctAt eval y g)
    (inputs : ∀ g, C.enters H g → x g = y g) (g : C.Gate) (hg : H g) :
    x g = y g :=
  (C.agree_or_copy eval H x y inputs (fun i hi => .inl (hx i hi)) hy g hg).1

/-- For any family of locally correct traces, inputs determine outputs. -/
theorem Subcircuit.determines {C : CircuitDescription Op} (S : C.Subcircuit)
    {W : Type} (τ : W → C.Trace V)
    (valid : ∀ w g, S.computes g → C.correctAt eval (τ w) g) :
    Determines (fun w => C.values S.inputs (τ w)) (fun w => C.values S.outputs (τ w)) := by
  intro u v same
  have agree (g) (hg : S.inputs g) : τ u g = τ v g := congrFun same ⟨g,hg⟩
  funext g
  rcases S.present g g.property with h | h
  · exact C.agree_on eval S.computes (valid u) (valid v) (fun i hi => agree i (S.supplied i hi)) g h
  · exact agree g h

/-- A boundary assignment is locally correct when it extends to a trace
    satisfying all selected gate equations. -/
def LocallyCorrect (io : C.Gate → Option V) (inside : C.Gate → Prop) : Prop :=
  ∃ t, (∀ g, C.boundary inside g → io g = some (t g)) ∧
       ∀ g, inside g → C.correctAt eval t g

variable [Inhabited V] (io : C.Gate → Option V)

open Classical in
/-- Local correctness is exactly evaluation on the given inputs and
    agreement on the outputs. The default is never used for a missing
    input of a correct block, since the right side also checks presence. -/
theorem block_iff (inside : C.Gate → Prop) :
    let part : CircuitDescription Op :=
      { C with gate := fun g => if inside g then C.gate g else .input, parts := .empty }
    C.LocallyCorrect eval io inside ↔
      ∀ g, C.boundary inside g → io g = some (part.evaluate eval (fun i => (io i).getD default) g) := by
  intro part
  let x := fun g => (io g).getD default
  let a : C.Trace V := part.evaluate eval x
  have evals (g) (h : inside g) : C.correctAt eval a g := by
    have eq := part.evaluate_correct eval x g
    unfold correctAt at eq ⊢
    rw [show part.gate g = C.gate g from ite_eq_left h] at eq
    cases gate : C.gate g <;> rw [gate] at eq <;> exact eq
  constructor
  · rintro ⟨w,edge,valid⟩
    have inputs (g) (h : C.enters inside g) : a g = w g := by
      apply (part.evaluate_input eval x g ?_).trans
      · simp [x,edge g (.inl h)]
      · rcases h with ⟨hg,raw⟩ | ⟨outside,_⟩
        · cases gate : C.gate g <;> simp [computed,part,hg,gate] at raw ⊢
        · simp [computed,part,outside]
    have same := C.agree_on eval inside evals valid inputs
    intro g h
    change io g = some (a g)
    rw [edge g h,h.elim (inputs g) (fun out => same g out.1)]
  · exact fun edge => ⟨a,edge,evals⟩

variable {B : Type} (block : B → C.Gate → Prop)
  (disjoint : ∀ i j g, block i g → block j g → i = j)

include disjoint in
/-- In a partition, an input of another block is an output of its producer. -/
private theorem shared (i j : B) (g : C.Gate) (inside : block j g)
    (edge : C.boundary (block i) g) : C.boundary (block j) g := by
  by_cases eq : i = j
  · exact eq ▸ edge
  have outside : ¬block i g := fun h => eq (disjoint i j g h inside)
  rcases edge with (⟨h,_⟩ | ⟨_,k,hk,src⟩) | ⟨h,_⟩
  · contradiction
  · exact .inr ⟨inside,.inr ⟨k,fun h => eq (disjoint i j k hk h),src⟩⟩
  · contradiction

include disjoint in
/-- One assignment works for all locally correct blocks in a partition.
    An unrelated commitment to an internal gate cannot change the result. -/
theorem common_completion :
    ∃ t, ∀ b, C.LocallyCorrect eval io (block b) →
      (∀ g, C.boundary (block b) g → io g = some (t g)) ∧
      ∀ g, block b g → C.correctAt eval t g := by
  classical
  let cut := fun g => ∃ b, C.boundary (block b) g
  let part : CircuitDescription Op :=
    { C with gate := fun g => if cut g then .input else C.gate g, parts := .empty }
  let x := fun g => (io g).getD default
  let t : C.Trace V := part.evaluate eval x
  refine ⟨t,?_⟩
  rintro b ⟨w,edge,valid⟩
  have same (g) (h : C.boundary (block b) g) : t g = w g := by
    have hc : cut g := ⟨b,h⟩
    exact (part.evaluate_input eval x g (by simp [computed,part,hc])).trans
      (by simp [x,edge g h])
  refine ⟨fun g h => by rw [same g h]; exact edge g h,?_⟩
  have step (g) (inside : block b g) : C.correctAt eval t g ∨ t g = w g := by
    by_cases h : cut g
    · obtain ⟨j,hj⟩ := h
      exact .inr (same g (shared C block disjoint j b g inside hj))
    · have eq := part.evaluate_correct eval x g
      unfold correctAt at eq ⊢
      rw [show part.gate g = C.gate g by simp [part,h]] at eq
      left
      cases gate : C.gate g <;> rw [gate] at eq <;> exact eq
  exact fun g h => (C.agree_or_copy eval _ t w (fun i hi => same i (.inl hi)) step valid g h).2

end Verity.CircuitDescription

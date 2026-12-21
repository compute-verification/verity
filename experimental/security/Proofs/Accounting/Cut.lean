import verity.circuits.Evaluation
import verity.circuits.Query
import security.Proofs.Causality

namespace Verity.CircuitDescription
open Security
variable {Op : Nat → Type} {W K V : Type} (C : CircuitDescription Op)
  (eval : ∀ {n}, Op n → (Fin n → V) → V)

/-- An arbitrary set of gates defines a graph cut. Accounting.Blocks selects a
    hardware block by device and tick. Here we include external predecessors and
    input gates inside. It can include state, clocks, control and randomness. -/
def enters (inside : C.Gate → Prop) (g : C.Gate) : Prop :=
  (inside g ∧ C.computed g = false) ∨
  (¬inside g ∧ ∃ t, inside t ∧ g ∈ C.sources t)

variable (S : C.Gate → Prop)

open Classical in
/-- Price the selected gates once, including zero prices for inactive slots
    when justified by the cost model. A price may depend on the run. -/
noncomputable def work (price : C.Gate → Nat) :=
  ((List.finRange C.size).map fun g => if S g then price g else 0).sum

/-- When joining blocks, an internal source stops crossing the cut.
    Primary inputs remain inputs even if the selection includes them. -/
theorem boundary_union (left right : C.Gate → Prop)
    (cover : ∀ g, S g ↔ left g ∨ right g) (g : C.Gate) :
    C.enters S g ↔ (C.enters left g ∨ C.enters right g) ∧
      (¬S g ∨ C.computed g = false) := by
  simp only [enters,cover,or_and_right,exists_or]
  grind

/-- Work adds on disjoint sets of operations, in space or in time. -/
theorem work_union (left right : C.Gate → Prop) (price : C.Gate → Nat)
    (cover : ∀ g, S g ↔ left g ∨ right g)
    (apart : ∀ g, left g → ¬right g) :
    C.work S price = C.work left price + C.work right price := by
  classical
  unfold work
  induction List.finRange C.size with
  | nil => simp
  | cons g gs ih =>
    simp only [List.map_cons,List.sum_cons,ih]
    by_cases h : left g
    · simp only [cover,h,apart g h,true_or,ite_true,ite_false]
      omega
    · simp only [cover,h,false_or,ite_false]
      omega

/-- The actual circuit can be arbitrarily complicated inside the window.
    A description that fixes every entering value fixes every result inside.
    Encoding the boundary in a given number of bits is a hardware premise. -/
theorem cut (inside : C.Gate → Prop) (x : W → C.Gate → V) (code : W → K)
    (covers : ∀ g, C.enters inside g → code ⟶[∞,0] (fun w => C.evaluate eval (x w) g))
    (g : C.Gate) (localGate : inside g) :
    code ⟶[∞,0] (fun w => C.evaluate eval (x w) g) := by
  intro u v eq
  induction g using (measure (fun i : C.Gate => i.val)).wf.induction with
  | h g ih =>
    cases hg : C.gate g with
    | input =>
      exact covers g (.inl ⟨localGate,by simp [computed,hg]⟩) eq
    | apply op src =>
      change C.evaluate eval (x u) g = C.evaluate eval (x v) g
      have hu := evaluate_correct C eval (x u) g
      have hv := evaluate_correct C eval (x v) g
      unfold correctAt at hu hv
      rw [hg] at hu hv
      rw [hu,hv]
      apply congrArg (eval op)
      funext i
      let a := (src i).castLE (Nat.le_of_lt g.isLt)
      by_cases ha : inside a
      · exact ih a (src i).isLt ha
      · apply covers a (.inr ⟨ha,g,localGate,?_⟩) eq
        simp only [sources,hg,List.mem_ofFn]
        exact ⟨i,rfl⟩

end Verity.CircuitDescription

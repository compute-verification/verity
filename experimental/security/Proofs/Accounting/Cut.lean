module

public import verity.circuits.Evaluation
public import verity.circuits.Query
public import security.Proofs.Causality

@[expose] public section

namespace Verity.CircuitDescription
open Security
variable {Op : Nat → Type} {W K V : Type} (C : CircuitDescription Op)
  (eval : ∀ {n}, Op n → (Fin n → V) → V)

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
  exact C.agree_on eval inside (fun i _ => C.evaluate_correct eval (x u) i)
    (fun i _ => C.evaluate_correct eval (x v) i) (fun i hi => covers i hi eq) g localGate

end Verity.CircuitDescription

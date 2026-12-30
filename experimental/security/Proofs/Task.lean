module

public import security.Definitions.Task
public import security.Proofs.Finite

@[expose] public section

set_option autoImplicit false
namespace Verity.Task
variable {X Y R C : Type}
variable {runs : List R} {x : R → X} {pass : R → Prop} {answer : R → Y}
  {Q : X → Y → Prop} {fits : (X → Y) → Prop} {num err den : Nat}

/-- State a finite bound of n hits as a rate with the original denominator.
    The count interpretation also works for the empty experiment. -/
theorem joint_count :
    Joint runs x pass answer Q num runs.length ↔
      hits runs (fun r => pass r ∧ Q (x r) (answer r)) ≤ num := by
  unfold Joint Security.Sound
  rw [Nat.mul_comm num]
  cases runs with
  | nil => simp [hits]
  | cons _ _ =>
    exact ⟨fun h => Nat.le_of_mul_le_mul_left h (by simp), Nat.mul_le_mul_left _⟩

/-- One sufficient proof. A different comparison may work for each task.
    Comparing success counts is weaker than reproducing any chosen wires. -/
theorem of_comparison (hard : Hard (runs.map x) fits Q num den)
    (compare : ∃ B, fits B ∧
      den * hits runs (fun r => pass r ∧ Q (x r) (answer r)) ≤
      den * hits runs (fun r => Q (x r) (B (x r))) + err * runs.length) :
    Joint runs x pass answer Q (num + err) den := by
  obtain ⟨B,cheap,le⟩ := compare
  have h := hard B cheap
  simp only [hits,List.countP_map,List.length_map] at h
  unfold Joint Security.Sound
  rw [Nat.add_mul]
  exact Nat.le_trans le (Nat.add_le_add h (Nat.le_refl _))

/-- Another sufficient proof. A protocol may enforce a property of a run.
    The second bound is over the original draws, including the ones outside E. -/
theorem of_enforcement {actual : R → C} {E : C → Prop}
    (sound : Security.Sound pass actual (fun c => ¬ E c)
      (fun event => den * hits runs event ≤ err * runs.length))
    (inside : den * hits runs (fun r => E (actual r) ∧ Q (x r) (answer r)) ≤
      num * runs.length) :
    Joint runs x pass answer Q (num + err) den := by
  classical
  have split := hits.split runs
    (a := fun r => pass r ∧ Q (x r) (answer r))
    (b := fun r => E (actual r) ∧ Q (x r) (answer r))
    (c := fun r => pass r ∧ ¬ E (actual r))
    (fun r ⟨a,b⟩ => if h : E (actual r) then .inl ⟨h,b⟩ else .inr ⟨a,h⟩)
  have bound := Nat.mul_le_mul_left den split
  rw [Nat.mul_add] at bound
  unfold Joint Security.Sound
  rw [Nat.add_mul]
  exact Nat.le_trans bound (Nat.add_le_add inside sound)

end Verity.Task

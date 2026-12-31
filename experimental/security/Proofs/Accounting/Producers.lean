module

public import verity.circuits.Evaluation
public import security.Definitions.Complexity
public import security.Definitions.Correspondence
public import security.Proofs.Accounting.Hardware

@[expose] public section

namespace Verity.Accounting
variable {W Pos : Type} {Op : Nat → Type} (C : CircuitDescription Op)

open Classical in
theorem units (S : C.Gate → Prop) (keep : C.Gate → Bool) :
    C.work S (fun g => if keep g then 1 else 0) =
      (((List.finRange C.size).filter fun g => decide (S g)).filter keep).length := by
  unfold CircuitDescription.work
  induction List.finRange C.size with
  | nil => simp
  | cons g gs ih =>
    by_cases h : S g <;> cases k : keep g <;>
      simp [h,k,ih,Nat.add_comm]

/-- Producing a tuple. The union S of its producers computes the
    tuple from its boundary inputs, which may also supply outputs directly.
    Any lower bound for that joint task therefore applies to S. -/
theorem producers {I : Type} (S : C.Gate → Prop)
    (eval : ∀ {n}, Op n → Bits n → Bool) (x : W → C.Trace) (E : W → Prop)
    (available : W → I → Bool) (feed : C.Gate → I)
    (boundary : ∀ g, C.enters S g → ∀ w, E w →
      available w (feed g) = C.evaluate eval (x w) g)
    (v : W → Pos → Bool)
    (supplied : Matches E (fun w => C.evaluate eval (x w)) v (fun g => S g ∨ C.enters S g) (fun _ => True)) :
    available ⟶[eval, E, (C.work S (fun g => if C.computed g then 1 else 0))] v := by
  classical
  let q : CircuitDescription Op :=
    { C with gate := fun g => if S g then C.gate g else .input, parts := .empty }
  let read := fun i => (supplied i trivial).choose
  refine ⟨q,?_,feed,read,?_⟩
  · have keep : q.computed = fun g => C.computed g && decide (S g) := by
      funext g
      cases op : C.gate g <;> by_cases h : S g <;> simp [CircuitDescription.computed,q,h,op]
    rw [units C S C.computed,CircuitDescription.computedGates,keep,List.filter_filter]
    exact Nat.le_refl _
  intro w hw
  have same (g : C.Gate) (inside : S g) :
      q.evaluate eval (available w ∘ feed) g = C.evaluate eval (x w) g := by
    induction g using (measure (fun i : C.Gate => i.val)).wf.induction with
    | h g ih =>
      have keep : q.gate g = C.gate g := ite_eq_left inside
      cases hg : C.gate g with
      | input =>
        rw [q.evaluate_input _ _ _ (by simp [CircuitDescription.computed,keep,hg])]
        exact boundary g (.inl ⟨inside,by simp [CircuitDescription.computed,hg]⟩) w hw
      | apply op src =>
        have lhs := q.evaluate_correct eval (available w ∘ feed) g
        have rhs := C.evaluate_correct eval (x w) g
        unfold CircuitDescription.correctAt at lhs rhs
        rw [keep,hg] at lhs
        rw [hg] at rhs
        rw [lhs,rhs]
        apply congrArg (eval op)
        funext i
        let a := (src i).castLE (Nat.le_of_lt g.isLt)
        by_cases ha : S a
        · exact ih a (src i).isLt ha
        · change q.evaluate eval (available w ∘ feed) a = _
          rw [q.evaluate_input _ _ _ (by simp [CircuitDescription.computed,q,ha])]
          apply boundary a (.inr ⟨ha,g,inside,?_⟩) w hw
          simp only [CircuitDescription.sources,hg,List.mem_ofFn]
          exact ⟨i,rfl⟩
  funext i
  refine Eq.trans ?_ ((supplied i trivial).choose_spec.2 w hw)
  by_cases h : S (read i)
  · exact same _ h
  · change q.evaluate eval (available w ∘ feed) (read i) = _
    rw [q.evaluate_input _ _ _ (by simp [CircuitDescription.computed,q,h])]
    exact boundary _ ((supplied i trivial).choose_spec.1.resolve_left h) w hw

/-- A joint complexity lower bound transfers to actual work. The same
    family, available bits and gate basis occur on both sides. The lower
    bound is a separate premise even when every position matches. -/
theorem work_lower_bound {I : Type} (S : C.Gate → Prop)
    (eval : ∀ {n}, Op n → Bits n → Bool) (x : W → C.Trace) (E : W → Prop)
    (available : W → I → Bool) (feed : C.Gate → I)
    (boundary : ∀ g, C.enters S g → ∀ w, E w →
      available w (feed g) = C.evaluate eval (x w) g)
    (z : W → Pos → Bool)
    (matchesTuple : Matches E (fun w => C.evaluate eval (x w)) z S (fun _ => True))
    {m : Nat} (hard : ∀ b, available ⟶[eval, E, b] z → m ≤ b) :
    m ≤ C.work S (fun g => if C.computed g then 1 else 0) :=
  hard _ (producers C S eval x E available feed boundary z (by
    intro i hi
    obtain ⟨g,h,eq⟩ := matchesTuple i hi
    exact ⟨g,.inl h,eq⟩))

end Verity.Accounting

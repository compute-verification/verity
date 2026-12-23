import security.Proofs.Dataflow
import security.Properties.Recursion

set_option autoImplicit false

namespace Verity.Security.Close
variable {A B T : Type} {tests : (B → Bool) → Prop} {d e : Nat}

theorem trans {xs ys zs : List B} (h : Close tests d xs ys) (k : Close tests e ys zs) :
    Close tests (d + e) xs zs := by
  refine ⟨h.1.trans k.1,fun test ok => ?_⟩
  have := h.2 test ok
  have := k.2 test ok
  omega

/-- Average over the first experiment, retaining all outcomes. -/
theorem average {xs : List A} {f g : A → List B}
    (h : ∀ x ∈ xs, Close tests e (f x) (g x)) :
    Close tests (xs.length * e) (xs.flatMap f) (xs.flatMap g) := by
  induction xs with
  | nil => simp [Close]
  | cons x xs ih =>
    rw [List.forall_mem_cons] at h
    have step := ih h.2
    simp only [List.flatMap_cons,List.length_cons,Nat.succ_mul]
    refine ⟨by simp [h.1.1,step.1],fun test ok => ?_⟩
    rw [List.countP_append,List.countP_append]
    have := h.1.2 test ok
    have := step.2 test ok
    omega

private theorem separate (xs : List A) (t : T) (ts : List T) (f : A → T → B) (test : B → Bool) :
    (xs.flatMap (fun x => (t :: ts).map (f x))).countP test =
      xs.countP (fun x => test (f x t)) + (xs.flatMap (fun x => ts.map (f x))).countP test := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.flatMap_cons,List.countP_append,List.map_cons,List.countP_cons] at *
    omega

/-- A test of the simulated continuation must be among the tests the
    commitment prefix hides against, for each fixed simulation tape. -/
theorem continueWith {xs ys : List A} {allowed : (A → Bool) → Prop}
    (ts : List T) (f : A → T → B) (h : Close allowed d xs ys)
    (closed : ∀ test, tests test → ∀ t ∈ ts, allowed (fun x => test (f x t))) :
    Close tests (ts.length * d) (xs.flatMap fun x => ts.map (f x))
      (ys.flatMap fun y => ts.map (f y)) := by
  induction ts with
  | nil =>
    have empty (zs : List A) : zs.flatMap (fun _ => ([] : List B)) = [] := by
      induction zs <;> simp_all
    simp [Close,empty]
  | cons t ts ih =>
    have step := ih fun test ok s mem => closed test ok s (by simp [mem])
    refine ⟨by simp [List.length_flatMap,List.map_const',h.1],fun test ok => ?_⟩
    rw [separate,separate,List.length_cons,Nat.succ_mul]
    have := h.2 _ (closed test ok t (by simp))
    have := step.2 test ok
    omega

end Verity.Security.Close

namespace Rounds.Recursion
open Verity.Security
variable {I : Inputs} {p v : Party} {n : Nat}

theorem run_pipe {X Y Z : Type} (a : Verity.Dataflow (Action I) WireFn X Y)
    (b : Verity.Dataflow (Action I) WireFn Y Z) (audit : Auditor) (f : Supply I) (s : State X) :
    run v (a.pipe b) audit f s = run v b audit f (run v a audit f s) := by
  simp only [run,interactFlow,Verity.Dataflow.foldM_pipe]
  rfl

/-- The simulator must handle incomplete statements too. In particular
    a skipped outer action is observable on the verifier's channel. -/
theorem private_recurse {A U X R T : Type} {a : Graph.Concealed I p v n}
    {outer : Graph.Outer I} {g : Graph I n}
    (built : a.recurse outer = .ok g) (auditor : A → U → Auditor) (supported : U → X → Prop)
    (inputs : U → Fin n → Message) (rs : List R) (ts : List T)
    (first : U → X → R → Supply I) (supply : U → X → R → T → Supply I)
    (tests : (View → Bool) → Prop) (early : (PrefixView → Bool) → Prop)
    (efficient : (U → List View) → Prop) (δ ε : Nat)
    (fake : A → U → List PrefixView) (simulate : A → U → PrefixView → T → View)
    (small : ∀ audit, efficient fun u => (fake audit u).flatMap fun h => ts.map (simulate audit u h))
    (closed : ∀ audit u test, tests test → ∀ t ∈ ts, early (fun h => test (simulate audit u h t))) :
    let before := fun audit u x r => run v a.body (auditor audit u) (first u x r) (start (inputs u))
    let proof := fun audit u x r =>
      Close tests ε
        (ts.map fun t => (run v (outer a.publicSize a.privateSize a.check) (auditor audit u)
          (supply u x r t) (before audit u x r)).2.2)
        (ts.map (simulate audit u (prefixView a (before audit u x r))))
    (∀ audit u x, supported u x → ∀ r ∈ rs, ∀ t ∈ ts,
      run v a.body (auditor audit u) (supply u x r t) (start (inputs u)) = before audit u x r) →
    (∀ audit u x, supported u x →
      Close early δ (rs.map fun r => prefixView a (before audit u x r)) (fake audit u)) →
    (∀ audit u x, supported u x → ∀ r ∈ rs, ready a (before audit u x r) → proof audit u x r) →
    (∀ audit u x, supported u x → ∀ r ∈ rs, ¬ready a (before audit u x r) → proof audit u x r) →
    Private (Dist := List)
      (fun audit u x => views v g (auditor audit u) (inputs u) rs ts (supply u x))
      supported efficient (Close tests (rs.length * ε + ts.length * δ)) := by
  intro before proof stable hidden zk failure audit
  refine ⟨_,small audit,?_⟩
  intro u x ok
  have left : ∀ r ∈ rs, proof audit u x r := by
    intro r mem
    by_cases h : ready a (before audit u x r)
    · exact zk audit u x ok r mem h
    · exact failure audit u x ok r mem h
  have right := Close.continueWith ts (simulate audit u) (hidden audit u x ok) (closed audit u)
  rw [List.flatMap_map] at right
  have eq : g = a.body.pipe (outer a.publicSize a.privateSize a.check) := by
    unfold Graph.Concealed.recurse at built
    simp only [Bind.bind,Except.bind,pure,Except.pure] at built
    repeat' first | contradiction | split at built
    all_goals cases built; rfl
  rw [eq]
  have replace : views v (a.body.pipe (outer a.publicSize a.privateSize a.check))
      (auditor audit u) (inputs u) rs ts (supply u x) =
      rs.flatMap (fun r => ts.map fun t => (run v (outer a.publicSize a.privateSize a.check)
        (auditor audit u) (supply u x r t) (before audit u x r)).2.2) := by
    unfold views
    simp only [List.flatMap_def]
    apply congrArg List.flatten
    apply List.map_congr_left
    intro r hr
    apply List.map_congr_left
    intro t ht
    rw [run_pipe,stable audit u x ok r hr t ht]
  dsimp only
  rw [replace]
  exact (Close.average left).trans right

end Rounds.Recursion

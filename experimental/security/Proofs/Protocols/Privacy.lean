module

public import security.Proofs.Dataflow
public import security.Properties.Recursion

@[expose] public section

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

theorem run_comp {X Y Z : Type} (a : Verity.Dataflow (Verity.Instruction (Action I) WireFn) X Y)
    (b : Verity.Dataflow (Verity.Instruction (Action I) WireFn) Y Z) (audit : Auditor) (f : Supply I) (s : State X) :
    run v (b.comp a) audit f s = run v b audit f (run v a audit f s) := by
  simp only [run,interactFlow,Verity.Dataflow.foldActions_comp]
  rfl

/-- The simulator must handle incomplete statements too. In particular
    a skipped outer action is observable on the verifier's channel. -/
theorem private_recurse {A X R T : Type} {a : Protocol.Concealed I p v n}
    {outer : Protocol.Outer I} {g : Protocol I n}
    (built : a.recurse outer = .ok g) (auditor : A → Auditor) (supported : X → Prop)
    (inputs : Fin n → Message) (rs : List R) (ts : List T)
    (first : X → R → Supply I) (supply : X → R → T → Supply I)
    (tests : (View → Bool) → Prop) (early : (PrefixView → Bool) → Prop)
    (efficient : List View → Prop) (δ ε : Nat)
    (fake : A → List PrefixView) (simulate : A → PrefixView → T → View)
    (small : ∀ audit, efficient ((fake audit).flatMap fun h => ts.map (simulate audit h)))
    (closed : ∀ audit test, tests test → ∀ t ∈ ts, early (fun h => test (simulate audit h t))) :
    let before := fun audit x r => run v a.body (auditor audit) (first x r) (start inputs)
    let proof := fun audit x r =>
      Close tests ε
        (ts.map fun t => (run v (outer a.publicSize a.privateSize a.check) (auditor audit)
          (supply x r t) (before audit x r)).2.2)
        (ts.map (simulate audit (prefixView a (before audit x r))))
    (∀ audit x, supported x → ∀ r ∈ rs, ∀ t ∈ ts,
      run v a.body (auditor audit) (supply x r t) (start inputs) = before audit x r) →
    (∀ audit x, supported x →
      Close early δ (rs.map fun r => prefixView a (before audit x r)) (fake audit)) →
    (∀ audit x, supported x → ∀ r ∈ rs, ready a (before audit x r) → proof audit x r) →
    (∀ audit x, supported x → ∀ r ∈ rs, ¬ready a (before audit x r) → proof audit x r) →
    Private (Dist := List)
      (fun audit x => views v g (auditor audit) inputs rs ts (supply x))
      supported efficient (Close tests (rs.length * ε + ts.length * δ)) := by
  intro before proof stable hidden zk failure audit
  refine ⟨_,small audit,?_⟩
  intro x ok
  have left : ∀ r ∈ rs, proof audit x r := by
    intro r mem
    by_cases h : ready a (before audit x r)
    · exact zk audit x ok r mem h
    · exact failure audit x ok r mem h
  have right := Close.continueWith ts (simulate audit) (hidden audit x ok) (closed audit)
  rw [List.flatMap_map] at right
  have eq : g = (outer a.publicSize a.privateSize a.check).comp a.body := by
    unfold Protocol.Concealed.recurse at built
    simp only [Bind.bind,Except.bind,pure,Except.pure] at built
    repeat' first | contradiction | split at built
    all_goals cases built; rfl
  rw [eq]
  have replace : views v ((outer a.publicSize a.privateSize a.check).comp a.body)
      (auditor audit) inputs rs ts (supply x) =
      rs.flatMap (fun r => ts.map fun t => (run v (outer a.publicSize a.privateSize a.check)
        (auditor audit) (supply x r t) (before audit x r)).2.2) := by
    unfold views
    simp only [List.flatMap_def]
    apply congrArg List.flatten
    apply List.map_congr_left
    intro r hr
    apply List.map_congr_left
    intro t ht
    rw [run_comp,stable audit x ok r hr t ht]
  dsimp only
  rw [replace]
  exact (Close.average left).trans right

end Rounds.Recursion

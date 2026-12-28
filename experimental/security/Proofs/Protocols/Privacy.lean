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

private theorem size (g : Protocol I) (audit : Auditor) (f : Supply I) (s : History × View) :
    (run v g audit f s).1.size = s.1.size + g.length := by
  induction g generalizing s with
  | nil => rfl
  | cons r rs ih =>
    let t := (Protocol.step (observe v audit f) s.1 r).run s.2
    change (run v rs audit f t).1.size = _
    rw [ih]
    have ht : t.1.size = s.1.size + 1 := Array.size_push ..
    rw [ht,List.length_cons]
    omega

private theorem run_congr (g : Protocol I) (audit : Auditor) (f h : Supply I) (s : History × View)
    (eq : ∀ i, s.1.size ≤ i → i < s.1.size + g.length → @f i = @h i) :
    run v g audit f s = run v g audit h s := by
  induction g generalizing s with
  | nil => rfl
  | cons r rs ih =>
    let t (k : Supply I) := (Protocol.step (observe v audit k) s.1 r).run s.2
    change run v rs audit f (t f) = run v rs audit h (t h)
    have step : t f = t h := by
      have same := eq s.1.size (Nat.le_refl _) (by simp)
      have reply : observe v audit f s.1.size = observe v audit h s.1.size := by
        unfold observe
        rw [same]
      simp only [t,Protocol.step,reply]
    rw [step]
    apply ih
    have ht : (t h).1.size = s.1.size + 1 := Array.size_push ..
    intro i lo hi
    rw [List.length_cons] at eq
    apply eq <;> omega

/-- The same runtime executes both parts. At the cut only the private
    input provider changes. The auditor retains its entire view. -/
theorem run_append (a b : Protocol I) (audit : Auditor) (first last : Supply I)
    (start : History × View) :
    run v (a ++ b) audit (fun i => if i < start.1.size + a.length then first i else last i) start =
      run v b audit last (run v a audit first start) := by
  let f : Supply I := fun i => if i < start.1.size + a.length then first i else last i
  have left : run v a audit f start = run v a audit first start :=
    run_congr _ _ _ _ _ fun _ _ hi => by funext; simp [f,hi]
  unfold run
  rw [List.foldlM_append]
  change run v b audit f (run v a audit f start) = run v b audit last (run v a audit first start)
  rw [left]
  apply run_congr
  intro i lo _
  rw [size] at lo
  funext
  simp [f,Nat.not_lt.mpr lo]


private theorem compiled {a : Concealed I p v n} {outer : Outer I} {g : Protocol I}
    (built : recurse a outer = .ok g) : g = a.rounds ++ a.proof outer ∧ (a.proof outer).all a.scoped = true := by
  simp only [recurse] at built
  split at built <;> cases built
  exact ⟨rfl,(Bool.and_eq_true_iff.mp (by assumption)).2⟩

private theorem absent {f : Nat → Option Message} {xs : List Nat} {i : Nat}
    (mem : i ∈ xs) (gap : f i = none) : xs.mapM f = none := by
  induction xs with
  | nil => contradiction
  | cons j js ih =>
    rw [List.mapM_cons]
    rcases List.mem_cons.mp mem with rfl | m
    · simp [gap]
    · simp [ih m]

private theorem waiting {a : Concealed I p v n} {state : History × View}
    {g : Protocol I} (audit : Auditor) (supply : Supply I)
    (scope : g.all a.scoped = true) (missing : (prefixView a state).2 = none)
    (empty : ∀ i ≥ n + a.rounds.length, state.1[i]?.join = none) :
    (run v g audit supply state).2 = state.2 := by
  induction g generalizing state with
  | nil => rfl
  | cons r rs ih =>
    obtain ⟨head,tail⟩ := Bool.and_eq_true_iff.mp (List.all_cons ▸ scope)
    have wait := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp head).1).2
    have skip : r.dependencies.mapM (fun i => state.1[i]?.join) = none := by
      rcases Bool.or_eq_true_iff.mp wait with h | h
      · obtain ⟨ys,eq⟩ := List.isPrefixOf_iff_prefix.mp h
        change a.statement.mapM (fun i => state.1[i]?.join) = none at missing
        simp [←eq,List.mapM_append,missing]
      · obtain ⟨i,mem,ge⟩ := List.any_eq_true.mp h
        exact absent mem (empty i (of_decide_eq_true ge))
    let t := (Protocol.step (observe v audit supply) state.1 r).run state.2
    change (run v rs audit supply t).2 = _
    have eq : t = (state.1.push none,state.2) := by
      simp only [t,Protocol.step,Round.dispatch,skip]
      rfl
    have same : (fun (i : Nat) => t.1[i]?.join) = (fun (i : Nat) => state.1[i]?.join) := by
      funext i
      rw [eq]
      simp only [Array.getElem?_push]
      split <;> simp_all
    rw [ih tail (by simpa only [prefixView,same] using missing)
      (by intro i ge; exact (congrFun same i).trans (empty i ge)),eq]

/-- If any statement message is absent, the outer proof contributes
    no observation, even for an adaptive verifier. -/
theorem silent {a : Concealed I p v n} {outer : Outer I} {g : Protocol I}
    (built : recurse a outer = .ok g) (audit : Auditor) (supply : Supply I)
    {state : History × View} (size : state.1.size = n + a.rounds.length)
    (missing : (prefixView a state).2 = none) :
    (run v (a.proof outer) audit supply state).2 = state.2 :=
  waiting audit supply (compiled built).2 missing fun i ge => by
    simp [Array.getElem?_eq_none (show state.1.size ≤ i by omega)]

def resume {T : Type} (simulate : View → List Message → T → View) (h : PrefixView) (t : T) :=
  match h.2 with
  | none => h.1
  | some s => simulate h.1 s t

/-- First replace the outer proof by its simulation on the real prefix.
    Then replace the prefix by its public simulation. An incomplete
    statement stops here. A complete but invalid statement needs a
    separate bound. The same simulator works for every supported secret. -/
theorem private_recurse {A U X R T : Type} {a : Concealed I p v n} {outer : Outer I} {g : Protocol I}
    (built : recurse a outer = .ok g) (auditor : A → U → Auditor) (supported : U → X → Prop)
    (inputs : U → Fin n → Message) (rs : List R) (ts : List T)
    (first : U → X → R → Supply I) (last : U → X → R → T → Supply I)
    (tests : (View → Bool) → Prop) (early : (PrefixView → Bool) → Prop)
    (efficient : (U → List View) → Prop) (δ ε : Nat)
    (fake : A → U → List PrefixView) (simulate : A → U → View → List Message → T → View)
    (small : ∀ audit, efficient fun u => (fake audit u).flatMap fun h => ts.map (resume (simulate audit u) h))
    (closed : ∀ audit u test, tests test → ∀ t ∈ ts, early (fun h => test (resume (simulate audit u) h t))) :
    let before := fun audit u x r => run v a.rounds (auditor audit u) (first u x r) (start (inputs u))
    let proof := fun audit u x r =>
      Close tests ε
        (ts.map fun t => (run v (a.proof outer) (auditor audit u) (last u x r t) (before audit u x r)).2)
        (ts.map (resume (simulate audit u) (prefixView a (before audit u x r))))
    (∀ audit u x, supported u x →
      Close early δ (rs.map fun r => prefixView a (before audit u x r)) (fake audit u)) →
    (∀ audit u x, supported u x → ∀ r ∈ rs, ready a (before audit u x r) → proof audit u x r) →
    (∀ audit u x, supported u x → ∀ r ∈ rs,
      (prefixView a (before audit u x r)).2 ≠ none → ¬ready a (before audit u x r) →
        proof audit u x r) →
    Private (Dist := List)
      (fun audit u x => views v g a.rounds.length (auditor audit u) (inputs u) rs ts (first u x) (last u x))
      supported efficient (Close tests (rs.length * ε + ts.length * δ)) := by
  intro before proof hidden zk failure audit
  refine ⟨_,small audit,?_⟩
  intro u x ok
  have left : ∀ r ∈ rs, proof audit u x r := by
    intro r mem
    by_cases h : ready a (before audit u x r)
    · exact zk audit u x ok r mem h
    · by_cases missing : (prefixView a (before audit u x r)).2 = none
      · have length : (before audit u x r).1.size = n + a.rounds.length := by
          simp [before,size,start]
        have stopped (t : T) := silent built (auditor audit u) (last u x r t) length missing
        have quiet : resume (simulate audit u) (prefixView a (before audit u x r)) =
            (fun _ => (before audit u x r).2) := by funext; simp only [resume,missing]; rfl
        simp only [proof,stopped,quiet]
        exact ⟨rfl,fun _ _ => ⟨Nat.le_add_right _ _,Nat.le_add_right _ _⟩⟩
      · exact failure audit u x ok r mem missing h
  have right := Close.continueWith ts (resume (simulate audit u)) (hidden audit u x ok) (closed audit u)
  rw [List.flatMap_map] at right
  have size : (start (inputs u)).1.size = n := by simp [start]
  unfold views
  rw [(compiled built).1]
  simp only [←size,run_append]
  exact (Close.average left).trans right

end Rounds.Recursion

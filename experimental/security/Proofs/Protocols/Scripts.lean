module

public import security.Proofs.Protocols.Privacy
public import security.Proofs.Protocols.Execution
public import security.Properties.Recursion
public import security.Proofs.Protocols.Leakage

/-! The fixed-script test on Core's own observations. The auditor may
    consult every prior delivery. For one proposed log, however, every
    answer it must give on the way to that log is already determined. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Recursion
open Verity Verity.Security Verity.Security.Leakage
variable {I : Inputs} {v : Party} {n : Nat} {X Y S R T : Type}
    {a b : Auditor}

/-- Only reached turns of the other party advance its input tape. -/
def proverTurns (v : Party) (h : Log) : Nat :=
  h.countP fun
    | .turn _ p (some _) _ => p != v
    | _ => false

private def recordAudit (v : Party) (audit : Auditor) (supply : Supply I)
    (op : Local I n) (args : Option (List Message)) : StateM Log (Option Message) :=
  fun h => Execution.record
    ⟨v,fun _ => supply (proverTurns v h),fun _ => args.bind (audit ((Execution.view v h).reverse))⟩ op args h

/-- The same graph interpreter and log recorder as ordinary replay, with
    the auditor in the role of the party free to choose its replies. -/
def recordedRun (v : Party) (g : Protocol (Local I) X Y) (audit : Auditor) (supply : Supply I)
    (x : X → Option Message) : StateM Log (Y → Option Message) :=
  interactFlow g (fun op => op) (recordAudit v audit supply) Execution.select x

private def restrict (v : Party) (h : Log) := (proverTurns v h,(Execution.view v h).reverse)

private def Agrees (v : Party) (full : StateM Log X) (localRun : StateM (Nat × View) X) : Prop :=
  ∀ h, localRun (restrict v h) = ((full h).1,restrict v (full h).2)

/-- At every starting prefix, running the auditor incrementally agrees
    with restricting the resulting execution. The auditor's stack stores
    those events newest first, including skips and choices. -/
theorem run_eq_view (v : Party) (g : Protocol (Local I) X Y)
    (audit : Auditor) (supply : Supply I) (x : X → Option Message) (h : Log) :
    let (y,t) := recordedRun v g audit supply x h
    run v g audit supply (x,proverTurns v h,(Execution.view v h).reverse) =
      (y,proverTurns v t,(Execution.view v t).reverse) := by
  suffices ok : Agrees v (recordedRun v g audit supply x)
      (interactFlow g (fun op => op) (observe v audit supply) (observeChoice v) x) from ok h
  unfold recordedRun
  refine Execution.interactFlow_related (R := Agrees v) (fun _ _ => rfl) ?_ ?_ ?_ g x
  · intro A B w w' f f' first next t
    change f' (w' (restrict v t)).1 (w' (restrict v t)).2 = _
    rw [first t]
    exact next _ _
  · intro k op args t
    cases args <;> by_cases same : op.party = v <;>
      simp [observe,recordAudit,Execution.record,Execution.answer,restrict,proverTurns,
        Execution.view,Delivery.atParty,same]
  · intro ps b t
    by_cases mem : v ∈ ps <;>
      simp [observeChoice,Execution.select,restrict,proverTurns,Execution.view,Delivery.atParty,mem]

private abbrev M := StateM (Nat × View)

-- A run extends a consistent log. Conversely, any auditor consistent
-- with the resulting log reproduces the same run on the same tape.
private def Replay (a b : Auditor) (f g : M X) : Prop :=
  ∀ s, (Consistent a s.2 → Consistent a (f s).2.2) ∧
    (Consistent b (f s).2.2 → Consistent b s.2 ∧ f s = g s)

private theorem silent {f : M X} (h : ∀ s, (f s).2 = s) : Replay a b f f := by
  intro s
  rw [h]
  exact ⟨id,fun ok => ⟨ok,rfl⟩⟩

private theorem bind {f g : M X} {u w : X → M Y}
    (first : Replay a b f g) (next : ∀ x, Replay a b (u x) (w x)) :
    Replay a b (f >>= u) (g >>= w) := by
  intro s
  have left := first s
  have right := next (f s).1 (f s).2
  refine ⟨right.1 ∘ left.1,fun ok => ?_⟩
  obtain ⟨prev,tail⟩ := right.2 ok
  obtain ⟨initial,eq⟩ := left.2 prev
  exact ⟨initial,tail.trans (congrArg (fun z => w z.1 z.2) eq)⟩

private theorem action (op : Local I n) (args : Option (List Message)) (supply : Supply I) :
    Replay a b (observe v a supply op args) (observe v b supply op args) := by
  rintro ⟨i,log⟩
  simp only [observe]
  split
  · cases args with
    | none => exact ⟨id,fun ok => ⟨ok,rfl⟩⟩
    | some xs =>
      simp only [Consistent]
      exact ⟨fun ok => ⟨trivial,ok⟩,fun ok => ⟨ok.2,by rw [ok.1]⟩⟩
  · exact ⟨id,fun ok => ⟨ok,rfl⟩⟩

private theorem flow (g : Protocol (Local I) X Y) (supply : Supply I)
    (env : X → Option Message) :
    Replay a b (interactFlow g (fun op => op) (observe v a supply) (observeChoice v) env)
      (interactFlow g (fun op => op) (observe v b supply) (observeChoice v) env) := by
  refine Execution.interactFlow_related (R := fun x y => Replay a b x y)
    (fun _ => silent fun _ => rfl) bind (fun op args => action op args supply) ?_ g env
  rintro ps bit ⟨i,log⟩
  cases mem : ps.contains v <;>
    simp only [observeChoice,Delivery.atParty,mem,Bool.false_eq_true,ite_true,ite_false] <;>
    exact ⟨id,fun ok => ⟨ok,trivial⟩⟩

private def answers (h : View) (j : Nat) : Option Message :=
  match h.reverse[j]? with
  | some (.action _ m) => m
  | _ => none

private theorem recorded (later h : View) : Consistent (script (answers (later ++ h))) h := by
  induction h generalizing later with
  | nil => trivial
  | cons event h ih =>
    have prev := ih (later ++ [event])
    rw [List.append_assoc,List.singleton_append] at prev
    cases event with
    | skip | choice => exact prev
    | action args m =>
      refine ⟨?_,prev⟩
      simp [script,answers,List.reverse_append]

private theorem replay (g : Protocol (Local I) (Fin n) Y)
    (supply : Supply I) (inputs : Fin n → Message) :
    Consistent a (run v g a supply (start inputs)).2.2 ∧
    (Consistent b (run v g a supply (start inputs)).2.2 →
      run v g a supply (start inputs) = run v g b supply (start inputs)) := by
  have h := flow (a := a) (b := b) (v := v) g supply (some ∘ inputs) (0,[])
  exact ⟨h.1 trivial,fun ok => (h.2 ok).2⟩

variable {V : Type}

/-- A fixed script suffices for one fiber of any observation retaining the
    log. Replay on identical prover inputs preserves even the private wires.
    This applies to both the full view and the prefix with its statement. -/
theorem script_fiber (v : Party) (g : Protocol (Local I) (Fin n) Y)
    (inputs : Fin n → Message) (see : State Y → V) (log : V → View)
    (reads : ∀ s, log (see s) = s.2.2) (audit : Auditor) (z : V) :
    ∃ cs, ∀ supply, see (run v g audit supply (start inputs)) = z ↔
      see (run v g (script cs) supply (start inputs)) = z ∧ Consistent audit (log z) := by
  refine ⟨answers (log z),fun supply => ?_⟩
  have h : Consistent (script (answers (log z))) (log z) := recorded [] _
  have ab := replay (v := v) (a := audit) (b := script (answers (log z))) g supply inputs
  have ba := replay (v := v) (a := script (answers (log z))) (b := audit) g supply inputs
  constructor
  · intro hz
    have ok := (show log z = _ from (congrArg log hz.symm).trans (reads _))
    exact ⟨(congrArg see (ab.2 (ok ▸ h)).symm).trans hz,ok.symm ▸ ab.1⟩
  · rintro ⟨hz,ok⟩
    rw [← hz,reads] at ok
    exact (congrArg see (ba.2 ok).symm).trans hz

/-- The experiment can include extra fields such as the statement, if
    these are determined by the final state and retain the auditor log. -/
theorem scripts_iff (v : Party) (g : Protocol (Local I) (Fin n) Y)
    (inputs : Fin n → Message) (see : State Y → V) (log : V → View)
    (reads : ∀ s, log (see s) = s.2.2) (rs : List R) (supply : X → R → Supply I)
    (supported : X → Prop) :
    let law := fun audit x => rs.map fun r => see (run v g audit (supply x r) (start inputs))
    (∀ audit, Invariant supported (law audit)) ↔
      ∀ cs, Invariant supported (law (script cs)) := by
  classical
  intro law
  refine ⟨fun all cs => all (script cs),?_⟩
  intro scripts audit x hx y hy
  apply List.perm_iff_count.mpr
  intro z
  obtain ⟨cs,fiber⟩ := script_fiber v g inputs see log reads audit z
  have count (u : X) : (law audit u).count z =
      if Consistent audit (log z) then (law (script cs) u).count z else 0 := by
    split
    · rename_i ok
      simp only [law,List.count_eq_countP,List.countP_map]
      apply List.countP_congr
      intro r _
      simp only [Function.comp_apply,beq_iff_eq,fiber,ok,and_true]
    · rename_i bad
      apply List.count_eq_zero_of_not_mem
      simp only [law,List.mem_map,fiber,bad,and_false,exists_false,not_false_eq_true]
  rw [count,count,(scripts cs x hx y hy).count_eq z]

private theorem product (v : Party) (g : Protocol (Local I) (Fin n) Unit) (audit : Auditor)
    (inputs : Fin n → Message) (rs : List R) (ts : List T) (supply : R → T → Supply I) :
    views v g audit inputs rs ts supply =
      (rs.flatMap fun r => ts.map fun t => (r,t)).map fun rt =>
        (run v g audit (supply rt.1 rt.2) (start inputs)).2.2 := by
  simp [views,List.map_flatMap,Function.comp_def]

/-- Exact privacy on the actual graph, including both phases, for arbitrary
    adaptive auditors. The script test involves only nonadaptive runs.
    Sampling the common law must still be efficient for each auditor. -/
theorem private_views_iff (v : Party) (g : Protocol (Local I) (Fin n) Unit) (inputs : Fin n → Message)
    (rs : List R) (ts : List T) (supply : X → R → T → Supply I)
    (supported : X → Prop) (efficient : List View → Prop)
    (reference : X) (ok : supported reference) :
    let real := fun audit x => views v g audit inputs rs ts (supply x)
    Private (Dist := List) real supported efficient (Close (fun _ => True) 0) ↔
      (∀ cs, Invariant supported (real (script cs))) ∧ Sampleable real efficient reference := by
  intro real
  have eq : (∀ audit, Invariant supported (real audit)) ↔
      ∀ cs, Invariant supported (real (script cs)) := by
    simp only [real,product]
    exact scripts_iff v g inputs (fun s => s.2.2) id (fun _ => rfl) _
      (fun x (rt : R × T) => supply x rt.1 rt.2) supported
  rw [← eq]
  exact private_iff_common reference ok

/-- Read back any statistic. No simulation of the continuation is needed
    for this direction, only a nonempty independent continuation tape. -/
theorem reflect_invariant {B : Type} (supported : X → Prop) (rs : List R) (ts : List T)
    (nonempty : ts ≠ []) (before : X → R → B) (after : X → R → T → V) (read : V → B)
    (visible : ∀ x, supported x → ∀ r ∈ rs, ∀ t ∈ ts, read (after x r t) = before x r) :
    Invariant supported (fun x => rs.flatMap fun r => ts.map (after x r)) →
      Invariant supported (fun x => rs.map (before x)) := by
  classical
  intro inv x hx y hy
  apply List.perm_iff_count.mpr
  intro z
  let test := fun b => b == z
  have count (u : X) (hu : supported u) :
      (rs.flatMap fun r => ts.map (after u r)).countP (test ∘ read) =
        ts.length * (rs.map (before u)).count z := by
    clear inv
    specialize visible u hu
    induction rs with
    | nil => simp
    | cons r rs ih =>
      have h : (ts.map (after u r)).map read = List.replicate ts.length (before u r) := by
        rw [List.map_map,← List.map_const' (l := ts)]
        exact List.map_congr_left fun t ht => visible r (by simp) t ht
      rw [List.flatMap_cons,List.countP_append,← List.countP_map,h,List.countP_replicate]
      simp only [List.map_cons,List.count_cons,Nat.mul_add, test]
      rw [List.forall_mem_cons] at visible
      rw [ih visible.2]
      split <;> simp_all [Nat.add_comm]
  apply Nat.eq_of_mul_eq_mul_left (List.length_pos_iff.mpr nonempty)
  rw [← count x hx,← count y hy]
  exact (inv x hx y hy).countP_eq _

/-- A common conditional law preserves equality even if it erases the
    entire boundary. No decoder or nonempty tape is needed. -/
theorem extend_invariant {B : Type} (supported : X → Prop) (rs : List R) (ts : List T)
    (before : X → R → B) (after : X → R → T → V) (resume : B → List V)
    (finish : ∀ x, supported x → ∀ r ∈ rs, (ts.map (after x r)).Perm (resume (before x r))) :
    Invariant supported (fun x => rs.map (before x)) →
      Invariant supported (fun x => rs.flatMap fun r => ts.map (after x r)) := by
  have eq (u : X) (hu : supported u) :
      (rs.flatMap fun r => ts.map (after u r)).Perm ((rs.map (before u)).flatMap resume) := by
    rw [List.flatMap_map]
    specialize finish u hu
    induction rs with
    | nil => exact .nil
    | cons r rs ih =>
      rw [List.forall_mem_cons] at finish
      exact finish.1.append (ih finish.2)
  intro inv x hx y hy
  exact (eq x hx).trans (((inv x hx y hy).flatMap_right resume).trans (eq y hy).symm)

-- A continuation which depends in law only on the boundary and from
-- which the boundary can be read preserves *and reflects* equality.
theorem continuation_iff {B : Type} (supported : X → Prop) (rs : List R) (ts : List T)
    (nonempty : ts ≠ []) (before : X → R → B) (after : X → R → T → V)
    (resume : B → List V) (read : V → B)
    (finish : ∀ x, supported x → ∀ r ∈ rs, (ts.map (after x r)).Perm (resume (before x r)))
    (visible : ∀ x, supported x → ∀ r ∈ rs, ∀ t ∈ ts, read (after x r t) = before x r) :
    Invariant supported (fun x => rs.flatMap fun r => ts.map (after x r)) ↔
      Invariant supported (fun x => rs.map (before x)) :=
  ⟨reflect_invariant supported rs ts nonempty before after read visible,
   extend_invariant supported rs ts before after resume finish⟩

/-- Simulate from a rich boundary, but read back only a statistic whose
    equality in law suffices for equality of that boundary. Use the identity
    statistic when the whole boundary is visible. -/
theorem private_prefix_iff {B : Type} {p : Party} {a : Protocol.Concealed I p v n}
    {outer : Protocol.Outer I} {g : Protocol (Local I) (Fin n) Unit} (built : a.recurse outer = .ok g)
    (inputs : Fin n → Message) (rs : List R) (ts : List T) (nonempty : ts ≠ [])
    (first : X → R → Supply I) (joint : X → R → T → Supply I)
    (supported : X → Prop) (efficient : List View → Prop)
    (reference : X) (ok : supported reference)
    (see : Prefix a → V) (resume : (Nat → Option Message) → V → List View)
    (summary : V → B) (read : (Nat → Option Message) → View → B) :
    let real := fun audit x => views v g audit inputs rs ts (joint x)
    let pre := fun cs x r => run v a.body (script cs) (first x r) (start inputs)
    let post := fun cs x r t => (run v (outer a.publicSize a.privateSize a.check)
      (script cs) (joint x r t) (pre cs x r)).2.2
    (∀ cs x, supported x → ∀ r ∈ rs, ∀ t ∈ ts,
      run v a.body (script cs) (joint x r t) (start inputs) = pre cs x r) →
    (∀ cs x, supported x → ∀ r ∈ rs,
      (ts.map (post cs x r)).Perm (resume cs (see (pre cs x r)))) →
    (∀ cs x, supported x → ∀ r ∈ rs, ∀ t ∈ ts,
      read cs (post cs x r t) = summary (see (pre cs x r))) →
    (∀ cs, Invariant supported (fun x => rs.map fun r => summary (see (pre cs x r))) →
      Invariant supported (fun x => rs.map fun r => see (pre cs x r))) →
    (Private (Dist := List) real supported efficient (Close (fun _ => True) 0) ↔
      (∀ cs, Invariant supported (fun x => rs.map fun r => see (pre cs x r))) ∧
        Sampleable real efficient reference) := by
  intro real pre post stable finish visible sufficient
  refine (private_views_iff v g inputs rs ts joint supported efficient reference ok).trans ?_
  apply and_congr_left
  intro _
  apply forall_congr'
  intro cs
  refine Iff.trans (b := Invariant supported (fun x => rs.flatMap fun r => ts.map (post cs x r))) ?_
    ⟨fun inv => sufficient cs (reflect_invariant supported rs ts nonempty
      (fun x r => summary (see (pre cs x r))) (post cs) (read cs) (visible cs) inv),
      extend_invariant supported rs ts (fun x r => see (pre cs x r)) (post cs) (resume cs) (finish cs)⟩
  have pipe : g = (outer a.publicSize a.privateSize a.check).comp a.body := by
    simp only [Protocol.Concealed.recurse,Bind.bind,Except.bind,pure,Except.pure] at built
    repeat' first | contradiction | split at built
    all_goals cases built; rfl
  have eq (x : X) (hx : supported x) : real (script cs) x =
      rs.flatMap fun r => ts.map (post cs x r) := by
    simp only [real,views,pipe,List.flatMap_def]
    apply congrArg List.flatten
    apply List.map_congr_left
    intro r hr
    apply List.map_congr_left
    intro t ht
    rw [run_comp,stable cs x hx r hr t ht]
  unfold Invariant
  apply forall_congr'
  intro x
  apply forall_congr'
  intro hx
  apply forall_congr'
  intro y
  apply forall_congr'
  intro hy
  dsimp only
  rw [← eq x hx,← eq y hy]

end Rounds.Recursion

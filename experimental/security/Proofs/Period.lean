import security.Proofs.Routing
import security.Proofs.Complexity
import security.Properties.Period
import security.Proofs.Computation
import security.Proofs.Composition

set_option autoImplicit false
namespace Verity.Properties
open Rounds (Inputs Party)
open Security
variable {I : Inputs} {n : Nat} {Op : Nat → Type}
    (eval : ∀ {k}, Op k → Bits k → Bool)

/-- Reuse the history that supplied the checks. An arbitrary witness
    for a successful play could describe a different set of replies. -/
theorem replayed {a : Rounds.Protocol I} {p v : Party} {i j : Nat}
    (P : Program Op n) (t : RunInputs I n) {m : Rounds.History} {c : Computation Op}
    (which : decision a p v i = some j)
    (played : Program.play a p t.input t.reply = .ok m)
    (known : (observe eval a p v i P t).actual = some c) :
    ∃ h, Program.Realizes eval P t.initial t.fresh a p t.input m (j+1) h ∧
      c = ⟨h.2.circuit,h.2.circuit.evaluate eval h.2.inputs⟩ := by
  simp only [observe,which,played,Id.run] at known
  obtain ⟨h,path,rfl⟩ := Option.map_eq_some_iff.mp known
  exact ⟨h,⟨path,t.reply,played⟩,rfl⟩

/-- Each published bit has a designated source in the observed circuit.
    The rule for finding it only inspects earlier frame lengths. -/
theorem published {a : Rounds.Protocol I} {p v : Party} {i j : Nat}
    (P : Program Op n) (t : RunInputs I n) {m : Rounds.History} {c : Computation Op}
    (which : decision a p v i = some j)
    (played : Program.play a p t.input t.reply = .ok m)
    (known : (observe eval a p v i P t).actual = some c)
    {r width : Nat} {x : Bits width} (lt : r ≤ j)
    (owner : a[r]?.map Rounds.Round.party = some p)
    (msg : m[r]?.join = some (List.ofFn x)) :
    Materialized c.2 x (Program.replySource c.1
      (((Program.turns a p m).take r).flatMap Program.Turn.outgoing).length) := by
  obtain ⟨h,ok,rfl⟩ := replayed eval P t which played known
  obtain ⟨_,atRound,party⟩ := Option.map_eq_some_iff.mp owner
  exact ok.materialized (Nat.lt_succ_of_le lt) (transmitted t played atRound party msg)

/-- The circuit used in the security claim comes from the same run and
    the same prefix as the selected verifier decision. -/
theorem recorded (a : Rounds.Protocol I) (p v : Party) (i : Nat)
    (P : Program Op n) (t : RunInputs I n) (c : Computation Op)
    (known : (observe eval a p v i P t).actual = some c) :
    ∃ m j h, Program.Realizes eval P t.initial t.fresh a p t.input m (j+1) h ∧
      decision a p v i = some j ∧ bit (m[j]?.join) = (observe eval a p v i P t).verdict ∧
      c = ⟨h.2.circuit,h.2.circuit.evaluate eval h.2.inputs⟩ := by
  cases selected : decision a p v i with
  | none => simp [observe,selected] at known
  | some j =>
    cases ran : Program.play a p t.input t.reply with
    | error => simp [observe,selected,ran] at known
    | ok m =>
      obtain ⟨h,path,eq⟩ := replayed eval P t selected ran known
      exact ⟨m,j,h,path,rfl,by simp [observe,selected,ran],eq⟩

/-- Bound all positive verdicts on prohibited computations. A positive
    with no replay is charged once, separately from the component errors.
    Every component uses one explanation and the original list of runs. -/
theorem sound_at_period {Seed J D : Type}
    (runs : List Seed) (run : Seed → Observation Op)
    (explain : Seed → D) (checks : List J)
    (claim : J → Computation Op → D → Prop) (error : J → Nat)
    (feasible prohibited : Computation Op → Prop) (missing : Nat)
    (fits : ∀ r, consistent feasible (run r).actual)
    (unmatched : hits runs (fun r => (run r).verdict = some true ∧
      (run r).actual = none) ≤ missing)
    (miss : ∀ j ∈ checks, hits runs (fun r => (run r).verdict = some true ∧
      ¬ consistent (fun c => claim j c (explain r)) (run r).actual) ≤ error j)
    (exclude : ∀ c, feasible c → enforced (fun x d => ∀ j ∈ checks, claim j x d) c →
      ¬prohibited c) :
    Sound (fun r => (run r).verdict = some true) (fun r => (run r).actual)
      (consistent prohibited) (fun e => hits runs e ≤ missing + (checks.map error).sum) := by
  have bound := composition runs (fun r => (run r).verdict = some true)
    (fun r => (run r).actual) explain checks
    (fun j h d => consistent (fun c => claim j c d) h) error
    (consistent feasible) (witnessed prohibited) fits miss (by
      rintro o ok ⟨d,all⟩ ⟨c,h,bad⟩
      exact exclude c (ok c h) ⟨d,fun j mem => all j mem c h⟩ bad)
  refine Nat.le_trans (hits.split runs ?_) (Nat.add_le_add unmatched bound)
  intro r yes
  cases eq : (run r).actual with
  | none => exact .inl ⟨yes.1,rfl⟩
  | some c => exact .inr ⟨yes.1,c,eq,yes.2 c eq⟩

/-- End to end for a constructed period. Use child indices in the
    supplied list. Bound each error at its own output, even if
    another check aborts. The common explanation, the error bounds and
    exclusion on feasible circuits are obligations of the construction. -/
theorem period_sound {Seed D : Type} (p v : Party)
    (declaration : Rounds.Protocol I) (policy : Rounds.Message → Bool)
    (proof : Rounds.Protocol I) (accounting : List (Rounds.Protocol I))
    {g a : Rounds.Protocol I}
    (children : Rounds.checks v declaration policy proof accounting = .ok g)
    (built : Rounds.period v declaration policy proof accounting = .ok a)
    (P : Program Op n) (runs : List Seed) (inputs : Seed → RunInputs I n)
    (explain : Seed → D) (claim : Nat → Computation Op → D → Prop)
    (error : Nat → Nat) (feasible prohibited : Computation Op → Prop) (missing : Nat) :
    let run := fun r => observe eval a p v 0 P (inputs r)
    let parts := Rounds.components v policy proof accounting
    let ids := List.range parts.length
    let child := fun i r => ∃ m g, Program.play a p (inputs r).input (inputs r).reply = .ok m ∧
        parts[i]? = some g ∧ ∀ j ∈ g.outputs,
          m[Rounds.route declaration parts i (1+j)]?.join = some [true]
    (∀ r, consistent feasible (run r).actual) →
    hits runs (fun r => (run r).verdict = some true ∧ (run r).actual = none) ≤ missing →
    (∀ i ∈ ids, hits runs (fun r => child i r ∧
      ¬consistent (fun c => claim i c (explain r)) (run r).actual) ≤ error i) →
    (∀ c, feasible c → enforced (fun x d => ∀ i ∈ ids, claim i x d) c → ¬prohibited c) →
    Sound (fun r => (run r).verdict = some true) (fun r => (run r).actual)
      (consistent prohibited) (fun e => hits runs e ≤ missing + (ids.map error).sum) := by
  intro run parts ids child fits unmatched fail exclude
  unfold Rounds.period at built
  rw [children] at built
  have and_ok : g.conjunction v = .ok a := built
  apply sound_at_period runs run explain ids claim error feasible prohibited missing
    fits unmatched _ exclude
  intro i hi
  refine Nat.le_trans (hits.mono runs ?_) (fail i hi)
  intro r bad
  obtain ⟨m,ran,agree⟩ := children_true children and_ok eval P (inputs r) bad.1
  have lt : i < parts.length := List.mem_range.mp hi
  exact ⟨⟨m,parts[i],ran,List.getElem?_eq_getElem lt,agree (List.getElem?_eq_getElem lt)⟩,bad.2⟩

/-- Fix one prover and one schedule. W indexes the comparison family.
    Runs carry the verifier weights and may repeat indices. Even a
    single successful explanation must supply one decoder on all of E.
    This cross-input step is an explicit obligation of the construction. -/
theorem family_bound {W J D B : Type} {width : Nat}
    (a : Rounds.Protocol I) (p v : Party) (i : Nat)
    (P : Program Op n) (inputs : W → RunInputs I n) (runs : List W)
    (E : W → Prop) (X : W → B → Bool)
    (target : (W → Option (Computation Op)) → W → Bits width)
    (work bits : Nat) (prohibited : (W → Option (Computation Op)) → Prop)
    (feasible : Computation Op → Prop)
    (explain : W → D) (checks : List J)
    (claim : J → Computation Op → D → Prop) (error : J → Nat) (missing : Nat) :
    let run := fun w => observe eval a p v i P (inputs w)
    let family := fun w => (run w).actual
    (∀ w, consistent feasible (family w)) →
    hits runs (fun w => (run w).verdict = some true ∧ family w = none) ≤ missing →
    (∀ j ∈ checks, hits runs (fun w => (run w).verdict = some true ∧
      ¬ consistent (fun c => claim j c (explain w)) (family w)) ≤ error j) →
    (∀ w c, (run w).verdict = some true → family w = some c → feasible c →
      (∀ j ∈ checks, claim j c (explain w)) →
      X ⟶[eval, E, work, bits] target family) →
    (prohibited family → (X ↛[eval, E, work, bits] target family)) →
    hits runs (fun w => (run w).verdict = some true ∧ prohibited family)
      ≤ missing + (checks.map error).sum := by
  intro run family fits unmatched miss recover hard
  have failures := joint runs (fun w => (run w).verdict = some true) checks
    (fun j w => consistent (fun c => claim j c (explain w)) (family w)) error miss
  refine Nat.le_trans (hits.split runs ?_) (Nat.add_le_add unmatched failures)
  intro w bad
  cases eq : family w with
  | none => exact .inl ⟨bad.1,rfl⟩
  | some c =>
    refine .inr ⟨bad.1,fun all => ?_⟩
    have cheap := recover w c bad.1 eq (fits w c eq) (fun j mem => all j mem c rfl)
    exact hard bad.2 cheap

/-- Instantiate all three goals on the same schedule. Component bounds,
    exclusion, honest execution and privacy are explicit premises. -/
theorem secure_at_period {Workload Input Seed Auditor Info View J D : Type}
    {Dist : Type → Type} [Bind Dist]
    (a : Rounds.Protocol I) (p v : Party) (i : Nat)
    (runs : List Seed) (inputs : Program Op n → Input → Seed → RunInputs I n)
    (feasible : Computation Op → Prop) (permitted : Workload → Computation Op → Prop)
    (prohibited : Computation Op → Prop) (valid : Workload → Input → Prop)
    (implements : Workload → Program Op n → Prop)
    (real : (Workload → Program Op n) → Auditor → ((w : Workload) × {x // valid w x}) → Dist View)
    (disclose : (Workload → Program Op n) → Auditor → ((w : Workload) × {x // valid w x}) → Dist Info)
    (efficient : (Info → Dist View) → Prop) (close : Dist View → Dist View → Prop)
    (explain : Program Op n → Input → Seed → D) (checks : List J)
    (claim : J → Computation Op → D → Prop) (error : J → Nat) (missing η : Nat)
    (disjoint : ∀ w c, permitted w c → ¬prohibited c)
    (exclude : ∀ c, feasible c → enforced (fun x d => ∀ j ∈ checks, claim j x d) c →
      ¬prohibited c)
    (honest : Workload → Program Op n) (implementation : ∀ w, implements w (honest w))
    (privacy : Private (real honest) (disclose honest) efficient close) :
    let run := fun P x r => observe eval a p v i P (inputs P x r)
    let fits := fun P x => ∀ r, consistent feasible (run P x r).actual
    (∀ P x, fits P x → hits runs (fun r => (run P x r).verdict = some true ∧
      (run P x r).actual = none) ≤ missing) →
    (∀ P x, fits P x → ∀ j ∈ checks, hits runs (fun r => (run P x r).verdict = some true ∧
      ¬ consistent (fun c => claim j c (explain P x r)) (run P x r).actual) ≤ error j) →
    (∀ w x, valid w x → fits (honest w) x ∧ hits runs (fun r =>
      ¬ ((run (honest w) x r).verdict = some true ∧
        witnessed (permitted w) (run (honest w) x r).actual)) ≤ η) →
    AtPeriod eval a p v i runs inputs feasible permitted prohibited valid implements
      (missing + (checks.map error).sum) η real disclose efficient close := by
  intro run fits unmatched miss useful
  refine ⟨?_,?_,honest,fun w => ⟨implementation w,useful w⟩,privacy⟩
  · rintro w o ⟨c,h,allowed⟩ bad
    exact disjoint w c allowed (bad c h)
  · intro P x ok
    exact sound_at_period runs (run P x) (explain P x) checks claim error
      feasible prohibited missing ok (unmatched P x ok) (miss P x ok) exclude

end Verity.Properties

import security.Proofs.Complexity
import security.Properties.Period
import security.Proofs.Computation
import security.Proofs.Composition

set_option autoImplicit false
namespace Verity.Properties
open Exchange (Inputs Party verifier Script)
open Security
variable {I : Inputs} {n : Nat} {Op : Nat → Type}
    (eval : ∀ {k}, Op k → Bits k → Bool)

/-- The circuit used in the security claim comes from the same run and
    the same prefix as the selected verifier decision. -/
theorem recorded (a : Exchange.Protocol I verifier) (names : List Party) (i : Nat)
    (P : Program Op n) (t : Trial I n) (c : Computation Op)
    (known : (observe eval a names i P t).actual = some c) :
    ∃ r cut h, Program.Realizes eval P t.initial t.fresh a names t.input t.coins r cut h ∧
      (r.localState verifier).decisions[i]? = some (cut,(observe eval a names i P t).verdict) ∧
      c = ⟨h.2.circuit,h.2.circuit.evaluate eval h.2.inputs⟩ := by
  unfold observe at *
  split at known <;> try contradiction
  rename_i valid
  split at known <;> try contradiction
  rename_i r ran
  split at known <;> try contradiction
  rename_i cut b decision
  obtain ⟨h,path,rfl⟩ := Option.map_eq_some_iff.mp known
  exact ⟨r,cut,h,⟨path,valid,t.reply,ran⟩,by simp [decision],rfl⟩

/-- Bound all positive verdicts on prohibited computations. A positive
    with no replay is charged once, separately from the component errors.
    Every component uses one explanation and the original trial list. -/
theorem sound_at_period {Seed J D : Type}
    (trials : List Seed) (run : Seed → Observation Op)
    (explain : Seed → D) (checks : List J)
    (claim : J → Computation Op → D → Prop) (error : J → Nat)
    (feasible prohibited : Computation Op → Prop) (missing : Nat)
    (fits : ∀ r, consistent feasible (run r).actual)
    (unmatched : hits trials (fun r => (run r).verdict = some true ∧
      (run r).actual = none) ≤ missing)
    (miss : ∀ j ∈ checks, hits trials (fun r => (run r).verdict = some true ∧
      ¬ consistent (fun c => claim j c (explain r)) (run r).actual) ≤ error j)
    (exclude : ∀ c, feasible c → enforced (fun x d => ∀ j ∈ checks, claim j x d) c →
      ¬prohibited c) :
    Sound (fun r => (run r).verdict = some true) (fun r => (run r).actual)
      (consistent prohibited) (fun e => hits trials e ≤ missing + (checks.map error).sum) := by
  have bound := composition trials (fun r => (run r).verdict = some true)
    (fun r => (run r).actual) explain checks
    (fun j h d => consistent (fun c => claim j c d) h) error
    (consistent feasible) (witnessed prohibited) fits miss (by
      rintro o ok ⟨d,all⟩ ⟨c,h,bad⟩
      exact exclude c (ok c h) ⟨d,fun j mem => all j mem c h⟩ bad)
  refine Nat.le_trans (hits.split trials ?_) (Nat.add_le_add unmatched bound)
  intro r yes
  cases eq : (run r).actual with
  | none => exact .inl ⟨yes.1,rfl⟩
  | some c => exact .inr ⟨yes.1,c,eq,yes.2 c eq⟩

/-- Fix one prover and one script. W indexes the comparison family.
    Trials carry the verifier weights and may repeat indices. Even a
    single successful explanation must supply one decoder on all of E.
    This cross-input step is an explicit obligation of the construction. -/
theorem family_bound {W J D B : Type} {width : Nat}
    (body : Script I Unit) (names : List Party) (i : Nat)
    (P : Program Op n) (trial : W → Trial I n) (trials : List W)
    (E : W → Prop) (X : W → B → Bool)
    (target : (W → Option (Computation Op)) → W → Bits width)
    (work bits : Nat) (prohibited : (W → Option (Computation Op)) → Prop)
    (feasible : Computation Op → Prop)
    (explain : W → D) (checks : List J)
    (claim : J → Computation Op → D → Prop) (error : J → Nat) (missing : Nat) :
    let run := fun w => observe eval (Exchange.build body) names i P (trial w)
    let family := fun w => (run w).actual
    (∀ w, consistent feasible (family w)) →
    hits trials (fun w => (run w).verdict = some true ∧ family w = none) ≤ missing →
    (∀ j ∈ checks, hits trials (fun w => (run w).verdict = some true ∧
      ¬ consistent (fun c => claim j c (explain w)) (family w)) ≤ error j) →
    (∀ w c, (run w).verdict = some true → family w = some c → feasible c →
      (∀ j ∈ checks, claim j c (explain w)) →
      X ⟶[eval, E, work, bits] target family) →
    (prohibited family → bits < Complexity.K eval E X (target family) work) →
    hits trials (fun w => (run w).verdict = some true ∧ prohibited family)
      ≤ missing + (checks.map error).sum := by
  intro run family fits unmatched miss recover hard
  have failures := joint trials (fun w => (run w).verdict = some true) checks
    (fun j w => consistent (fun c => claim j c (explain w)) (family w)) error miss
  refine Nat.le_trans (hits.split trials ?_) (Nat.add_le_add unmatched failures)
  intro w bad
  cases eq : family w with
  | none => exact .inl ⟨bad.1,rfl⟩
  | some c =>
    refine .inr ⟨bad.1,fun all => ?_⟩
    have cheap := recover w c bad.1 eq (fits w c eq) (fun j mem => all j mem c rfl)
    exact Nat.not_lt_of_ge ((Complexity.K_le eval E).mpr cheap) (hard bad.2)

/-- Instantiate all three goals on one script. Component bounds,
    exclusion, honest execution and privacy are explicit premises. -/
theorem secure_at_period {Workload Input Seed Auditor Info View J D : Type}
    {Dist : Type → Type} [Bind Dist]
    (body : Script I Unit) (names : List Party) (i : Nat)
    (trials : List Seed) (trial : Program Op n → Input → Seed → Trial I n)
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
    let run := fun P x r => observe eval (Exchange.build body) names i P (trial P x r)
    let fits := fun P x => ∀ r, consistent feasible (run P x r).actual
    (∀ P x, fits P x → hits trials (fun r => (run P x r).verdict = some true ∧
      (run P x r).actual = none) ≤ missing) →
    (∀ P x, fits P x → ∀ j ∈ checks, hits trials (fun r => (run P x r).verdict = some true ∧
      ¬ consistent (fun c => claim j c (explain P x r)) (run P x r).actual) ≤ error j) →
    (∀ w x, valid w x → fits (honest w) x ∧ hits trials (fun r =>
      ¬ ((run (honest w) x r).verdict = some true ∧
        witnessed (permitted w) (run (honest w) x r).actual)) ≤ η) →
    AtPeriod eval body names i trials trial feasible permitted prohibited valid implements
      (missing + (checks.map error).sum) η real disclose efficient close := by
  intro run fits unmatched miss useful
  refine ⟨?_,?_,honest,fun w => ⟨implementation w,useful w⟩,privacy⟩
  · rintro w o ⟨c,h,allowed⟩ bad
    exact disjoint w c allowed (bad c h)
  · intro P x ok
    exact sound_at_period trials (run P x) (explain P x) checks claim error
      feasible prohibited missing ok (unmatched P x ok) (miss P x ok) exclude

end Verity.Properties

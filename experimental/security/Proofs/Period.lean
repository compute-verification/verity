import security.Proofs.Protocols.Composition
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

/-- The declaration d comes from the same history as every child verdict.
    Each child pays for its own positive verdict with a false claim, even
    when a sibling aborts. Policy must suffice for every d it permits. -/
theorem period_sound {Seed : Type} (p v : Party)
    (declaration : Rounds.Graph I 0) (policy : Rounds.Message → Bool)
    (proof : Rounds.Graph I 1) (accounting : List (Rounds.Graph I 1))
    {a : Rounds.Protocol I}
    (built : (Rounds.period v declaration policy proof accounting).bind Rounds.lower = .ok a)
    (P : Program Op n) (runs : List Seed) (inputs : Seed → RunInputs I n)
    (claim : Nat → Computation Op → Rounds.Message → Prop)
    (error : Nat → Nat) (feasible target : Computation Op → Prop) (missing : Nat) :
    let run := fun r => observe eval a p v 0 P (inputs r)
    let parts := Rounds.policyCheck v policy :: proof :: accounting
    let ids := (List.range (proof :: accounting).length).map Nat.succ
    let one := fun (l : Rounds.Layout a v declaration parts) i r c d => ∃ m,
      Program.play a p (inputs r).input (inputs r).reply = .ok m ∧
      (run r).actual = some c ∧ m[l.d]?.join = some d ∧
      ∃ child, l.projections[i]? = some child ∧ m[child.result]?.join = some [true]
    (∀ r, consistent feasible (run r).actual) →
    hits runs (fun r => (run r).verdict = some true ∧ (run r).actual = none) ≤ missing →
    (∀ l, ∀ i ∈ ids, hits runs (fun r => ∃ c d, one l i r c d ∧ ¬claim i c d) ≤ error i) →
    (∀ d, policy d = true → SufficientFor feasible target
      (fun c msg => ∀ i ∈ ids, claim i c msg) d) →
    Sound (fun r => (run r).verdict = some true) (fun r => (run r).actual)
      (fun o => ¬witnessed target o)
      (fun event => hits runs event ≤ missing + (ids.map error).sum) := by
  intro run parts ids one fits unmatched fail sufficient
  obtain ⟨l⟩ := Rounds.period_layout built
  have bound := composition runs ids (one l) claim error (fun d => policy d = true)
    feasible target sufficient (fail l)
  refine Nat.le_trans (hits.split runs ?_) (Nat.add_le_add unmatched bound)
  intro r bad
  cases actual : (run r).actual with
  | none => exact .inl ⟨bad.1,rfl⟩
  | some c =>
    apply Or.inr
    obtain ⟨m,d,ran,read,ok,agree⟩ := l.accepted eval P (inputs r) bad.1
    refine ⟨c,d,fits r c actual,ok,?_,fun meets => bad.2 ⟨c,actual,meets⟩⟩
    intro i mem
    have lt : i < l.projections.length := by
      obtain ⟨j,hj,rfl⟩ := List.mem_map.mp mem
      rw [l.projected.length,List.length_cons]
      exact Nat.succ_lt_succ (List.mem_range.mp hj)
    exact ⟨m,ran,actual,read,_,List.getElem?_eq_getElem lt,agree _ (List.getElem_mem lt)⟩

/-- Fix one prover and one schedule. W indexes the comparison family.
    Runs carry the verifier weights and may repeat indices. Even a
    single positive verdict must supply one decoder on all of E.
    This cross-input step is an explicit obligation of the construction. -/
theorem family_bound {W B : Type} {width : Nat}
    (a : Rounds.Protocol I) (p v : Party) (i : Nat)
    (P : Program Op n) (inputs : W → RunInputs I n) (runs : List W)
    (E : W → Prop) (X : W → B → Bool)
    (target : (W → Option (Computation Op)) → W → Bits width)
    (work bits : Nat) (prohibited : (W → Option (Computation Op)) → Prop)
    (guarantee : Computation Op → Prop) (δ : Nat) :
    let run := fun w => observe eval a p v i P (inputs w)
    let family := fun w => (run w).actual
    Sound (fun w => (run w).verdict = some true) family
      (fun o => ¬witnessed guarantee o) (fun event => hits runs event ≤ δ) →
    (∀ w c, (run w).verdict = some true → family w = some c → guarantee c →
      X ⟶[eval, E, work, bits] target family) →
    (prohibited family → (X ↛[eval, E, work, bits] target family)) →
    hits runs (fun w => (run w).verdict = some true ∧ prohibited family) ≤ δ := by
  intro run family bound recover hard
  refine Nat.le_trans (hits.mono runs ?_) bound
  intro w bad
  exact ⟨bad.1,fun ⟨c,matchRun,ok⟩ => hard bad.2 (recover w c bad.1 matchRun ok)⟩

/-- Supply period_sound for each feasible prover and input. Usefulness
    and privacy must hold for the same honest implementation. -/
theorem secure_at_period {Workload Public Input Seed Auditor View : Type} {Dist : Type → Type}
    (a : Rounds.Protocol I) (p v : Party) (i : Nat)
    (runs : List Seed) (inputs : Program Op n → Public × Input → Seed → RunInputs I n)
    (feasible : Computation Op → Prop) (permitted : Workload → Computation Op → Prop)
    (target prohibited : Computation Op → Prop) (efficientTest : (Computation Op → Bool) → Prop)
    (supported : Workload → Public × Input → Prop)
    (implements : Workload → Program Op n → Prop)
    (real : Auditor → Program Op n → Public × Input → Dist View)
    (efficient : (Public → Dist View) → Prop) (close : Dist View → Dist View → Prop)
    (δ η : Nat) (decides : EfficientlyDecidable target efficientTest)
    (includePermitted : ∀ w c, feasible c → permitted w c → target c)
    (exclude : ∀ c, feasible c → target c → ¬prohibited c)
    (honest : Workload → Program Op n) (implementation : ∀ w, implements w (honest w))
    (privacy : Private (fun a u (r : Workload × Input) => real a (honest r.1) (u,r.2))
      (fun u r => supported r.1 (u,r.2)) efficient close) :
    let run := fun P x r => observe eval a p v i P (inputs P x r)
    let fits := fun P x => ∀ r, consistent feasible (run P x r).actual
    (∀ P x, fits P x → Sound (fun r => (run P x r).verdict = some true)
      (fun r => (run P x r).actual) (fun o => ¬witnessed target o)
      (fun event => hits runs event ≤ δ)) →
    (∀ w x, supported w x → fits (honest w) x ∧ hits runs (fun r =>
      ¬ ((run (honest w) x r).verdict = some true ∧
        witnessed (permitted w) (run (honest w) x r).actual)) ≤ η) →
    AtPeriod eval a p v i runs inputs feasible permitted target prohibited efficientTest
      supported implements δ η real efficient close := by
  intro run fits bound useful
  refine ⟨?_,?_,?_,bound,honest,fun w => ⟨implementation w,useful w⟩,privacy⟩
  · obtain ⟨test,fast,spec⟩ := decides
    refine ⟨fun o => o.any test,fast,?_⟩
    intro o
    cases o <;> simp [witnessed,spec]
  · rintro w _ feasibleRun ⟨c,h,ok⟩
    exact ⟨c,h,includePermitted w c (feasibleRun c h) ok⟩
  · rintro _ feasibleRun ⟨c,rfl,ok⟩ ⟨b,eq,bad⟩
    cases Option.some.inj eq
    exact exclude c (feasibleRun c rfl) ok bad

end Verity.Properties

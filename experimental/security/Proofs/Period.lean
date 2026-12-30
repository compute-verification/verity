module

public import security.Proofs.Protocols.Composition
public import security.Proofs.Complexity
public import security.Properties.Period
public import security.Proofs.Computation
public import security.Proofs.Composition

@[expose] public section

set_option autoImplicit false
namespace Verity.Properties
open Rounds (Inputs Party)
open Security
variable {I : Inputs} {n : Nat} {Op : Nat → Type}
    (eval : ∀ {k}, Op k → Bits k → Bool)

open Rounds.Execution

/-- The gate values used in a period claim are exactly the trace of
    the same prover execution, in the order used for local complexity. -/
theorem recorded {a : Rounds.Protocol (Rounds.Local I) (Fin 0) Unit} {p v : Party}
    (P : Program Op n) (t : RunInputs I n) {C : Computation Op}
    (known : (observe eval a p v P t).actual = some C) :
    let log := (t.run p a).2
    ∃ h, Program.Realizes eval P t.z t.coins (Program.turns p log) log.length h ∧
      C = h.2.assigned ∧ List.ofFn (C.trace eval) = h.2.trace := by
  obtain ⟨h,played,rfl⟩ := Option.map_eq_some_iff.mp known
  have ok : Program.Realizes eval P t.z t.coins (Program.turns p (t.run p a).2)
      (t.run p a).2.length h := played
  refine ⟨h,ok,rfl,?_⟩
  obtain ⟨q,ran,rfl⟩ := ok.path.1
  exact congrArg List.ofFn (q.history.evaluates eval ((Program.start_safe P t.z.initial).run ran).1.valid)

/-- The source of a published reply is fixed by earlier frame lengths
    in the actual run, including any aborts. -/
theorem published {a : Rounds.Protocol (Rounds.Local I) (Fin 0) Unit} {p v : Party}
    (P : Program Op n) (t : RunInputs I n) {c : Computation Op}
    (known : (observe eval a p v P t).actual = some c)
    {r i width : Nat} {x : Bits width} {xs : List Rounds.Message}
    (msg : (t.run p a).2[r]? = some (.turn i p (some xs) (some (List.ofFn x)))) :
    Materialized (c.trace eval) x (Program.replySource c.circuit
      (((Program.turns p (t.run p a).2).take r).flatMap Program.Turn.outgoing).length) := by
  obtain ⟨h,ok,rfl,_⟩ := recorded eval P t known
  apply ok.materialized (List.getElem?_eq_some_iff.mp msg).choose
  simp [Program.turns,List.getElem?_map,msg,Program.turn,Program.Turn.encode]

theorem positive {g : Rounds.Protocol (Rounds.Local I) (Fin 0) Unit} {p v : Party}
    (P : Program Op n) (t : RunInputs I n)
    (yes : (observe eval g p v P t).verdict = some true) :
    v ≠ p ∧ (t.run p g).1 () = some [true] := by
  change decision p v (t.run p g).1 (t.run p g).2 = some true at yes
  unfold decision at yes
  split at yes <;> try contradiction
  simp only [guard] at yes
  split at yes <;> try contradiction
  rename_i ok
  rw [ok.2.2] at yes
  change bit _ = some true at yes
  exact ⟨ok.1.symm,by unfold bit at yes; split at yes <;> simp_all⟩

/-- The declaration d comes from the same history as every child verdict.
    Each child pays for its own positive verdict with a false claim, even
    when a sibling aborts. Policy must suffice for every d it permits. -/
theorem period_sound {Seed : Type} (p v : Party)
    (declaration : Rounds.Protocol (Rounds.Local I) (Fin 0) Unit) (policy : Rounds.Message → Bool)
    (proof : Rounds.Protocol (Rounds.Local I) (Fin 1) Unit) (accounting : List (Rounds.Protocol (Rounds.Local I) (Fin 1) Unit))
    {a : Rounds.Protocol (Rounds.Local I) (Fin 0) Unit}
    (built : (Rounds.period v declaration policy proof accounting) = .ok a)
    (P : Program Op n) (runs : List Seed) (inputs : Seed → RunInputs I n)
    (claim : Nat → Computation Op → Rounds.Message → Prop)
    (error : Nat → Nat) (feasible target : Computation Op → Prop) (missing : Nat) :
    let run := fun r => observe eval a p v P (inputs r)
    let parts := Rounds.policyCheck v policy :: proof :: accounting
    let ids := (List.range (proof :: accounting).length).map Nat.succ
    let one := fun i r c d => ∃ rs,
      Checked ((inputs r).answers p) declaration parts ((inputs r).run p a).2 d rs ∧
      (run r).actual = some c ∧ ∃ child, rs[i]? = some child ∧ child.result = some [true]
    (∀ r, consistent feasible (run r).actual) →
    hits runs (fun r => (run r).verdict = some true ∧ (run r).actual = none) ≤ missing →
    (∀ i ∈ ids, hits runs (fun r => ∃ c d, one i r c d ∧ ¬claim i c d) ≤ error i) →
    (∀ d, policy d = true → SufficientFor feasible target
      (fun c msg => ∀ i ∈ ids, claim i c msg) d) →
    Sound (fun r => (run r).verdict = some true) (fun r => (run r).actual)
      (fun o => ¬witnessed target o)
      (fun event => hits runs event ≤ missing + (ids.map error).sum) := by
  intro run parts ids one fits unmatched fail sufficient
  have bound := composition runs ids one claim error (fun d => policy d = true)
    feasible target sufficient fail
  refine Nat.le_trans (hits.split runs ?_) (Nat.add_le_add unmatched bound)
  intro r bad
  cases actual : (run r).actual with
  | none => exact .inl ⟨bad.1,rfl⟩
  | some c =>
    apply Or.inr
    obtain ⟨diff,yes⟩ := positive eval P (inputs r) bad.1
    obtain ⟨d,rs,ok,checked,agree⟩ := accepted built (a := (inputs r).answers p) diff
      (played ((inputs r).answers p) a Fin.elim0) yes
    refine ⟨c,d,fits r c actual,ok,?_,fun meets => bad.2 ⟨c,actual,meets⟩⟩
    intro i mem
    have lt : i < rs.length := by
      obtain ⟨_,_,_,_,_,projected,_⟩ := checked
      obtain ⟨j,hj,rfl⟩ := List.mem_map.mp mem
      rw [projected.length,List.length_cons]
      exact Nat.succ_lt_succ (List.mem_range.mp hj)
    exact ⟨rs,checked,actual,_,List.getElem?_eq_getElem lt,agree _ (List.getElem_mem lt)⟩

/-- Fix one prover and one graph. W indexes the comparison family.
    Runs carry the verifier weights and may repeat indices. Even a
    single positive verdict must supply one decoder on all of E.
    This cross-input step is an explicit obligation of the construction. -/
theorem family_bound {W B : Type} {width : Nat}
    (a : Rounds.Protocol (Rounds.Local I) (Fin 0) Unit) (p v : Party)
    (P : Program Op n) (inputs : W → RunInputs I n) (runs : List W)
    (E : W → Prop) (X : W → B → Bool)
    (target : (W → Option (Computation Op)) → W → Bits width)
    (work bits : Nat) (prohibited : (W → Option (Computation Op)) → Prop)
    (guarantee : Computation Op → Prop) (δ : Nat) :
    let run := fun w => observe eval a p v P (inputs w)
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
theorem secure_at_period {Workload Auditor View : Type} {Dist : Type → Type}
    (a : Rounds.Protocol (Rounds.Local I) (Fin 0) Unit) (p v : Party)
    (e : Experiment I Op n) (faithful : e.Faithful eval a p v)
    (feasible : Computation Op → Prop) (permitted : Workload → Computation Op → Prop)
    (target prohibited : Computation Op → Prop) (efficientTest : (Computation Op → Bool) → Prop)
    (supported : Workload → Program.Input n → Prop)
    (implements : Workload → Program Op n → Prop)
    (real : Auditor → Program Op n → Program.Input n → Dist View)
    (efficient : Dist View → Prop) (close : Dist View → Dist View → Prop)
    (δ η : Nat) (decides : EfficientlyDecidable target efficientTest)
    (includePermitted : ∀ w c, feasible c → permitted w c → target c)
    (exclude : ∀ c, feasible c → target c → ¬prohibited c)
    (honest : Workload → Program Op n) (implementation : ∀ w, implements w (honest w))
    (privacy : Private (fun audit (s : Workload × Program.Input n) => real audit (honest s.1) s.2)
      (fun s => supported s.1 s.2) efficient close) :
    let runs := e.runs
    let run := fun P z r => observe eval a p v P (e.inputs P z r)
    let fits := fun P z => ∀ r, consistent feasible (run P z r).actual
    (∀ P z, fits P z → Sound (fun r => (run P z r).verdict = some true)
      (fun r => (run P z r).actual) (fun o => ¬witnessed target o)
      (fun event => hits runs event ≤ δ)) →
    (∀ w z, supported w z → fits (honest w) z ∧
      Useful (run (honest w) z) (witnessed (permitted w)) (fun event => hits runs event ≤ η)) →
    AtPeriod eval a p v e feasible permitted target prohibited efficientTest
      supported implements δ η real efficient close := by
  intro runs run fits bound useful
  refine ⟨faithful,?_,?_,?_,bound,honest,fun w => ⟨implementation w,useful w⟩,privacy⟩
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

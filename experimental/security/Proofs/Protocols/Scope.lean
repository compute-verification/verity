module

import all Init.Control.State
public import security.Proofs.Dataflow
public import security.Properties.Recursion

/-! A missing statement blocks every action in a scoped outer graph. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Recursion
open Verity Protocol.Scope
variable {I : Inputs} {p v : Party} {s n i : Nat} {X Y S : Type}
    {audit : Auditor} {supply : Supply I}

private theorem unavailable (l : List (Option Message)) :
    l.mapM id = none ↔ none ∈ l := by
  induction l with
  | nil => simp
  | cons m l ih =>
    rw [List.mapM_cons,List.mem_cons,← ih]
    cases m <;> cases l.mapM id <;> simp

-- One statement wire is missing. Every message wire will also be missing.
private def Missing (i : Nat) (o : Origin) (m : Option Message) :=
  o = .statement i ∨ o.isMessage → m = none

private def Related (i : Nat) (labels : X → Origin) (env : X → Option Message) :=
  ∀ x, Missing i (labels x) (env x)

private theorem absent {args : Fin n → Origin} {vals : Fin n → Option Message}
    (hi : i < s) (rel : Related i args vals)
    (guarded : ((List.range s).map Origin.statement).isPrefixOf (List.ofFn args) ||
      (List.ofFn args).any Origin.isMessage) :
    (List.ofFn vals).mapM id = none := by
  apply (unavailable _).mpr
  rw [Bool.or_eq_true] at guarded
  apply List.mem_ofFn.mpr
  rcases guarded with hs | hm
  · have mem := (List.isPrefixOf_iff_prefix.mp hs).subset
      (List.mem_map.mpr ⟨i,List.mem_range.mpr hi,rfl⟩)
    obtain ⟨j,eq⟩ := List.mem_ofFn.mp mem
    exact ⟨j,rel j (.inl eq)⟩
  · obtain ⟨o,mem,msg⟩ := List.any_eq_true.mp hm
    obtain ⟨j,rfl⟩ := List.mem_ofFn.mp mem
    exact ⟨j,rel j (.inr msg)⟩

private abbrev Check (X : Type) := StateT Nat Option (X → Origin)
private abbrev Play (X : Type) := StateM (Nat × View) (X → Option Message)

private def Blocked (i : Nat) (v : Party) (ops : List (Σ n, Local I n))
    (scan : Check X) (play : Play X) :=
  ∀ j labels k, scan.run j = some (labels,k) → ∀ st,
    Related i labels (play st).1 ∧
    (play st).2.2 = List.replicate (verifierTurns v ops) .skip ++ st.2

private def play (v : Party) (g : Protocol (Local I) X Y) (audit : Auditor)
    (supply : Supply I) (env : X → Option Message) : Play Y :=
  interactFlow g (fun op => op) (observe v audit supply)
    (fun ps b (j,log) => ((),j,if ps.contains v then .choice b :: log else log)) env

private theorem blocked_flow (g : Protocol (Local I) X Y)
    (hi : i < s) (labels : X → Origin) (env : X → Option Message) (rel : Related i labels env) :
    Blocked i v g.actions (scan p v s g labels) (play v g audit supply env) := by
  unfold scan play interactFlow
  induction g using Dataflow.Program.inductionUnroll with
  | ret refs =>
    intro j out k eq st
    change some (_,j) = some (out,k) at eq
    cases eq
    exact ⟨fun x => rel (refs x),rfl⟩
  | branch =>
    intro j out k eq
    contradiction
  | scan n step ih =>
    simp only [Dataflow.Program.actions_scan,Dataflow.Program.foldActions_scan]
    exact ih labels env rel
  | seq g args rest ip it =>
    rw [Dataflow.Program.actions_let,Dataflow.Program.foldActions_let,Dataflow.Program.foldActions_let]
    intro j out k eq st
    simp only [StateT.run_bind,Option.bind_eq_bind,Option.bind_eq_some_iff] at eq
    obtain ⟨⟨l,u⟩,first,more⟩ := eq
    obtain ⟨bound,log⟩ := ip (labels ∘ args) (env ∘ args) (fun z => rel (args z)) j l u first st
    obtain ⟨outRel,endLog⟩ := it (Sum.elim labels l) (Sum.elim env _)
      (by rintro (z|z); exact rel z; exact bound z) u out k more _
    refine ⟨outRel,endLog.trans ?_⟩
    erw [log]
    simp only [verifierTurns,List.countP_append,Nat.add_comm (g.actions.countP _),← List.append_assoc,List.replicate_append_replicate]
  | @prim _ K instr =>
    cases instr with
    | action op =>
      intro j out k eq st
      simp only [Dataflow.Program.foldActions,Dataflow.Program.runWith,Dataflow.Program.dispatch,
        StateT.run_bind,StateT.run_pure,Option.bind_eq_bind,Option.bind_eq_some_iff] at eq
      obtain ⟨⟨z,t⟩,read,eq⟩ := eq
      change inspect p v s op labels j = some (z,t) at read
      dsimp only [inspect] at read
      split at read <;> try contradiction
      rename_i ok
      have miss := absent hi rel (Bool.and_eq_true_iff.mp ok).2
      cases read
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj eq)
      rcases st with ⟨t,log⟩
      simp only [Dataflow.Program.foldActions,Dataflow.Program.runWith,Dataflow.Program.dispatch,miss,
        Bind.bind,StateT.bind,StateT.pure, Pure.pure]
      by_cases h : op.party == v
      · simp [observe,h,verifierTurns,Dataflow.Program.actions,Dataflow.Program.operations,
          Dataflow.Program.action?,Related,Missing]
      · simp [observe,h,verifierTurns,Dataflow.Program.actions,Dataflow.Program.operations,
          Dataflow.Program.action?,Related,Missing]
    | compute f =>
      intro j out k eq st
      let hid := (List.ofFn labels).contains Origin.witness
      let lab := fun _ : K => if hid then Origin.witness else Origin.localValue
      change some (lab,j) = some (out,k) at eq
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj eq)
      refine ⟨?_,?_⟩
      · intro x
        simp [Missing,lab]
        split <;> simp [Origin.isMessage]
      · simp only [Dataflow.Program.foldActions,Dataflow.Program.runWith,Dataflow.Program.dispatch,
          Bind.bind,StateT.bind,localResults]
        cases (Vector.ofFn env).mapM id <;> rfl

/-- Every outer action requires the statement or an earlier outer message.
    Thus a missing field gives one skip per verifier action, even in scans.
    No behavior of either party needs to be assumed on this path. -/
theorem outer_blocked {a : Protocol.Concealed I p v n} {outer : Protocol.Outer I} {g : Protocol (Local I) (Fin n) Unit}
    (built : a.recurse outer = .ok g) (audit : Auditor) (supply : Supply I)
    (st : Prefix a) (missing : (prefixView a st).2 = none) :
    let proof := outer a.publicSize a.privateSize a.check
    (run v proof audit supply st).1 () = none ∧
    (run v proof audit supply st).2.2 =
      List.replicate (verifierTurns v proof.actions) .skip ++ st.2.2 := by
  intro proof
  have ok : wellScoped p v a.publicSize proof = true := by
    simp only [Protocol.Concealed.recurse,Bind.bind,Except.bind,pure,Except.pure] at built
    split at built <;> first | contradiction | simp_all [proof]
  unfold wellScoped at ok
  split at ok <;> try contradiction
  rename_i out j eq
  obtain ⟨idx,absent⟩ := List.mem_ofFn.mp ((unavailable _).mp missing)
  have rel : Related idx.val (Sum.elim (Origin.statement ∘ Fin.val) (fun _ => .witness)) st.1 := by
    rintro (i|i)
    · simp [Missing,Origin.isMessage]
      intro h
      exact (Fin.ext h : i = idx).symm ▸ absent
    · simp [Missing,Origin.isMessage]
  have blocked := blocked_flow (audit := audit) (supply := supply) proof idx.isLt _ _ rel 0 out j eq st.2
  refine ⟨blocked.1 () (.inr ?_),blocked.2⟩
  have final := eq_of_beq ok
  simp [final,Origin.isMessage]

theorem outer_skips {a : Protocol.Concealed I p v n} {outer : Protocol.Outer I} {g : Protocol (Local I) (Fin n) Unit}
    (built : a.recurse outer = .ok g) (audit : Auditor) (supply : Supply I)
    (st : Prefix a) (missing : (prefixView a st).2 = none) :
    let proof := outer a.publicSize a.privateSize a.check
    (run v proof audit supply st).2.2 =
      List.replicate (verifierTurns v proof.actions) .skip ++ st.2.2 :=
  (outer_blocked built audit supply st missing).2

end Rounds.Recursion

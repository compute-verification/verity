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

private def Blocked (i : Nat) (v : Party) (ops : List (Σ n, Action I n))
    (scan : Check X) (play : Play X) :=
  ∀ j labels k, scan.run j = some (labels,k) → ∀ st,
    Related i labels (play st).1 ∧
    (play st).2.2 = List.replicate (verifierTurns v ops) .skip ++ st.2

private theorem join (a b : Nat) (l : View) :
    List.replicate b .skip ++ (List.replicate a .skip ++ l) =
      List.replicate (a+b) .skip ++ l := by
  induction b with
  | zero => simp
  | succ b ih => rw [← Nat.add_assoc,List.replicate_succ,List.replicate_succ,List.cons_append,List.cons_append,ih]

private theorem copies {body : Fin n → Dataflow (Instruction (Action I) WireFn) (S ⊕ X) (S ⊕ Y)}
    {f : Fin n → (S ⊕ X → Origin) → Check (S ⊕ Y)}
    {g : Fin n → (S ⊕ X → Option Message) → Play (S ⊕ Y)}
    (good : ∀ t a b, Related i a b → Blocked i v (body t).actions (f t a) (g t b))
    {labels : Dataflow.Batch S n X → Origin} {env : Dataflow.Batch S n X → Option Message}
    (rel : Related i labels env) :
    Blocked i v ((List.finRange n).flatMap fun t => (body t).actions)
      (Dataflow.iterateM (m := StateT Nat Option) (V := Origin) f labels) (Dataflow.iterateM (m := StateM (Nat × View)) (V := Option Message) g env) := by
  induction n with
  | zero =>
    intro j out k eq st
    change some (_,j) = some (out,k) at eq
    cases eq
    refine ⟨?_,rfl⟩
    rintro (s|z)
    · exact rel (.inl s)
    · exact Fin.elim0 z.1
  | succ n ih =>
    intro j out k eq st
    simp only [Dataflow.iterateM,StateT.run_bind,StateT.run_pure,Option.pure_def] at eq
    simp only [Bind.bind,Option.bind_eq_some_iff] at eq
    obtain ⟨⟨first,k₁⟩,head,⟨tail,k₂⟩,rest,done⟩ := eq
    cases done
    let x := Sum.elim (fun t => env (.inl t)) fun a => env (.inr (0,a))
    have start : Related i (Sum.elim (fun t => labels (.inl t)) fun a => labels (.inr (0,a))) x := by
      rintro (t|a)
      · exact rel (.inl t)
      · exact rel (.inr (0,a))
    obtain ⟨rh,lh⟩ := good 0 _ x start j first k₁ head st
    let y := g 0 x st
    let xs := Sum.elim (fun t => y.1 (.inl t)) fun z : Fin n × X => env (.inr (z.1.succ,z.2))
    have rt := ih (body := fun j => body j.succ) (f := fun j => f j.succ)
      (g := fun j => g j.succ) (fun j => good j.succ)
      (labels := Sum.elim (fun t => first (.inl t)) fun z => labels (.inr (z.1.succ,z.2)))
      (env := xs) (by
        rintro (t|z)
        · exact rh (.inl t)
        · exact rel (.inr (z.1.succ,z.2))) k₁ tail k₂ rest y.2
    constructor
    · rintro (t|⟨j,a⟩)
      · exact rt.1 (.inl t)
      · cases j using Fin.cases with
        | zero => exact rh (.inr a)
        | succ j => exact rt.1 (.inr (j,a))
    · simp only [List.finRange_succ,List.flatMap_cons,List.flatMap_map,verifierTurns,
        List.countP_append]
      exact rt.2.trans ((congrArg (List.append _) lh).trans (join _ _ _))

private def play (v : Party) (g : Dataflow (Instruction (Action I) WireFn) X Y) (audit : Auditor)
    (supply : Supply I) (env : X → Option Message) : Play Y :=
  interactFlow g (fun op => op) (observe v audit supply)
    (fun ps b (j,log) => ((),j,if ps.contains v then .choice b :: log else log)) env

private theorem blocked_flow (g : Dataflow (Instruction (Action I) WireFn) X Y)
    (hi : i < s) (labels : X → Origin) (env : X → Option Message) (rel : Related i labels env) :
    Blocked i v g.actions (scan p v s g labels) (play v g audit supply env) := by
  unfold scan play interactFlow
  induction g with
  | ret refs =>
    intro j out k eq st
    change some (_,j) = some (out,k) at eq
    cases eq
    exact ⟨fun x => rel (refs x),rfl⟩
  | cond =>
    intro j out k eq
    contradiction
  | @letOp _ K _ _ instr args rest ih =>
    cases instr with
    | action op =>
      intro j out k eq st
      simp only [Verity.Dataflow.foldActions_action,StateT.run_bind] at eq
      change (inspect p v s op (labels ∘ args) j).bind _ = _ at eq
      dsimp only [inspect] at eq
      split at eq <;> try contradiction
      rename_i ok
      rw [Bool.and_eq_true] at ok
      have miss := absent hi (fun z => rel (args z) : Related i (labels ∘ args) (env ∘ args))
        ok.2
      have next := ih (Sum.elim labels (fun _ => .message (j+1)
        (op.party == v && ((List.range s).map Origin.statement).isPrefixOf (List.ofFn (labels ∘ args)))))
        (Sum.elim env (fun _ => none)) (by
          rintro (x|x)
          · exact rel x
          · exact fun _ => rfl) (j+1) out k eq
      change (List.ofFn (env ∘ args)).mapM id = none at miss
      simp only [Verity.Dataflow.foldActions_action,miss,Bind.bind,StateT.bind,Dataflow.actions_action,verifierTurns,List.countP_cons]
      rcases st with ⟨t,log⟩
      by_cases h : op.party == v
      · simp only [observe,h,ite_true,List.replicate_succ',List.append_assoc,List.singleton_append]
        exact next (t,.skip :: log)
      · simp only [observe,h,Bool.false_eq_true,ite_false]
        exact next (t,log)
    | compute f =>
      intro j out k eq st
      let hid := (List.ofFn (labels ∘ args)).contains Origin.witness
      let lab := fun _ : K => if hid then Origin.witness else Origin.localValue
      generalize h : (localResults (m := StateM (Nat × View)) f (env ∘ args)) st = pair
      have same : pair.2 = st := by
        rw [← h]
        unfold localResults
        cases (Vector.ofFn (env ∘ args)).mapM id <;> rfl
      rcases pair with ⟨values,t⟩
      change t = st at same
      subst t
      have next := ih (Sum.elim labels lab) (Sum.elim env values.get) (by
        rintro (x|x)
        · exact rel x
        · simp [lab,Missing]
          split <;> simp [Origin.isMessage]) j out k eq st
      simp only [Verity.Dataflow.foldActions_compute,Bind.bind,StateT.bind,h]
      exact next
  | loop body args rest hb ih =>
    intro j out k eq st
    simp only [Verity.Dataflow.foldActions_loop,StateT.run_bind] at eq
    simp only [Bind.bind,Option.bind_eq_some_iff] at eq
    obtain ⟨⟨l,c⟩,head,tail⟩ := eq
    obtain ⟨rh,lh⟩ := copies (body := body) hb (labels := labels ∘ args)
      (env := env ∘ args) (fun x => rel (args x)) j l c head st
    let y := Dataflow.iterateM (m := StateM (Nat × View)) (V := Option Message)
      (fun j => play v (body j) audit supply) (env ∘ args) st
    have next := ih (Sum.elim labels l) (Sum.elim env y.1) (by
      rintro (x|x)
      · exact rel x
      · exact rh x) c out k tail y.2
    simp only [Dataflow.actions_loop,verifierTurns,List.countP_append]
    exact ⟨next.1,next.2.trans ((congrArg (List.append _) lh).trans (join _ _ _))⟩

/-- Every outer action requires the statement or an earlier outer message.
    Thus a missing field gives one skip per verifier action, even in scans.
    No behavior of either party needs to be assumed on this path. -/
theorem outer_blocked {a : Protocol.Concealed I p v n} {outer : Protocol.Outer I} {g : Protocol I n}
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

theorem outer_skips {a : Protocol.Concealed I p v n} {outer : Protocol.Outer I} {g : Protocol I n}
    (built : a.recurse outer = .ok g) (audit : Auditor) (supply : Supply I)
    (st : Prefix a) (missing : (prefixView a st).2 = none) :
    let proof := outer a.publicSize a.privateSize a.check
    (run v proof audit supply st).2.2 =
      List.replicate (verifierTurns v proof.actions) .skip ++ st.2.2 :=
  (outer_blocked built audit supply st missing).2

end Rounds.Recursion

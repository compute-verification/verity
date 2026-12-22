import security.Properties.Period
import security.Definitions.Composition
import verity.protocols.Verity

/-! The component error events can refer to their own verdicts in the
    combined run. No assumptions about independent challenges or aborts. -/
set_option autoImplicit false
-- Specification of the final verifier decision in a scheduled history.
namespace Rounds.Protocol
variable {I : Inputs}

def allOf (v : Party) (ids : List Nat) : Round I :=
  ⟨v,ids,.none,fun _ => andBits,true⟩

/-- Combining another party's outputs would release them. Such a
    disclosure must be explicit in the parent. In an open protocol,
    the first n indices belong to the parent. -/
def conjunction (g : Protocol I) (v : Party) (n := 0) : Except String (Protocol I) := do
  unless g.valid n && !g.outputs.isEmpty do throw "expected verdicts"
  unless g.all (fun r => !r.output || r.party == v) do throw "private output"
  return g.unmark ++ [allOf v (g.outputs.map (n + ·))]

end Rounds.Protocol

namespace Verity.Properties
open Rounds (Party Inputs Protocol Round)
variable {I : Inputs} {n : Nat} {Op : Nat → Type}

private theorem read_true {ids : List Nat} {read : Nat → Option Rounds.Message}
    {xs : List Rounds.Message} (ok : ids.mapM read = some xs)
    (all : Protocol.andBits xs = some [true]) :
    ∀ i ∈ ids, read i = some [true] := by
  unfold Protocol.andBits at all
  split at all <;> try contradiction
  have every := List.all_eq_true.mp (Bool.and_eq_true_iff.mp (List.cons.inj (Option.some.inj all)).1).2
  rename_i well
  clear all well
  induction ids generalizing xs with
  | nil => simp
  | cons j js ih =>
    rw [List.mapM_cons] at ok
    cases first : read j <;> cases rest : js.mapM read <;>
      simp [first,rest] at ok
    subst xs
    simp only [List.forall_mem_cons] at every ⊢
    exact ⟨first.trans (congrArg some (eq_of_beq every.1)),ih rest every.2⟩

private theorem prior (f : Nat → Round I → List Rounds.Message →
    Except String (Option Rounds.Message)) (g : Protocol I) (h m : Rounds.History)
    (eq : g.foldlM (Protocol.step f) h = .ok m) (j : Nat) (lt : j < h.size) :
    m[j]? = h[j]? := by
  induction g generalizing h with
  | nil => change (Except.ok h : Except String _) = Except.ok m at eq; cases eq; rfl
  | cons r g ih =>
    rw [List.foldlM_cons] at eq
    cases out : r.dispatch (f h.size r) (fun i => h[i]?.join) with
    | error e => simp only [Protocol.step,out,Bind.bind,Except.bind] at eq; contradiction
    | ok x =>
      have step : Protocol.step f h r = .ok (h.push x) := by unfold Protocol.step; rw [out]; rfl
      rw [step] at eq
      rw [ih _ eq (by simp; omega), Array.getElem?_push_lt lt, Array.getElem?_eq_getElem lt]

/-- Appending rounds preserves every earlier message and abort for
    the same reply function. This says nothing about timing or privacy. -/
theorem prefix_history {a b : Protocol I} {h m : Rounds.History}
    {f : Nat → Round I → List Rounds.Message → Except String (Option Rounds.Message)}
    (prefixRun : a.interact f = .ok h) (wholeRun : (a ++ b).interact f = .ok m) :
    ∀ j < h.size, m[j]? = h[j]? := by
  unfold Protocol.interact at prefixRun wholeRun
  split at prefixRun <;> try contradiction
  split at wholeRun <;> try contradiction
  dsimp only at prefixRun wholeRun
  rw [List.foldlM_append,prefixRun] at wholeRun
  exact prior f b h m wholeRun

private theorem absent (ids : List Nat) (read : Nat → Option Rounds.Message) (j : Nat)
    (mem : j ∈ ids) (missing : read j = none) : ∀ xs, ids.mapM read ≠ some xs := by
  suffices ids.mapM read = none by simp [this]
  induction ids with
  | nil => simp at mem
  | cons i tail ih =>
    rw [List.mapM_cons]
    rcases List.mem_cons.mp mem with rfl | h
    · simp [missing]
    · simp [ih h]

private theorem reached {p : Party} (t : RunInputs I n) {h m : Rounds.History}
    {g : Protocol I} {i : Nat} {r : Round I} {msg : Rounds.Message}
    (ran : g.foldlM (Protocol.step (Program.answer p t.input t.reply)) h = .ok m)
    (atRound : g[i]? = some r)
    (sent : m[h.size+i]?.join = some msg) :
    (∀ j ∈ r.dependencies, j < h.size+i ∧ (m[j]?.join).isSome) ∧
    ∃ xs, r.dependencies.mapM (fun j => m[j]?.join) = some xs ∧
      (r.party ≠ p → r.respond (t.input (h.size+i)) xs = some msg) := by
  induction g generalizing h i with
  | nil => simp at atRound
  | cons a g ih =>
    let read := fun j : Nat => h[j]?.join
    let y := (a.dependencies.mapM read).bind fun xs =>
      if a.party == p then t.reply h.size else a.respond (t.input h.size) xs
    have step : Protocol.step (Program.answer p t.input t.reply) h a = .ok (h.push y) := by
      unfold Protocol.step Round.dispatch y
      cases a.dependencies.mapM read <;> rfl
    rw [List.foldlM_cons,step] at ran
    cases i with
    | succ i =>
      simp only [List.getElem?_cons_succ] at atRound
      simpa only [Array.size_push,Nat.add_right_comm h.size 1,Nat.add_assoc,Nat.add_comm 1] using
        ih ran atRound (by simpa [Nat.add_assoc,Nat.add_comm 1] using sent)
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq] at atRound
      subst a
      have kept (j) (lt : j < (h.push y).size) : m[j]? = (h.push y)[j]? := by
        exact prior _ _ _ _ ran j lt
      simp only [Nat.add_zero] at sent ⊢
      rw [kept _ (by simp),Array.getElem?_push_size] at sent
      change y = some msg at sent
      unfold y at sent
      cases args : r.dependencies.mapM read with
      | none => simp [args] at sent
      | some xs =>
        have available (j) (mem : j ∈ r.dependencies) : j < h.size ∧ read j ≠ none := by
          have present := fun missing => absent r.dependencies read j mem missing xs args
          refine ⟨?_,present⟩
          exact Nat.lt_of_not_ge fun nope => present (by simp [read,Array.getElem?_eq_none nope])
        have same (j) (mem : j ∈ r.dependencies) : m[j]?.join = read j := by
          have lt := (available j mem).1
          rw [kept _ (by simp; omega),Array.getElem?_push_lt lt]
          simp only [read, Array.getElem?_eq_getElem lt]
        refine ⟨fun j mem => ⟨(available j mem).1, ?_⟩, xs, (r.read_eq same).trans args,
          fun other => by simpa [args,other] using sent⟩
        rw [same j mem]
        exact Option.isSome_iff_ne_none.mpr (available j mem).2

/-- Every reached verifier or attester round used exactly these messages
    from the joint history, even if other branches stopped. -/
theorem answered {p : Party} (t : RunInputs I n) {a : Protocol I} {m : Rounds.History}
    {i : Nat} {r : Round I} {msg : Rounds.Message}
    (ran : Program.play a p t.input t.reply = .ok m)
    (atRound : a[i]? = some r) (other : r.party ≠ p) (sent : m[i]?.join = some msg) :
    ∃ xs, r.dependencies.mapM (fun j => m[j]?.join) = some xs ∧
      r.respond (t.input i) xs = some msg := by
  unfold Program.play Protocol.interact at ran
  split at ran <;> try contradiction
  obtain ⟨_,xs,h,answer⟩ := reached t ran atRound (msg := msg) (by simpa using sent)
  exact ⟨xs,h,by simpa using answer other⟩

/-- A present prover reply also certifies that this turn was reached.
    Its contents may come from any program. -/
theorem transmitted {p : Party} (t : RunInputs I n) {a : Protocol I} {m : Rounds.History}
    {i : Nat} {r : Round I} {msg : Rounds.Message}
    (ran : Program.play a p t.input t.reply = .ok m)
    (atRound : a[i]? = some r) (owner : r.party = p) (sent : m[i]?.join = some msg) :
    ((Program.turns a p m)[i]?).map Program.Turn.outgoing = some (Program.frame (some msg)) := by
  unfold Program.play Protocol.interact at ran
  split at ran <;> try contradiction
  have available : ∀ j ∈ r.dependencies, j < i ∧ (m[j]?.join).isSome :=
    by simpa using (reached t ran atRound (msg := msg) (by simpa using sent)).1
  have lt := (List.getElem?_eq_some_iff.mp atRound).choose
  have ready (js : List Nat) (ok : ∀ j ∈ js, j < i ∧ (m[j]?.join).isSome) :
      ∃ xs, js.mapM (Program.delivery a p m i) = some xs := by
    induction js with
    | nil => exact ⟨[],rfl⟩
    | cons j js ih =>
      simp only [List.forall_mem_cons] at ok
      obtain ⟨xs,hx⟩ := ih ok.2
      obtain ⟨v,hv⟩ := Option.isSome_iff_exists.mp ok.1.2
      rw [List.mapM_cons,hx]
      simp only [Program.delivery,List.getElem?_take,ite_eq_left ok.1.1,Array.getElem?_toList,
        hv,List.getElem?_eq_getElem (Nat.lt_trans ok.1.1 lt),Option.map_some,bind,Option.bind_some]
      split <;> simp
  obtain ⟨xs,args⟩ := ready r.dependencies available
  simp only [Program.turns,List.getElem?_map,List.getElem?_range lt,Option.map_some,
    atRound,owner,beq_self_eq_true,sent]
  simp only [args]
  rfl

/-- Recover the answer to the request at its original position, including
    when several rounds ask the same question. -/
theorem supplied {p v : Party} (t : RunInputs I n) {a : Protocol I} {m : Rounds.History}
    {i : Nat} {ids : List Nat} {X : Type} {req : I v X}
    {f : X → List Rounds.Message → Option Rounds.Message} {label : Bool} {msg : Rounds.Message}
    (ran : Program.play a p t.input t.reply = .ok m) (other : v ≠ p)
    (wire : a[i]? = some ⟨v,ids,.ask req,f,label⟩) (sent : m[i]?.join = some msg) :
    ∃ x, t.input i req = some x ∧ ∃ xs, ids.mapM (fun j => m[j]?.join) = some xs ∧
      f x xs = some msg := by
  obtain ⟨xs,args,result⟩ := answered t ran wire other sent
  change (t.input i req : Option X).bind (fun x => f x xs) = some msg at result
  cases h : t.input i req with
  | none => simp [h] at result
  | some x => exact ⟨x,rfl,xs,args,by simpa [h] using result⟩

/-- The statement comes from the message at d in the actual run.
    A shared d and selector therefore give every check the same input. -/
theorem checked {p v : Party} (t : RunInputs I n) {a : Protocol I} {m : Rounds.History}
    {i d : Nat} {ids : List Nat} {S : Type} {select : Rounds.Message → Option S}
    {check : S → List Rounds.Message → Bool} {label : Bool}
    (ran : Program.play a p t.input t.reply = .ok m) (other : v ≠ p)
    (wire : a[i]? = some {Rounds.verdict v (d :: ids) (Rounds.onStatement select check)
      with output := label}) :
    Security.Proves (m[d]?.join.bind select)
      (fun s => ∃ xs, ids.mapM (fun j => m[j]?.join) = some xs ∧ check s xs = true)
      (m[i]?.join = some [true]) := by
  intro yes
  obtain ⟨xs,read,ok⟩ := answered t ran wire other yes
  change (d :: ids).mapM (fun j => m[j]?.join) = some xs at read
  change some [Rounds.onStatement select check xs] = some [true] at ok
  rw [List.mapM_cons] at read
  cases first : m[d]?.join <;> cases rest : ids.mapM (fun j => m[j]?.join) <;>
    simp [first,rest] at read
  subst xs
  simp only [Rounds.onStatement,List.cons.injEq,Option.some.injEq,and_true] at ok
  obtain ⟨s,h,good⟩ := (Option.any_eq_true ..).mp ok
  exact ⟨s,h,_,rfl,good⟩

/-- A shared input has one meaning, regardless of how many children use it. -/
theorem _root_.Verity.Security.Proves.at_input {S : Type}
    {req : Option S} {R : S → Prop} {one : Prop} {s : S}
    (h : Security.Proves req R one) (read : req = some s) (yes : one) : R s := by
  obtain ⟨_,eq,ok⟩ := h yes
  cases Option.some.inj (eq.symm.trans read)
  exact ok

/-- An AND can itself be a child of another protocol. -/
theorem conjuncts {p v : Party} (t : RunInputs I n) {a : Protocol I} {m : Rounds.History}
    {i : Nat} {ids : List Nat} {label : Bool}
    (ran : Program.play a p t.input t.reply = .ok m) (other : v ≠ p)
    (wire : a[i]? = some ⟨v,ids,.none,fun _ => Protocol.andBits,label⟩)
    (yes : m[i]?.join = some [true]) : ∀ j ∈ ids, m[j]?.join = some [true] := by
  obtain ⟨xs,args,result⟩ := answered t ran wire other yes
  exact read_true args result

theorem conjunction_shape {g a : Protocol I} {v : Party} (ok : g.conjunction v = .ok a) :
    a = g.unmark ++ [Protocol.allOf v g.outputs] := by
  dsimp only [Protocol.conjunction] at ok
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  simpa [Protocol.allOf] using (Option.some.inj (congrArg Except.toOption ok)).symm

private theorem unique_output (g : Protocol I) (v : Party) :
    (g.unmark ++ [Protocol.allOf v g.outputs]).outputs = [g.unmark.length] := by
  have none : g.unmark.outputs = [] := by
    simp [Protocol.outputs,Protocol.unmark,List.zipIdx_map,List.filterMap_map,
      List.filterMap_eq_nil_iff]
  unfold Protocol.outputs at *
  rw [List.zipIdx_append,List.filterMap_append,none]
  simp [List.zipIdx,Protocol.allOf]

theorem positive {a : Protocol I} {p v : Party} {i : Nat}
    (eval : ∀ {k}, Op k → Bits k → Bool) (P : Program Op n) (t : RunInputs I n)
    (yes : (observe eval a p v i P t).verdict = some true) :
    ∃ j m, decision a p v i = some j ∧ Program.play a p t.input t.reply = .ok m ∧
      m[j]?.join = some [true] := by
  unfold observe at yes
  split at yes <;> try contradiction
  rename_i j selected
  split at yes <;> try contradiction
  rename_i m ran
  refine ⟨j,m,selected,ran,?_⟩
  change bit (m[j]?.join) = some true at yes
  unfold bit at yes
  split at yes <;> simp_all

/-- A positive decision in the actual composition entails one true bit
    at every selected child output in this very transcript. -/
theorem all_true {g a : Protocol I} {p v : Party}
    (ok : g.conjunction v = .ok a) (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t : RunInputs I n)
    (yes : (observe eval a p v 0 P t).verdict = some true) :
    ∃ m, Program.play a p t.input t.reply = .ok m ∧
      ∀ i ∈ g.outputs, m[i]? = some (some [true]) := by
  rw [conjunction_shape ok] at yes ⊢
  obtain ⟨j,m,selected,ran,pos⟩ := positive eval P t yes
  refine ⟨m,ran,?_⟩
  have diff : p ≠ v := by
    intro eq
    simp [decision,eq,guard] at selected
    contradiction
  have index : j = g.unmark.length := by
    unfold decision at selected
    rw [unique_output] at selected
    simp [diff,guard,Protocol.allOf] at selected
    exact selected.symm
  subst j
  have every := conjuncts t ran (Ne.symm diff) (ids := g.outputs) (label := true)
    (show (g.unmark ++ [Protocol.allOf v g.outputs])[g.unmark.length]? =
      some (Protocol.allOf v g.outputs) by simp) pos
  intro i hi
  specialize every i hi
  cases e : m[i]? <;> simp [e] at every ⊢
  exact every

end Verity.Properties

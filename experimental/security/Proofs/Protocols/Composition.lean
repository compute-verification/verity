module

public import verity.protocols.Verity
public import security.Proofs.Protocols.Execution

/-! Partition the actual interaction into child runs. Interleaving rotates
    the continuations of actions and choices, never a local calculation. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds.Execution
open Verity
variable {I : Inputs} {X : Type}

structure ChildRun where
  log : Log
  result : Option Message

/-- One projection per child, in input order. Every occurrence counts,
    including repeated uses of the same graph. -/
def Projects (g : Answers I) (env : X → Option Message) (scope : Log) :
    List (Dataflow (Instruction (Action I) WireFn) X Unit) → List ChildRun → Prop
  | [], [] => True
  | child :: gs, r :: rs =>
    r.log.Sublist scope ∧ Played g child env r.log (fun _ => r.result) ∧
      Projects g env scope gs rs
  | _, _ => False

namespace Projects
variable {g : Answers I} {env : X → Option Message} {ids : Log}
    {gs : List (Dataflow (Instruction (Action I) WireFn) X Unit)} {rs : List ChildRun}

theorem unroll (h : Projects g env ids (gs.map Dataflow.unrollLoops) rs) :
    Projects g env ids gs rs := by
  induction gs generalizing rs with
  | nil => exact h
  | cons p ps ih =>
    cases rs with
    | nil => contradiction
    | cons r rs => exact ⟨h.1,Played.unroll.mp h.2.1,ih h.2.2⟩

private theorem others {K : Type} {values : K → Option Message}
    (h : Projects g (Sum.elim env values) ids (gs.map (fun q => q.rewire Sum.inl)) rs) :
    Projects g env ids gs rs := by
  induction gs generalizing rs with
  | nil => cases rs <;> exact h
  | cons q qs ih =>
    cases rs with
    | nil => contradiction
    | cons s ss => exact ⟨h.1,by have t := Played.rewire.mp h.2.1; exact t,ih h.2.2⟩

private theorem rotate {K : Type} {head : Log} {values : K → Option Message} {p : Dataflow (Instruction (Action I) WireFn) (X ⊕ K) Unit}
    (h : Projects g (Sum.elim env values) ids
      (gs.map (fun q => q.rewire Sum.inl) ++ [p]) rs) :
    ∃ r others, rs = others ++ [r] ∧ r.log.Sublist ids ∧
      Played g p (Sum.elim env values) r.log (fun _ => r.result) ∧
      Projects g env (head ++ ids) gs others := by
  induction gs generalizing rs with
  | nil =>
    cases rs with
    | nil => contradiction
    | cons r rs =>
      cases rs with
      | nil => exact ⟨r,[],rfl,h.1,h.2.1,trivial⟩
      | cons => exact False.elim h.2.2
  | cons q qs ih =>
    cases rs with
    | nil => contradiction
    | cons s ss =>
      obtain ⟨r,others,rfl,sub,atR,rest⟩ := ih h.2.2
      have next := Played.rewire.mp h.2.1
      exact ⟨r,s :: others,rfl,sub,atR,h.1.trans (List.sublist_append_right ..),next,rest⟩

/-- An interleaving consumes disjoint subsequences of the log.
    Its results are a permutation of the children's designated results. -/
theorem weave {v : Party} {count fuel : Nat} {owner : X → Option Party} {done : List X}
    {batch : Dataflow (Instruction (Action I) WireFn) X (Fin count)} {outs : Fin count → Option Message}
    (ok : weaveChecks v count owner gs done fuel = .ok batch)
    (placed : Played g batch env ids outs) :
    ∃ rs, Projects g env ids gs rs ∧
      (rs.flatMap ChildRun.log).Perm ids ∧
      (done.map env ++ rs.map ChildRun.result).Perm (List.ofFn outs) := by
  induction fuel generalizing X ids batch env owner gs done with
  | zero => contradiction
  | succ fuel ih =>
    cases gs with
    | nil =>
      simp only [weaveChecks] at ok
      split at ok <;> try contradiction
      rename_i len
      cases ok
      obtain ⟨rfl,rfl⟩ := Played.ret.mp placed
      refine ⟨[],trivial,.refl _,?_⟩
      subst count
      have eq : (List.ofFn fun i : Fin done.length => env (done.reverse[i.val]'(by simp))) =
          done.reverse.map env := by apply List.ext_getElem <;> simp
      simp only [List.map_nil,List.append_nil,Function.comp_def]
      rw [eq,List.map_reverse]
      exact (List.reverse_perm _).symm
    | cons q qs =>
      cases q with
      | ret refs =>
        simp only [weaveChecks] at ok
        split at ok <;> try contradiction
        obtain ⟨rs,rest,disjoint,perm⟩ := ih ok placed
        refine ⟨⟨[],env (refs ())⟩ :: rs,⟨List.nil_sublist _,Played.ret.mpr ⟨?_,rfl⟩,rest⟩,disjoint,?_⟩
        · rfl
        · exact List.perm_middle.trans perm
      | loop => contradiction
      | cond b t e rest =>
        simp only [weaveChecks,Bind.bind,Except.bind] at ok
        split at ok <;> try contradiction
        rename_i next built
        cases ok
        obtain ⟨l,u,z,rfl,read,sub⟩ := Played.cond.mp placed
        obtain ⟨rs,all,disjoint,perm⟩ := ih built sub
        obtain ⟨r,others,rfl,subset,located,siblings⟩ := rotate (head := l) all
        refine ⟨⟨l ++ r.log,r.result⟩ :: others,
          ⟨List.Sublist.append (.refl _) subset,Played.cond.mpr ⟨l,_,z,rfl,read,located⟩,siblings⟩,?_,?_⟩
        · simp only [List.flatMap_append,List.flatMap_cons,List.flatMap_nil,List.append_nil,List.append_assoc] at disjoint ⊢
          exact List.Perm.append_left _ (List.perm_append_comm.trans disjoint)
        · simp only [List.map_map,List.map_append,List.map_cons,List.map_nil] at perm ⊢
          exact (List.Perm.append_left _ List.perm_append_comm).trans perm
      | letOp instr args rest =>
        cases instr with
        | compute f =>
          simp only [weaveChecks,Bind.bind,Except.bind] at ok
          split at ok <;> try contradiction
          rename_i next built
          cases ok
          obtain ⟨rs,all,disjoint,perm⟩ := ih built (Played.localWork.mp placed)
          cases rs with
          | nil => contradiction
          | cons r rs =>
            refine ⟨r :: rs,⟨all.1,Played.localWork.mpr all.2.1,?_⟩,disjoint,?_⟩
            · exact others all.2.2
            · simp only [List.map_map] at perm
              exact perm
        | action op =>
          simp only [weaveChecks,Bind.bind,Except.bind] at ok
          split at ok <;> try contradiction
          rename_i next built
          cases ok
          obtain ⟨i,u,rfl,sub⟩ := Played.step.mp placed
          let xs := (List.ofFn (env ∘ args)).mapM id
          let event := Delivery.turn i op.party xs (answer g i op xs)
          obtain ⟨rs,all,disjoint,perm⟩ := ih built sub
          obtain ⟨r,others,rfl,subset,located,siblings⟩ := rotate (head := [event]) all
          refine ⟨⟨[event] ++ r.log,r.result⟩ :: others,
            ⟨List.Sublist.append (.refl _) subset,Played.step.mpr ⟨i,_,rfl,located⟩,siblings⟩,?_,?_⟩
          · simp only [List.flatMap_append,List.flatMap_cons,List.flatMap_nil,List.append_nil,List.append_assoc] at disjoint ⊢
            exact List.Perm.append_left _ (List.perm_append_comm.trans disjoint)
          · simp only [List.map_map,List.map_append,List.map_cons,List.map_nil] at perm ⊢
            exact (List.Perm.append_left _ List.perm_append_comm).trans perm
end Projects

theorem Projects.length {g : Answers I} {env : X → Option Message} {ids : Log}
    {gs : List (Dataflow (Instruction (Action I) WireFn) X Unit)} {rs : List ChildRun}
    (h : Projects g env ids gs rs) : rs.length = gs.length := by
  induction gs generalizing rs with
  | nil => cases rs <;> first | rfl | contradiction
  | cons p ps ih =>
    cases rs with
    | nil => contradiction
    | cons => exact congrArg Nat.succ (ih h.2.2)

private theorem read_true {ids : List (Option Message)} {read : Option Message → Option Rounds.Message}
    {xs : List Rounds.Message} (ok : ids.mapM read = some xs)
    (all : andBits xs = some [true]) :
    ∀ i ∈ ids, read i = some [true] := by
  unfold andBits at all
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

/-- This is a fact about one execution, including its exact declaration
    prefix and the actual subsequence consumed by every child. -/
def Checked (a : Answers I) (decl : Protocol I 0) (parts : List (Protocol I 1))
    (h : Log) (d : Message) (rs : List ChildRun) : Prop :=
  ∃ pre mid last, h = pre ++ mid ++ [last] ∧
    Played a decl Fin.elim0 pre (fun _ => some d) ∧
    Projects a (fun _ => some d) mid parts rs ∧ (rs.flatMap ChildRun.log).Perm mid

theorem accepted {g : Protocol I 0} {v : Party} {decl : Protocol I 0}
    {policy : Message → Bool} {proof : Protocol I 1} {accounts : List (Protocol I 1)}
    (built : period v decl policy proof accounts = .ok g)
    {a : Answers I} (diff : v ≠ a.prover) {h : Log} {out : Unit → Option Message}
    (ran : Played a g Fin.elim0 h out) (yes : out () = some [true]) :
    ∃ d rs, policy d = true ∧ Checked a decl (policyCheck v policy :: proof :: accounts) h d rs ∧
      ∀ r ∈ rs, r.result = some [true] := by
  cases made : parallelChecks v (policyCheck (I := I) v policy :: proof :: accounts) with
  | error e => simp [period,allChecks,made,Bind.bind,Except.bind] at built
  | ok batch =>
    simp [period,allChecks,made,Bind.bind,Except.bind,pure,Except.pure] at built
    subst g
    obtain ⟨pre,tail,env,rfl,start,rest⟩ := ran.comp
    obtain ⟨mid,last,outs,rfl,body,join⟩ := (Played.rewire.mp rest).comp_withInput
    obtain ⟨i,more,rfl,finish⟩ := Played.step.mp join
    obtain ⟨rfl,rfl⟩ := Played.ret.mp finish
    change answer a i (Action.all (n := (policyCheck (I := I) v policy :: proof :: accounts).length) v) ((List.ofFn outs).mapM id) = some [true] at yes
    have every : ∀ y ∈ List.ofFn outs, y = some [true] := by
      cases read : (List.ofFn outs).mapM id with
      | none => rw [read] at yes; contradiction
      | some xs =>
        rw [read] at yes
        simp only [answer,Action.all,Option.bind_eq_bind,Option.bind_some,beq_eq_false_iff_ne.mpr diff] at yes
        exact read_true read yes
    unfold parallelChecks at made
    obtain ⟨rs,all,disjoint,perm⟩ := Projects.weave made body
    have projected := all.unroll
    have agree : ∀ r ∈ rs, r.result = some [true] := fun r hr =>
      every _ (perm.mem_iff.mp (List.mem_map_of_mem hr))
    cases rs with
    | nil => contradiction
    | cons r rs =>
      obtain ⟨j,_,_,done⟩ := Played.step.mp projected.2.1
      have ok := (congrFun (Played.ret.mp done).1 ()).trans (agree r (by simp))
      change answer a j (Action.test (n := 1) v fun xs => xs.head?.any policy)
        ([env ()].mapM id) = some [true] at ok
      cases seen : env () with
      | none => rw [seen] at ok; contradiction
      | some d =>
        have eq : env = fun _ => some d := funext fun _ => seen
        subst env
        have pol : policy d = true := by
          simp [answer,Action.test,diff,Action.respond,List.mapM_cons] at ok
          exact (List.cons.inj (Option.some.inj ok)).1
        exact ⟨d,_,pol,⟨pre,mid,_,List.append_assoc .. |>.symm,start,projected,disjoint⟩,agree⟩

end Rounds.Execution

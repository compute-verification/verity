module

public import verity.protocols.Verity
public import security.Proofs.Protocols.Execution

/-! Partition the actual interaction into child runs. Interleaving rotates
    the continuations of actions and choices, never a local calculation. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds.Interleave
open Verity Verity.Dataflow Verity.Dataflow.Program
variable {D : Inputs} {I J O A B S X Y : Type}
local notation "P" => Protocol (Local D)
variable {V : Type} {m : Type → Type} [Monad m] [LawfulMonad m]
    (perform : ∀ {n}, Local D n → (Fin n → V) → m V)
    (compute : ∀ {n K}, WireFn n K → (Fin n → V) → m (Thunk (K → V)))
    (select : ∀ {K : Type}, (Unit → List (Σ n, Local D n)) → V →
      (Unit → m (K → V)) → (Unit → m (K → V)) → m (K → V))
local notation "runP" => foldActions perform compute select

omit [LawfulMonad m] in
private theorem foldActions_iterate (n : Nat) (p : P (S ⊕ X) (S ⊕ Y)) (x : Batch S n X → V) :
    runP (.scan n p) x = iterateM (n := n) (fun _ => runP p) x := rfl

omit [LawfulMonad m] in
private theorem peel (n : Nat) (step : P (S ⊕ X) (S ⊕ Y))
    (x : Batch S (n+1) X → V) :
    runP (.scan (n+1) step) x =
      runP (.let step (Sum.map id (fun b => (0,b))) (restOfScan step)) x := by
  rw [foldActions_scan]
  simp only [scanIndexed_succ, foldActions_let, foldActions_ret, restOfScan]
  simp only [foldActions_scanIndexed, foldActions_iterate]

private theorem assoc {A B C D : Type} (f : C → D) (g : B → C) (k : A → B) :
    (f ∘ g) ∘ k = f ∘ (g ∘ k) := rfl

private theorem continueWith (t : P (J ⊕ A) B) (a : I → J)
    (r : P (I ⊕ B) O) (x : J → V) (y : A → V) :
    runP (after r a t) (Sum.elim x y) =
      (runP t (Sum.elim x y) >>= fun w =>
        runP r (Sum.elim (x ∘ a) w)) := by
  rw [after, foldActions_let]
  simp only [Function.comp_id, foldActions_rewire, Sum.elim_comp_map]
  rfl

theorem run_front (p : P I O) (a : I → J) (x : J → V) :
    runP (front p a).program x = runP p (x ∘ a) := by
  induction p with
  | ret => rfl
  | annotate t => nomatch t
  | prim | branch => simp only [front, Front.program, foldActions_let, foldActions_ret, Sum.elim_comp_inr, bind_pure]
  | «let» p b r ip ir =>
    have h := ip (a ∘ b)
    rw [front, foldActions_let]
    split
    · rename_i out h1
      rw [h1, Front.program, foldActions_ret] at h
      rw [assoc, ← h, pure_bind, ir, Sum.comp_elim]
    · rename_i _ _ q c t h1
      rw [h1, Front.program, foldActions_let] at h
      rw [assoc, ← h, bind_assoc, Front.program, foldActions_let]
      simp only [continueWith]
  | scan n p ih =>
    cases n with
    | zero =>
      simp only [front, Front.program, foldActions_ret, foldActions_iterate, iterateM]
      congr 1
      funext i
      cases i with
      | inl => rfl
      | inr z => exact Fin.elim0 z.1
    | succ n =>
      have h := ih (a ∘ Sum.map id (fun b => (0,b)))
      rw [front]
      split
      case isFalse => simp only [Front.program, foldActions_let, foldActions_ret, Sum.elim_comp_inr, bind_pure]
      unfold beginScan
      split
      · simp only [Front.program, foldActions_let, foldActions_ret, Sum.elim_comp_inr, bind_pure]
      · rename_i _ _ q c t h1
        rw [h1, Front.program, foldActions_let] at h
        rw [peel, Front.program, foldActions_let, foldActions_let, assoc, ← h, bind_assoc]
        simp only [continueWith]

end Rounds.Interleave

namespace Rounds.Execution
open Verity
variable {I : Inputs} {X : Type}

structure ChildRun where
  log : Log
  result : Option Message

/-- One projection per child, in input order. Every occurrence counts,
    including repeated uses of the same graph. -/
def Projects (g : Answers I) (env : X → Option Message) (scope : Log) :
    List (Protocol (Local I) X Unit) → List ChildRun → Prop
  | [], [] => True
  | child :: gs, r :: rs =>
    r.log.Sublist scope ∧ Played g child env r.log (fun _ => r.result) ∧
      Projects g env scope gs rs
  | _, _ => False

namespace Projects
variable {g : Answers I} {env : X → Option Message} {ids : Log}
    {gs : List (Protocol (Local I) X Unit)} {rs : List ChildRun}

private theorem others {K : Type} {values : K → Option Message}
    (h : Projects g (Sum.elim env values) ids (gs.map (fun q => q.rewire Sum.inl)) rs) :
    Projects g env ids gs rs := by
  induction gs generalizing rs with
  | nil => cases rs <;> exact h
  | cons q qs ih =>
    cases rs with
    | nil => contradiction
    | cons s ss => exact ⟨h.1,by have t := Played.rewire.mp h.2.1; exact t,ih h.2.2⟩

private theorem rotate {K : Type} {head : Log} {values : K → Option Message} {p : Protocol (Local I) (X ⊕ K) Unit}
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

private theorem widen {h : Log} (ok : Projects g env ids gs rs) :
    Projects g env (h ++ ids) gs rs := by
  induction gs generalizing rs with
  | nil => cases rs <;> exact ok
  | cons p ps ih =>
    cases rs with
    | nil => contradiction
    | cons r rs => exact ⟨ok.1.trans (List.sublist_append_right ..),ok.2.1,ih ok.2.2⟩

private theorem inspect (p : Protocol (Local I) X Unit) (y : Unit → Option Message) :
    Played g p env ids y ↔ Played g (Interleave.front p id).program env ids y := by
  simp only [Played,replay,interactFlow,Interleave.run_front,Function.comp_id]

/-- An interleaving consumes disjoint subsequences of the log.
    Its results are a permutation of the children's designated results. -/
theorem weave {count fuel : Nat} {done : List X}
    {batch : Protocol (Local I) X (Fin count)} {outs : Fin count → Option Message}
    (ok : Interleave.weave count gs done fuel = .ok batch)
    (placed : Played g batch env ids outs) :
    ∃ rs, Projects g env ids gs rs ∧
      (rs.flatMap ChildRun.log).Perm ids ∧
      (done.map env ++ rs.map ChildRun.result).Perm (List.ofFn outs) := by
  induction fuel generalizing X ids batch env gs done with
  | zero => contradiction
  | succ fuel ih =>
    cases gs with
    | nil =>
      simp only [Interleave.weave] at ok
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
      cases qs with
      | nil =>
        simp only [Interleave.weave,Bind.bind,Except.bind] at ok
        split at ok <;> try contradiction
        rename_i next built
        cases ok
        obtain ⟨l,u,z,rfl,read,sub⟩ := Played.binding.mp placed
        obtain ⟨rs,all,disjoint,perm⟩ := ih built sub
        cases rs with
        | cons => contradiction
        | nil =>
          have empty : u = [] := List.Perm.eq_nil disjoint.symm
          subst u
          rw [List.append_nil]
          refine ⟨[⟨l,z ()⟩],⟨.refl _,read,trivial⟩,?_,?_⟩
          · simp
          · simp only [List.map_map,List.map_cons,List.map_nil,List.append_nil,Sum.elim_comp_inl] at perm ⊢
            exact List.perm_middle.trans (by rw [List.append_nil]; exact perm)
      | cons other tail =>
        simp only [Interleave.weave] at ok
        cases h : Interleave.front q id with
        | done refs =>
          rw [h] at ok
          obtain ⟨rs,rest,disjoint,perm⟩ := ih ok placed
          refine ⟨⟨[],env (refs ())⟩ :: rs,⟨List.nil_sublist _,?_,rest⟩,disjoint,List.perm_middle.trans perm⟩
          rw [inspect,h,Interleave.Front.program]
          exact Played.ret.mpr ⟨rfl,rfl⟩
        | next op args rest =>
          rw [h] at ok
          simp only [Bind.bind,Except.bind] at ok
          split at ok <;> try contradiction
          rename_i next built
          cases ok
          obtain ⟨l,u,z,rfl,read,sub⟩ := Played.binding.mp placed
          obtain ⟨rs,all,disjoint,perm⟩ := ih built sub
          split at all
          · obtain ⟨r,others,rfl,subset,located,siblings⟩ := rotate (gs := other :: tail) (head := l) all
            refine ⟨⟨l ++ r.log,r.result⟩ :: others,
              ⟨List.Sublist.append (.refl _) subset,?_,siblings⟩,?_,?_⟩
            · rw [inspect,h,Interleave.Front.program]
              exact Played.binding.mpr ⟨l,_,z,rfl,read,located⟩
            · simp only [List.flatMap_append,List.flatMap_cons,List.flatMap_nil,List.append_nil,List.append_assoc] at disjoint ⊢
              exact List.Perm.append_left _ (List.perm_append_comm.trans disjoint)
            · simp only [List.map_map,List.map_append,List.map_cons,List.map_nil] at perm ⊢
              exact (List.Perm.append_left _ List.perm_append_comm).trans perm
          · cases rs with
            | nil => contradiction
            | cons r rs =>
              refine ⟨⟨l ++ r.log,r.result⟩ :: rs,
                ⟨List.Sublist.append (.refl _) all.1,?_,widen (others (gs := other :: tail) all.2.2)⟩,?_,?_⟩
              · rw [inspect,h,Interleave.Front.program]
                exact Played.binding.mpr ⟨l,_,z,rfl,read,all.2.1⟩
              · simp only [List.flatMap_cons,List.append_assoc]
                exact List.Perm.append_left l disjoint
              · simp only [List.map_map] at perm
                exact perm
end Projects

theorem Projects.length {g : Answers I} {env : X → Option Message} {ids : Log}
    {gs : List (Protocol (Local I) X Unit)} {rs : List ChildRun}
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
def Checked (a : Answers I) (decl : Protocol (Local I) (Fin 0) Unit) (parts : List (Protocol (Local I) (Fin 1) Unit))
    (h : Log) (d : Message) (rs : List ChildRun) : Prop :=
  ∃ pre mid last, h = pre ++ mid ++ [last] ∧
    Played a decl Fin.elim0 pre (fun _ => some d) ∧
    Projects a (fun _ => some d) mid parts rs ∧ (rs.flatMap ChildRun.log).Perm mid

theorem accepted {g : Protocol (Local I) (Fin 0) Unit} {v : Party} {decl : Protocol (Local I) (Fin 0) Unit}
    {policy : Message → Bool} {proof : Protocol (Local I) (Fin 1) Unit} {accounts : List (Protocol (Local I) (Fin 1) Unit)}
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
    change answer a i (Local.all (n := (policyCheck (I := I) v policy :: proof :: accounts).length) v) ((List.ofFn outs).mapM id) = some [true] at yes
    have every : ∀ y ∈ List.ofFn outs, y = some [true] := by
      cases read : (List.ofFn outs).mapM id with
      | none => rw [read] at yes; contradiction
      | some xs =>
        rw [read] at yes
        simp only [answer,Local.all,Option.bind_eq_bind,Option.bind_some,beq_eq_false_iff_ne.mpr diff] at yes
        exact read_true read yes
    unfold parallelChecks at made
    split at made <;> try contradiction
    obtain ⟨rs,projected,disjoint,perm⟩ := Projects.weave made body
    have agree : ∀ r ∈ rs, r.result = some [true] := fun r hr =>
      every _ (perm.mem_iff.mp (List.mem_map_of_mem hr))
    cases rs with
    | nil => contradiction
    | cons r rs =>
      obtain ⟨j,_,_,done⟩ := Played.step.mp projected.2.1
      have ok := (congrFun (Played.ret.mp done).1 ()).trans (agree r (by simp))
      change answer a j (Local.test (n := 1) v fun xs => xs.head?.any policy)
        ([env ()].mapM id) = some [true] at ok
      cases seen : env () with
      | none => rw [seen] at ok; contradiction
      | some d =>
        have eq : env = fun _ => some d := funext fun _ => seen
        subst env
        have pol : policy d = true := by
          simp [answer,Local.test,diff,Local.respond,List.mapM_cons] at ok
          exact (List.cons.inj (Option.some.inj ok)).1
        exact ⟨d,_,pol,⟨pre,mid,_,List.append_assoc .. |>.symm,start,projected,disjoint⟩,agree⟩

end Rounds.Execution

import verity.protocols.Verity
import security.Proofs.Protocols.Dataflow
import security.Proofs.Conjunction

/-! Project a lowered graph back onto its children. Reading the schedule
    checks each round itself, including its party, request and dependencies.
    There is no assumption about the provider or the prover's replies. -/
set_option autoImplicit false
namespace Rounds
open Verity

variable {I : Inputs} {X Y Z : Type} {n : Nat}
private abbrev Cursor := StateT (List Nat) Option

open Classical in
private noncomputable def consume (g : Protocol I) {k : Nat} (op : Action I k)
    (args : Fin k → Nat) : Cursor Nat := fun ids => do
  let i :: rest := ids | none
  guard (g.unmark[i]? = some (op.wire args))
  return (i,rest)

private def localWork {n : Nat} {k : Type} (_ : WireFn n k) (_ : Fin n → Nat) :
    Cursor (Thunk (k → Nat)) := fun _ => none

private def unresolved {k : Nat} (_ : Unit → List (Σ n, Action I n)) (_ : Nat)
    (_ _ : Unit → Cursor (Fin k → Nat)) : Cursor (Fin k → Nat) := fun _ => none

/-- Each operation occupies its next assigned position, taking references
    only from the current scope. The remaining positions belong to the caller. -/
def Placed (g : Protocol I) (p : Dataflow (Action I) WireFn X Y)
    (env : X → Nat) (ids : List Nat) (out : Y → Nat) (rest : List Nat) : Prop :=
  (p.foldM (consume g) localWork unresolved env).run ids = some (out,rest)

namespace Placed
variable {g : Protocol I} {p : Dataflow (Action I) WireFn X Y}
  {env : X → Nat} {out : Y → Nat} {ids tail : List Nat}

theorem ret {refs : Y → X} :
    Placed g (.ret refs) env ids out tail ↔ env ∘ refs = out ∧ ids = tail := by
  simp [Placed,Dataflow.foldM]

theorem step {k : Nat} {op : Action I k} {args : Fin k → X}
    {q : Dataflow (Action I) WireFn (X ⊕ Unit) Y} :
    Placed g (.apply op args q) env ids out tail ↔
      ∃ j js, ids = j :: js ∧ g.unmark[j]? = some (op.wire (env ∘ args)) ∧
        Placed g q (Sum.elim env (fun _ => j)) js out tail := by
  classical
  simp only [Placed,Dataflow.foldM,StateT.run_bind]
  cases ids <;> simp [consume,StateT.run,guard]
  split <;> simp_all [and_assoc,Option.bind,failure]

theorem rewire {f : X → Z} {z : Z → Nat} :
    Placed g (p.rewire f) z ids out tail ↔ Placed g p (z ∘ f) ids out tail := by
  simp only [Placed, Dataflow.foldM_rewire]

theorem plug {q : Dataflow (Action I) WireFn (X ⊕ Y) Z} {res : Z → Nat} :
    Placed g (p.plug q) env ids res tail ↔
      ∃ y js, Placed g p env ids y js ∧ Placed g q (Sum.elim env y) js res tail := by
  simp [Placed,Dataflow.foldM_plug,StateT.run_bind,Option.bind_eq_some_iff]

theorem unroll : Placed g p.unrollLoops env ids out tail ↔ Placed g p env ids out tail := by
  simp only [Placed, Dataflow.foldM_unrollLoops]

private theorem emit {k : Nat} {xs : X → Fin k} {rs : Protocol I}
    (built : scheduleFlat p (fun op => op.wire) k xs = some (rs,out))
    (atRound : ∀ i, i < rs.length → g.unmark[k+i]? = rs.unmark[i]?) :
    Placed g p (Fin.val ∘ xs) (List.range' k rs.length) out [] := by
  induction p generalizing k rs with
  | ret refs =>
    simp [scheduleFlat] at built
    obtain ⟨rfl,rfl⟩ := built
    exact ret.mpr ⟨rfl,rfl⟩
  | cond | loop | letMany => simp [scheduleFlat] at built
  | apply op args rest ih =>
    simp only [scheduleFlat,Option.bind_eq_bind,Option.bind_eq_some_iff] at built
    obtain ⟨⟨gs,ys⟩,eq,e⟩ := built
    simp at e
    obtain ⟨rfl,rfl⟩ := e
    rw [List.length_cons,List.range'_succ]
    refine step.mpr ⟨k,_,rfl,by simpa [Protocol.unmark,Action.wire,Function.comp_def] using atRound 0 (by simp),?_⟩
    have sub := ih eq (by
      intro i hi
      rw [show k+1+i = k+(i+1) by omega]
      simpa [Protocol.unmark,Action.wire,Function.comp_def] using atRound (i+1) (by simp [hi]))
    rwa [show Fin.val ∘ Sum.elim (Fin.castSucc ∘ xs) (fun _ : Unit => Fin.last k) =
      Sum.elim (Fin.val ∘ xs) (fun _ => k) by funext i; cases i <;> rfl] at sub

theorem lower {p : Graph I 0} (built : Rounds.lower p = .ok g) :
    ∃ j, g.outputs = [j] ∧ Placed g p Fin.elim0 (List.range' 0 g.length) (fun _ => j) [] := by
  unfold Rounds.lower at built
  cases eq : schedule p (fun op => op) 0 id with
  | none => rw [eq] at built; contradiction
  | some pair =>
    rcases pair with ⟨rs,out⟩
    rw [eq] at built
    change (Except.ok (mark rs (out ())) : Except String _) = .ok g at built
    cases built
    obtain ⟨_,lt⟩ := schedule_valid p (fun op => op) id eq
    refine ⟨out (),marked_output rs _ (by simpa using lt ()),?_⟩
    rw [show (mark rs (out ())).length = rs.length by simp [mark],
      show (Fin.elim0 : Fin 0 → Nat) = Fin.val ∘ (id : Fin 0 → Fin 0) from funext fun i => Fin.elim0 i,
      ← unroll]
    apply emit eq
    intro i hi
    obtain ⟨r,hr⟩ : ∃ r, rs[i]? = some r := ⟨_,List.getElem?_eq_getElem hi⟩
    simp [Protocol.unmark,mark,List.getElem?_zipIdx,hr]

open Dataflow in
private theorem iterSuffix {S : Type} {n : Nat}
    {body : Fin n → Dataflow (Action I) WireFn (S ⊕ X) (S ⊕ Y)}
    (ih : ∀ i {env out ids rest}, Placed g (body i) env ids out rest → rest <:+ ids)
    {env : Batch S n X → Nat} {out : Batch S n Y → Nat}
    (h : (iterateM (fun i => foldM (consume g) localWork unresolved (body i)) env).run ids = some (out,tail)) :
    tail <:+ ids := by
  induction n generalizing ids with
  | zero =>
    simp [iterateM] at h
    exact h.2 ▸ List.suffix_refl _
  | succ n step =>
    simp only [iterateM,StateT.run_bind,Option.bind_eq_bind,Option.bind_eq_some_iff] at h
    obtain ⟨⟨_,_⟩,first,⟨_,_⟩,rest,last⟩ := h
    simp at last
    cases last.2
    exact (step (body := fun i => body i.succ) (fun i => ih i.succ) rest).trans (ih 0 first)

theorem suffix (h : Placed g p env ids out tail) : tail <:+ ids := by
  induction p generalizing ids tail with
  | ret =>
    rw [(ret.mp h).2]
    exact List.suffix_refl _
  | apply _ _ _ ih =>
    obtain ⟨j,js,rfl,_,sub⟩ := step.mp h
    exact (ih sub).trans ⟨[j],rfl⟩
  | cond | letMany =>
    simp only [Placed,Dataflow.foldM,StateT.run_bind] at h
    contradiction
  | loop body _ _ it ih =>
    simp only [Placed,Dataflow.foldM,StateT.run_bind,Option.bind_eq_bind,Option.bind_eq_some_iff] at h
    obtain ⟨⟨_,_⟩,first,rest⟩ := h
    exact (ih rest).trans (iterSuffix (body := body) (fun i {_ _ _ _} => it i) first)

end Placed

/-- Positions of one child in a period, in the child's own order. -/
structure Projection where
  positions : List Nat
  result : Nat

/-- One projection per child, in input order. Every occurrence counts,
    including repeated uses of the same graph. -/
def Projects (g : Protocol I) (env : X → Nat) (scope : List Nat) :
    List (Dataflow (Action I) WireFn X Unit) → List Projection → Prop
  | [], [] => True
  | child :: gs, r :: rs =>
    r.positions.Sublist scope ∧ Placed g child env r.positions (fun _ => r.result) [] ∧
      Projects g env scope gs rs
  | _, _ => False

namespace Projects
variable {g : Protocol I} {env : X → Nat} {ids : List Nat}
    {gs : List (Dataflow (Action I) WireFn X Unit)} {rs : List Projection}

theorem unroll (h : Projects g env ids (gs.map Dataflow.unrollLoops) rs) :
    Projects g env ids gs rs := by
  induction gs generalizing rs with
  | nil => exact h
  | cons p ps ih =>
    cases rs with
    | nil => contradiction
    | cons r rs => exact ⟨h.1,Placed.unroll.mp h.2.1,ih h.2.2⟩

private theorem rotate {j : Nat} {p : Dataflow (Action I) WireFn (X ⊕ Unit) Unit}
    (h : Projects g (Sum.elim env (fun _ => j)) ids
      (gs.map (fun q => q.rewire Sum.inl) ++ [p]) rs) :
    ∃ r others, rs = others ++ [r] ∧ r.positions.Sublist ids ∧
      Placed g p (Sum.elim env (fun _ => j)) r.positions (fun _ => r.result) [] ∧
      Projects g env (j :: ids) gs others := by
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
      have next := Placed.rewire.mp h.2.1
      exact ⟨r,s :: others,rfl,sub,atR,h.1.cons j,next,rest⟩

/-- An interleaving consumes disjoint subsequences of the schedule.
    Its results are a permutation of the children's designated results. -/
theorem weave {v : Party} {count fuel : Nat} {owner : X → Option Party} {done : List X}
    {batch : Dataflow (Action I) WireFn X (Fin count)} {outs : Fin count → Nat} {tail : List Nat}
    (ok : weaveChecks v count owner gs done fuel = .ok batch)
    (placed : Placed g batch env ids outs tail) :
    ∃ used rs, ids = used ++ tail ∧ Projects g env used gs rs ∧
      (rs.flatMap Projection.positions).Perm used ∧
      (done.map env ++ rs.map Projection.result).Perm (List.ofFn outs) := by
  induction fuel generalizing X ids batch env owner gs done with
  | zero => contradiction
  | succ fuel ih =>
    cases gs with
    | nil =>
      simp only [weaveChecks] at ok
      split at ok <;> try contradiction
      rename_i len
      cases ok
      obtain ⟨rfl,rfl⟩ := Placed.ret.mp placed
      refine ⟨[],[],rfl,trivial,.refl _,?_⟩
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
        obtain ⟨used,rs,eq,rest,disjoint,perm⟩ := ih ok placed
        refine ⟨used,⟨[],env (refs ())⟩ :: rs,eq,⟨List.nil_sublist _,Placed.ret.mpr ⟨?_,rfl⟩,rest⟩,disjoint,?_⟩
        · rfl
        · exact List.perm_middle.trans perm
      | loop => contradiction
      | cond b t e rest | letMany _ _ rest =>
        simp only [weaveChecks,Bind.bind,Except.bind] at ok
        split at ok <;> try contradiction
        cases ok
        simp only [Placed,Dataflow.foldM,StateT.run_bind] at placed
        contradiction
      | apply op args rest =>
        simp only [weaveChecks,Bind.bind,Except.bind] at ok
        split at ok <;> try contradiction
        rename_i next built
        cases ok
        obtain ⟨j,js,rfl,wire,sub⟩ := Placed.step.mp placed
        obtain ⟨used,rs,rfl,all,disjoint,perm⟩ := ih built sub
        obtain ⟨r,others,rfl,subset,located,siblings⟩ := rotate all
        refine ⟨j :: used,⟨j :: r.positions,r.result⟩ :: others,rfl,
          ⟨subset.cons_cons _,Placed.step.mpr ⟨j,_,rfl,wire,located⟩,siblings⟩,?_,?_⟩
        · simp only [List.flatMap_append,List.flatMap_cons,List.flatMap_nil,List.append_nil] at disjoint ⊢
          exact .cons j (List.perm_append_comm.trans disjoint)
        · simp only [List.map_map, List.map_append, List.map_cons,List.map_nil] at perm ⊢
          exact (List.Perm.append_left _ List.perm_append_comm).trans perm

end Projects

theorem Projects.length {g : Protocol I} {env : X → Nat} {ids : List Nat}
    {gs : List (Dataflow (Action I) WireFn X Unit)} {rs : List Projection}
    (h : Projects g env ids gs rs) : rs.length = gs.length := by
  induction gs generalizing rs with
  | nil => cases rs <;> first | rfl | contradiction
  | cons p ps ih =>
    cases rs with
    | nil => contradiction
    | cons => exact congrArg Nat.succ (ih h.2.2)

/-- The fixed addresses used by a period. The children receive only d.
    Their positions partition the middle of the schedule. -/
structure Layout (g : Protocol I) (v : Party) (declaration : Graph I 0)
    (children : List (Graph I 1)) where
  d : Nat
  finalId : Nat
  projections : List Projection
  before : List Nat
  used : List Nat
  args : List Nat
  ordered : before ++ (used ++ [finalId]) = List.range' 0 g.length
  declared : Placed g declaration Fin.elim0 (List.range' 0 g.length) (fun _ => d) (used ++ [finalId])
  projected : Projects g (fun _ => d) used children projections
  partition : (projections.flatMap Projection.positions).Perm used
  results : (projections.map Projection.result).Perm args
  joined : g.unmark[finalId]? = some ⟨v,args,.none,fun _ => Protocol.andBits,false⟩
  only : g.outputs = [finalId]

theorem period_layout {g : Protocol I} {v : Party} {decl : Graph I 0}
    {policy : Message → Bool} {proof : Graph I 1} {accounts : List (Graph I 1)}
    (built : (period v decl policy proof accounts).bind lower = .ok g) :
    Nonempty (Layout g v decl (policyCheck v policy :: proof :: accounts)) := by
  cases made : parallelChecks v (policyCheck (I := I) v policy :: proof :: accounts) with
  | error e =>
    simp [period,allChecks,made,Bind.bind,Except.bind] at built
  | ok batch =>
    simp [period,allChecks,made,Bind.bind,Except.bind,pure,Except.pure] at built
    unfold parallelChecks at made
    obtain ⟨j,only,placed⟩ := Placed.lower built
    obtain ⟨env,ids,start,tail⟩ := Placed.plug.mp placed
    obtain ⟨outs,js,mid,last⟩ := Placed.plug.mp (Placed.rewire.mp tail)
    obtain ⟨i,more,rfl,wire,finish⟩ := Placed.step.mp last
    obtain ⟨out,rfl⟩ := Placed.ret.mp finish
    have ij : i = j := congrFun out ()
    subst i
    obtain ⟨used,rs,rfl,all,disjoint,perm⟩ := Projects.weave made mid
    obtain ⟨pre,eq⟩ := start.suffix
    exact ⟨env (),j,rs,pre,used,List.ofFn outs,eq,start,all.unroll,disjoint,perm,wire,only⟩

theorem Protocol.at_unmark {g : Protocol I} {i : Nat} {r : Round I}
    (h : g.unmark[i]? = some r) : ∃ b, g[i]? = some {r with output := b} := by
  simp only [Protocol.unmark,List.getElem?_map] at h
  obtain ⟨s,atS,rfl⟩ := Option.map_eq_some_iff.mp h
  exact ⟨s.output,atS⟩

open Verity.Properties in
/-- Even with arbitrary prover replies, all children approved the same
    declaration in this history. No fresh run of a child is used. -/
theorem Layout.accepted {g : Protocol I} {p v : Party} {decl : Graph I 0}
    {policy : Message → Bool} {children : List (Graph I 1)}
    (l : Layout g v decl (policyCheck v policy :: children))
    {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t : RunInputs I n)
    (yes : (observe eval g p v 0 P t).verdict = some true) :
    ∃ m msg, Program.play g p t.input t.reply = .ok m ∧ m[l.d]?.join = some msg ∧
      policy msg = true ∧ ∀ r ∈ l.projections, m[r.result]?.join = some [true] := by
  obtain ⟨j,m,selected,ran,pos⟩ := positive eval P t yes
  obtain ⟨label,wire⟩ := Protocol.at_unmark l.joined
  have diff : p ≠ v := by
    intro eq
    simp [Verity.Properties.decision,eq,guard] at selected
    contradiction
  have idx : j = l.finalId := by
    simp [Verity.Properties.decision,diff,guard,l.only,wire] at selected
    exact selected.symm
  subst j
  have all := conjuncts t ran diff.symm wire pos
  have every : ∀ r ∈ l.projections, m[r.result]?.join = some [true] := fun r hr =>
    all _ (l.results.mem_iff.mp (List.mem_map_of_mem hr))
  have h := l.projected
  cases eq : l.projections with
  | nil => rw [eq] at h; contradiction
  | cons r rs =>
    rw [eq] at h
    obtain ⟨i,_,_,test,done⟩ := Placed.step.mp h.2.1
    have ix : i = r.result := congrFun (Placed.ret.mp done).1 ()
    subst i
    obtain ⟨_,check⟩ := Protocol.at_unmark test
    obtain ⟨xs,read,ok⟩ := answered t ran check diff.symm (every r (by simp [eq]))
    change [l.d].mapM (fun j => m[j]?.join) = some xs at read
    change some [xs.head?.any policy] = some [true] at ok
    cases seen : m[l.d]?.join <;> simp [List.mapM_cons,seen] at read
    subst xs
    exact ⟨m,_,ran,seen,(List.cons.inj (Option.some.inj ok)).1,eq ▸ every⟩

end Rounds

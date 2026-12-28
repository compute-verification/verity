import evidence.Constructions.Flock.Verifier.Decision

/-! How many steps an accepted evaluation runs, from the graph alone. The
    two arms of the one conditional, a Merkle level's, have one step each. -/
set_option autoImplicit false
namespace Verity.Local

/-- The steps an evaluation runs when it is not refused: a conditional runs
    its longer arm at most. -/
def workOf {Op : Nat → Type _} {W : Nat → Type → Type} {I O : Type} : Dataflow Op W I O → Nat
  | .ret _ => 0
  | .apply _ _ rest => 1 + workOf rest
  | .letMany _ _ rest => workOf rest
  | .cond _ t e rest => max (workOf t) (workOf e) + workOf rest
  | .loop (n := n) body _ rest => ((List.finRange n).map fun i => workOf (body i)).sum + workOf rest

section Laws
variable {Op : Nat → Type _} {W : Nat → Type → Type} {I J O : Type}

theorem work_rewire (p : Dataflow Op W I O) (f : I → J) : workOf (p.rewire f) = workOf p := by
  induction p generalizing J <;> simp_all [Dataflow.rewire,workOf]

theorem work_pipe (p : Dataflow Op W I J) (q : Dataflow Op W J O) : workOf (p.pipe q) = workOf p + workOf q := by
  induction p <;> simp_all [Dataflow.pipe,workOf,work_rewire,Nat.add_assoc]

theorem work_plug (p : Dataflow Op W I J) (q : Dataflow Op W (I ⊕ J) O) : workOf (p.plug q) = workOf p + workOf q := by
  induction p generalizing O <;> simp_all [Dataflow.plug,workOf,work_rewire,Nat.add_assoc]

variable {K S X Y R : Type} {ty : K → Type} [DecidableEq I]

omit [DecidableEq I] in
theorem work_ret (refs : O → I) : workOf (Dataflow.ret refs : Flow ty I O) = 0 := rfl

theorem work_bind {n : Nat} (w : I) (s : Step ty n) (args : Vector I n) (rest : Flow ty I O) :
    workOf (Flow.bind w s args rest) = 1 + workOf rest := by
  simp [Flow.bind,workOf,work_rewire]

omit [DecidableEq I] in
theorem work_sub (p : Flow ty J R) (reads : J → I) (out : I → Option R) (rest : Flow ty I O) :
    workOf (Flow.sub p reads out rest) = workOf p + workOf rest := by
  simp [Flow.sub,work_plug,work_rewire]

theorem work_choose (w test : I) (yes no : Flow ty I Unit) (rest : Flow ty I O) :
    workOf (Flow.choose w test yes no rest) = max (workOf yes) (workOf no) + workOf rest := by
  simp [Flow.choose,workOf,work_pipe,work_rewire]

theorem work_rounds {n : Nat} (body : Fin n → Flow ty J S) (reads : J → S ⊕ I) (carry : S → I)
    (back : I → Option S) (rest : Flow ty I O) :
    workOf (Flow.rounds body reads carry back rest) =
      ((List.finRange n).map fun i => workOf (body i)).sum + workOf rest := by
  simp [Flow.rounds,Flow.loop,workOf,work_pipe,work_rewire]

/-- A loop whose bodies all have the same work. -/
theorem work_same {n : Nat} (f : Fin n → Nat) (k : Nat) (same : ∀ i, f i = k) : ((List.finRange n).map f).sum = n*k := by
  simp [show f = fun _ => k from funext same,List.map_const']
end Laws
end Verity.Local

namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local

variable (v : Variant)

/-- A round of either sumcheck. -/
theorem round_work (s : Sumcheck v.Value) (i : Nat) : workOf (roundFlow v s i) = 6 := by
  simp only [roundFlow,split,work_bind,work_ret]

theorem sumcheck_work (h : Held v.Value) (st : Reducing) :
    workOf (sumcheckFlow v h st) = 25 + 6*(st.m - 6) + 6*(st.kLog - 6) := by
  simp only [sumcheckFlow,split,work_bind,work_ret,work_rounds,work_same _ _ fun _ => round_work v _ _]
  omega

/-- The ring switch: 7 steps, and 10 a claim. -/
theorem ringSwitch_work (n : Nat) : workOf (ringSwitchFlow v n) = 7 + 10*n := by
  have claim : ∀ k, workOf (claimFlow v k) = 10 := fun k => by simp only [claimFlow,split,work_bind,work_ret]
  simp only [ringSwitchFlow,split,work_bind,work_ret,work_rounds,work_same _ _ fun _ => claim _]
  omega

/-- A Merkle level: the sibling, the side, one node, the index above. -/
theorem level_work (ms : MerkleScheme) (i : Nat) : workOf (levelFlow v ms i) = 4 := by
  simp [levelFlow,nodeFlow,work_bind,work_choose,work_ret]

/-- A query climbs w levels. -/
theorem query_work (ms : MerkleScheme) (w lanes j : Nat) : workOf (queryFlow v ms w lanes j) = 7 + 4*w := by
  simp only [queryFlow,pathFlow,work_bind,work_ret,work_rounds,work_same _ _ fun _ => level_work v ms _]
  omega

theorem merkle_work (ms : MerkleScheme) (c d lanes n : Nat) :
    workOf (merkleFlow v ms c d lanes n) = 2 + n*(7 + 4*(d-c)) := by
  simp only [merkleFlow,work_bind,work_ret,work_rounds,work_same _ _ fun _ => query_work v ms _ _ _]
  omega

theorem lanes_work {O : Type} (hide : v.Proof → Option _root_.Flock.Zk.Level0) (n : Nat) (last : Nat → Bool)
    (rest : Flow (Kind.type v) OpeningWire O) : workOf (lanesFlow v hide n last rest) = 1 + 3*n + workOf rest := by
  have lane : ∀ b, workOf (laneFlow v hide b) = 3 := fun b => by simp only [laneFlow,work_bind,work_ret]
  simp only [lanesFlow,work_bind,work_rounds,work_same _ _ fun _ => lane _]
  omega

/-- A level's queries and their paths. -/
def levelQueries (lv : Level) : Nat := 10 + queryCount lv*(7 + 4*(lv.d - lv.cap))

theorem queries_work (ms : MerkleScheme) (lv : Level) (lanes : Nat) (width : Array F128 → Nat) :
    workOf (queriesFlow v ms lv lanes width) = levelQueries lv := by
  simp only [queriesFlow,work_bind,work_ret,work_sub,merkle_work,levelQueries]
  omega

/-- A level above 0, and one more test below the last. -/
theorem levels_work (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (i : Nat) :
    workOf (levelsFlow v ms sch i) =
      if i + 1 < sch.levels.size - 1 then 20 + levelQueries (lvl sch (i+1))
      else 19 + levelQueries (lvl sch (sch.levels.size - 1)) := by
  simp only [levelsFlow,work_bind,lanes_work]
  split <;> simp only [advance,openLevel,batchSum,work_bind,work_ret,work_sub,queries_work] <;> omega

/-- The final check: 8 steps, 4 a sample, 6 a level and 3 a query. -/
theorem settle_work (sch : _root_.Flock.Schedule) : workOf (settleFlow v sch) =
    8 + 4*oodCount sch + ((List.finRange (rowCount sch)).map fun c => 6 + 3*queryCount (lvl sch c.val)).sum := by
  have sample : ∀ ext i, workOf (sampleFlow v ext i) = 4 := fun ext i => by simp only [sampleFlow,work_bind,work_ret]
  have row : ∀ ext j, workOf (rowFlow v ext j) = 3 := fun ext j => by simp only [rowFlow,work_bind,work_ret]
  have rows : ∀ ext n c, workOf (rowsFlow v ext n c) = 6 + 3*n := fun ext n c => by
    simp only [rowsFlow,work_bind,work_ret,work_rounds,work_same _ _ fun _ => row _ _]
    omega
  simp only [settleFlow,work_bind,work_ret,work_rounds,work_same _ _ fun _ => sample _ _,rows]
  omega

/-- The opening: level 0, then the levels above. -/
theorem opening_work (ms : MerkleScheme) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    workOf (openingFlow v ms sch r) = 9 + workOf (settleFlow v sch.1) + 3*sch.1.k0 + levelQueries (lvl sch.1 0) +
      ((List.finRange (sch.1.levels.size - 1)).map fun i =>
        if i.val + 1 < sch.1.levels.size - 1 then 20 + levelQueries (lvl sch.1 (i.val+1))
        else 19 + levelQueries (lvl sch.1 (sch.1.levels.size - 1))).sum := by
  simp only [openingFlow,advance,openLevel,batchSum,work_bind,work_ret,work_sub,lanes_work,queries_work,work_rounds,
    levels_work]
  omega

/-- An opened column: 7 steps, and 4 a level of its path. -/
theorem column_work (lay : _root_.Flock.Zk.PadLayout) (k : Nat) :
    workOf (columnFlow v lay k) = 7 + 4*innerDepth lay := by
  simp only [columnFlow,pathFlow,work_bind,work_ret,work_rounds,work_same _ _ fun _ => level_work v _ _]
  omega

/-- The inner proof: 21 steps, and its columns. -/
theorem close_work (c : Closing v.Proof v.Value) (st : Setup) (sch : _root_.Flock.Schedule) :
    workOf (closeFlow v c st sch) = 21 + _root_.Flock.Zk.Q*(7 + 4*innerDepth (c.layout st sch)) := by
  simp only [closeFlow,split,work_bind,work_ret,work_rounds,work_same _ _ fun _ => column_work v _ _]
  omega

/-- The steps that end a repetition. -/
def endingWork (st : Setup) (sch : _root_.Flock.Schedule) : Nat :=
  match v.closing with
  | none => 0
  | some c => 21 + _root_.Flock.Zk.Q*(7 + 4*innerDepth (c.layout st sch))

theorem ending_work {O : Type} (st : Setup) (sch : _root_.Flock.Schedule) (rest : Flow (Kind.type v) RepWire O) :
    workOf (ending v st sch rest) = endingWork v st sch + workOf rest := by
  unfold ending endingWork
  split
  · rename_i h; simp only [h,Nat.zero_add]
  · rename_i h; simp only [h,work_sub,close_work]

/-- One repetition: nine steps around its subgraphs. -/
theorem rep_work (links : Nat) (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    workOf (rep v links spec st sch r) = 9 + workOf (sumcheckFlow v (v.held st sch.1) (v.reducing st)) +
      workOf (ringSwitchFlow v (2 + links)) + workOf (openingFlow v st.merkle sch r) +
      endingWork v st sch.1 := by
  simp only [rep,ending_work,work_bind,work_ret,work_sub]
  omega

end Verity.Flock.Argument.Verifier

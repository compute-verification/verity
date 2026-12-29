import evidence.Constructions.Flock.Verifier.Runs
import evidence.Constructions.Flock.Verifier.Decision

/-! The decision's steps, graph by graph. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local

variable (v : Variant)

/-- A round of either sumcheck. -/
theorem round_work (s : Sumcheck v.Value) (i : Nat) : workOf (roundFlow v s i) = 6 := by
  simp only [roundFlow,Flow.bind2,work_bind,work_ret]

theorem sumcheck_work (h : Held v.Value) (st : Reducing) :
    workOf (sumcheckFlow v h st) = 25 + 6*(st.m - 6) + 6*(st.kLog - 6) := by
  simp only [sumcheckFlow,Flow.bind2,work_bind,work_ret,work_rounds,work_same _ _ fun _ => round_work v _ _]
  omega

/-- The ring switch: 7 steps, and 10 a claim. -/
theorem ringSwitch_work (n : Nat) : workOf (ringSwitchFlow v n) = 7 + 10*n := by
  have claim : ∀ k, workOf (claimFlow v k) = 10 := fun k => by simp only [claimFlow,Flow.bind2,work_bind,work_ret]
  simp only [ringSwitchFlow,Flow.bind2,work_bind,work_ret,work_rounds,work_same _ _ fun _ => claim _]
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
  have lane : ∀ b, workOf (laneFlow v hide b) = 3 := fun b => by simp only [laneFlow,Flow.bind2,work_bind,work_ret]
  simp only [lanesFlow,work_bind,work_rounds,work_same _ _ fun _ => lane _]
  omega

/-- A level's queries and their paths, and the rows' sum. -/
def levelQueries (lv : Level) : Nat := 12 + queryCount lv*(7 + 4*(lv.d - lv.cap)) + 3*lv.q

theorem queries_work (ms : MerkleScheme) (lv : Level) (lanes : Nat) (width : Array F128 → Nat) :
    workOf (queriesFlow v ms lv lanes width) = levelQueries lv := by
  have row : ∀ j, workOf (enforcedRow v width j) = 3 := fun j => by simp only [enforcedRow,work_bind,work_ret]
  simp only [queriesFlow,Flow.fold,Flow.bind2,work_bind,work_ret,work_sub,work_rounds,work_same _ _ fun _ => row _,merkle_work,levelQueries]
  omega

theorem advances_work {O : Type} (name : String) (n : Nat) (x : LigeritoProof → Nat → LM Unit)
    (rest : Flow (Kind.type v) OpeningWire O) : workOf (advances v name n x rest) = n + workOf rest := by
  simp only [advances,Flow.fold,advance,work_bind,work_ret,work_rounds,work_same _ _ fun _ => rfl]
  omega

theorem next_work {O : Type} (cap : LigeritoProof → Array ByteArray) (dim level : Nat)
    (rest : Flow (Kind.type v) OpeningWire O) : workOf (nextFlow v cap dim level rest) = 3 + workOf rest := by
  simp only [nextFlow,advance,work_bind,advances_work]
  omega

theorem word_work {O : Type} (ext : Nat) (rest : Flow (Kind.type v) OpeningWire O) :
    workOf (wordFlow v ext rest) = 2 + 2 ^ (ext + 1) + workOf rest := by
  simp only [wordFlow,work_bind,advances_work]
  omega

/-- The steps of a hidden level 0's own lanes. -/
def hiddenWork (hides : Bool) (lv : Level) : Nat := if hides then 4 + 3*queryCount lv else 0

theorem hidden_work {O : Type} (lv : Level) (r : Nat) (rest : Flow (Kind.type v) OpeningWire O) :
    workOf (hiddenFlow v lv r rest) = hiddenWork v.blinding.isSome lv + workOf rest := by
  have row : ∀ msgs j, workOf (hiddenRow v msgs lv r j) = 3 := fun _ _ => by simp only [hiddenRow,work_bind,work_ret]
  unfold hiddenFlow hiddenWork
  cases v.blinding with
  | none => simp
  | some msgs =>
    simp only [Flow.fold,work_bind,work_rounds,work_same _ _ fun _ => row _ _,Option.isSome_some,↓reduceIte]
    omega

/-- Level i+1, whose last one absorbs the last word. -/
def levelWork (sch : _root_.Flock.Schedule) (i : Nat) : Nat :=
  if i + 1 < sch.levels.size - 1 then 22 + levelQueries (lvl sch (i+1))
  else 20 + 2 ^ (remaining sch i - 4 + 1) + levelQueries (lvl sch (sch.levels.size - 1))

theorem levels_work (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (i : Nat) :
    workOf (levelsFlow v ms sch i) = levelWork sch i := by
  simp only [levelsFlow,levelWork,work_bind,lanes_work]
  split <;> simp only [openLevel,batchSum,work_bind,work_ret,work_sub,next_work,word_work,queries_work] <;> omega

/-- The final check: 8 steps, 4 a sample, 6 a level and 3 a query. -/
theorem settle_work (sch : _root_.Flock.Schedule) : workOf (settleFlow v sch) =
    8 + 4*oodCount sch + ((List.finRange (rowCount sch)).map fun c => 6 + 3*queryCount (lvl sch c.val)).sum := by
  have sample : ∀ ext i, workOf (sampleFlow v ext i) = 4 := fun ext i => by simp only [sampleFlow,work_bind,work_ret]
  have row : ∀ ext j, workOf (rowFlow v ext j) = 3 := fun ext j => by simp only [rowFlow,work_bind,work_ret]
  have rows : ∀ ext n c, workOf (rowsFlow v ext n c) = 6 + 3*n := fun ext n c => by
    simp only [rowsFlow,Flow.fold,work_bind,work_ret,work_rounds,work_same _ _ fun _ => row _ _]
    omega
  simp only [settleFlow,Flow.fold,work_bind,work_ret,work_rounds,work_same _ _ fun _ => sample _ _,rows]
  omega

/-- The opening: level 0, then the levels above. -/
theorem opening_work (ms : MerkleScheme) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    workOf (openingFlow v ms sch r) = 10 + workOf (settleFlow v sch.1) + 3*sch.1.k0 + levelQueries (lvl sch.1 0) +
      hiddenWork v.blinding.isSome (lvl sch.1 0) +
      ((List.finRange (sch.1.levels.size - 1)).map fun i => levelWork sch.1 i.val).sum := by
  simp only [openingFlow,advance,openLevel,batchSum,work_bind,work_ret,work_sub,lanes_work,queries_work,work_rounds,
    levels_work,next_work,hidden_work]
  omega

/-- An opened column: 7 steps, and 4 a level of its path. -/
theorem column_work (lay : _root_.Flock.Zk.PadLayout) (k : Nat) :
    workOf (columnFlow v lay k) = 7 + 4*innerDepth lay := by
  simp only [columnFlow,pathFlow,work_bind,work_ret,work_rounds,work_same _ _ fun _ => level_work v _ _]
  omega

/-- The inner proof: 24 steps, one a lane round, and its columns. -/
theorem close_work (c : Closing v.Proof v.Value) (st : Setup) (sch : _root_.Flock.Schedule) :
    workOf (closeFlow v c st sch) =
      24 + (c.layout st sch).k0 + _root_.Flock.Zk.Q*(7 + 4*innerDepth (c.layout st sch)) := by
  have lane : ∀ lay j, workOf (maskedLaneFlow v lay j) = 1 := fun lay j => by simp only [maskedLaneFlow,work_bind,work_ret]
  simp only [closeFlow,Flow.fold,Flow.bind2,work_bind,work_ret,work_rounds,work_same _ _ fun _ => column_work v _ _,
    work_same _ _ fun _ => lane _ _]
  omega

/-- The steps that end a repetition. -/
def endingWork (st : Setup) (sch : _root_.Flock.Schedule) : Nat :=
  match v.closing with
  | none => 0
  | some c => 24 + (c.layout st sch).k0 + _root_.Flock.Zk.Q*(7 + 4*innerDepth (c.layout st sch))

theorem ending_work {O : Type} (st : Setup) (sch : _root_.Flock.Schedule) (rest : Flow (Kind.type v) RepWire O) :
    workOf (ending v st sch rest) = endingWork v st sch + workOf rest := by
  unfold ending endingWork
  split
  · rename_i h; simp only [h,Nat.zero_add]
  · rename_i h; simp only [h,work_sub,close_work]

/-- One repetition: nine steps around its subgraphs. A proof file's steps
    are its layout's: one a read, whatever its width, and one to append an
    item to its list. -/
theorem rep_work (links : Nat) (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    workOf (rep v links spec st sch r) = 9 + decodeWork v (shapeOf v st sch.1 links) + workOf (sumcheckFlow v (v.held st sch.1) (v.reducing st)) +
      workOf (ringSwitchFlow v (2 + links)) + workOf (openingFlow v st.merkle sch r) +
      endingWork v st sch.1 := by
  simp only [rep,ending_work,work_bind,work_ret,work_sub,(decode_work v _).1]
  omega

end Verity.Flock.Argument.Verifier

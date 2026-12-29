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
  counts [roundFlow]

theorem sumcheck_work (h : Held v.Value) (st : Reducing) :
    workOf (sumcheckFlow v h st) = 25 + 6*(st.m - 6) + 6*(st.kLog - 6) := by
  counts [sumcheckFlow,work_same _ _ fun _ => round_work v _ _]

/-- The ring switch: 7 steps, and 10 a claim. -/
theorem ringSwitch_work (n : Nat) : workOf (ringSwitchFlow v n) = 7 + 10*n := by
  have claim : ∀ k, workOf (claimFlow v k) = 10 := fun k => by counts [claimFlow]
  counts [ringSwitchFlow,work_same _ _ fun _ => claim _]

/-- A Merkle level: the sibling, the side, one node, the index above. -/
theorem level_work (ms : MerkleScheme) (i : Nat) : workOf (levelFlow v ms i) = 4 := by
  counts [levelFlow,nodeFlow]

/-- A query climbs w levels. -/
theorem query_work (ms : MerkleScheme) (w lanes j : Nat) : workOf (queryFlow v ms w lanes j) = 7 + 4*w := by
  counts [queryFlow,pathFlow,work_same _ _ fun _ => level_work v ms _]

theorem merkle_work (ms : MerkleScheme) (c d lanes n : Nat) :
    workOf (merkleFlow v ms c d lanes n) = 2 + n*(7 + 4*(d-c)) := by
  counts [merkleFlow,work_same _ _ fun _ => query_work v ms _ _ _]

theorem lanes_work {O : Type} (hide : v.Proof → Option _root_.Flock.Zk.Level0) (n : Nat) (last : Nat → Bool)
    (rest : Flow (Kind.type v) OpeningWire O) : workOf (lanesFlow v hide n last rest) = 1 + 3*n + workOf rest := by
  counts [lanesFlow,laneFlow,work_same _ _ fun _ => rfl]

/-- A level's queries and their paths, and the rows' sum. -/
def levelQueries (lv : Level) : Nat := 12 + queryCount lv*(7 + 4*(lv.d - lv.cap)) + 3*lv.q

theorem queries_work (ms : MerkleScheme) (lv : Level) (lanes : Nat) (width : Array F128 → Nat) :
    workOf (queriesFlow v ms lv lanes width) = levelQueries lv := by
  counts [queriesFlow,enforcedRow,work_same _ _ fun _ => rfl,merkle_work,levelQueries]

theorem advances_work {O : Type} (name : String) (n : Nat) (x : LigeritoProof → Nat → LM Unit)
    (rest : Flow (Kind.type v) OpeningWire O) : workOf (advances v name n x rest) = n + workOf rest := by
  counts [advances,advance,work_same _ _ fun _ => rfl]

theorem next_work {O : Type} (cap : LigeritoProof → Array ByteArray) (dim level : Nat)
    (rest : Flow (Kind.type v) OpeningWire O) : workOf (nextFlow v cap dim level rest) = 3 + workOf rest := by
  counts [nextFlow,advance,advances_work]

theorem word_work {O : Type} (ext : Nat) (rest : Flow (Kind.type v) OpeningWire O) :
    workOf (wordFlow v ext rest) = 2 + 2 ^ (ext + 1) + workOf rest := by
  counts [wordFlow,advances_work]

/-- The steps of a hidden level 0's own lanes. -/
def hiddenWork (hides : Bool) (lv : Level) : Nat := if hides then 4 + 3*queryCount lv else 0

theorem hidden_work {O : Type} (lv : Level) (r : Nat) (rest : Flow (Kind.type v) OpeningWire O) :
    workOf (hiddenFlow v lv r rest) = hiddenWork v.blinding.isSome lv + workOf rest := by
  unfold hiddenFlow hiddenWork
  cases v.blinding with
  | none => simp
  | some msgs => counts [hiddenRow,work_same _ _ fun _ => rfl,Option.isSome_some,↓reduceIte]

/-- Level i+1, whose last one absorbs the last word. -/
def levelWork (sch : _root_.Flock.Schedule) (i : Nat) : Nat :=
  if i + 1 < sch.levels.size - 1 then 22 + levelQueries (lvl sch (i+1))
  else 20 + 2 ^ (remaining sch i - 4 + 1) + levelQueries (lvl sch (sch.levels.size - 1))

theorem levels_work (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (i : Nat) :
    workOf (levelsFlow v ms sch i) = levelWork sch i := by
  counts [levelsFlow,levelWork,lanes_work]
  split <;> counts [openLevel,batchSum,next_work,word_work,queries_work]

/-- The final check: 8 steps, 4 a sample, 6 a level and 3 a query. -/
def settleWork (sch : _root_.Flock.Schedule) : Nat :=
  8 + 4*oodCount sch + ((List.finRange (rowCount sch)).map fun c => 6 + 3*queryCount (lvl sch c.val)).sum

theorem settle_work (sch : _root_.Flock.Schedule) : workOf (settleFlow v sch) = settleWork sch := by
  have rows : ∀ ext n c, workOf (rowsFlow v ext n c) = 6 + 3*n := fun ext n c => by
    counts [rowsFlow,rowFlow,work_same _ _ fun _ => rfl]
  counts [settleFlow,sampleFlow,rows,work_same _ _ fun _ => rfl,settleWork]

/-- The opening: level 0, whose lanes may hide it, then the levels above. -/
def openingWork (hides : Bool) (sch : _root_.Flock.Schedule) : Nat :=
  10 + settleWork sch + 3*sch.k0 + levelQueries (lvl sch 0) + hiddenWork hides (lvl sch 0) +
    ((List.finRange (sch.levels.size - 1)).map fun i => levelWork sch i.val).sum

theorem opening_work (ms : MerkleScheme) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    workOf (openingFlow v ms sch r) = openingWork v.blinding.isSome sch.1 := by
  counts [openingFlow,advance,openLevel,batchSum,lanes_work,queries_work,levels_work,next_work,hidden_work,settle_work,openingWork]

/-- An opened column: 7 steps, and 4 a level of its path. -/
theorem column_work (lay : _root_.Flock.Zk.PadLayout) (k : Nat) :
    workOf (columnFlow v lay k) = 7 + 4*innerDepth lay := by
  counts [columnFlow,pathFlow,work_same _ _ fun _ => level_work v _ _]

/-- The inner proof, of so many lane rounds and a tree so deep: 24 steps, one a lane round, and its columns. -/
def closingWork : Option (Nat × Nat) → Nat
  | none => 0
  | some (lanes,depth) => 24 + lanes + _root_.Flock.Zk.Q*(7 + 4*depth)

/-- The inner proof's lane rounds and its tree's depth, when there is one. -/
def Variant.innerSize (st : Setup) (sch : _root_.Flock.Schedule) : Option (Nat × Nat) :=
  v.closing.map fun c => ((c.layout st sch).k0,innerDepth (c.layout st sch))

theorem ending_work {O : Type} (st : Setup) (sch : _root_.Flock.Schedule) (rest : Flow (Kind.type v) RepWire O) :
    workOf (ending v st sch rest) = closingWork (v.innerSize st sch) + workOf rest := by
  unfold ending Variant.innerSize
  cases v.closing with
  | none => counts [Option.map_none,closingWork]
  | some c => counts [Option.map_some,closingWork,closeFlow,maskedLaneFlow,work_same _ _ fun _ => column_work v _ _,
      work_same _ _ fun _ => rfl]

/-- One repetition: nine steps around its subgraphs. A proof file's steps
    are its layout's: one a read, whatever its width, and one to append an
    item to its list. -/
theorem rep_work (links : Nat) (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    workOf (rep v links spec st sch r) = 9 + decodeWork v (shapeOf v st sch.1 links) + workOf (sumcheckFlow v (v.held st sch.1) (v.reducing st)) +
      workOf (ringSwitchFlow v (2 + links)) + workOf (openingFlow v st.merkle sch r) +
      closingWork (v.innerSize st sch.1) := by
  counts [rep,ending_work,(decode_work v _).1]

end Verity.Flock.Argument.Verifier

module

public import evidence.Constructions.Flows.Runs
public import constructions.Flock.Verifier.Decision
public import constructions.Flock.Masked
meta import evidence.Constructions.Flows.Runs
meta import constructions.Flock.Verifier.Decision
meta import constructions.Flock.Masked

/-! The decision's steps: how many each graph runs, both arms of its
    conditionals alike, then how many an accepted decision runs, in the
    setting's parameters. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local

variable (v : Variant)

theorem level_work (ms : MerkleScheme) (i : Nat) : workOf (levelFlow v ms i) = 4 ∧ Even (levelFlow v ms i) := by
  counts [levelFlow,nodeFlow]

/-- A query climbs w levels. -/
theorem query_work (ms : MerkleScheme) (w lanes j : Nat) :
    workOf (queryFlow v ms w lanes j) = 7 + 4*w ∧ Even (queryFlow v ms w lanes j) := by
  counts [queryFlow,pathFlow,level_work]

theorem merkle_work (ms : MerkleScheme) (c d lanes n : Nat) :
    workOf (merkleFlow v ms c d lanes n) = 2 + n*(7 + 4*(d-c)) ∧ Even (merkleFlow v ms c d lanes n) := by
  counts [merkleFlow,query_work]

theorem lanes_work {O : Type} (hide : v.Proof → Option _root_.Flock.Zk.Level0) (n : Nat) (last : Nat → Bool)
    (rest : Flow (Kind.type v) OpeningWire O) :
    workOf (lanesFlow v hide n last rest) = 1 + 3*n + workOf rest ∧ (Even (lanesFlow v hide n last rest) ↔ Even rest) := by
  counts [lanesFlow,laneFlow]

/-- A level's queries and their paths, and the rows' sum. -/
def levelQueries (lv : Level) : Nat := 12 + queryCount lv*(7 + 4*(lv.d - lv.cap)) + 3*lv.q

theorem queries_work (ms : MerkleScheme) (lv : Level) (lanes : Nat) (width : Array F128 → Nat) :
    workOf (queriesFlow v ms lv lanes width) = levelQueries lv ∧ Even (queriesFlow v ms lv lanes width) := by
  counts [queriesFlow,enforcedRow,merkle_work,levelQueries]

theorem advances_work {O : Type} (name : String) (n : Nat) (x : LigeritoProof → Nat → LM Unit)
    (rest : Flow (Kind.type v) OpeningWire O) :
    workOf (advances v name n x rest) = n + workOf rest ∧ (Even (advances v name n x rest) ↔ Even rest) := by
  counts [advances,advance]

/-- The steps of a hidden level 0's own lanes. -/
def hiddenWork (hides : Bool) (lv : Level) : Nat := if hides then 4 + 3*queryCount lv else 0

theorem hidden_work {O : Type} (lv : Level) (r : Nat) (rest : Flow (Kind.type v) OpeningWire O) :
    workOf (hiddenFlow v lv r rest) = hiddenWork v.blinding.isSome lv + workOf rest ∧
      (Even (hiddenFlow v lv r rest) ↔ Even rest) := by
  unfold hiddenFlow hiddenWork
  cases v.blinding <;> counts [hiddenRow,Option.isSome_some,Option.isSome_none,Bool.false_eq_true,↓reduceIte,Nat.zero_add]

/-- Level i+1, whose last one absorbs the last word. -/
def levelWork (sch : _root_.Flock.Schedule) (i : Nat) : Nat :=
  if i + 1 < sch.levels.size - 1 then 22 + levelQueries (lvl sch (i+1))
  else 20 + 2 ^ (remaining sch i - 4 + 1) + levelQueries (lvl sch (sch.levels.size - 1))

theorem levels_work (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (i : Nat) :
    workOf (levelsFlow v ms sch i) = levelWork sch i ∧ Even (levelsFlow v ms sch i) := by
  by_cases last : i + 1 < sch.levels.size - 1 <;> counts [levelsFlow,levelWork,last,↓reduceIte,lanes_work,openLevel,batchSum,nextFlow,wordFlow,advance,advances_work,queries_work]

/-- The final check: 8 steps, 4 a sample, 6 a level and 3 a query. -/
def settleWork (sch : _root_.Flock.Schedule) : Nat :=
  8 + 4*oodCount sch + ((List.finRange (rowCount sch)).map fun c => 6 + 3*queryCount (lvl sch c.val)).sum

theorem settle_work (sch : _root_.Flock.Schedule) :
    workOf (settleFlow v sch) = settleWork sch ∧ Even (settleFlow v sch) := by
  have rows : ∀ ext n c, workOf (rowsFlow v ext n c) = 6 + 3*n ∧ Even (rowsFlow v ext n c) := fun ext n c => by
    counts [rowsFlow,rowFlow]
  counts [settleFlow,sampleFlow,rows,settleWork]

/-- The opening: level 0, whose lanes may hide it, then the levels above. -/
def openingWork (hides : Bool) (sch : _root_.Flock.Schedule) : Nat :=
  10 + settleWork sch + 3*sch.k0 + levelQueries (lvl sch 0) + hiddenWork hides (lvl sch 0) +
    ((List.finRange (sch.levels.size - 1)).map fun i => levelWork sch i.val).sum

theorem opening_work (ms : MerkleScheme) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    workOf (openingFlow v ms sch r) = openingWork v.blinding.isSome sch.1 ∧ Even (openingFlow v ms sch r) := by
  counts [openingFlow,nextFlow,advance,openLevel,batchSum,lanes_work,queries_work,levels_work,advances_work,hidden_work,settle_work,
    openingWork]

/-- The inner proof, of so many lane rounds and a tree so deep: 24 steps, one a lane round, and its columns. -/
def closingWork : Option (Nat × Nat) → Nat
  | none => 0
  | some (lanes,depth) => 24 + lanes + _root_.Flock.Zk.Q*(7 + 4*depth)

/-- The inner proof's lane rounds and its tree's depth, when there is one. -/
def Variant.innerSize (st : Setup) (sch : _root_.Flock.Schedule) : Option (Nat × Nat) :=
  v.closing.map fun c => ((c.layout st sch).k0,innerDepth (c.layout st sch))

/-- An opened column: 7 steps, and 4 a level of its path. -/
theorem column_work (lay : _root_.Flock.Zk.PadLayout) (k : Nat) :
    workOf (columnFlow v lay k) = 7 + 4*innerDepth lay ∧ Even (columnFlow v lay k) := by
  counts [columnFlow,pathFlow,level_work]

theorem ending_work {O : Type} (st : Setup) (sch : _root_.Flock.Schedule) (rest : Flow (Kind.type v) RepWire O) :
    workOf (ending v st sch rest) = closingWork (v.innerSize st sch) + workOf rest ∧
      (Even (ending v st sch rest) ↔ Even rest) := by
  unfold ending Variant.innerSize
  cases v.closing <;> counts [Option.map_none,Option.map_some,closingWork,closeFlow,maskedLaneFlow,column_work,Nat.zero_add]

/-- What the steps of a decision depend on. -/
structure Size where
  m : Nat
  kLog : Nat
  /-- the claims the statement adds to the sumchecks' two -/
  links : Nat
  schedule : _root_.Flock.Schedule
  /-- the inner proof's lane rounds and its tree's depth, when there is one -/
  inner : Option (Nat × Nat)
  /-- level 0 has lanes of its own -/
  hides : Bool
  /-- the steps of a proof file's decoding -/
  decoding : Nat
  /-- the steps of the record's -/
  reading : Nat

/-- One repetition: nine steps around its subgraphs. A proof file's steps
    are its layout's: one a read, whatever its width, and one to append an
    item to its list. The sumchecks take 25 steps and 6 a round, the ring
    switch 7 and 10 a claim. -/
def Size.repetition (z : Size) : Nat :=
  9 + z.decoding + (25 + 6*(z.m - 6) + 6*(z.kLog - 6)) + (7 + 10*(2 + z.links)) +
    openingWork z.hides z.schedule + closingWork z.inner

def Size.decision (z : Size) : Nat := 17 + z.reading + 2*z.repetition

def sizeOf (st : Setup) (links : Nat) (sch : _root_.Flock.Schedule) (reading : Nat) : Size :=
  { m := (v.reducing st).m, kLog := (v.reducing st).kLog, links, schedule := sch,
    inner := v.innerSize st sch, hides := v.blinding.isSome,
    decoding := decodeWork v (shapeOf v st sch links), reading }

theorem rep_work (links : Nat) (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r reading : Nat) :
    workOf (rep v links spec st sch r) = (sizeOf v st links sch.1 reading).repetition ∧ Even (rep v links spec st sch r) := by
  counts [rep,sumcheckFlow,roundFlow,ringSwitchFlow,claimFlow,opening_work,ending_work,decode_work,Size.repetition,sizeOf]

/-- The shape of a proof file whose rows are salted, as `hm96-sha512` leaves are. -/
def salted (m kLog links : Nat) (sch : _root_.Flock.Schedule) : Shape :=
  { m, kLog, claims := 2 + links, sched := sch, hashLen := 64, saltLen := some 192 }

/-- The steps of the record of one table, whose repetitions' rounds have
    these coins. The link points have a coordinate a level of 2^m rows
    above a block's 2^kLog, and PT_LOCAL more. -/
def recordSteps (m kLog : Nat) (coins : List Nat) : Nat := recordWork 1 2 (PT_LOCAL + (m - kLog)) 2 coins

/-- A statement of 2^m rows at the deployed schedules. Of the Merkle scheme
    the counts read only whether rows are salted: a digest is one step,
    whatever it hashes, and one read, whatever its width. -/
def plainSize (m kLog links : Nat) : Option Size :=
  match fast100 m, RecVStar.repRounds m kLog (2 + links) with
  | some sch, some rounds => some ⟨m,kLog,links,sch,none,false,(proofLayout (salted m kLog links sch) 0).work + 2,
    recordSteps m kLog ((rounds.map (·.1)).filter (· != 0)).toList⟩
  | _, _ => none

def maskedSize (m kLog links : Nat) : Option Size :=
  match _root_.Flock.Zk.schedule false m, ZkServer.Session.repCoins false m kLog (2 + links) with
  | .ok sch, .ok coins => some ⟨m,kLog,links,sch.1,some (sch.1.k0,innerDepth (_root_.Flock.Zk.PadLayout.new m kLog sch.1.k0)),true,
    (maskedLayout (salted m kLog links sch.1)).work + 2,recordSteps m kLog coins.toList⟩
  | _, _ => none

-- At kLog = 6 and no links: the whole decision, one file's decoding, the record's.
#guard [22,25,28].map (fun m => (plainSize m 6 0).map fun z => (z.decision,z.decoding,z.reading)) =
  [some (100020,38367,5041),some (122838,43484,6167),some (116310,29229,7175)]
-- Masked Flock has no schedule below m = 25.
#guard [22,25,28].map (fun m => (maskedSize m 6 0).map fun z => (z.decision,z.decoding,z.reading)) =
  [none,some (191132,65641,7787),some (163434,42172,8441)]
-- Each further kLog adds 46 steps, or 58 in masked Flock while the inner tree
-- keeps its depth, 12 at these sizes. Each link adds 616.
#guard [25,28].all fun m => (List.range' 6 17).all fun kLog => [0,3].all fun links =>
  (maskedSize m kLog links).any fun z => z.inner.map (·.2) = some 12 ∧
    some (z.decision - 58*(kLog - 6) - 616*links) = (maskedSize m 6 0).map Size.decision
#guard [22,25,28].all fun m => (plainSize m 20 3).map Size.decision = (plainSize m 6 0).map fun z => z.decision + 46*14 + 616*3

theorem decision_work (s : Setting) (spec : SessionSpec) (t : Stmt) (sch : _root_.Flock.Schedule × Nat)
    (setup : Plain.setupWith v.zk v.tags s.profile s.sample = .ok (spec,t))
    (schedule : v.schedule (Setup.ofCircuit t) = .ok sch) :
    workOf (decision v s) = (sizeOf v (Setup.ofCircuit t) (t.regions.size*spec.points) sch.1
      (recordWork spec.tables.size spec.points spec.mPts spec.repStreams.size s.schedule.plan)).decision := by
  counts [decision,setup,session,schedule,framesFlow,frameFlow,recordFlow_work,
    rep_work v _ _ _ _ _ 0,Size.decision,Size.repetition,sizeOf]

theorem decision_even (s : Setting) : Even (decision v s) := by
  counts [decision,framesFlow,frameFlow]
  split
  · counts []
  · unfold session
    cases v.schedule _ <;> counts [rep_work v _ _ _ _ _ 0,recordFlow_work]

/-- An accepted decision runs exactly this many steps. -/
theorem accepted_steps (s : Setting) (messages : List Rounds.Message) (spec : SessionSpec) (t : Stmt)
    (sch : _root_.Flock.Schedule × Nat) (setup : Plain.setupWith v.zk v.tags s.profile s.sample = .ok (spec,t))
    (schedule : v.schedule (Setup.ofCircuit t) = .ok sch) (accepted : decide v s messages = .ok ()) :
    (Flow.tally (truth v) (decision v s) (start v messages) 0).2 =
      (sizeOf v (Setup.ofCircuit t) (t.regions.size*spec.points) sch.1
      (recordWork spec.tables.size spec.points spec.mPts spec.repStreams.size s.schedule.plan)).decision := by
  obtain ⟨_,_,exact_⟩ := tally_costs (truth v) (decision v s) (start v messages) 0
  unfold decide at accepted
  cases h : Flow.eval (truth v) (decision v s) (start v messages) with
  | error e => rw [h] at accepted; cases accepted
  | ok y => rw [exact_ (decision_even v s) y h,decision_work v s spec t sch setup schedule,Nat.zero_add]

/-- Any decision, refused or not, runs no more than its graph has. -/
theorem any_steps (s : Setting) (messages : List Rounds.Message) :
    (Flow.tally (truth v) (decision v s) (start v messages) 0).2 ≤ workOf (decision v s) := by
  have := (tally_costs (truth v) (decision v s) (start v messages) 0).2.1
  omega

end Verity.Flock.Argument.Verifier

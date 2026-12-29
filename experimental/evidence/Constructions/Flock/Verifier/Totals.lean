import evidence.Constructions.Flock.Zk
import evidence.Constructions.Flock.Verifier.Work

/-! The steps of one accepted decision, in the setting's parameters. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local

variable (v : Variant)

section Even
/-- Unfold a graph to its loops' bodies and its subgraphs. -/
macro "arms" " [" args:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| simp only [Flow.bind2,Flow.fold,even_bind,even_ret,even_sub,even_rounds,even_loop,even_choose,work_bind,work_ret,
    implies_true,and_self,and_true,true_and,$args,*])

theorem level_even (ms : MerkleScheme) (i : Nat) : Even (levelFlow v ms i) := by arms [levelFlow,nodeFlow]

theorem merkle_even (ms : MerkleScheme) (c d lanes n : Nat) : Even (merkleFlow v ms c d lanes n) := by
  arms [merkleFlow,queryFlow,pathFlow,level_even]

theorem queries_even (ms : MerkleScheme) (lv : Level) (lanes : Nat) (width : Array F128 → Nat) :
    Even (queriesFlow v ms lv lanes width) := by arms [queriesFlow,enforcedRow,merkle_even]

theorem hidden_even {O : Type} (lv : Level) (r : Nat) (rest : Flow (Kind.type v) OpeningWire O) :
    Even (hiddenFlow v lv r rest) ↔ Even rest := by
  unfold hiddenFlow
  split
  · rfl
  · arms [hiddenRow]

theorem lanes_even {O : Type} (hide : v.Proof → Option _root_.Flock.Zk.Level0) (n : Nat) (last : Nat → Bool)
    (rest : Flow (Kind.type v) OpeningWire O) : Even (lanesFlow v hide n last rest) ↔ Even rest := by
  arms [lanesFlow,laneFlow]

theorem opening_even (ms : MerkleScheme) (sch : _root_.Flock.Schedule × Nat) (r : Nat) : Even (openingFlow v ms sch r) := by
  have levels : ∀ i, Even (levelsFlow v ms sch.1 i) := fun i => by
    arms [levelsFlow,lanes_even]
    split <;> arms [advance,advances,nextFlow,wordFlow,openLevel,batchSum,queries_even]
  arms [openingFlow,advance,advances,nextFlow,hidden_even,openLevel,batchSum,queries_even,lanes_even,levels,settleFlow,sampleFlow,rowsFlow,rowFlow]

theorem ending_even {O : Type} (st : Setup) (sch : _root_.Flock.Schedule) (rest : Flow (Kind.type v) RepWire O) :
    Even (ending v st sch rest) ↔ Even rest := by
  unfold ending
  split
  · rfl
  · arms [closeFlow,maskedLaneFlow,columnFlow,pathFlow,level_even]

theorem rep_even (links : Nat) (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    Even (rep v links spec st sch r) := by
  arms [rep,(decode_work v _).2,ending_even,opening_even,ringSwitchFlow,claimFlow,sumcheckFlow,roundFlow]

theorem item_even {X Y : Type} (p : Flow (Kind.type v) X Y) : Even (item v p) ↔ Even p := by
  simp only [item,even_pipe,even_rewire,even_ret,and_true]

theorem decision_even (s : Setting) : Even (decision v s) := by
  arms [decision,framesFlow,frameFlow,item_even]
  split
  · arms []
  · unfold session
    cases v.schedule _ <;> arms [item_even,rep_even,recordFlow_work]
end Even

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

def Size.settle (z : Size) : Nat :=
  8 + 4*oodCount z.schedule + ((List.finRange (rowCount z.schedule)).map fun c => 6 + 3*queryCount (lvl z.schedule c.val)).sum

def Size.opening (z : Size) : Nat :=
  10 + z.settle + 3*z.schedule.k0 + levelQueries (lvl z.schedule 0) + hiddenWork z.hides (lvl z.schedule 0) +
    ((List.finRange (z.schedule.levels.size - 1)).map fun i => levelWork z.schedule i.val).sum

def Size.closing (z : Size) : Nat :=
  match z.inner with
  | none => 0
  | some (lanes,depth) => 24 + lanes + _root_.Flock.Zk.Q*(7 + 4*depth)

def Size.repetition (z : Size) : Nat :=
  9 + z.decoding + (25 + 6*(z.m - 6) + 6*(z.kLog - 6)) + (7 + 10*(2 + z.links)) + z.opening + z.closing

def Size.decision (z : Size) : Nat := 17 + z.reading + 2*z.repetition

def sizeOf (st : Setup) (links : Nat) (sch : _root_.Flock.Schedule) (reading : Nat) : Size :=
  { m := (v.reducing st).m, kLog := (v.reducing st).kLog, links, schedule := sch,
    inner := v.closing.map fun c => ((c.layout st sch).k0,innerDepth (c.layout st sch)), hides := v.blinding.isSome,
    decoding := decodeWork v (shapeOf v st sch links), reading }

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

theorem repetition_work (links : Nat) (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r reading : Nat) :
    workOf (rep v links spec st sch r) = (sizeOf v st links sch.1 reading).repetition := by
  rw [rep_work,sumcheck_work,ringSwitch_work,opening_work,settle_work]
  unfold Size.repetition Size.opening Size.closing Size.settle endingWork sizeOf
  cases v.closing <;> rfl

theorem decision_work (s : Setting) (spec : SessionSpec) (t : Stmt) (sch : _root_.Flock.Schedule × Nat)
    (setup : Plain.setupWith v.zk v.tags s.profile s.sample = .ok (spec,t))
    (schedule : v.schedule (Setup.ofCircuit t) = .ok sch) :
    workOf (decision v s) = (sizeOf v (Setup.ofCircuit t) (t.regions.size*spec.points) sch.1
      (recordWork spec.tables.size spec.points spec.mPts spec.repStreams.size s.schedule.plan)).decision := by
  have item_work : ∀ {X Y : Type} (p : Flow (Kind.type v) X Y), workOf (item v p) = workOf p := fun p => by
    simp only [item,work_pipe,work_rewire,work_ret,Nat.add_zero]
  have frames : workOf (framesFlow v s) = 6 := by
    simp only [framesFlow,frameFlow,work_bind,work_loop,item_work,work_ret,work_same _ _ fun _ => rfl]
  simp only [decision,setup,session,schedule,work_bind,work_sub,work_loop,item_work,work_ret,frames,
    recordFlow_work,work_same _ _ fun _ => repetition_work v _ _ _ _ _ (recordWork spec.tables.size spec.points spec.mPts
      spec.repStreams.size s.schedule.plan),Size.decision]
  rw [show (sizeOf v (Setup.ofCircuit t) (t.regions.size*spec.points) sch.1 (recordWork spec.tables.size spec.points spec.mPts
    spec.repStreams.size s.schedule.plan)).reading = recordWork spec.tables.size spec.points spec.mPts spec.repStreams.size
      s.schedule.plan from rfl]
  omega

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

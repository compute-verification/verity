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
  `(tactic| simp only [split,even_bind,even_ret,even_sub,even_rounds,even_loop,even_choose,work_bind,work_ret,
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
  · arms [closeFlow,columnFlow,pathFlow,level_even]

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
    cases v.schedule _ <;> arms [item_even,rep_even]
end Even

/-- What the steps of a decision depend on. -/
structure Size where
  m : Nat
  kLog : Nat
  /-- the claims the statement adds to the sumchecks' two -/
  links : Nat
  schedule : _root_.Flock.Schedule
  /-- the depth of the inner proof's tree, when there is one -/
  inner : Option Nat
  /-- level 0 has lanes of its own -/
  hides : Bool
  /-- the steps of a proof file's decoding -/
  decoding : Nat

def Size.settle (z : Size) : Nat :=
  8 + 4*oodCount z.schedule + ((List.finRange (rowCount z.schedule)).map fun c => 6 + 3*queryCount (lvl z.schedule c.val)).sum

def Size.opening (z : Size) : Nat :=
  10 + z.settle + 3*z.schedule.k0 + levelQueries (lvl z.schedule 0) + hiddenWork z.hides (lvl z.schedule 0) +
    ((List.finRange (z.schedule.levels.size - 1)).map fun i => levelWork z.schedule i.val).sum

def Size.closing (z : Size) : Nat :=
  match z.inner with
  | none => 0
  | some depth => 21 + _root_.Flock.Zk.Q*(7 + 4*depth)

def Size.repetition (z : Size) : Nat :=
  9 + z.decoding + (25 + 6*(z.m - 6) + 6*(z.kLog - 6)) + (7 + 10*(2 + z.links)) + z.opening + z.closing

def Size.decision (z : Size) : Nat := 18 + 2*z.repetition

def sizeOf (st : Setup) (links : Nat) (sch : _root_.Flock.Schedule) : Size :=
  { m := (v.reducing st).m, kLog := (v.reducing st).kLog, links, schedule := sch,
    inner := v.closing.map fun c => innerDepth (c.layout st sch), hides := v.blinding.isSome,
    decoding := decodeWork v (shapeOf v st sch links) }

/-- The shape of a proof file whose rows are salted, as `hm96-sha512` leaves are. -/
def salted (m kLog links : Nat) (sch : _root_.Flock.Schedule) : Shape :=
  { m, kLog, claims := 2 + links, sched := sch, hashLen := 64, saltLen := some 192 }

/-- A statement of 2^m rows at the deployed schedules. Of the Merkle scheme
    the counts read only whether rows are salted: a digest is one step,
    whatever it hashes, and one read, whatever its width. -/
def plainSize (m kLog links : Nat) : Option Size :=
  (fast100 m).map fun sch =>
    ⟨m,kLog,links,sch,none,false,(proofLayout (salted m kLog links sch) 0).work + 2⟩

def maskedSize (m kLog links : Nat) : Option Size :=
  match _root_.Flock.Zk.schedule false m with
  | .ok sch => some ⟨m,kLog,links,sch.1,some (innerDepth (_root_.Flock.Zk.PadLayout.new m kLog sch.1.k0)),true,
    (maskedLayout (salted m kLog links sch.1)).work + 2⟩
  | .error _ => none

-- At kLog = 6 and no links: the whole decision, and one file's decoding.
#guard [22,25,28].map (fun m => (plainSize m 6 0).map fun z => (z.decision,z.decoding)) =
  [some (94980,38367),some (116672,43484),some (109136,29229)]
-- Masked Flock has no schedule below m = 25.
#guard [22,25,28].map (fun m => (maskedSize m 6 0).map fun z => (z.decision,z.decoding)) =
  [none,some (183328,65641),some (154980,42172)]
-- Each further kLog adds 20 steps, or 32 in masked Flock while the inner tree
-- keeps its depth, 12 at these sizes. Each link adds 542.
#guard [25,28].all fun m => (List.range' 6 18).all fun kLog => [0,3].all fun links =>
  (maskedSize m kLog links).any fun z => z.inner = some 12 ∧
    some (z.decision - 32*(kLog - 6) - 542*links) = (maskedSize m 6 0).map Size.decision
#guard [22,25,28].all fun m => (plainSize m 20 3).map Size.decision = (plainSize m 6 0).map fun z => z.decision + 20*14 + 542*3

theorem repetition_work (links : Nat) (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    workOf (rep v links spec st sch r) = (sizeOf v st links sch.1).repetition := by
  rw [rep_work,sumcheck_work,ringSwitch_work,opening_work,settle_work]
  unfold Size.repetition Size.opening Size.closing Size.settle endingWork sizeOf
  cases v.closing <;> rfl

theorem decision_work (s : Setting) (spec : SessionSpec) (t : Stmt) (sch : _root_.Flock.Schedule × Nat)
    (setup : Plain.setupWith v.zk v.tags s.profile s.sample = .ok (spec,t))
    (schedule : v.schedule (Setup.ofCircuit t) = .ok sch) :
    workOf (decision v s) = (sizeOf v (Setup.ofCircuit t) (t.regions.size*spec.points) sch.1).decision := by
  have item_work : ∀ {X Y : Type} (p : Flow (Kind.type v) X Y), workOf (item v p) = workOf p := fun p => by
    simp only [item,work_pipe,work_rewire,work_ret,Nat.add_zero]
  have frames : workOf (framesFlow v s) = 6 := by
    simp only [framesFlow,frameFlow,work_bind,work_loop,item_work,work_ret,work_same _ _ fun _ => rfl]
  simp only [decision,setup,session,schedule,work_bind,work_sub,work_loop,item_work,work_ret,frames,
    work_same _ _ fun _ => repetition_work v _ _ _ _ _,Size.decision]
  omega

/-- An accepted decision runs exactly this many steps. -/
theorem accepted_steps (s : Setting) (messages : List Rounds.Message) (spec : SessionSpec) (t : Stmt)
    (sch : _root_.Flock.Schedule × Nat) (setup : Plain.setupWith v.zk v.tags s.profile s.sample = .ok (spec,t))
    (schedule : v.schedule (Setup.ofCircuit t) = .ok sch) (accepted : decide v s messages = .ok ()) :
    (Flow.tally (truth v) (decision v s) (start v messages) 0).2 =
      (sizeOf v (Setup.ofCircuit t) (t.regions.size*spec.points) sch.1).decision := by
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

module

public import constructions.Flock.Prover.Repetition
public import Flock.Record

/-! A session of the honest prover, one program for plain and masked Flock:
    every table's schedule and commitment, the link, then the repetitions.
    What it leaves is printed as the proof files and the record. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verifier (lvl)
export FlockComplete (packed TapeZk padsOf)

/-- **What a variant of Flock fixes of its session**: each table's schedule,
    row q of its codeword on the normalisers and the packed table, and the
    repetition r of table i. -/
structure Party (C E P : Type) where
  sch : Nat → _root_.Flock.Schedule
  row : Nat → Array F128 → Array F128 → Nat → Array F128
  side : Nat → Nat → Side C E P

/-- A proof as the session keeps it: beside its table and how many claims
    the statement adds. -/
abbrev Shown (P : Type) := Nat × Nat × P

/-- What the repetitions pass on: the rounds each recorded, and the proofs. -/
abbrev Kept (P : Type) := Array (Array Round) × Array (Shown P)

/-- What a session leaves to print. -/
structure Played (P : Type) where
  roots : Array ByteArray
  points : Array (Array F128)
  streams : Array (Array Round)
  proofs : Array (Shown P)

variable {C E P : Type} (ch : Channel C) (spec : SessionSpec) (tabs : Array Setup)

/-- The tables' packed traces. -/
def packs (trs : Array Trace) : Array (Array F128) := (Array.range tabs.size).map fun i => packed trs[i]! tabs[i]!.m

/-- The transcript a repetition starts from. -/
def domainOf (i r : Nat) : ByteArray := (spec.domain spec.tables[i]! r).toUTF8

def pointsOf (coin : Nat → F128) : Array (Array F128) :=
  (Array.range spec.points).map fun p => (Array.range spec.mPts).map fun j => coin (p * spec.mPts + j)

/-- The link: every table's root, and no public words, answered by the points. -/
def linked (roots : Array ByteArray) : StateT C V (Array (Array F128)) := do
  let coin ← ch.link roots (tabs.map fun _ => ByteArray.empty)
  return pointsOf spec coin

/-- The points a table's second repetition checks ahead of its own: the
    first one's, whose rounds are the last recorded. -/
def priorPoints (st : Setup) (streams : Array (Array Round)) (r : Nat) : Array (List F128) :=
  if r = 1 then roundPoints st.m st.kLog streams.back! else #[]

variable (party : Party C E P) (salt : Nat → Nat → Nat → Nat → ByteArray)

/-- Table i's commitment, salted as level 0 of its first repetition. -/
def tableCommit (i : Nat) (g : Array F128) : Commit :=
  committed tabs[i]!.merkle (lvl (party.sch i) 0).cap (lvl (party.sch i) 0).d (rowsOf (lvl (party.sch i) 0) (party.row i) g)
    ((Array.range (2 ^ (lvl (party.sch i) 0).d)).map fun q => fitBytes tabs[i]!.merkle.saltBytes (salt i 0 0 q))

def commits (tables : Array (Array F128)) : Array Commit :=
  (Array.range tabs.size).map fun i => tableCommit tabs party salt i tables[i]!

/-- The repetition of the k-th stream, from a fresh transcript. -/
def turn (trs : Array Trace) (tables : Array (Array F128)) (cms : Array Commit) (points : Array (Array F128)) (k : Nat)
    (now : Kept P) : StateT C V (Kept P) := do
  let i := spec.repStreams[k]!.1
  let r := spec.repStreams[k]!.2.1
  let extras ← liftM (tabs[i]!.extra points)
  let d ← (repetition ch tabs[i]! (party.sch i) (party.side i r) trs[i]! tables[i]! cms[i]!
    (priorPoints tabs[i]! now.1 r) extras).run (Transcript.init #[] (domainOf spec i r))
  return (now.1.push d.2.rounds,now.2.push (i,extras.size,d.1))

/-- **A session of the prover** on its tables' traces, at given schedules. -/
def session (trs : Array Trace) : StateT C V (Played P) := do
  let tables := packs tabs trs
  let cms := commits tabs party salt tables
  let roots := cms.map fun cm => flat cm.cap
  let points ← linked ch spec tabs roots
  let kept ← steps (turn ch spec tabs party trs tables cms points) spec.repStreams.size (#[],#[])
  return ⟨roots,points,kept.1,kept.2⟩

/-- **The whole session**: every table's schedule, or a refusal, then the
    session of the party they fix. -/
def wholeSession {S : Type} (schedule : Setup → V S) (at_ : Array S → Party C E P) (trs : Array Trace) :
    StateT C V (Array S × Played P) := do
  let schs ← tabs.mapM fun st => (liftM (schedule st) : StateT C V S)
  let played ← session ch spec tabs (at_ schs) salt trs
  return (schs,played)

section Parties
/-- Flock's schedules. -/
def plainSchedule (st : Setup) : V _root_.Flock.Schedule :=
  match fast100 st.m with
  | some sch => pure sch
  | none => throw s!"m = {st.m}: no fast100 schedule"

/-- **Flock.** -/
def plainParty (schs : Array _root_.Flock.Schedule) : Party C Unit _root_.Flock.Proof where
  sch := fun i => schs[i]!
  row := fun i => codeRow (lvl schs[i]! 0)
  side := fun i r => plainSide ch tabs[i]! schs[i]! (fitted tabs[i]!.merkle schs[i]! (salt i r))

/-- Masked Flock's schedules, each with its padding's length. -/
def maskedSchedule (st : Setup) : V (_root_.Flock.Schedule × Nat) := Zk.schedule st.wideLeaf st.m

variable (tape : TapeZk) (full : Nat → Array (List F128) → Bool)

def layOf (st : Setup) (sch : _root_.Flock.Schedule) : Zk.PadLayout := .new st.m st.kLog sch.k0

/-- Repetition r of table i's pads. -/
def padsAt (schs : Array (_root_.Flock.Schedule × Nat)) (i r : Nat) : PadsZk :=
  padsOf tape i r (layOf tabs[i]! schs[i]!.1)

def maskingAt (schs : Array (_root_.Flock.Schedule × Nat)) (i r : Nat) : Masking where
  lay := layOf tabs[i]! schs[i]!.1
  h := (padsAt tabs tape schs i r).h
  rep := r
  tPad := schs[i]!.2
  extra := tape.extra i
  lanePad := tape.lanePad i

/-- **Masked Flock**: `full` is each table's rank test. -/
def maskedParty (schs : Array (_root_.Flock.Schedule × Nat)) : Party C (Zk.Level0Msgs × Zk.L0Rec) Zk.ZkProof where
  sch := fun i => schs[i]!.1
  row := fun i => maskedRow schs[i]!.2 (tape.extra i) (tape.lanePad i) (lvl schs[i]!.1 0)
  side := fun i r => maskedSide ch tabs[i]! schs[i]!.1 (fitted tabs[i]!.merkle schs[i]!.1 (tape.salt i r))
    (maskingAt tabs tape schs i r) (full i) (domainOf spec i r) (padsAt tabs tape schs i r)
    (padsCommitted (padsAt tabs tape schs i r) (tape.innerSalt i r))
end Parties

end Verity.Flock.Argument.Prover

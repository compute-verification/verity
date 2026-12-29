import evidence.Constructions.Flock.Verifier.Variant

/-! The decision's steps as pure functions: each is a fragment of the
    deployed verifier's text, named. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript (TM)
open Lean (Json)

def wholeBytes (messages : List Rounds.Message) : V (Array ByteArray) :=
  match bytes messages with
  | some m => pure m.toArray
  | none => throw "a message is not a whole number of bytes"

def frameOf (s : Setting) (r : Nat) (m : Array ByteArray) : ByteArray := m.getD (s.schedule.place 2 0 + r) .empty

def frameLength (s : Setting) (m : Array ByteArray) : V Unit :=
  if 8*(frameOf s 0 m).size = 8*s.schedule.bound ∧ 8*(frameOf s 1 m).size = 8*s.schedule.bound then pure ()
  else throw "frame length"

/-- Repetition r's proof, from a frame of the setting's length. -/
def readFrame (s : Setting) (r : Nat) (b : ByteArray) : V ByteArray :=
  if h : 8*b.size = 8*s.schedule.bound then
    Verity.Flock.decodeProof s.schedule.bound s.profile.files.tags.table r (bitsOfBytes b ∘ Fin.cast h.symm)
  else throw "frame length"

/-- The two proof files, from the two frames of the setting's length. -/
def readFrames (s : Setting) (m : Array ByteArray) : V (Array ByteArray) := do
  frameLength s m
  return #[← readFrame s 0 (frameOf s 0 m),← readFrame s 1 (frameOf s 1 m)]

def sameDraw (s : Setting) (record : String) : V Unit :=
  unless Plain.sameSample (Witness.recordDraw record) (some (norm s.sample)) do throw "different sample"

/-- The deployed command's refusals after the checks. -/
def after (v : Variant) (p : Plain.Profile) (sample : Json) (t : Stmt) (record : String) : V Unit :=
  let i := p.files
  let parsed := ProvedScope.circuitOf (v.tags i) i.circuitFile i.tables
  let ks := if (v.tags i).hiddenOutputs then parsed else HmOut.parse (v.tags i) i.circuitFile i.tables
  Refusals.after (ProvedScope.checkOf parsed (v.tags i) v.zk i.publicFile i.count false false)
    v.zk false (v.tags i) i.tags #[(Setup.ofCircuit t).m] (some (norm sample)) (pure ()) i.program parsed ks
    (i.program.map ProvedScope.programDigest) record (v.files ks i) v.zk i.publicFile i.count
    (some (.tree (Zk.coinSpec #[i.tags.table])))

def oneTable (spec : SessionSpec) (st : Setup) : V Unit :=
  if #[st].size != spec.tables.size || #[st].size == 0 then throw "setup: one statement per table expected" else pure ()

def publicsOk (st : Setup) (sess : RunRecord) : V Unit := do
  for (st,p) in #[st].zip sess.publics do st.publics p

def countOk (spec : SessionSpec) (proofs : Array ByteArray) : V Unit :=
  if proofs.size != spec.repStreams.size then throw s!"{spec.repStreams.size} proofs expected" else pure ()

def listedOk (spec : SessionSpec) (sess : RunRecord) : V Unit :=
  if sess.proofSha.size != spec.repStreams.size ||
      !spec.repStreams.all (fun (_, _, w) => sess.proofSha.any (·.1 == w)) then
    throw s!"S17: proof_{spec.dk} does not list exactly the tables' rep streams"
  else pure ()

/-- S17: every proof file is the one whose digest the record names. -/
def receivedOk (spec : SessionSpec) (sess : RunRecord) (proofs : Array ByteArray) : V Unit := do
  for ((_, _, w), b) in spec.repStreams.zip proofs do
    if (sess.proofSha.find? (·.1 == w)).map (·.2) != some (hexOf (spec.dg b)) then
      throw s!"S17: {w}: the proof is not the one the server received"

def sameCap (spec : SessionSpec) (c0 c1 : ByteArray) : V Unit :=
  if c0 != c1 then throw s!"S18/R1: {spec.tables[0]!}: the reps' caps differ" else pure ()

def repName (spec : SessionSpec) (r : Nat) : String := s!"{spec.tables[0]!}/rep{r}"

def streamOf (spec : SessionSpec) (r : Nat) (sess : RunRecord) : V StreamRec :=
  match sess.streams.find? (·.name == repName spec r) with
  | some stream => pure stream
  | none => throw s!"S11: no stream {repName spec r}"

/-- The shape of a proof file, of a statement that adds `links` claims. -/
def shapeOf (v : Variant) (st : Setup) (sch : _root_.Flock.Schedule) (links : Nat) : Shape :=
  { m := st.m, kLog := st.kLog, claims := 2 + links, sched := sch, hashLen := st.merkle.digestLen,
    saltLen := v.saltLen st }

/-- The two claims the sumchecks leave about the table, before the statement's own. -/
def sumcheckClaims (v : Variant) (st : Setup) (p : v.Proof) (r : Reduced v.Value) : Array Claim :=
  let zc : ZcOut := { z := r.zerocheck.z, rho := r.zerocheck.rounds, rRest := r.zerocheck.coordinates, vA := 0, vB := 0, vC := 0 }
  let lc : LcOut := { w := 0, rPrime := r.lincheck.skip, rIn := r.lincheck.rounds }
  let claims := abcClaims st.m st.kLog zc lc
  #[{ claims[0]! with value := v.claimed r.w claims[0]! (v.inner p).ringSwitches[0]! },
    { claims[1]! with value := v.claimed r.c claims[1]! (v.inner p).ringSwitches[1]! }]

def startOf (spec : SessionSpec) (r : Nat) (stream : StreamRec) : Transcript :=
  Transcript.init stream.rounds (spec.domain spec.tables[0]! r).toUTF8

def consumed (spec : SessionSpec) (r : Nat) (stream : StreamRec) (tr : Transcript) : V Unit :=
  if tr.k != stream.rounds.size then
    throw s!"S15/R2: {repName spec r}: {stream.rounds.size - tr.k} recorded rounds were never consumed"
  else pure ()

def rootOk (v : Variant) (spec : SessionSpec) (r : Nat) (p : v.Proof) (sess : RunRecord) : V ByteArray :=
  if (v.inner p).cap.foldl (· ++ ·) ByteArray.empty != sess.rootB[0]! then
    throw s!"S16/R1: {repName spec r}: the proof's cap is not the committed root_B"
  else pure ((v.inner p).cap.foldl (· ++ ·) ByteArray.empty)

end Verity.Flock.Argument.Verifier

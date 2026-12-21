import VStarRecursive.SpotFlockPlainRun
import Flock.ZkServer.Session
import SPOT
import Constructions.Subset
import Frames
import Bytes

/- A single SPOT level checks a recorded plain Flock session. The record
   stands for the preceding interaction. Only its last two proof frames
   are replayed as messages. No proof generation or live device here. -/
namespace Connect
open VStar Verity
open FlockRun (Statement)
open SpotFlockRun (Audited)

def params : FlockRun.Params := ⟨"verity/flock-circuit",2^20⟩
def tree := FlockRun.coinSpec params
def population := 32
def count := 16
def bound : Nat := 2^20

abbrev Root := Bits 512
abbrev Coins := Bits (8 * SPOT.challengeBytes population count)
abbrev Proofs := Fin 2 → Bits (8 * bound)

/-- Derive the only permissible statement without consulting the session. -/
def derive (x : Audited) (root : Root) (coins : Coins) : Option Statement := do
  guard (x.population = population)
  let digest ← SpotFlockRun.commitment x
  guard (digest.data = (bytesOfBits root).data)
  let ids ← SPOT.subset population count (bytesOfBits coins)
  return { x.flock with sample := some (SpotFlockRun.sampleOf population ids) }

/-- The child inherits the complete parent statement. Only its sample changes. -/
theorem pinned (x : Audited) (root : Root) (coins : Coins) (st : Statement)
    (h : derive x root coins = some st) :
    x.population = population ∧ SpotFlockRun.commitment x = some (bytesOfBits root) ∧
    ∃ ids, SPOT.subset population count (bytesOfBits coins) = some ids ∧
      st = { x.flock with sample := some (SpotFlockRun.sampleOf population ids) } := by
  unfold derive at h
  simp only [guard,bind,Option.bind_eq_some_iff] at h
  split at h <;> simp_all
  obtain ⟨_,digest,hd,ids,selection,eq⟩ := h
  exact ⟨digest.trans (congrArg some (ByteArray.ext hd)),ids,selection,eq.symm⟩

#print axioms pinned

/-- Check both proof requests, including their stream identities. -/
def decode (h : Verity.Flock.History) : Except String (Array ByteArray) := do
  if h.size != 2 then throw "expected both proof frames"
  let some frames := Verity.Flock.frames bound h | throw "invalid frame"
  (Array.range 2).mapM fun i => do
    let some m := frames[i]? | throw "missing frame"
    let some r := FlockRun.proofOf (bytesOfBits m.2) | throw "invalid proof request"
    if r.rep != i || r.table != FlockRun.table params then throw "incorrect stream"
    return r.bytes

/-- Prepare once from one immutable file set. The verifier obtains its
    sample from the SPOT statement, never from the recording. -/
def prepare (files : Array (String × ByteArray)) :
    Except String (Audited × _root_.Flock.Witness.Inputs) := do
  let setup : FlockRun.SetupOf := fun i sample =>
    _root_.Flock.Stmt.setupTables i.tags i.circuitFile i.publicFile (.tree tree) i.count i.tables
      (sample.map _root_.Flock.norm) i.partition i.program
  let x ← SpotFlockRun.statementBy setup params files count
  let I ← FlockRun.inputsOf params files
  if let some why := _root_.Flock.ProvedScope.wideLeafWhy I.tags false false then throw why
  return (x,I)

def setup (I : _root_.Flock.Witness.Inputs) (st : Statement) :
    Except String (_root_.Flock.SessionSpec × _root_.Flock.Stmt) := do
  let (spec,sts) ← FlockRun.setupChecks false I I.tags (.tree tree) (st.sample.map _root_.Flock.norm)
  let #[t] := sts | throw "expected one table"
  FlockPlainRun.shapeOk st spec t
  return (spec,t)

def verify (x : Audited) (I : _root_.Flock.Witness.Inputs) (st : Statement) (text : String)
    (proofs : Array ByteArray) : Except String Unit := do
  if st.files != x.flock.files then throw "different files"
  let sample := st.sample.map _root_.Flock.norm
  if sample.isNone || sample != _root_.Flock.Witness.recordDraw text then throw "different sample"
  let (spec,t) ← setup I st
  (_root_.Flock.verify spec #[_root_.Flock.Setup.ofCircuit t] text proofs).mapError ("Flock.verify " ++ ·)
  FlockRun.refusals false I I.tags #[t] sample text (some (.tree tree))

def check (x : Audited) (I : _root_.Flock.Witness.Inputs) (text : String) (st : Statement)
    (h : Verity.Flock.History) := ((decode h).bind (verify x I st text)).isOk

def child (check : Statement → Verity.Flock.History → Bool) :=
  let send := fun i => Verity.Flock.reply (O := Done) (8*bound) fun (_ : Statement) (w : Proofs) _ => w i
  Verity.Flock.protocol [send 0,send 1] check

def audit (check : Statement → Verity.Flock.History → Bool) :=
  let choose := SPOT.level (O := Done) 512 (8*SPOT.challengeBytes population count)
    (fun _ (w : Root × Proofs) => .read w.1) derive
  choose.andThen (Parties.prove (fun _ w => w.2) (child check))

theorem checked (check : Statement → Verity.Flock.History → Bool) (x : Audited)
    (root : Root) (coins : Coins) (proofs : Proofs) :
    (audit check).verify x ((root,coins),proofs 0,proofs 1) = true ↔
      ∃ st, derive x root coins = some st ∧
        check st #[⟨8*bound,proofs 0⟩,⟨8*bound,proofs 1⟩] = true := by
  exact Parties.valid (fun _ (w : Root × Proofs) => w.2) (child check) (derive x root coins)
    (proofs 0, proofs 1)

/-- Expose the exact statement, bytes and successful call to the repository
    verifier. No premise about the meaning of its verdict is needed. -/
theorem verified (x : Audited) (I : _root_.Flock.Witness.Inputs) (text : String)
    (root : Root) (coins : Coins) (proofs : Proofs)
    (ok : (audit (check x I text)).verify x ((root,coins),proofs 0,proofs 1) = true) :
    ∃ st payload spec t, derive x root coins = some st ∧
      decode #[⟨8*bound,proofs 0⟩,⟨8*bound,proofs 1⟩] = .ok payload ∧
      setup I st = .ok (spec,t) ∧
      _root_.Flock.verify spec #[_root_.Flock.Setup.ofCircuit t] text payload = .ok () := by
  obtain ⟨st,hs,h⟩ := (checked _ _ _ _ _).mp ok
  unfold check at h
  cases d : decode #[⟨8*bound,proofs 0⟩,⟨8*bound,proofs 1⟩] with
  | error => rw [d] at h; contradiction
  | ok payload =>
    rw [d] at h
    change (verify x I st text payload).isOk = true at h
    unfold verify at h
    split at h
    · contradiction
    · simp only at h
      split at h
      · contradiction
      · cases e : setup I st with
        | error => rw [e] at h; contradiction
        | ok p =>
          obtain ⟨spec,t⟩ := p
          refine ⟨st,payload,spec,t,hs,rfl,e,?_⟩
          rw [e] at h
          simp only [bind, Except.bind] at h
          cases v : _root_.Flock.verify spec #[_root_.Flock.Setup.ofCircuit t] text payload with
          | error => rw [v] at h; contradiction
          | ok => rfl

#print axioms verified

end Connect

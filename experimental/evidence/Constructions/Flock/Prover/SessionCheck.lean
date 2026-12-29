import evidence.Constructions.Flock.Prover.SessionGraph
import evidence.Constructions.Flock.Prover.RingSwitchCheck
import evidence.Constructions.Flock.Prover.OpenCheck
import Proofs.Flock.Soundness.Discharge.ZkView.Wire

/-! A whole session run at a tiny schedule, plain and masked: one table of
    2^13 addresses, a statement of one claim, its two repetitions. The
    graph's proofs are encoded as files, and the deployed verifier's own
    `verifyRep` decodes and replays each. No deployed schedule is this
    small, so the schedule is given. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover.SessionCheck
open _root_.Flock
open _root_.Flock.Transcript
open OpenCheck (sch saltOf)
open Check (coins)

def st : Setup where
  m := 13
  kLog := Check.kLog
  digest := ByteArray.mk #[1,2,3]
  fold := Check.identity
  extra := fun _ => pure #[claim]
  publics := fun _ => pure ()
  merkle := .hm96Sha512
where
  /-- The statement's one claim, true of the honest trace at a point it fixes. -/
  claim : Claim :=
    let c : Claim := { value := 0, skip := skipWeights ⟨5,3⟩, x := (Array.range 7).map fun i => ⟨i.toUInt64 + 11,7⟩ }
    { c with value := Zk.claimCheck c (switchVec Check.honest c) }

def spec : SessionSpec :=
  { (default : SessionSpec) with tables := #["check"], domain := fun t r => s!"{t}/rep{r}", mPts := 3 }

def salt (_ r l q : Nat) : ByteArray := saltOf (r + 3 * l) q

def value (a b i : Nat) : F128 := ⟨(a * i + b).toUInt64,(i * i + a).toUInt64⟩

def tape : TapeZk :=
  { (default : TapeZk) with
    salt
    h := fun _ r => value (9 + r) 4
    mu := fun _ r => value (5 + r) 8
    padH := fun _ r => value (3 + r) 1
    padMu := fun _ r => value (7 + r) 2
    tauSalt := fun _ r => saltOf 5 r
    innerSalt := fun _ r j => saltOf (6 + r) j
    extra := fun _ e => value (13 * e + 1) 5
    lanePad := fun _ l => value (11 * l + 2) 9 }

/-- What the verifier's record holds of a session. -/
def recorded {P : Type} (p : Played P) : RunRecord :=
  { (default : RunRecord) with
    rootB := p.roots
    points := p.points
    streams := p.streams.mapIdx fun r rounds => { (default : StreamRec) with name := s!"check/rep{r}", rounds } }

/-- Every repetition's file passes, and opens the one committed root. -/
def passes {P : Type} (verify : RunRecord → Nat → P → V ByteArray) (p : Played P) : Bool :=
  p.proofs.size == 2 && (List.range 2).all fun r =>
    match p.proofs[r]? with
    | some shown => (verify (recorded p) r shown.2.2).toOption.isSome
    | none => false

def shape : Shape := { m := st.m, kLog := st.kLog, claims := 3, sched := sch, hashLen := 64, saltLen := some 192 }

def plainPlayed (tr : Trace) : V (Played _root_.Flock.Proof) := do
  let r ← (graphSession plainProofs #[st] (fun _ => pure sch) (fun schs => plainSession coins spec #[st] (fun _ => 1) schs salt)
    #[tr]).run 0
  return r.1.2

def maskedPlayed (tr : Trace) : V (Played Zk.ZkProof) := do
  let r ← (graphSession maskedProofs #[st] (fun _ => pure (sch,6))
    (maskedSession coins spec #[st] (fun _ => 1) tape fun _ _ => true) #[tr]).run 0
  return r.1.2

def plainPasses (p : Played _root_.Flock.Proof) : Bool :=
  passes (fun rec r proof => verifyRep spec st sch rec 0 r (Wire.proofFile shape proof)) p

def maskedPasses (p : Played Zk.ZkProof) : Bool :=
  passes (fun rec r proof => Zk.verifyRep spec st sch 6 rec 0 r (FlockSoundness.Discharge.ZkView.encZk shape proof)) p

/-- One message of the last repetition's zerocheck, moved. -/
def flip (p : _root_.Flock.Proof) : _root_.Flock.Proof :=
  { p with zerocheck := { p.zerocheck with rounds := p.zerocheck.rounds.modify 2 fun g => (g.1 + 1,g.2) } }

def changed {P : Type} (f : P → P) (p : Played P) : Played P :=
  { p with proofs := p.proofs.modify 1 fun s => (s.1,s.2.1,f s.2.2) }

/-- One guard a variant, so each session runs once: the honest one passes,
    and one flipped message is refused. -/
def holds {P : Type} (played : V (Played P)) (ok : Played P → Bool) (f : P → P) : Bool :=
  match played with
  | .ok p => ok p && !ok (changed f p)
  | .error _ => false

#guard holds (plainPlayed Check.honest) plainPasses flip
#guard holds (maskedPlayed Check.honest) maskedPasses fun p => { p with proof := flip p.proof }

end Verity.Flock.Argument.Prover.SessionCheck

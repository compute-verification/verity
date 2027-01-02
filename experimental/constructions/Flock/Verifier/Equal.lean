module

public import constructions.Flock.Verifier.Steps
public import constructions.Flock.Verifier.RingSwitch
public import constructions.Flock.Verifier.LinkClaims

/-! Expose the two repetitions and their common cap check at the deployed file interface.
The equality includes malformed files and the exact reason for rejection. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local
open Lean (Json)

variable (v : Variant)

def ligeritoOf (p : v.Proof) : LigeritoProof := (v.inner p).ligerito

/-- One repetition's check as the steps in sequence. -/
def repCheck (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r : Nat)
    (sess : RunRecord) (files : Array ByteArray) : V ByteArray := do
  let stream ← streamOf spec r sess
  let extras ← st.extra sess.points
  let p ← v.decode (shapeOf v st sch.1 extras.size) files[r]!
  v.admit st sch.1 p
  let red ← (sumchecks (v.held st sch.1) (v.reducing st) (v.pads p) (v.inner p)).run (startOf spec r stream)
  let sw ← (ringSwitch st.m (sumcheckClaims v st p red.1 ++ extras) (v.inner p).ringSwitches).run red.2
  let op ← (opening (v.hide sch.2 r p) st.merkle sch.1 sw.1.1 (v.inner p).cap (ligeritoOf v p) (basis sw.1.2)).run sw.2
  let tr ← (·.2) <$> (v.close st sch.1 p red.1 op.1).run op.2
  consumed spec r stream tr
  rootOk v spec r p sess

/-- The session's checks as the steps in sequence. -/
def sessionCheck (spec : SessionSpec) (st : Setup) (record : String) (proofs : Array ByteArray) : V Unit := do
  oneTable spec st
  v.coins spec
  let sess ← Record.decode spec record
  publicsOk st sess
  let sch ← v.schedule st
  countOk spec proofs
  listedOk spec sess
  receivedOk spec sess proofs
  let c0 ← repCheck v spec st sch 0 sess proofs
  let c1 ← repCheck v spec st sch 1 sess proofs
  sameCap spec c0 c1

/-- The decision as the steps in sequence. -/
def decisionCheck (s : Setting) (messages : List Rounds.Message) : V Unit := do
  let m ← wholeBytes messages
  let proofs ← readFrames s m
  let text ← record s m proofs
  sameDraw s text
  let (spec,t) ← Plain.setupWith v.zk v.tags s.profile s.sample
  sessionCheck v spec (Setup.ofCircuit t) text proofs
  after v s.profile s.sample t text

/-- The steps in sequence are the deployed decision of any profile whose
    verifier is the shared one over a check that, on one table, is the
    session's steps. -/
theorem check_eq_deployed (o : Ops)
    (check : SessionSpec → Array Setup → String → Array ByteArray → V Unit)
    (verifies : o.verify = Plain.verifyWith v.zk v.tags check v.files)
    (one : ∀ spec st record proofs, check spec #[st] record proofs = sessionCheck v spec st record proofs)
    (s : Setting) (messages : List Rounds.Message) :
    decisionCheck v s messages = decisionWith o s messages := by
  unfold decisionCheck decisionWith wholeBytes
  cases bytes messages with
  | none => rfl
  | some m =>
    simp only [pure_bind,readFrames,frameLength]
    by_cases h : 8*(frameOf s 0 m.toArray).size = 8*s.schedule.bound ∧ 8*(frameOf s 1 m.toArray).size = 8*s.schedule.bound
    · refine .trans ?_ (dite_eq_left h).symm
      simp only [readFrame,h,and_self,↓reduceIte,↓reduceDIte,Plain.decode,bind_assoc,pure_bind]
      refine bind_congr fun _ => bind_congr fun _ => bind_congr fun text => ?_
      rw [verifies]
      unfold Plain.verifyWith sameDraw after
      simp only [one]
      cases Plain.sameSample (Witness.recordDraw text) (some (norm s.sample)) <;> rfl
    · refine .trans ?_ (dite_eq_right h).symm
      simp only [h,↓reduceIte]
      rfl

end Verity.Flock.Argument.Verifier

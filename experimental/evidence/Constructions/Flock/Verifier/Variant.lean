import evidence.Constructions.Flock.Session
import evidence.Constructions.Flock.Verifier.Flow

/-! What the verifier's decision is made of: the kinds of its wires, and the
    places where plain and masked Flock differ, as one record of arguments.
    Everything else in the decision is one text for both. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript (TM)
open Lean (Json)

/-- Where plain and masked Flock differ in the decision. -/
structure Variant where
  zk : Bool
  tags : Witness.Inputs → Tags
  /-- the refusal of the files' form, among the refusals after the checks -/
  files : V Circuit → Witness.Inputs → V Unit
  /-- refused before the record is read -/
  coins : SessionSpec → V Unit
  /-- the Ligerito schedule, and the pads of level 0 -/
  schedule : Setup → V (_root_.Flock.Schedule × Nat)
  Proof : Type
  saltLen : Setup → Option Nat
  decode : Shape → ByteArray → V Proof
  /-- refusals on the decoded proof, before any coin is replayed -/
  admit : Setup → _root_.Flock.Schedule → Proof → V Unit
  cap : Proof → Array ByteArray
  /-- what the sumchecks leave: the claims about the committed table -/
  Reduced : Type
  /-- what the opening leaves -/
  Opened : Type
  reduce : Setup → _root_.Flock.Schedule → Proof → TM Reduced
  /-- the claims the ring switch opens, before the statement's own -/
  claims : Setup → Proof → Reduced → Array Claim
  switches : Proof → Array (Array F128)
  /-- the opening of repetition r at the batched claim -/
  opening : Setup → _root_.Flock.Schedule × Nat → Nat → Proof → F128 × Array Switched → TM Opened
  close : Setup → _root_.Flock.Schedule → Proof → Reduced → Opened → TM Unit

inductive Kind where
  | messages | files | bytes | text | unit | session | stream | claims | proof | transcript
  | reduced | switched | opened
  deriving DecidableEq, Repr

/-- The type of the values on a wire of each kind. A sumcheck's result
    travels with the transcript it left. -/
@[reducible] def Kind.type (v : Variant) : Kind → Type
  | .messages => List Rounds.Message
  | .files => Array ByteArray
  | .bytes => ByteArray
  | .text => String
  | .unit => Unit
  | .session => RunRecord
  | .stream => StreamRec
  | .claims => Array Claim
  | .proof => v.Proof
  | .transcript => Transcript
  | .reduced => v.Reduced × Transcript
  | .switched => (F128 × Array Switched) × Transcript
  | .opened => v.Opened × Transcript

@[reducible] def plain : Variant where
  zk := false
  tags := fun i => i.tags
  files := fun _ _ => pure ()
  coins := fun _ => pure ()
  schedule := fun st => match fast100 st.m with
    | some sch => pure (sch,0)
    | none => throw s!"m = {st.m}: no fast100 schedule"
  Proof := Proof
  saltLen := fun st => if st.merkle.saltBytes = 0 && !st.openedSalts then none else some st.merkle.saltBytes
  decode := _root_.Flock.decodeProof
  admit := fun st sch p =>
    if p.params != pcsParams st.merkle sch then throw "R7/F2: the proof's PCS parameters are not the pinned fast100 parameters"
    else pure ()
  cap := fun p => p.cap
  Reduced := ZcOut × LcOut
  Opened := Unit
  reduce := fun st _ p => do
    let zc ← bindAndZerocheck st.m st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) p.zerocheck
    let lc ← lincheck st.fold zc p.lincheck
    return (zc,lc)
  claims := fun st _ r => abcClaims st.m st.kLog r.1 r.2
  switches := fun p => p.ringSwitches
  opening := fun st sch _ p sw => ligerito st.merkle sch.1 sw.1 p.cap p.ligerito (basis sw.2)
  close := fun _ _ _ _ _ => pure ()

end Verity.Flock.Argument.Verifier

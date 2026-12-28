import evidence.Constructions.Flock.Session
import evidence.Constructions.Flock.Verifier.PlainSumchecks
import evidence.Constructions.Flock.Verifier.MaskedSumchecks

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
  /-- the proof in plain Flock's form: masked Flock's holds one, its values masked -/
  inner : Proof → _root_.Flock.Proof
  /-- the pads' root, absorbed with the statement -/
  pads : Proof → Option ByteArray
  /-- the statement as the sumchecks read it -/
  reducing : Setup → Reducing
  /-- a number of the proof as the verifier holds it -/
  Value : Type
  inhabited : Inhabited Value
  held : Setup → _root_.Flock.Schedule → Held Value
  /-- the value of a sumcheck's claim that the ring switch opens -/
  claimed : Value → Claim → Array F128 → F128
  /-- what the opening leaves -/
  Opened : Type
  /-- the opening of repetition r at the batched claim -/
  opening : Setup → _root_.Flock.Schedule × Nat → Nat → Proof → F128 × Array Switched → TM Opened
  close : Setup → _root_.Flock.Schedule → Proof → Reduced Value → Opened → TM Unit

instance (v : Variant) : Inhabited v.Value := v.inhabited

inductive Kind where
  | messages | files | bytes | text | unit | session | stream | claims | proof | transcript
  | reduced | switched | opened
  -- the sumchecks' wires
  | element | elements | message | value | constraints | zerocheckPoint | lincheckPoint
  -- a drawn result, and the transcript after it
  | drawnElement | drawnElements | drawnMessage
  -- the Merkle openings' wires
  | index | indices | bit | rows
  deriving DecidableEq, Repr

/-- The type of the values on a wire of each kind. A drawn result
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
  | .reduced => Reduced v.Value
  | .switched => (F128 × Array Switched) × Transcript
  | .opened => v.Opened × Transcript
  | .element => F128
  | .elements => Array F128
  | .message => F128 × F128
  | .value => v.Value
  | .constraints => Array (String × v.Value)
  | .zerocheckPoint => ZerocheckPoint
  | .lincheckPoint => LincheckPoint
  | .drawnElement => F128 × Transcript
  | .drawnElements => Array F128 × Transcript
  | .drawnMessage => (F128 × F128) × Transcript
  | .index => Nat
  | .indices => Array Nat
  | .bit => Bool
  | .rows => Array (Array F128)

/-- What a conditional reads on its test wire. -/
def truth (v : Variant) : Verity.Local.Val (Kind.type v) → Option Bool
  | ⟨.bit,b⟩ => some b
  | _ => none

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
  inner := id
  pads := fun _ => none
  reducing := plainReducing
  Value := F128
  inhabited := inferInstance
  held := fun _ _ => clear
  claimed := fun x _ _ => x
  Opened := Unit
  opening := fun st sch _ p sw => ligerito st.merkle sch.1 sw.1 p.cap p.ligerito (basis sw.2)
  close := fun _ _ _ _ _ => pure ()

end Verity.Flock.Argument.Verifier

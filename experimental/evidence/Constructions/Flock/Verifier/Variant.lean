import evidence.Constructions.Flock.Session
import evidence.Constructions.Flock.Verifier.PlainSumchecks
import evidence.Constructions.Flock.Verifier.MaskedSumchecks
import evidence.Constructions.Flock.Verifier.PlainOpening
import evidence.Constructions.Flock.Verifier.MaskedOpening
import evidence.Constructions.Flock.Verifier.OneEncoding

/-! What the verifier's decision is made of: the kinds of its wires, and the
    places where plain and masked Flock differ, as one record of arguments.
    Everything else in the decision is one text for both. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript (TM)
open Lean (Json)

/-- What the inner proof is about: where the pads sit, the proof, the
    constraints of the sumchecks and the ring switch, and the messages of
    level 0's lane phase, whose constraints are the last. -/
structure Closing (Proof Value : Type) where
  layout : Setup → _root_.Flock.Schedule → _root_.Flock.Zk.PadLayout
  inner : Proof → _root_.Flock.Zk.InnerProof
  constraints : Setup → _root_.Flock.Schedule → Proof → Reduced Value → Array (String × _root_.Flock.Zk.Lin)
  level0 : Proof → _root_.Flock.Zk.Level0Msgs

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
  /-- what the proof file holds, and its layout -/
  item : Item
  layout : Shape → Layout item
  /-- the test of where the layout ended, in the file it was read from -/
  finish : ByteArray → item.type → Nat → V Proof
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
  /-- the messages that hide the opening's level 0, when it is hidden -/
  blinding : Option (Proof → _root_.Flock.Zk.Level0Msgs)
  /-- the inner proof that ends a masked repetition -/
  closing : Option (Closing Proof Value)

/-- A proof file's proof: its layout read from the first byte, then the end. -/
def Variant.decode (v : Variant) (sh : Shape) (file : ByteArray) : V v.Proof := do
  let (x,r) ← (v.layout sh).run.run ⟨file,0⟩
  v.finish file x r.pos

/-- The end of a repetition. -/
def Variant.close (v : Variant) (st : Setup) (sch : _root_.Flock.Schedule) (p : v.Proof) (r : Reduced v.Value)
    (rec : _root_.Flock.Zk.L0Rec) : TM Unit :=
  match v.closing with
  | none => pure ()
  | some c => do
    let lanes ← liftM (_root_.Flock.Zk.ligeritoConstraints (c.layout st sch) rec (v.inner p).ligerito (c.level0 p))
    _root_.Flock.Zk.verifyInner (c.layout st sch) (c.inner p) (v.inner p).zerocheck.finalC
      (c.constraints st sch p r ++ lanes)

instance (v : Variant) : Inhabited v.Value := v.inhabited

/-- Repetition r's hiding of level 0, with t_pad coefficients a lane. -/
def Variant.hide (v : Variant) (tPad r : Nat) (p : v.Proof) : Option _root_.Flock.Zk.Level0 :=
  v.blinding.map fun msgs => ⟨tPad,r,msgs p⟩

inductive Kind where
  | messages | files | bytes | text | unit | session | stream | claims | proof | transcript
  | reduced | switched | opened
  -- the sumchecks' wires
  | element | elements | message | value | constraints | zerocheckPoint | lincheckPoint
  -- a drawn result, and the transcript after it
  | drawnElement | drawnElements | drawnMessage
  -- the Merkle openings' wires
  | index | indices | bit | rows
  -- the ring switch's wires
  | claim | switches
  -- the opening's wires: its state and transcript, and what its rounds draw
  | live | lanes | queries | sum | levels | openings | drawnLanes | drawnQueries
  -- the final check's wires
  | words | folded | sample | rowClaim
  -- the inner proof's wires
  | inner | forms | form | lane
  -- the proof file's wires: a part of it, and the reader after it
  | part (a : Item)
  -- the record's wires
  | json | jsons | retained | round | rounds | streams | digest | digests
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
  | .opened => _root_.Flock.Zk.L0Rec × Transcript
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
  | .claim => Claim
  | .switches => Array (Array F128 × Array F128)
  | .live => LState × Transcript
  | .lanes => Lanes
  | .queries => Queries
  | .sum => F256
  | .levels => Array (Array F256)
  | .openings => LevelProof
  | .drawnLanes => (Lanes × LState) × Transcript
  | .drawnQueries => (Queries × LState) × Transcript
  | .words => Array F256
  | .folded => Array F256 × F256
  | .sample => OodCtx
  | .rowClaim => ConsCtx
  | .inner => _root_.Flock.Zk.InnerProof
  | .forms => Array (String × _root_.Flock.Zk.Lin)
  | .form => _root_.Flock.Zk.Lin
  | .part a => a.type × Reader
  | .json => Json
  | .jsons => Array Json
  | .retained => Option ByteArray
  | .round => Round
  | .rounds => Array Round
  | .streams => Array StreamRec
  | .digest => String × String
  | .digests => Array (String × String)
  | .lane => _root_.Flock.Zk.Lin2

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
  item := .proof
  layout := fun sh => proofLayout sh 0
  finish := plainEnd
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
  blinding := none
  closing := none

/-- Plain Flock's deployed decoder is its layout's. -/
theorem plain_decode (sh : Shape) (file : ByteArray) : plain.decode sh file = _root_.Flock.decodeProof sh file :=
  (decodeProof_run sh file).symm

end Verity.Flock.Argument.Verifier

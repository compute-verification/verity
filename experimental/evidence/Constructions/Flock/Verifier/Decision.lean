import evidence.Constructions.Flock.Verifier.FramesGraph
import evidence.Constructions.Flock.Verifier.RingSwitchGraph
import evidence.Constructions.Flock.Verifier.OpeningGraph
import evidence.Constructions.Flock.Verifier.InnerGraph
import evidence.Constructions.Flock.Verifier.LayoutGraph
import evidence.Constructions.Flock.Verifier.RecordGraph

/-! The verifier's decision as one Core dataflow, for plain and masked Flock:
    the frames, the record, the statement, the session's checks, one body
    per repetition, the last tests. Each node is a step of Steps or a field
    of the variant, the record's a step of RecordSteps, a proof file's a read.
    The statement and the schedule read no message, so they are known when
    the graph is built and fix its shape. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local
open Lean (Json)

/-- The wires of one repetition's check. -/
inductive RepWire where
  | session | files | file | stream | extras | claims | proof | unit | reduced | switched | opened | transcript | cap
  deriving DecidableEq

/-- The wires of the decision. -/
inductive Wire where
  | messages | bytes | proofs | record | unit | session | cap0 | cap1
  deriving DecidableEq

variable (v : Variant)

/-- The sumchecks read the proof and the transcript. Their other wires are
    bound before they are read. -/
def sumcheckReads : ReduceWire → RepWire
  | .transcript => .transcript
  | _ => .proof

def sumcheckLeaves : RepWire → Option Settled
  | .reduced => some .reduced
  | .transcript => some .transcript
  | _ => none

/-- The ring switch reads the claims, the proof and the transcript. -/
def switchedReads : SwitchWire → RepWire
  | .claims => .claims
  | .transcript => .transcript
  | _ => .proof

def switchedLeaves : RepWire → Option Unit
  | .switched => some ()
  | _ => none

/-- The opening reads the proof and the switched claims. -/
def openingReads : OpeningWire → RepWire
  | .switched => .switched
  | _ => .proof

def openingLeaves : RepWire → Option Unit
  | .opened => some ()
  | _ => none

def closeReads : InnerWire → RepWire
  | .reduced => .reduced
  | .opened => .opened
  | .transcript => .transcript
  | _ => .proof

def closeLeaves : RepWire → Option Unit
  | .transcript => some ()
  | _ => none

/-- The end of a repetition: masked Flock's inner proof, in plain Flock nothing. -/
def ending {O : Type} (st : Setup) (sch : _root_.Flock.Schedule) (rest : Flow (Kind.type v) RepWire O) :
    Flow (Kind.type v) RepWire O :=
  match v.closing with
  | none => rest
  | some c => Flow.sub (closeFlow v c st sch) closeReads closeLeaves rest

/-- Repetition r of the one table: decode its proof file by its layout, replay its coins
    through the sumchecks, the ring switch and the opening, and return the
    proof's root. The statement adds `links` claims to the sumchecks' two. -/
def rep (links : Nat) (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    Flow (Kind.type v) RepWire Unit :=
  Flow.bind .stream (.unary "stream" .session .stream (streamOf spec r)) #v[.session] <|
  Flow.bind .extras (.unary "link claims" .session .claims fun (sess : RunRecord) => st.extra sess.points) #v[.session] <|
  Flow.bind .file (.unary "proof file" .files .bytes fun (files : Array ByteArray) => pure files[r]!) #v[.files] <|
  Flow.sub (decodeFlow v (shapeOf v st sch.1 links)) (fun _ => .file) (onto .proof) <|
  Flow.bind .unit (.unary "admit" .proof .unit (v.admit st sch.1)) #v[.proof] <|
  Flow.bind .transcript (.unary "start" .stream .transcript fun (stream : StreamRec) => pure (startOf spec r stream))
    #v[.stream] <|
  Flow.sub (sumcheckFlow v (v.held st sch.1) (v.reducing st)) sumcheckReads sumcheckLeaves <|
  Flow.bind .claims (.ternary "claims" .claims .proof .reduced .claims
    fun (extras : Array Claim) (p : v.Proof) (red : Reduced v.Value) => pure (sumcheckClaims v st p red ++ extras))
    #v[.extras,.proof,.reduced] <|
  Flow.sub (ringSwitchFlow v (2 + links)) switchedReads switchedLeaves <|
  Flow.sub (openingFlow v st.merkle sch r) openingReads openingLeaves <|
  Flow.bind .transcript (.unary "transcript" .opened .transcript fun (op : _root_.Flock.Zk.L0Rec × Transcript) => pure op.2)
    #v[.opened] <|
  ending v st sch.1 <|
  Flow.bind .unit (.binary "consumed" .stream .transcript .unit (consumed spec r)) #v[.stream,.transcript] <|
  Flow.bind .cap (.binary "root" .proof .session .bytes (rootOk v spec r)) #v[.proof,.session] <|
  .ret fun _ => .cap

/-- Each repetition reads the record and the proof files. Its other wires
    start at the unit wire and are bound before they are read. -/
def repReads : Dataflow.Batch Empty 2 RepWire → Wire
  | .inr (_,.session) => .session
  | .inr (_,.files) => .proofs
  | _ => .unit

def repRoots : Wire → Option (Dataflow.Batch Empty 2 Unit)
  | .cap0 => some (.inr (0,()))
  | .cap1 => some (.inr (1,()))
  | _ => none

/-- The session's checks on the record and the two proof files. `plan` lists
    the coins of a repetition's rounds. -/
def session {O : Type} (plan : List Nat) (links : Nat) (spec : SessionSpec) (st : Setup) (rest : Flow (Kind.type v) Wire O) :
    Flow (Kind.type v) Wire O :=
  Flow.bind .unit (.const "one table" .unit (oneTable spec st)) #v[] <|
  Flow.bind .unit (.const "coins" .unit (v.coins spec)) #v[] <|
  Flow.sub (recordFlow v spec plan) (fun _ => .record) (onto .session) <|
  Flow.bind .unit (.unary "publics" .session .unit (publicsOk st)) #v[.session] <|
  match v.schedule st with
  | .error e => Flow.bind .unit (.const "schedule" .unit (.error e)) #v[] rest
  | .ok sch =>
    Flow.bind .unit (.unary "proof count" .files .unit (countOk spec)) #v[.proofs] <|
    Flow.bind .unit (.unary "proofs listed" .session .unit (listedOk spec)) #v[.session] <|
    Flow.bind .unit (.binary "proofs received" .session .files .unit (receivedOk spec)) #v[.session,.proofs] <|
    Flow.loop (fun r : Fin 2 => item v (rep v links spec st sch r.val)) repReads repRoots <|
    Flow.bind .unit (.binary "same root" .bytes .bytes .unit (sameCap spec)) #v[.cap0,.cap1] rest

def framesLeaves : Wire → Option Unit
  | .proofs => some ()
  | _ => none

/-- The decision on every message of the interaction. -/
def decision (s : Setting) : Flow (Kind.type v) Wire Unit :=
  Flow.bind .bytes (.unary "bytes" .messages .files wholeBytes) #v[.messages] <|
  Flow.sub (framesFlow v s) (fun _ => .bytes) framesLeaves <|
  Flow.bind .record (.binary "record" .files .files .text (record s)) #v[.bytes,.proofs] <|
  Flow.bind .unit (.unary "sample" .text .unit (sameDraw s)) #v[.record] <|
  match Plain.setupWith v.zk v.tags s.profile s.sample with
  | .error e => Flow.bind .unit (.const "statement" .unit (.error e)) #v[] (.ret fun _ => .unit)
  | .ok (spec,t) =>
    session v s.schedule.plan (t.regions.size*spec.points) spec (Setup.ofCircuit t) <|
    Flow.bind .unit (.unary "after" .text .unit (after v s.profile s.sample t)) #v[.record] <|
    .ret fun _ => .unit

/-- The wires before the first step: the messages, and unit elsewhere. -/
def start (messages : List Rounds.Message) : Wire → Val (Kind.type v)
  | .messages => ⟨.messages,messages⟩
  | _ => ⟨.unit,()⟩

/-- Core's evaluation of the decision's graph: ok, or the refusal. -/
def decide (s : Setting) (messages : List Rounds.Message) : V Unit :=
  (fun _ => ()) <$> Flow.eval (truth v) (decision v s) (start v messages)

end Verity.Flock.Argument.Verifier

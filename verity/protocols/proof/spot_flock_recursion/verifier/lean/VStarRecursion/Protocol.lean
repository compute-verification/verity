module

public import CoreProtocol.Blobs
public import Spot.ChallengerInnerTrees
public import Flock
public import Flock.RecLinkPart
public import Spot.OneStageZk
public import VStarRecursive.Caller
public import VStarRecursive.PartVerdict
import all Init.Data.Ord.String
import all Lean.Data.Json.Basic
meta import CoreProtocol.Blobs
meta import Spot.ChallengerInnerTrees
meta import Flock
meta import Spot.OneStageZk

/-!
SPOT's recursive audit (`verity/sampled-proofs/recursive/v1`), a `Core.BlobProtocol`: one-stage v1's audit
(`Spot.OneStage.checkLive`) with its one verdict of record computed by V*'s compiled check, the recursive
verifier the auditor runs (`verity-verify-proof verify --zk` once per V* part with that part's recursive inputs), on the blobs.

* **params**: v1's, plus `recursive`, exactly `{"circuit", "draw", "parts", "public", "registration"}`: the SHA-512s of
  the inner statement's circuit file, its sample (`--rec-inner-draw`), its public file and the circuit registration
  (`--rec-inner-registration`, or null), and for each of V*'s statements at the inner shape, in `RecVStar.statements`'
  order, exactly `{"bindings", "circuit", "partition", "program", "registered"}`: the part's `--rec-bindings` object,
  its circuit's SHA-512, its partition object, its program's descriptor and its registered file (or null). The inner
  statement's program and partition are v1's `program` and `partition`, which must not be null. Every one of
  them is the verifier's own and is fixed before any coin, `RecDeploy.RecX`'s statement. Parameters that parse are
  refused by name (`Flock.RecSetup.RECURSION_REFUSED`), so no check below reaches an accept;
* **commitment**: v1's (the registration record);
* **evidence**: v1's without `verdicts`, with exactly one session, plus `recursive`, exactly `{"parts", "record", "rows",
  "transcript"}`: the SHA-512s of the inner session's record, of V*'s shared rows (`--rec-rows`, one file every part
  reads: they register the prover's running sums, so the prover stages them, `RecDeploy.Stage.rows`) and of the challenger's
  live-coin part's transcript of the inner session, and for each part `{"public", "record", "reps"}`: its staged public file's
  SHA-512, its `session.json`'s and `{file: SHA-512}` naming at least each rep file its session reads;
* **blobs**: the files those digests name (`Core.Blobs`);
* **inner coins** (`innerCoinsHeld`): v1's `challenger`, with its `window_root`, must be named
  (`OneStageZk.NO_CHALLENGER`), and the inner session's coins are the challenger's: the window's challenger session, as
  the evidence's `coins` show it under the challenger's key (`OneStageZk.treesOf`), logs exactly one coin tree, the inner
  record's `coin_tree`, and opened every round of it the challenger's live-coin part's transcript lists, as it lists it, after the bytes
  the challenger's live-coin part opens it after, and no other (`Challenger.innerTreesReason`); else the check refuses, before any part
  is verified;
* **check**: the verifier's inner shape from the inner statement's files (`RecVStar.innerOf`, as `verity-verify-proof
  rec-inner --program` writes it), and Flock's plain verifier's own checks on the inner statement at its sample
  (`innerOk`, `RecDeploy.innerOk`); then, for each part `j`, `verity-verify-proof verify --zk --statement verity/flock-circuit`
  with the part's `--circuit`, `--public`, `--partition`, `--program`, `--registered`, `--rec-inner`, `--rec-part j`,
  `--rec-bindings` and `--rec-rows`, the inner statement's files (`--rec-inner-circuit`, `--rec-inner-public`,
  `--rec-inner-partition`, `--rec-inner-program`, `--rec-inner-statement verity/flock-circuit+plain-leaves
  --rec-inner-draw`), `--rec-inner-session`, `--rec-inner-transcript` and
  `--rec-inner-registration`, no link table (no `--rec-links`), and one `--session`
  (`partVerdict`, the Flock library calls `verifyCmd` makes on that path, as `recursion_e2e`'s lean step runs it); then
  v1's live check (`OneStage.checkLive`: at the coins `OneStage.coinsOf` reads, the challenger's) on one verdict of record (`flock-verify/<session>`), accepted exactly when every part's is, whose units are the
  inner public file's units at the inner record's sample; its acceptance held to the caller's check against the inner
  statement's verifier (`Caller.gate`).

**Form.** Only the dense form, the one `Flock.Guarantees.RecursiveKSAt`'s statements (`RecDeploy.DenseAt`) cover: the
inner circuits are public (no `--hide`), there is no RecSparse phase (no `--sparse`), and an inner circuit whose META
names R's shape is refused, as `rec-inner` refuses it without `--sparse`. One recursive session, with one part per V*
statement at the inner shape, in order. Any other form is refused, as are a part statement with plain SHA-512 leaves
(`verify --zk`'s refusal) and a staged public file, inner record or transcript of `2^56` bytes or more (`fits`).

Without blobs (`toProtocol`) every check rejects: no blob holds the inner circuit file.
-/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace VStar.Recursive

open Lean (Json)
open Flock (V)
open Spot

def PROTOCOL : String := "verity/sampled-proofs/recursive/v1"

structure Params where
  base : OneStage.Params
  own : Own

structure Evidence where
  base : OneStage.Evidence
  proofs : Proofs

private def exactly (j : Json) (ks : Array String) (what : String) : V Unit :=
  if keys? j != some (sortStrings ks) then throw s!"the keys of {what} are not {", ".intercalate (sortStrings ks).toList}"
  else pure ()

private def digest? (s : String) : Bool := s.length == 128 && isHex s

private def digestOf (j : Json) (what : String) : V String := do
  let .str d := j | throw s!"{what} is not a SHA-512 digest (128 lowercase hex)"
  if !digest? d then throw s!"{what} is not a SHA-512 digest (128 lowercase hex)"
  pure d

private def objOrNull (j : Json) (what : String) : V (Option Json) :=
  match j with
  | .null => pure none
  | o@(.obj _) => pure (some o)
  | _ => throw s!"{what} is not an object or null"

private def without (j : Json) (k : String) : List (String × Json) :=
  match j with
  | .obj kvs => (kvs.toArray.filter (·.1 != k)).toList
  | _ => []

private def partOwnOf (j : Json) : V PartOwn := do
  exactly j #["bindings", "circuit", "partition", "program", "registered"] "a part"
  let circuit ← digestOf (getD j "circuit") "a part's circuit"
  let (bindings@(.obj _), partition@(.obj _), programJ@(.obj _)) := (getD j "bindings", getD j "partition", getD j "program")
    | throw "a part's bindings, partition and program are not objects"
  pure { bindings, circuit, partition, programJ, program := (← Flock.canon programJ).toUTF8,
         registered := ← objOrNull (getD j "registered") "a part's registered" }

/-- The params' `recursive`, with v1's program and partition the inner statement's. -/
def ownOf (rec_ programJ : Json) (partition : Option Json) : V Own := do
  exactly rec_ #["circuit", "draw", "parts", "public", "registration"] "recursive"
  let circuit ← digestOf (getD rec_ "circuit") "recursive: circuit"
  let pub ← digestOf (getD rec_ "public") "recursive: public"
  let draw ← digestOf (getD rec_ "draw") "recursive: draw"
  let docket ← match getD rec_ "registration" with
    | .null => pure none
    | j => some <$> digestOf j "recursive: registration"
  let some partition := partition
    | throw "partition is null: the inner statement is set up against the verifier's own partition object"
  let .arr ps := getD rec_ "parts" | throw "recursive: parts is not a list"
  pure { circuit, pub, draw, docket, programJ, program := (← Flock.canon programJ).toUTF8, partition,
         parts := ← ps.mapM partOwnOf }

def paramsOfJson (j : Json) : V Params := do
  let some r := field? j "recursive"
    | throw "the parameters name no recursive (the inner circuit's digest and V*'s parts)"
  let rest := Json.mkObj (without j "recursive")
  let base ← OneStage.paramsOfJson rest
  discard <| (ownOf r (getD rest "program") base.verifier.partition).mapError (s!"recursive: " ++ ·)
  throw Flock.RecSetup.RECURSION_REFUSED

/-- The `verdicts` command's own inputs: exactly `{"partition", "program", "recursive"}`. -/
def ownOfJson (j : Json) : V Own := do
  exactly j #["partition", "program", "recursive"] "the verifier's own inputs"
  let (programJ@(.obj _), partition@(.obj _)) := (getD j "program", getD j "partition")
    | throw "the program and the partition are not objects"
  ownOf (getD j "recursive") programJ (some partition)

private def partProofOf (j : Json) : V PartProof := do
  exactly j #["public", "record", "reps"] "a part's session"
  let (.str pub, .str record, .obj _) := (getD j "public", getD j "record", getD j "reps")
    | throw "a part's session is not its public file's, its record's and its rep files' digests"
  let reps ← (entries (getD j "reps")).mapM fun (f, d) => match d with
    | .str d => pure (f, d)
    | _ => throw s!"a part's rep file {f}'s digest is not a string"
  pure { pub, record, reps }

/-- The evidence's `recursive`. -/
def proofsOf (j : Json) : V Proofs := do
  exactly j #["parts", "record", "rows", "transcript"] "the evidence's recursive"
  let (.str record, .str rows, .str transcript) := (getD j "record", getD j "rows", getD j "transcript")
    | throw "recursive: record, rows and transcript are not digests"
  let .arr ps := getD j "parts" | throw "recursive: parts is not a list"
  pure { record, rows, transcript, parts := ← ps.mapM partProofOf }

def evidenceOf (b : ByteArray) : V Evidence := do
  let j ← Core.canonicalJson b
  if !(j matches .obj _) then throw "the evidence is not an object"
  if (field? j "verdicts").isSome then
    throw "the evidence names verdicts: this audit's verdict is its own run of V*'s compiled check on the proofs"
  let some r := field? j "recursive" | throw "the evidence names no recursive (the recursive session's files)"
  let base ← OneStage.evidenceOf (← Flock.canon (Json.mkObj (without j "recursive" ++ [("verdicts", Json.mkObj [])]))).toUTF8
  if base.sessions.size != 1 then
    throw s!"the evidence names {base.sessions.size} sessions: a recursive audit is one recursive session"
  pure { base, proofs := ← proofsOf r }

/-- The one inner form the recursive audit's soundness covers, `RecDeploy`'s `Form.Dense`: public inner circuits
(`holo = false`), no RecSparse phase and no R. -/
def dense (i : Flock.RecVStar.Inner) : Bool := !i.holo && i.sparse.isNone && i.stacked.isNone

/-- `j`'s canonical bytes (`Flock.canon`): the form the statement the component's inputs name carries a parsed field
in. -/
def canonBytes (j : Json) : V ByteArray := do
  pure (← Flock.canon j).toUTF8

/-- What the statement the inputs name encodes beside one Flock statement's or the whole's files: its length words,
flags and format strings. -/
def STMT_OVER : Nat := 1024

/-- **Part `j`'s bytes in the statement the inputs name**: its statement's name, circuit, staged public file and program,
and the canonical bytes of its partition, registered reads, sample (the one `partVerdict` reads off its record) and
bindings. -/
def partSize (j : Nat) (p : PartOwn) (s : PartProof) (bs : Core.Blobs) : V Nat := do
  let some tags0 := Flock.Tags.find? STATEMENT | throw s!"the statement {STATEMENT} is not known"
  let circuitB ← bs.get p.circuit s!"part {j}'s circuit"
  let pubB ← bs.get s.pub s!"part {j}'s public file"
  let tags := Flock.Zk.tags tags0 (Flock.Zk.maskLogOf circuitB) 1
  let some record := String.fromUTF8? (← bs.get s.record s!"part {j}'s record")
    | throw s!"part {j}'s record is not UTF-8"
  let sampleB ← (if tags.hm96Rows then Flock.Witness.recordDraw record else none).mapM canonBytes
  let regB ← p.registered.mapM canonBytes
  let partitionB ← canonBytes p.partition
  let bindingsB ← canonBytes p.bindings
  pure (STMT_OVER + STATEMENT.toUTF8.size + circuitB.size + pubB.size + p.program.size + partitionB.size +
    (regB.map (·.size)).getD 0 + (sampleB.map (·.size)).getD 0 + bindingsB.size)

/-- The parts' bytes in the statement, part `j` on. -/
def partsSize (bs : Core.Blobs) : Nat → List PartOwn → List PartProof → V Nat
  | j, p :: ps, s :: ss => do
    let a ← partSize j p s bs
    let b ← partsSize bs (j + 1) ps ss
    pure (a + b)
  | _, _, _ => pure 0

/-- **A bound on the bytes of the statement the inputs name** (`Names`): the inner statement's name, circuit, public file,
sample and program and its partition's canonical bytes, the inner shape's canonical bytes, the registration and each
part's (`partsSize`). -/
def statementSize (h : InnerHeld) (o : Own) (pr : Proofs) (bs : Core.Blobs) : V Nat := do
  let circuitB ← bs.get o.circuit "the inner circuit"
  let pubB ← bs.get o.pub "the inner public file"
  let sampleB ← bs.get o.draw "the inner statement's draw"
  let regB ← o.docket.mapM fun d => bs.get d "rec inner registration"
  let partitionB ← canonBytes o.partition
  let shapeB ← canonBytes h.shape.toJson
  let partsB ← partsSize bs 0 o.parts.toList pr.parts.toList
  pure (STMT_OVER + (STMT_OVER + INNER_STATEMENT.toUTF8.size + circuitB.size + pubB.size + sampleB.size + o.program.size +
    partitionB.size) + shapeB.size + (regB.map (·.size)).getD 0 + partsB)

/-- `need` on the statement's size: it is under `limit` bytes (`FIELD_MAX` in `partVerdicts`), so every part's
statement, which encodes it, keeps its length words under `2^64`. -/
def statementFits (limit : Nat) (h : InnerHeld) (o : Own) (pr : Proofs) (bs : Core.Blobs) : V Unit := do
  let n ← statementSize h o pr bs
  need (n < limit) s!"the statement the inputs name is {n} bytes, {limit} or more"

/-- Whether each parsed field's canonical bytes parse back to it (the sample up to `Flock.norm`, the inner shape through
`Inner.ofJson`): that `Names`' canonical pins agree with its parsed ones at these inputs. The difftest's, at the honest
session. -/
def roundTrips (h : InnerHeld) (o : Own) (pr : Proofs) (bs : Core.Blobs) : V Bool := do
  let back (j : Json) : V Bool := do pure ((Flock.JsonParse.parse (← Flock.canon j)).toOption == some j)
  let shapeOk := (do Flock.RecVStar.Inner.ofJson (← Flock.JsonParse.parse (← Flock.canon h.shape.toJson))).toOption == some h.shape
  let mut ok := shapeOk && (← back o.partition)
  let some tags0 := Flock.Tags.find? STATEMENT | throw s!"the statement {STATEMENT} is not known"
  for (p, s) in o.parts.zip pr.parts do
    let circuitB ← bs.get p.circuit "a part's circuit"
    let tags := Flock.Zk.tags tags0 (Flock.Zk.maskLogOf circuitB) 1
    let record := (String.fromUTF8? (← bs.get s.record "a part's record")).getD ""
    let draw := if tags.hm96Rows then Flock.Witness.recordDraw record else none
    let sampleOk ← match draw with
      | none => pure true
      | some d => do pure ((Flock.JsonParse.parse (← Flock.canon d)).toOption.map Flock.norm == some d)
    let regOk ← match p.registered with
      | none => pure true
      | some r => back r
    ok := ok && sampleOk && regOk && (← back p.partition) && (← back p.bindings)
  pure ok

/-- **The recursive session's verdict**: the inner session held (`innerHeld`), one part per V* statement at its shape
(`RecVStar.statements`), in order, and each part's verdict (`partVerdict`), and the statement the inputs name under
`FIELD_MAX` bytes (`statementFits`). Each part's verdict, by its statement's name, and the session's: accepted exactly when
every part's is. -/
def partVerdicts (o : Own) (pr : Proofs) (bs : Core.Blobs) : V (InnerHeld × Array (String × V Unit)) := do
  let h ← innerHeld o pr bs
  let ss ← Flock.RecVStar.statements h.shape
  need (dense h.shape) "recursive: the inner shape is not dense (private inner circuits, RecSparse or R)"
  need (o.parts.size == ss.size)
    s!"recursive: the verifier holds {o.parts.size} parts, and V* has {ss.size} statements at the inner shape"
  need (pr.parts.size == ss.size)
    s!"recursive: the evidence has {pr.parts.size} part sessions, and V* has {ss.size} statements at the inner shape"
  let vs ← partsAt h ss o pr bs (List.range ss.size)
  statementFits FIELD_MAX h o pr bs
  pure (h, vs.toArray)
where
  /-- The parts `js`' verdicts, in order: part `j`'s at V*'s statement `j`. -/
  partsAt (h : InnerHeld) (ss : Array VStar.Stmt) (o : Own) (pr : Proofs) (bs : Core.Blobs) :
      List Nat → V (List (String × V Unit))
    | [] => pure []
    | j :: js => match ss[j]?, o.parts[j]?, pr.parts[j]? with
      | some sj, some p, some s => do
        let v ← partVerdict h j p s bs
        pure ((sj.name, v) :: (← partsAt h ss o pr bs js))
      | _, _, _ => throw "recursive: a part out of range"

/-- The units the recursive session proved: the inner public file's unit indices (`units.indices`) of the instances the
inner record drew (`unit_draw.units`), ascending (`OneStageZk.provedUnits`). -/
def provedUnits (pubB : ByteArray) (record : String) : V (Array Nat) := OneStageZk.provedUnits pubB record

/-- The units an accepted recursive session proved (`provedUnits` at the inner public file and record), and none for a
refused one. -/
def unitsOf (ok : Bool) (o : Own) (pr : Proofs) (bs : Core.Blobs) : V (Array Nat) :=
  if ok then do
    provedUnits (← bs.get o.pub "the inner public file")
      ((String.fromUTF8? (← bs.get pr.record "the inner session's record")).getD "")
  else pure #[]

/-- A part's verdict as the audit's verdict reports it. -/
def partJson (x : String × V Unit) : Json :=
  Json.mkObj [("statement", Json.str x.1), ("accepted", Json.bool x.2.toBool),
    ("why", Json.str (match x.2 with | .ok () => "" | .error e => e))]

/-- The audit's verdict of record: accepted or not, the session, the first part's refusal, the units it proved, each
part's verdict and the inner program's digest. -/
def verdictJson (ok : Bool) (session why : String) (units : Array Nat) (parts : Array Json) (programSha : Option String) :
    Json :=
  Json.mkObj ([("accepted", Json.bool ok), ("of_record", Json.bool true), ("session", Json.str session),
    ("why", Json.str why), ("units", natsJson units), ("parts", Json.arr parts)] ++
    (match programSha with | some h => [("program_sha512", Json.str h)] | none => []))

theorem verdictJson_accepted (ok : Bool) (session why : String) (units : Array Nat) (parts : Array Json)
    (programSha : Option String) : getD (verdictJson ok session why units parts programSha) "accepted" = .bool ok := by
  cases programSha <;> rfl

/-- The audit's one verdict of record, `flock-verify/<session>`, with the units an accepted one proved and each part's
verdict. A refusal where the inputs refuse before any session, or where an accepted session's inner program is not the
partition object's, or its proved units are not the evidence's. -/
def verdicts (o : Own) (session : String) (pr : Proofs) (provedUnits? : Option (Array Nat)) (bs : Core.Blobs) :
    V (Array (String × Json)) := do
  let parts := (← partVerdicts o pr bs).2
  let ok := parts.all (·.2.toBool)
  let why := match parts.findIdx? (!·.2.toBool) with
    | some j => match parts[j]? with
      | some (nm, .error e) => s!"part {j} ({nm}): {e}"
      | _ => ""
    | none => ""
  let programSha := OneStageZk.programDigest o.program
  let want := getD o.partition "program"
  need (!(ok && (programSha.map Json.str) != some want))
    s!"session {session}'s inner program is {programSha.getD "none"}, not the partition object's {want.compress}"
  let units ← unitsOf ok o pr bs
  need (!(ok && provedUnits?.any (units.qsort (· < ·) != ·)))
    "the units the recursive session proved are not the evidence's proved_units"
  pure #[(s!"flock-verify/{session}", verdictJson ok session why units (parts.map partJson) programSha)]

/-- A blob as JSON: refused where no blob holds it or it isn't UTF-8, `null` where it isn't JSON. -/
private def jsonBlob (bs : Core.Blobs) (d what : String) : V Json := do
  let some s := String.fromUTF8? (← bs.get d what) | throw s!"{what} is not UTF-8"
  pure ((Json.parse s).toOption.getD Json.null)

/-- **The inner session's coins are the challenger's**: the coin trees the window's challenger session shows it sampled
and opened (`OneStageZk.treesOf`: from the evidence's `coins` under the parameters' challenger, which must be named), and
the inner session `session` held to them (`Challenger.innerTreesReason`): its record's `coin_tree` the one tree logged,
the challenger's live-coin part's transcript's link points and every round it lists opened as it says, after the bytes the challenger's live-coin part
opens it after (`rec_live.link_after`, `round_after`), and every opening the log shows one the transcript reads. Every
part's check then holds the record's coins to the transcript's (`Flock.RecVStar.innerCommits`, `innerLink`), so the
inner coins every part reads are the ones the challenger's signed release log shows. -/
def innerCoinsHeld (p : Params) (session : String) (e : Evidence) (bs : Core.Blobs) : V Unit := do
  let ts ← OneStageZk.treesOf p.base e.base
  let record ← jsonBlob bs e.proofs.record "the inner session's record"
  let transcript ← jsonBlob bs e.proofs.transcript "rec inner transcript"
  if let some why := Challenger.innerTreesReason ts #[(session, getD record "coin_tree", transcript)] then throw why

/-- The verdict of record (`verdicts`) once the inner session's coins are held (`innerCoinsHeld`). -/
def heldVerdicts (p : Params) (session : String) (e : Evidence) (bs : Core.Blobs) : V (Array (String × Json)) := do
  innerCoinsHeld p session e bs
  verdicts p.own session e.proofs (some e.base.provedUnits) bs

theorem heldVerdicts_ok {p : Params} {session : String} {e : Evidence} {bs : Core.Blobs} {vs : Array (String × Json)}
    (h : heldVerdicts p session e bs = .ok vs) : verdicts p.own session e.proofs (some e.base.provedUnits) bs = .ok vs := by
  unfold heldVerdicts at h
  cases hc : innerCoinsHeld p session e bs with
  | error err => rw [hc] at h; cases h
  | ok u => cases u; rw [hc] at h; exact h

def checkBlobs (p : Params) (c : OneStage.Commitment) (e : Evidence) (bs : Core.Blobs) :
    Core.Outcome OneStage.Public Core.Integrity :=
  match e.base.sessions[0]? with
  | none => .reject "proofs: a recursive audit is one recursive session"
  | some session =>
  match heldVerdicts p session e bs with
  | .error err => .reject s!"proofs: {err}"
  | .ok vs => Caller.gate c.record p.base.verifier (OneStage.checkLive p.base c { e.base with verdicts := vs })

def protocol : Core.BlobProtocol where
  id := PROTOCOL
  Params := Params
  Commitment := OneStage.Commitment
  Evidence := Evidence
  Public := OneStage.Public
  Profile := Core.Integrity
  params := paramsOfJson
  commitment := OneStage.commitmentOf
  evidence := evidenceOf
  digest c := c.digest
  check p c e := checkBlobs p c e Core.Blobs.empty
  publicJson := OneStage.publicJson
  profileJson := Core.Integrity.toJson
  checkBlobs := checkBlobs

/-- `protocol.main`'s commands, and `verdicts OWN PROOFS [BLOB ...]`: the recursive session's part verdicts alone
(`partVerdicts`), from the verifier's own inputs (`ownOfJson`) and the evidence's `recursive` (`proofsOf`), each file
canonical JSON; one line, `{"parts": [{"statement", "accepted", "why"}, ...]}` in V*'s order or `{"refused": why}`, exit 0
when every part accepted, else 1. The difftest holds each part's to `verity-verify-proof verify --zk` at that part's flags. -/
def main (args : List String) : IO UInt32 := do
  match args with
  | "verdicts" :: own :: proofs :: blobs =>
    let bs ← blobs.toArray.mapM fun (f : String) => IO.FS.readBinFile f
    let ownB ← IO.FS.readBinFile own
    let proofsB ← IO.FS.readBinFile proofs
    let r : V (Array (String × V Unit)) := do
      let pr ← proofsOf (← Core.canonicalJson proofsB)
      pure (← partVerdicts (← ownOfJson (← Core.canonicalJson ownB)) pr (Core.Blobs.ofArray bs)).2
    let line := match r with
      | .ok vs => Json.mkObj [("parts", Json.arr (vs.map fun (nm, v) => Json.mkObj [("statement", Json.str nm),
          ("accepted", Json.bool v.toBool), ("why", Json.str (match v with | .ok () => "" | .error e => e))]))]
      | .error e => Json.mkObj [("refused", Json.str e)]
    IO.println ((Flock.canon line).toOption.getD line.compress)
    return if (r.toOption.map fun vs => vs.all (·.2.toBool)).getD false then 0 else 1
  | "statement" :: limit :: own :: proofs :: blobs =>
    let bs := Core.Blobs.ofArray (← blobs.toArray.mapM fun (f : String) => IO.FS.readBinFile f)
    let ownB ← IO.FS.readBinFile own
    let proofsB ← IO.FS.readBinFile proofs
    let r : V Json := do
      let pr ← proofsOf (← Core.canonicalJson proofsB)
      let o ← ownOfJson (← Core.canonicalJson ownB)
      let h ← innerHeld o pr bs
      let fitsWhy := match statementFits limit.toNat! h o pr bs with
        | .ok () => ""
        | .error e => e
      pure (Json.mkObj [("size", Lean.toJson (← statementSize h o pr bs)), ("round_trips", Json.bool (← roundTrips h o pr bs)),
        ("fits", Json.str fitsWhy)])
    let line := match r with
      | .ok j => j
      | .error e => Json.mkObj [("refused", Json.str e)]
    IO.println ((Flock.canon line).toOption.getD line.compress)
    return if r.toOption.isSome then 0 else 1
  | _ => protocol.main args

end VStar.Recursive

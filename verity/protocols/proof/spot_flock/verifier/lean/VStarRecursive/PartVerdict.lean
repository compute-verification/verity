module

public import CoreProtocol.Blobs
public import Flock
public import Flock.RecLinkPart
public import Spot.OneStageZk
meta import CoreProtocol.Blobs
meta import Flock
meta import Spot.OneStageZk

/-!
A V* part's verdict in SPOT's recursive audit (`partVerdict`), and the inner session it reads (`innerHeld`), on blobs:
the recursive audit's check (`VStarRecursion.Protocol`) runs it on the evidence's blobs, and recursion's outer spec on
the blobs of what a part's run holds (`runVerdict`).
-/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace VStar.Recursive

open Lean (Json)
open Flock (V)
open Spot

/-- The statement every V* part's session proves. -/
def STATEMENT : String := "verity/flock-circuit"
/-- The inner statement's tags, as each V* part's setup is told to set it up (`--rec-inner-statement`). -/
def INNER_STATEMENT : String := Flock.Tags.circuitPlainLeaves.name

/-- A V* part, as the verifier holds it before any coin. -/
structure PartOwn where
  bindings : Json
  circuit : String
  partition : Json
  programJ : Json
  program : ByteArray
  registered : Option Json

def exactly (j : Json) (ks : Array String) (what : String) : V Unit :=
  if keys? j != some (sortStrings ks) then throw s!"the keys of {what} are not {", ".intercalate (sortStrings ks).toList}"
  else pure ()

def digest? (s : String) : Bool := s.length == 128 && isHex s

def digestOf (j : Json) (what : String) : V String := do
  let .str d := j | throw s!"{what} is not a SHA-512 digest (128 lowercase hex)"
  if !digest? d then throw s!"{what} is not a SHA-512 digest (128 lowercase hex)"
  pure d

def objOrNull (j : Json) (what : String) : V (Option Json) :=
  match j with
  | .null => pure none
  | o@(.obj _) => pure (some o)
  | _ => throw s!"{what} is not an object or null"

/-- A part as the verifier's own inputs name it: exactly `{"bindings", "circuit", "partition", "program",
"registered"}`. -/
def partOwnOf (j : Json) : V PartOwn := do
  exactly j #["bindings", "circuit", "partition", "program", "registered"] "a part"
  let circuit ← digestOf (getD j "circuit") "a part's circuit"
  let (bindings@(.obj _), partition@(.obj _), programJ@(.obj _)) := (getD j "bindings", getD j "partition", getD j "program")
    | throw "a part's bindings, partition and program are not objects"
  pure { bindings, circuit, partition, programJ, program := (← Flock.canon programJ).toUTF8,
         registered := ← objOrNull (getD j "registered") "a part's registered" }

/-- The verifier's own inputs: the inner statement's circuit, public file, sample and registration digests, its program
and partition, and the parts. -/
structure Own where
  circuit : String
  pub : String
  sample : String
  docket : Option String
  programJ : Json
  program : ByteArray
  partition : Json
  parts : Array PartOwn

/-- A V* part's session, as the prover sends it: its staged public file, its record and its rep files. -/
structure PartProof where
  pub : String
  record : String
  reps : Array (String × String)

/-- The recursive session's files, by SHA-512. -/
structure Proofs where
  record : String
  rows : String
  transcript : String
  parts : Array PartProof

/-- The end of the line that starts at `i` (the next newline's index, or the end). -/
def lineEnd (b : ByteArray) (i : Nat) : Nat :=
  if h : i < b.size then (if b[i] == 10 then i else lineEnd b (i + 1)) else i
termination_by b.size - i

/-- `verity-verify-proof`'s `innerMeta` on the inner circuit's bytes: its `META` line among its first nine, as JSON. -/
def metaOf (b : ByteArray) : V Json := do
  let mut at_ := 0
  for _ in [0:9] do
    if at_ < b.size then
      let e := lineEnd b at_
      let some line := String.fromUTF8? (b.extract at_ e) | throw "rec inner circuit: not UTF-8"
      if line.startsWith "META " then
        match Flock.JsonParse.parse (line.drop 5).toString with
        | .ok m => return m
        | .error err => throw s!"rec inner circuit: META is not JSON: {err}"
      at_ := e + 1
  throw "rec inner circuit: no META line"

/-- **The verifier's inner shape**, dense: `verity-verify-proof rec-inner --circuit --public --partition --program` without
`--hide` or `--sparse`, which refuses an inner circuit whose META names R's shape. -/
def shapeOf (circuitB pubB : ByteArray) (partition : Json) (program : ByteArray) : V Flock.RecVStar.Inner := do
  let stacked ← (do Flock.RecVStar.stackedShapeOf (← metaOf circuitB)).mapError (s!"rec-inner: " ++ ·)
  if let some r := stacked then
    throw (s!"rec-inner: the inner circuit's META names R's shape (m {r.m}, claims {r.claims}), and the verifier names " ++
      "no RecSparse shape (--sparse NU,ELL,S_LOG,T_LOG): R opens the sparse phase's claims, so V*'s list would miss RecSparse")
  let i ← (Flock.RecVStar.innerOf circuitB pubB (some partition) (some program) false).mapError (s!"rec-inner: " ++ ·)
  pure { i with holo := false, sparse := none, stacked := none }

/-- `verity-verify-proof`'s `registeredFile` on a canonical object: the ports, `true` (`verity-verify-proof` runs `checkComplete` on
every registered file), the known rows and the template parameters the ports read. -/
def registeredOf (j : Json) :
    V (Array Flock.Registered.Port × Bool × Array (String × Array (Array Nat × ByteArray)) × Array String) := do
  let own ← Flock.Registered.ofJson j
  let known ← Flock.Registered.knownOf j
  Flock.Registered.checkKnownAll own known
  pure (own, true, known, ← Flock.Registered.paramsOf j)

/-- `pure ()` when `b`, else the refusal `why`. -/
def need (b : Bool) (why : String) : V Unit := if b then pure () else throw why

/-- The bound on a file every part's session encodes as one field (the staged public file, the inner record and the challenger's
live-coin part's transcript), and on the whole statement the inputs name (`statementFits`): each field's length is one 8-byte
word, so the verifier refuses a file or statement of `2^56` bytes or more, under which every encoded field stays under
`2^64`. -/
def FIELD_MAX : Nat := 2 ^ 56

/-- `need` on a file's size: `what` is under `FIELD_MAX` bytes. -/
def fits (b : ByteArray) (what : String) : V Unit :=
  need (b.size < FIELD_MAX) s!"{what} is 2^56 bytes or more"

/-- **Flock's own checks on the inner statement** (`RecDeploy.innerOk`): Flock's plain verifier sets the inner statement
up as each part's setup is told to (`--statement verity/flock-circuit+plain-leaves` without `--coins`, as
`RecDeploy`'s reading of the inner statement sets it up; each part checks the inner session's coins on the challenger's
coin tree, `RecCoins`), the verifier's own partition and program, the inner statement's sample, `--stratified` at the population the verifier's partition object and
program give (`85-rec-reprice.sh`'s inner `verify`: the inner session's full sample, `rec_live.full_draw`), no lookup
tables, registered reads or identifier: `verifyCmd`'s plain path), its scope check passes (`ProvedScope.check`), and it
carries a sample. The population is `HmRow.stratifiedSamplingDesign`'s at `K = 1`, which every nonempty population admits. -/
def innerOk (o : Own) (circuitB pubB sampleB : ByteArray) : V Unit := do
  let some tags := Flock.Tags.find? INNER_STATEMENT | throw s!"the statement {INNER_STATEMENT} is not known"
  let coins := Flock.Coins.seed
  let some t := String.fromUTF8? sampleB | throw "draw: not UTF-8"
  let sampled := some (Flock.norm (← (Flock.JsonParse.parse t).mapError fun e => s!"draw: not JSON: {e}"))
  let partition := some o.partition
  let program := some o.program
  let (_, n) ← Flock.HmRow.stratifiedSamplingDesign o.partition o.program 1
  if !tags.hm96Rows then
    throw s!"{tags.name}: refused: a statement without hm96-sha512 rows has no draw, and every claim is about a drawn session"
  Flock.RecSetup.checkInner none none (pure (none, none))
  let (_, sts) ← Flock.Stmt.setupTables tags circuitB pubB coins 1 [] sampled partition program none (some n) none none
  for st in sts do
    Flock.checkRegistered st none
    OneStageZk.checkIdentifier st
  Flock.Registered.checkFull none sampled
  Flock.RecSetup.checks none none tags [] sts circuitB partition program none none none none
  sts.forM (Flock.RecCoins.check · none (Flock.RecCoins.Source.atC3 none none none) (Flock.RecSetup.c3 none none))
  sts.forM (Flock.RecVStar.checkPubRows · none none none)
  Flock.ProvedScope.sampleDesign false tags false sampled
  Flock.ProvedScope.check tags false circuitB pubB [] 1 false false

/-- How each part's setup is told to set the inner statement up (`--rec-inner-statement`, `--rec-inner-draw`), which
`RecSetup.checkForm` holds to the inner statement's files: no lookup table, at the inner statement's sample `sampleB`. -/
def innerForm (sampleB : ByteArray) : Flock.RecCoins.InnerForm :=
  { statement := INNER_STATEMENT, tables := [], draw := some sampleB }

/-- What every part's check reads of the inner session: the inner shape, the inner statement's files (check 5's
source), what the inner circuit's META binds, the challenger's live-coin part's transcript as `verify` holds it and its link points. -/
structure InnerHeld where
  shape : Flock.RecVStar.Inner
  src : Flock.RecCoins.Source
  bound : V (Option String × Option Flock.RecVStar.StackedShape)
  commits : Flock.RecVStar.InnerCommits
  link : Flock.RecVStar.InnerLink
  rows : Array Flock.Registered.Port

/-- The inner session's inputs on the blobs, as `verifyCmd` reads them before any session (`recInnerInput`,
`RecCoins.filesInput`, `innerMetaRegistration`, `recTranscriptInput`, `recLinkInput`), and V*'s shared rows the prover
staged (`--rec-rows`), the one set every part reads. -/
def innerHeld (o : Own) (pr : Proofs) (bs : Core.Blobs) : V InnerHeld := do
  let circuitB ← bs.get o.circuit "the inner circuit"
  let pubB ← bs.get o.pub "the inner public file"
  let shape ← shapeOf circuitB pubB o.partition o.program
  let recordB ← bs.get pr.record "the inner session's record"
  fits recordB "rec inner session: the record"
  let some record := String.fromUTF8? recordB
    | throw "rec inner session: the record is not UTF-8"
  let sampleB ← bs.get o.sample "the inner statement's draw"
  (innerOk o circuitB pubB sampleB).mapError (s!"rec inner statement: Flock's plain verifier refuses it: " ++ ·)
  let src : Flock.RecCoins.Source := .files
    { circuit := circuitB, pub := pubB, partition := o.partition, record,
      form := some (innerForm sampleB),
      program := some o.program }
  let bound : V (Option String × Option Flock.RecVStar.StackedShape) := do Flock.RecSetup.metaBound (← metaOf circuitB)
  let transcriptB ← bs.get pr.transcript "rec inner transcript"
  fits transcriptB "rec inner transcript"
  let some t := String.fromUTF8? transcriptB
    | throw "rec inner transcript: not UTF-8"
  let reg ← o.docket.mapM fun d => do
    let some s := String.fromUTF8? (← bs.get d "rec inner registration") | throw "rec inner registration: not UTF-8"
    pure s
  let commits ← Flock.RecSetup.commits (some shape) (pure t) (pure reg) bound record
  let link ← match Flock.JsonParse.parse t with
    | .ok j => Flock.RecVStar.innerLink j record
    | .error e => throw s!"rec inner transcript: not JSON: {e}"
  let rowsB ← bs.get pr.rows "the staged rows"
  fits rowsB "the staged rows"
  let rows ← (do
      let some t := String.fromUTF8? rowsB | throw "not UTF-8"
      pure (← registeredOf (← (Flock.JsonParse.parse t).mapError (s!"not JSON: " ++ ·))).1).mapError (s!"rec rows: " ++ ·)
  pure { shape, src, bound, commits, link, rows }

/-- One part's verdict: `verifyCmd`'s `--zk` path at part `j`'s recursive inputs and the inner session held, on its one
session, `.ok ()` or the session's refusal. An input `verify` would refuse before any session (its exit 2) is the
whole check's refusal. -/
def partVerdict (h : InnerHeld) (j : Nat) (p : PartOwn) (s : PartProof) (bs : Core.Blobs) : V (V Unit) := do
  let some tags0 := Flock.Tags.find? STATEMENT | throw s!"the statement {STATEMENT} is not known"
  need (!tags0.plainLeaves) (s!"verify --zk: refused: {tags0.name}, a statement with plain SHA-512 leaves " ++
    "(flock-leaf/sha512-unsalted): --zk's hiding needs hm96-sha512/v1 leaves")
  let count := 1
  let coins := Flock.Coins.tree (Flock.Zk.coinSpec (tags0.tableNames count))
  let circuitB ← bs.get p.circuit s!"part {j}'s circuit"
  let pubB ← bs.get s.pub s!"part {j}'s public file"
  fits pubB s!"part {j}'s public file"
  let tags := Flock.Zk.tags tags0 (Flock.Zk.maskLogOf circuitB) count
  let tables : List (String × ByteArray) := []
  let (registered, complete, known, regParams) ← match p.registered with
    | none => pure (none, false, #[], #[])
    | some r => (fun (own, c, k, ps) => (some own, c, k, ps)) <$> registeredOf r
  let rows := some h.rows
  let bindings ← Flock.RecVStar.ownBindingsOfJson p.bindings
  let partition := some p.partition
  let program := some p.program
  let inner := some h.shape
  let recCoins := some h.src
  let recCommits := some h.commits
  let parsed := Flock.ProvedScope.circuitOf tags circuitB tables
  let scope := Flock.ProvedScope.checkOf parsed tags true pubB count false registered.isSome
  let setupOf := fun (sampled : Option Json) =>
    match (do
        Flock.Registered.checkProgram program registered.isSome
        Flock.RecSetup.checkInner inner recCoins h.bound
        Flock.RecLinkPart.checkShape inner none
        Flock.RecBudget.regs inner registered
        Flock.RecBudget.statements inner
        let r ← OneStageZk.buildSessionOf parsed tags circuitB pubB coins tables count sampled partition program registered
        if complete then r.2.forM fun (st : Flock.Stmt) => Flock.Registered.checkComplete st.c (registered.getD #[])
        r.2.forM fun (st : Flock.Stmt) => Flock.Registered.checkCover st.c program partition registered regParams
        r.2.forM fun (st : Flock.Stmt) => Flock.KnownRead.check st.c known
        Flock.RecSetup.checks inner recCommits tags0 tables r.2 circuitB partition program registered (some j) (some bindings)
          rows
        Flock.RecSetup.oneFull inner r.2
        Flock.RecBudget.table inner r.2
        r.2.forM Flock.Zk.shapeOk
        r.2.forM (Flock.RecCoins.check · registered (Flock.RecCoins.Source.atC3 recCoins inner recCommits)
          (Flock.RecSetup.c3 inner recCommits))
        r.2.forM (Flock.RecVStar.checkPubRows · registered recCommits (inner.bind (·.sparse)))
        Flock.RecVStar.checkLinkRounds h.shape h.link
        r.2.forM (Flock.RecVStar.checkTopRows · registered (some h.link))
        r.2.forM (Flock.RecCoins.checkLink · registered (Flock.RecCoins.Source.atC3 recCoins inner recCommits) (some h.link))
        r.2.forM (Flock.RecLinkPart.check · registered recCoins none)
        Flock.RecVStar.checkLabels sampled count r.2
        pure r) with
    | .ok (spec, sts) => (if sampled.isSome then Flock.ProvedScope.sampleDesign true tags false sampled else .ok ()).map fun () =>
        (spec, sts.map Flock.Setup.ofCircuit)
    | .error e => Except.error s!"setup: {e}"
  let some record := String.fromUTF8? (← bs.get s.record s!"part {j}'s record")
    | throw s!"part {j}'s record is not UTF-8"
  let sampled := if tags.hm96Rows then Flock.Witness.recordDraw record else none
  let st := setupOf sampled
  let files : V (Array ByteArray) := do
    let (spec, _) ← st
    spec.repStreams.mapM fun (_, _, w) => do
      let n := s!"{w.replace "/" "."}.bin"
      let some (_, d) := s.reps.find? (·.1 == n) | throw s!"session files: the session names no rep file {n}"
      (bs.get d s!"session files: {n}")
  let verdict : V Unit := do
    let proofs ← files
    let (spec, tabs) ← st
    Flock.Zk.verify spec tabs record proofs
    scope
    Flock.ProvedScope.sizesOk true (tabs.map (·.m))
    if sampled.isNone then Flock.ProvedScope.sampleDesign true tags false sampled
    Flock.RecSetup.fullSample inner true sampled record
    Flock.RecSetup.innerSampled recCoins
    Flock.ProvedScope.programHeld program
    Flock.RecordText.check record
  pure verdict

/-- A blob's SHA-512, as a digest the blobs are read by. -/
def digestHex (b : ByteArray) : String := Flock.hexOf (Flock.Sha512.hash b)

/-- The rep files of a part's run, by the names `partVerdict` reads them under: for each rep stream of the statement's
tables, `<table>.rep<r>.bin`, its proof in the run's order. -/
def runReps (proofs : Array ByteArray) : V (Array (String × String)) := do
  let some tags0 := Flock.Tags.find? STATEMENT | throw s!"the statement {STATEMENT} is not known"
  let streams := (tags0.tableNames 1).flatMap fun t => #[s!"{t}/rep0", s!"{t}/rep1"]
  pure (streams.zipWith (fun w b => (s!"{w.replace "/" "."}.bin", digestHex b)) proofs)

/-- **Part `j`'s verdict on its run**: `partVerdict` at the verifier's own part `p`, on the blobs of what the part's run
holds, its circuit `circuitB`, its staged public file `pubB`, its record `record` and its proofs, one per rep stream in
order. The circuit is read by the verifier's own digest, so a run on any other circuit has no blob of it. -/
def runVerdict (h : InnerHeld) (j : Nat) (p : PartOwn) (circuitB pubB : ByteArray) (record : String)
    (proofs : Array ByteArray) : V (V Unit) := do
  let s : PartProof := { pub := digestHex pubB, record := digestHex record.toUTF8, reps := ← runReps proofs }
  partVerdict h j p s (Core.Blobs.ofArray (#[circuitB, pubB, record.toUTF8] ++ proofs))

/-- The inner session's full sample over `n` units (`rec_live.full_draw`): the stratified sampling design at `K = n`, every unit sampled. -/
private def fullSampleB (n : Nat) (k : Nat := n) : ByteArray :=
  let s : Flock.Draw.Stratum := { template := "t", units := #[(0, n)], k := k }
  let d : Flock.Draw.UnitSample := { samplingDesign := .stratified k #[s], population := n, units := Array.range k }
  d.toJson.compress.toUTF8

-- each part's setup accepts the form `innerHeld` tells it, at its files' units (`checkForm` reads only `n` of them)
#guard (Flock.RecSetup.checkForm (some (innerForm (fullSampleB 4))) { (default : Flock.Stmt) with n := 4 }).toOption.isSome
#guard (Flock.RecSetup.checkForm (some (innerForm (fullSampleB 4 3))) { (default : Flock.Stmt) with n := 4 }).toOption.isNone
#guard lineEnd "ab\ncd".toUTF8 0 == 2
#guard lineEnd "ab\ncd".toUTF8 3 == 5
#guard ((metaOf "c x\nMETA {\"a\":1}\nrest".toUTF8).toOption.map (·.compress)) == some "{\"a\":1}"
#guard (metaOf "1\n2\n3\n4\n5\n6\n7\n8\n9\nMETA {}".toUTF8).toOption.isNone
#guard ((metaOf "1\n2\n3\n4\n5\n6\n7\n8\nMETA {}".toUTF8).toOption.map (·.compress)) == some "{}"

/-! A part's run is read under the names and digests `partVerdict` reads, and its refusals are `partVerdict`'s. -/

private def errorOf {α} (v : V α) : String := match v with
  | .ok _ => ""
  | .error e => e

private def TOY_HELD : InnerHeld :=
  { shape := default, src := .files { circuit := .empty, pub := .empty, partition := .null, record := "" },
    bound := pure (none, none), commits := { reps := #[] }, link := default, rows := #[] }

private def TOY_PART : PartOwn :=
  { bindings := .null, circuit := digestHex "c".toUTF8, partition := .null, programJ := .null, program := .empty,
    registered := none }

#guard (runReps #["a".toUTF8, "b".toUTF8]).toOption ==
  some #[("circuit.rep0.bin", digestHex "a".toUTF8), ("circuit.rep1.bin", digestHex "b".toUTF8)]
-- the verifier reads the part's circuit by its own digest: a run on another circuit has no blob of it
#guard errorOf (runVerdict TOY_HELD 3 TOY_PART "d".toUTF8 .empty "" #[]) ==
  s!"part 3's circuit: no blob has the SHA-512 {digestHex "c".toUTF8}"
-- the verifier's own circuit is read, and the bindings, which are not an object, are refused as `partVerdict` refuses them
#guard (errorOf (runVerdict TOY_HELD 3 TOY_PART "c".toUTF8 .empty "" #[])).length > 0 &&
  !(errorOf (runVerdict TOY_HELD 3 TOY_PART "c".toUTF8 .empty "" #[])).startsWith "part 3's circuit"

end VStar.Recursive

/-
The outer spec of Flock's plain run on the device's coin tree under recursion (`FlockPlainRun.deviceSpec` under
`Core.Rec` with `main`'s row commitment): the outer prover, given the openings of the run's commitments, sends the inner
statement's files and V*'s shared rows, then each of V*'s parts at the inner shape in a run of Flock's (`FlockRun`), whose
last round is the part's verdict (`Recursive.runVerdict`) on the inner run the verifier held. The last round holds the
files to the inner statement's digests and every part's run to its accept, and refuses by name
(`RecSetup.RECURSION_REFUSED`): no soundness theorem covers the recursive form's accept.
-/
module

public import VStarRecursive.FlockPlainInner
public import VStarRecursive.PartVerdict
meta import VStarRecursive.FlockPlainInner
meta import VStarRecursive.PartVerdict

@[expose] public section

namespace VStar.RecOuter

open Lean (Json)
open Flock
open Core (Held Message Order Spec Hosted)
open Core.Rec (Openings)

def ID : String := "verity/rec-outer/v1"

/-! The prover's device's functions. `STAGE` stages V*'s parts from the openings it is handed (each a message and its
salt, `u32le`-framed) and gives nothing; `INNER_FILE` gives the inner statement's files' bytes, concatenated in the
statement's order, at the offset and length it is handed (`be64 offset ‖ be64 length`); `ROWS` gives V*'s shared rows
(`rec_vstage.staged_shared_rows`); `PART` gives the statement of the part it is handed (`be64 j`), Flock's run's
(`FlockRun.Statement.toJson`); `REGISTERED` gives that part's registered reads (its `registered.json`), or nothing for a
part that has none. -/

def STAGE : String := "rec-stage"

def INNER_FILE : String := "rec-inner-file"

def ROWS : String := "rec-rows"

def PART : String := "rec-part"

def REGISTERED : String := "rec-registered"

/-! Refusals by name. -/

/-- The inner statement's setup, or V*'s statements at its shape, refuse. -/
def INNER : String := "REC-OUTER-INNER: "

/-- The prover's statement of a part is not a statement. -/
def PART_STATEMENT : String := "REC-OUTER-PART: "

/-- A part's run did not accept. -/
def PARTS : String := "REC-OUTER-PARTS: "

structure Params where
  /-- The most bytes of the inner statement's files, and of a part's, one message carries. -/
  chunk : Nat
  /-- V*'s parts at the inner shape, in `RecVStar.statements`' order, as the verifier holds them before any coin; a
  part's registered reads are the prover's, which it sends before the part's run. -/
  parts : Array Recursive.PartOwn

/-- `{"chunk", "parts"}`, each part exactly `{"bindings", "circuit", "partition", "program"}`. -/
def decodeParams (j : Json) : V Params := do
  let chunk ← J.nat j "chunk" "outer"
  if chunk == 0 then throw "outer.chunk is 0"
  let parts ← (← J.arr j "parts" "outer").mapM fun p => do
    if (Spot.getD p "registered") != .null then throw "outer.parts: a part's registered reads are the prover's"
    Recursive.partOwnOf (p.setObjVal! "registered" .null)
  pure { chunk, parts }

/-- What the outer run is on: the plain run's parameters and statement, and the claim on the way to its last round. -/
structure Statement where
  inner : FlockPlainRun.Params
  x : FlockRun.Statement
  claim : Core.Rec.Claim

def framed (os : Openings) : ByteArray :=
  os.foldl (fun b (m, s) => b ++ FlockRun.put m ++ FlockRun.put s) .empty

/-- The files of `x`, cut from their concatenation `all` by their sizes. -/
def cut (x : FlockRun.Statement) (all : ByteArray) : Array ByteArray := Id.run do
  let mut at_ := 0
  let mut out := #[]
  for f in x.files do
    out := out.push (all.extract at_ (at_ + f.bytes))
    at_ := at_ + f.bytes
  return out

/-- **What every part's verdict reads of the inner run** (`Recursive.innerHeld`), from the chunks of the inner
statement's files `chunks`, V*'s shared rows `rows` and the way `steps` to the plain run's last round: the inner run's
records are `FlockPlainInner.ofSteps`' of the way, and the inner statement's sample is the plain run's. -/
def heldOf (s : Statement) (pp : Params) (chunks : Array ByteArray) (rows : ByteArray) : V Recursive.InnerHeld := do
  let files := cut s.x (chunks.foldl (· ++ ·) .empty)
  let some d := s.x.sample | throw "the inner statement has no sample"
  let (circuitB, pubB, partitionB, programB) := (files[0]!, files[1]!, files[2]!, files[3]!)
  let some pt := String.fromUTF8? partitionB | throw "the inner partition is not UTF-8"
  let partition ← JsonParse.parse pt
  let some pg := String.fromUTF8? programB | throw "the inner program is not UTF-8"
  let programJ ← JsonParse.parse pg
  let (spec, st) ← FlockPlainInner.innerSetup circuitB pubB partition (some programB) d
  let (transcript, record) ← FlockPlainInner.ofSteps s.inner s.x spec st s.claim.steps
  let sampleB := (← canon d).toUTF8
  let o : Recursive.Own :=
    { circuit := Recursive.digestHex circuitB, pub := Recursive.digestHex pubB, sample := Recursive.digestHex sampleB,
      docket := none, programJ, program := programB, partition, parts := pp.parts }
  let pr : Recursive.Proofs :=
    { record := Recursive.digestHex record.toUTF8, rows := Recursive.digestHex rows,
      transcript := Recursive.digestHex transcript.toUTF8, parts := #[] }
  Recursive.innerHeld o pr (Core.Blobs.ofArray #[circuitB, pubB, sampleB, record.toUTF8, transcript.toUTF8, rows])

/-- `heldOf`, refused by `INNER`'s name. -/
def innerOf (s : Statement) (pp : Params) (chunks : Array ByteArray) (rows : ByteArray) : V Recursive.InnerHeld :=
  (heldOf s pp chunks rows).mapError (INNER ++ ·)

/-- Part `j`'s run's last round: the part's verdict (`Recursive.runVerdict`), on what it reads of the inner run `inner`,
of the files and the record its run holds. -/
def partCheck (inner : Unit → V Recursive.InnerHeld) (j : Nat) (part : Recursive.PartOwn) (pp : FlockRun.Params)
    (x : FlockRun.Statement) (p : FlockRun.Places) (count : Nat) (held : Held) : V Unit := do
  let files ← FlockRun.filesOf x p.files count held
  let (text, proofs) ← FlockRun.recordBy .own pp x p held
  (← Recursive.runVerdict (← inner ()) j part files[0]! files[1]! text proofs)

/-- The part's statement the prover sent. -/
def statementOf (b : ByteArray) : V FlockRun.Statement := do
  let some t := String.fromUTF8? b | throw "not UTF-8"
  FlockRun.decodeStatement (← JsonParse.parse t)

/-- The part's registered reads the prover sent: none where it sent nothing. -/
def registeredOf (b : ByteArray) : V (Option Json) := do
  if b.isEmpty then return none
  let some t := String.fromUTF8? b | throw "not UTF-8"
  Recursive.objOrNull (← JsonParse.parse t) "registered"

/-- A message of the prover's to the verifier, its device's `program` of `be64 j`. -/
def sent (program : String) (j : Nat) : Message Openings :=
  { sender := .prover, receivers := [.verifier], size := FlockRun.MOST, exact := false, program := some program,
    compute := fun _ => pure (be64 j.toUInt64) }

/-- Each part from `j` on: the prover sends its statement and its registered reads, then a run of Flock's on it; then
`next`. Nothing of the order's shape reads the inner run: `inner` is read only by each part's last round. -/
def parts (pp : Params) (inner : Unit → V Recursive.InnerHeld) (j : Nat) (next : Order Openings) :
    List Recursive.PartOwn → Order Openings
  | [] => next
  | part :: rest =>
    let ppj : FlockRun.Params := { tags := Recursive.STATEMENT, chunk := pp.chunk }
    .round (sent PART j) fun read =>
    .round (sent REGISTERED j) fun reg =>
    match statementOf (read.getD .empty), registeredOf (reg.getD .empty) with
    | .error e, _ => .last fun _ => throw s!"{PART_STATEMENT}part {j}: {e}"
    | _, .error e => .last fun _ => throw s!"{PART_STATEMENT}part {j}'s registered reads: {e}"
    | .ok xj, .ok registered =>
      let part := { part with registered }
      .run FlockRun.ID (fun _ _ => ()) [.prover, .verifier] (FlockRun.orderBy .own ppj xj (partCheck inner j part ppj xj))
        (parts pp inner (j + 1) next rest)

/-- The inner statement's files' chunks `cs`, then `next` of the chunks read. -/
def filesThen (cs : List (Nat × Nat)) (read : Array ByteArray) (next : Array ByteArray → Order Openings) :
    Order Openings :=
  match cs with
  | [] => next read
  | (o, n) :: rest =>
    .round { sender := .prover, receivers := [.verifier], size := n, program := some INNER_FILE,
             compute := fun _ => pure (be64 o.toUInt64 ++ be64 n.toUInt64) } fun b =>
    filesThen rest (read.push (b.getD .empty)) next

/-- The last round's check, after `count` chunks of the files and `n` parts: the files are the statement's, V* has
`statements` statements at the inner shape, one a part, every part's run accepted, and the recursive form is refused by
name. -/
def finish (x : FlockRun.Statement) (count n : Nat) (statements : V Nat) (held : Held) : V Unit := do
  let _ ← FlockRun.filesOf x 1 count held
  let k ← statements
  if k != n then throw s!"{INNER}V* has {k} statements at the inner shape, and the verifier holds {n} parts"
  for j in [0:n] do
    if (held[count + 4 + 3 * j]?.join.map (·.bytes)) != some Core.ACCEPT then
      throw s!"{PARTS}part {j}'s run did not accept"
  throw RecSetup.RECURSION_REFUSED

/-- **The outer run.** The prover stages V*'s parts from the openings it is given, sending no one; sends the inner
statement's files, in chunks of at most `chunk` bytes, and V*'s shared rows; then, for each of V*'s parts at the inner
shape, its statement, its registered reads and a run of Flock's on it whose last round is the part's verdict
(`parts`). The verifier's last
round holds the files to the inner statement's digests and every part's run to its accept, then refuses by name
(`RecSetup.RECURSION_REFUSED`). -/
def order (pp : Params) (s : Statement) : Order Openings :=
  let cs := (FlockRun.chunks { tags := s.inner.tags, chunk := pp.chunk } s.x).toList
  .round { sender := .prover, receivers := [], size := 0, program := some STAGE,
           compute := fun v => pure (framed v.given) } fun _ =>
  filesThen cs #[] fun chunks =>
  .round { sender := .prover, receivers := [.verifier], size := FlockRun.MOST, exact := false, program := some ROWS,
           compute := fun _ => pure .empty } fun rows =>
  let inner := fun () => innerOf s pp chunks (rows.getD .empty)
  parts pp inner 0 (.last fun view => finish s.x cs.length pp.parts.size
    (do pure (← RecVStar.statements (← inner ()).shape).size) view.held) pp.parts.toList

def spec : Spec where
  id := ID
  Params := Params
  Statement := Statement
  Input := Openings
  parties := [.prover, .verifier]
  order := order

/-- Flock's plain run on the device's coin tree under recursion, with `main`'s row commitment and this outer spec. -/
def recSpec : Spec :=
  Core.Rec.spec FlockPlainRun.deviceSpec FlockPlainFrames.rowCom spec (fun inner x claim => { inner, x, claim }) id

def hostedRec : Hosted :=
  Core.Rec.hosted FlockPlainRun.deviceHosted FlockPlainFrames.rowCom spec decodeParams
    (fun inner x claim => { inner, x, claim }) id

#guard recSpec.id == s!"rec({FlockPlainRun.ID_DEVICE},hm96-sha512/row/v1,{ID})" &&
  recSpec.parties == [.prover, .verifier]

/-! The last round refuses an honest run's held, whose files are the statement's and whose part's run accepted, by
the recursive form's name; a part's run that did not accept, and an outer run whose inner statement has no sample, by
their own. -/

private def TOY_FILE : ByteArray := ⟨#[1, 2, 3, 4, 5]⟩

private def TOY_X : FlockRun.Statement :=
  { files := #[⟨"circuit", 5, Sha512.hash TOY_FILE⟩], sample := none, mPts := 0, m := 0, kLog := 0, claims := 0 }

private def toyHeld (bit : ByteArray) : Held :=
  #[some ⟨.empty, 0⟩, some ⟨TOY_FILE.extract 0 4, 0⟩, some ⟨TOY_FILE.extract 4 5, 0⟩, some ⟨.empty, 0⟩,
    some ⟨.empty, 0⟩, some ⟨.empty, 0⟩, some ⟨bit, 0⟩]

private def refusal (v : V Unit) : Option String := match v with
  | .error e => some e
  | .ok () => none

#guard refusal (finish TOY_X 2 1 (pure 1) (toyHeld Core.ACCEPT)) == some RecSetup.RECURSION_REFUSED
#guard refusal (finish TOY_X 2 1 (pure 1) (toyHeld .empty)) == some s!"{PARTS}part 0's run did not accept"
#guard refusal (finish TOY_X 2 1 (pure 2) (toyHeld Core.ACCEPT)) ==
  some s!"{INNER}V* has 2 statements at the inner shape, and the verifier holds 1 parts"

private def NO_SAMPLE : Statement :=
  { inner := { tags := Tags.circuitPlainLeaves.name, chunk := 4, proof := 0 },
    x := { files := #[], sample := none, mPts := 0, m := 0, kLog := 0, claims := 0 },
    claim := { steps := [], holds := fun _ => pure () } }

#guard refusal ((innerOf NO_SAMPLE { chunk := 4, parts := #[] } #[] .empty).map fun _ => ()) ==
  some s!"{INNER}the inner statement has no sample"

end VStar.RecOuter

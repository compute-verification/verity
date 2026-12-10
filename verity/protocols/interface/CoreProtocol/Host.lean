module

public import CoreProtocol.Cursor
public import Base.Canon
public import Base.JsonParse
public import Lean.Data.Json

/-!
The loop as the runtime asks for it: a party's part in a run held by one process, one line of JSON for each request
and one for its answer.
-/

@[expose] public section

namespace Core

open Lean (Json)
open Flock (V)

namespace Party

/-- A party's name in a request: `prover`, `verifier`, or an attester's own name. -/
def name : Party → String
  | .prover => "prover"
  | .verifier => "verifier"
  | .attester name => name

def ofName (s : String) : Party :=
  if s == "prover" then .prover else if s == "verifier" then .verifier else .attester s

end Party

/-- A spec with its texts: its parameters and its statement read from JSON, and the prover's input from bytes. A request
names no statement: each request reads `statement` of `null`, which a spec served to the loop with a statement has
said in the run (`Hosted.adaptive`), and which refuses where the spec reads a statement of its own. `entries` are the
ids of its entries where it is a list, in the list's order, and none where it is no list. `takes` are, under an
entry's id, the keys of the entry's parameters that it takes from the list's statement, each with its name there. -/
structure Hosted where
  spec : Spec
  params : Json → V spec.Params
  statement : Json → V spec.Statement
  input : ByteArray → V spec.Input
  entries : List String := []
  takes : List (String × List (String × String)) := []

namespace Hosted

/-- What party `p` is given, from its bytes. -/
def given (h : Hosted) : (p : Party) → ByteArray → V (p.Reads h.spec.Input)
  | .prover, bytes => h.input bytes
  | .attester _, bytes => pure bytes
  | .verifier, _ => pure ()

end Hosted

/-- A message as a request gives it. Its bytes are `file` where the request names a file of them, else the hex under
`bytes`. -/
def Entry.ofJson (j : Json) (file : Option ByteArray := none) : V Entry := do
  let run ← (← Flock.J.arr j "run" "entry").mapM (Flock.J.asNat · "entry.run")
  let receivers ← (← Flock.J.arr j "receivers" "entry").mapM fun r => do
    pure (Party.ofName (← Flock.J.asStr r "entry.receivers"))
  pure {
    run := run.toList
    place := ← Flock.J.nat j "place" "entry"
    sender := Party.ofName (← Flock.J.str j "sender" "entry")
    receivers := receivers.toList
    bytes := ← match file with
      | some bytes => pure bytes
      | none => do Flock.unhex (← Flock.J.str j "bytes" "entry")
    time := ← Flock.J.nat j "time" "entry" }

def Hosted.text (s : Option String) : Json := (s.map Json.str).getD .null

def Hosted.path (run : Path) : Json := Json.arr (run.toArray.map fun (n : Nat) => (n : Json))

def Entry.json (e : Entry) : Json :=
  Json.mkObj [("run", Hosted.path e.run), ("place", e.place), ("sender", e.sender.name),
    ("receivers", .arr (e.receivers.toArray.map fun r => (r.name : Json))), ("bytes", Flock.hexOf e.bytes),
    ("time", e.time)]

def Move.json : Move → Json
  | .send run place receivers bytes spec program kept =>
    Json.mkObj [("move", "send"), ("run", Hosted.path run), ("place", place),
      ("receivers", .arr (receivers.toArray.map fun r => (r.name : Json))), ("bytes", Flock.hexOf bytes),
      ("spec", spec), ("program", Hosted.text program), ("kept", kept)]
  | .output run place result =>
    Json.mkObj [("move", "output"), ("run", Hosted.path run), ("place", place), ("bit", result.isOk),
      ("reason", match result with
        | .error reason => reason
        | .ok _ => Json.null)]
  | .abort run place reason =>
    Json.mkObj [("move", "abort"), ("run", Hosted.path run), ("place", place), ("reason", reason)]
  | .flip bytes => Json.mkObj [("move", "flip"), ("bytes", bytes)]
  | .wait wake senders =>
    Json.mkObj [("move", "wait"), ("wake", (wake.map fun t => (t : Json)).getD .null),
      ("senders", .arr (senders.toArray.map fun s => (s.name : Json)))]
  | .done bit => Json.mkObj [("move", "done"), ("bit", Hosted.text (bit.map fun b => Flock.hexOf b.bytes))]

/-- A hex string under `key`, or none where the request has none or `null` there. -/
def Hosted.bytesAt (j : Json) (key : String) : V (Option ByteArray) :=
  match (j.getObjVal? key).toOption with
  | none | some .null => pure none
  | some value => do pure (some (← Flock.unhex (← Flock.J.asStr value key)))

/-- What a request says the party's device stores: under each id, hex. -/
def Hosted.keptOf (request : Json) (id : String) : Option ByteArray :=
  match (request.getObjVal? "kept").toOption with
  | some kept => (Hosted.bytesAt kept id).toOption.join
  | none => none

namespace Hosted

/-- **The verifier's bit**, from what it holds. -/
def verdict (h : Hosted) (request : Json) : V Json := do
  let pp ← h.params (← Flock.J.get request "params" "request")
  let x ← h.statement .null
  let log ← (← Flock.J.arr request "log" "request").mapM Entry.ofJson
  pure <| match h.spec.verdict pp x log (2 * log.size + 16) (keptOf request) with
    | .ok _ => Json.mkObj [("bit", true), ("reason", Json.null)]
    | .error reason => Json.mkObj [("bit", false), ("reason", reason)]

/-- A device's function as a request's table gives it (`programs`: under a spec's id and the function's name, each
input's hex to its output's), refused where the table has no entry for the input. -/
def programOf (request : Json) (id name : String) (bytes : ByteArray) : V ByteArray :=
  let said := (request.getObjVal? "programs").toOption.bind fun t =>
    ((t.getObjVal? id).toOption.bind fun t => (t.getObjVal? name).toOption).bind fun t =>
      (bytesAt t (Flock.hexOf bytes)).toOption.join
  match said with
  | some out => pure out
  | none => throw (programRefusal id name)

/-- **The honest run** in the model, where each fresh byte is `coins`, each clock reads the number of messages so
far and each device's functions are the request's table (`programOf`): its bit, its log and its refusals. -/
def honest (h : Hosted) (request : Json) : V Json := do
  let pp ← h.params (← Flock.J.get request "params" "request")
  let x ← h.statement .null
  let input ← h.input ((← bytesAt request "given").getD .empty)
  let coins ← Flock.J.nat request "coins" "request"
  let run := h.spec.honest pp x (Party.given input)
    (fun _ i => { randomness := fun n => some ⟨Array.replicate n coins.toUInt8⟩, now := i,
                  program := programOf request })
    (← Flock.J.nat request "fuel" "request")
  pure <| Json.mkObj [("bit", run.bit), ("log", .arr (run.log.map (·.json))),
    ("refusals", .arr (run.refusals.map fun r =>
      Json.mkObj [("run", path r.run), ("party", r.party.name), ("reason", r.reason)]))]

/-- The answer to a request that reads no opened part: a spec's parties, its entries' ids (`entries`), what each
entry's parameters take from the statement (`takes`), the verifier's bit from a log, the honest run. -/
def answerOf (specs : List Hosted) (request : Json) : V Json := do
  let id ← Flock.J.str request "spec" "request"
  let some h := specs.find? (·.spec.id == id) | throw s!"spec: {id} is none here"
  match ← Flock.J.str request "ask" "request" with
  | "parties" => pure (.arr (h.spec.parties.toArray.map fun p => (p.name : Json)))
  | "entries" => pure (.arr (h.entries.toArray.map Json.str))
  | "takes" => pure (Json.mkObj (h.takes.map fun (id, keys) =>
      (id, Json.mkObj (keys.map fun (key, name) => (key, .str name)))))
  | "verdict" => h.verdict request
  | "honest" => h.honest request
  | ask => throw s!"ask: {ask} is none of open, hold, keep, next, restarts, parties, entries, takes, verdict, honest"

end Hosted

/-- Runs as a request gives them: an array, each entry a place or `null`, which is every place. -/
def Hosted.runsOf (j : Json) : V Runs := do
  (← Flock.J.asArr j "runs").toList.mapM fun
    | .null => pure none
    | place => do pure (some (← Flock.J.asNat place "runs"))

/-- A party's subparties as a request gives them (`subparties`: under the party's name, an array of those after the
first, each an array of runs), none where the request names none for it. -/
def Hosted.subpartiesOf (request : Json) (p : Party) : V Subparties :=
  match ((request.getObjVal? "subparties").toOption.bind fun parts => (parts.getObjVal? p.name).toOption) with
  | none | some .null => pure []
  | some parts => do
    (← Flock.J.asArr parts "subparties").toList.mapM fun runs => do
      (← Flock.J.asArr runs "subparties").toList.mapM runsOf

/-- Party `q`'s subparties, of each party's. -/
def partsOf (subparties : List (Party × Subparties)) (q : Party) : Subparties :=
  ((subparties.find? (·.1 == q)).map (·.2)).getD []

/-- One subparty in one run, as the process that hosts the spec holds it between requests: what the party is given,
the messages the subparty holds, and what its device stores. `subparties` are each party's, and `subparty` is which
of its party's this one is. `cursor` is where its walk of the order stands, which tracks the walk of the whole log
(`tracks`); under `check`, each move is also the walk of the whole log, and a move the two differ on is refused.
`restarts` counts the times the cursor went back to the order's start. -/
structure Opened where
  h : Hosted
  pp : h.spec.Params
  x : h.spec.Statement
  p : Party
  given : p.Reads h.spec.Input
  log : Array Entry := #[]
  kept : Json := Json.mkObj []
  subparties : List (Party × Subparties) := []
  subparty : Nat := 0
  check : Bool := false
  cursor : Cursor p := Cursor.start h.spec pp x given subparty log
  tracks : Cursor.Tracks (partsOf subparties p) subparty (Cursor.start h.spec pp x given subparty) log cursor := by
    first | exact Cursor.start_tracks _ _ _ _ _ _ _ | assumption
  restarts : Nat := 0

namespace Opened

def NONE : String := "open: no party's part is open"

def SUBPARTY : String := "subparty: the party has no such subparty"

/-- The subparty a request opens: the spec, its parameters, the party, what it is given (`file` where the
request names a file of it, else the hex under `given`), what its device stores from earlier runs (`kept`: under
each spec's id, hex), each party's subparties (`subparties`), which of its party's this one is (`subparty`, the
first where the request names none) and whether each move is checked against the walk of the whole log (`check`). -/
def of (specs : List Hosted) (request : Json) (file : Option ByteArray := none) : Except String Opened :=
  match Flock.J.str request "spec" "request" with
  | .error e => .error e
  | .ok id =>
    match specs.find? (·.spec.id == id) with
    | none => .error s!"spec: {id} is none here"
    | some h =>
      let read : V (h.spec.Params × h.spec.Statement × List (Party × Subparties) × Nat ×
          (p : Party) × p.Reads h.spec.Input) := do
        let pp ← h.params (← Flock.J.get request "params" "request")
        let x ← h.statement .null
        let p := Party.ofName (← Flock.J.str request "party" "request")
        let bytes ← match file with
          | some bytes => pure bytes
          | none => do pure ((← Hosted.bytesAt request "given").getD .empty)
        let subparties ← h.spec.parties.mapM fun q => do pure (q, ← Hosted.subpartiesOf request q)
        let subparty ← match (request.getObjVal? "subparty").toOption with
          | none | some .null => pure 0
          | some k => Flock.J.asNat k "subparty"
        if ((subparties.find? (·.1 == p)).map (·.2.length)).getD 0 < subparty then throw SUBPARTY
        pure (pp, x, subparties, subparty, ⟨p, ← h.given p bytes⟩)
      match read with
      | .error e => .error e
      | .ok (pp, x, subparties, subparty, ⟨p, given⟩) =>
        .ok { h, pp, x, p, given, subparties, subparty,
              kept := (request.getObjVal? "kept").toOption.getD (Json.mkObj []),
              check := ((request.getObjValAs? Bool "check").toOption).getD false }

/-- Party `q`'s subparties. -/
def subpartiesOf (s : Opened) (q : Party) : Subparties := partsOf s.subparties q

/-- The party's other subparties that hold a message of the run `run`, which this one shares it with. -/
def shares (s : Opened) (run : Path) : Json :=
  .arr (((s.subpartiesOf s.p).shares s.subparty run).toArray.map fun (k : Nat) => (k : Json))

/-- A move as the subparty's answer: a message it sends says, under each receiver's name, which subparty of the
receiver makes its moves in the message's run (`to`). -/
def said (s : Opened) (move : Move) : Json :=
  match move with
  | .send run _ receivers .. =>
    move.json.setObjVal! "to" (Json.mkObj (receivers.map fun r => (r.name, (((s.subpartiesOf r).owner run : Nat) : Json))))
  | _ => move.json

/-- Where a request for a move (`next`, or the `next` a `hold` carries) names a file the process may write (`write`) and
a bound (`inline`), a send move's bytes past the bound: the file and the bytes it is to hold. -/
def written (asked : Json) : Move → Option (String × ByteArray)
  | .send _ _ _ bytes .. => do
    let path ← (asked.getObjValAs? String "write").toOption
    let bound ← (asked.getObjValAs? Nat "inline").toOption
    if bytes.size > bound then some (path, bytes) else none
  | _ => none

/-- The move as the answer to `asked` says it (`said`), with the bytes `written` puts in a file named under `file` in
place of their hex, and that file's write. -/
def answered (s : Opened) (asked : Json) (move : Move) : Json × Option (String × ByteArray) :=
  match written asked move, move with
  | some (path, bytes), .send run place receivers _ spec program kept =>
    (((s.said (.send run place receivers .empty spec program kept)).setObjVal! "bytes" .null).setObjVal! "file" path,
      some (path, bytes))
  | _, _ => (s.said move, none)

/-- The subparty holding `entry` after its log: its cursor holds it too, unless the entry is of a run the cursor has
passed, where the cursor goes back to the order's start. -/
def hold (s : Opened) (entry : Entry) : Opened :=
  if he : s.cursor.stale entry = false then
    { s with log := s.log.push entry, cursor := s.cursor.append #[entry], tracks := s.tracks.hold _ _ entry he }
  else
    { s with log := s.log.push entry, cursor := Cursor.start s.h.spec s.pp s.x s.given s.subparty (s.log.push entry),
             tracks := Cursor.start_tracks _ _ _ _ _ _ _, restarts := s.restarts + 1 }

/-- How many entries of the order a move's cursor passes at most. -/
def FUEL : Nat := 1 <<< 30

/-- The subparty with its cursor past every entry of the order it can pass. -/
def advance (s : Opened) : Opened :=
  { s with cursor := s.cursor.advance (s.subpartiesOf s.p) s.subparty FUEL, tracks := s.tracks.advance _ _ FUEL }

/-- **A move from the cursor is the subparty's algorithm's on the whole log**, under every device. -/
theorem walk (s : Opened) (device : Device) :
    s.cursor.walk (s.subpartiesOf s.p) s.subparty device =
      Core.subparty s.h.spec s.pp s.p s.x s.given (s.subpartiesOf s.p) s.subparty s.log device :=
  s.tracks.subparty _ _ device

/-- **The subparty's next move**: the party's algorithm as the subparty runs it (`subparty`, which is `build` where
the party has no other), on what the subparty holds, at its clock's reading (`now`) and with the fresh bytes its
device flipped (`randomness`), walked from its cursor (`walk`). -/
def next (s : Opened) (request : Json) : V Move := do
  let coins ← Hosted.bytesAt request "randomness"
  let device : Device := {
    randomness := fun n => coins.filter (·.size == n)
    now := ← Flock.J.nat request "now" "request"
    kept := fun id => (Hosted.bytesAt s.kept id).toOption.join }
  let move := s.cursor.walk (s.subpartiesOf s.p) s.subparty device
  if s.check then
    let whole := Core.subparty s.h.spec s.pp s.p s.x s.given (s.subpartiesOf s.p) s.subparty s.log device
    if whole.json.compress != move.json.compress then
      let (place, run, id) := s.cursor.outermost
      throw s!"check: at place {place} of the run {run} of {id}, the move from the cursor is not the walk of the whole \
        log"
  pure move

end Opened

namespace Hosted

/-- The file a request names (`file`: a path), whose bytes stand for the hex of what `open` gives the party or of the
message `hold` adds: a line holds hex only of what is short. -/
def fileOf (request : V Json) : Option String :=
  request.toOption.bind fun j => (j.getObjValAs? String "file").toOption

/-- One request's answer, as a line, and the subparty after it. `open` starts a subparty in a run; `hold` adds a
message to what it holds, stores it as what its device keeps under the spec id it names (`keep`), and answers with the
party's other subparties that hold the message too (`share`) and, where it carries what `next` does (`next`: the
clock's reading and the fresh bytes), with the next move after it (`next`); `keep` stores a message its device keeps; `next` is its next move; `restarts` is `Opened.restarts`. `file` is the bytes of the file the request names;
the last of the three is the file the answer names and the bytes to write to it before the answer leaves
(`Opened.answered`). -/
def step (specs : List Hosted) (opened : Option Opened) (request : V Json) (file : Option ByteArray := none) :
    String × Option Opened × Option (String × ByteArray) :=
  let said (j : Json) (opened : Option Opened) := (j.compress, opened, none)
  let refused (e : String) := said (Json.mkObj [("error", e)]) opened
  let asked : V (Json × String) := do
    let request ← request
    pure (request, ← Flock.J.str request "ask" "request")
  match asked, opened with
  | .error e, _ => refused e
  | .ok (request, "open"), _ =>
    match Opened.of specs request file with
    | .ok s => said (Json.mkObj [("open", true)]) (some s)
    | .error e => refused e
  | .ok (request, "hold"), some s =>
    match (do Entry.ofJson (← Flock.J.get request "entry" "request") file : V Entry) with
    | .ok entry =>
      let held := [("held", ((s.log.size + 1 : Nat) : Json)), ("share", s.shares entry.run)]
      let s := s.hold entry
      let s := match (request.getObjValAs? String "keep").toOption with
        | some id => { s with kept := s.kept.setObjVal! id (Flock.hexOf entry.bytes) }
        | none => s
      match (request.getObjVal? "next").toOption with
      | none => said (Json.mkObj held) (some s)
      | some asked =>
        let s' := s.advance
        match s'.next asked with
        | .ok move =>
          let (j, write) := s'.answered asked move
          (Json.mkObj (held ++ [("next", j)]) |>.compress, some s', write)
        | .error e => said (Json.mkObj [("error", e)]) (some s')
    | .error e => refused e
  | .ok (request, "keep"), some s =>
    let read : V (String × String) := do
      let bytes ← Flock.J.str request "bytes" "request"
      let _ ← Flock.unhex bytes
      pure (← Flock.J.str request "id" "request", bytes)
    match read with
    | .ok (id, bytes) => said (Json.mkObj [("kept", id)]) (some { s with kept := s.kept.setObjVal! id bytes })
    | .error e => refused e
  | .ok (request, "next"), some s =>
    let s := s.advance
    match s.next request with
    | .ok move =>
      let (j, write) := s.answered request move
      (j.compress, some s, write)
    | .error e => refused e
  | .ok (_, "restarts"), some s => said (Json.mkObj [("restarts", s.restarts)]) opened
  | .ok (_, "hold"), none | .ok (_, "keep"), none | .ok (_, "next"), none | .ok (_, "restarts"), none =>
    refused Opened.NONE
  | .ok (request, _), _ =>
    match answerOf specs request with
    | .ok j => said j opened
    | .error e => refused e

/-- One request's answer where no part is open. -/
def answer (specs : List Hosted) (line : String) : String := (step specs none (Flock.JsonParse.parse line)).1

partial def serve (specs : List Hosted) (stdin stdout : IO.FS.Stream) (opened : Option Opened := none) :
    IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then return
  let request := Flock.JsonParse.parse line
  let file ← match fileOf request with
    | some path => (IO.FS.readBinFile path).toBaseIO
    | none => pure (.ok .empty)
  let (out, opened, write) := match file with
    | .ok bytes => step specs opened request ((fileOf request).map fun _ => bytes)
    | .error e => ((Json.mkObj [("error", s!"file: {e}")]).compress, opened, none)
  let out ← match write with
    | some (path, bytes) => do
      match ← (IO.FS.writeBinFile path bytes).toBaseIO with
      | .ok () => pure out
      | .error e => pure (Json.mkObj [("error", s!"write: {e}")]).compress
    | none => pure out
  stdout.putStrLn out
  stdout.flush
  serve specs stdin stdout opened

/-- The command of an executable that hosts `specs`: `ids`, or `serve`, which answers each line of its input. -/
def main (specs : List Hosted) (args : List String) : IO UInt32 := do
  match args with
  | ["ids"] => specs.forM (fun h => IO.println h.spec.id) *> pure 0
  | ["serve"] => serve specs (← IO.getStdin) (← IO.getStdout) *> pure 0
  | _ => IO.eprintln "usage: ids | serve" *> pure 64

end Hosted

namespace Protocol

def FRAME : String := "blobs: not each after its length in 8 bytes"

/-- Byte strings as one: each after its length, 8 bytes, the most significant first. -/
def frame (blobs : Array ByteArray) : ByteArray :=
  blobs.foldl (fun out b => out ++ Flock.be64 b.size.toUInt64 ++ b) .empty

def unframe (bytes : ByteArray) : V (Array ByteArray) := do
  let mut out := #[]
  let mut i := 0
  for _ in [0:bytes.size] do
    if i == bytes.size then break
    if bytes.size < i + 8 then throw FRAME
    let n := (bytes.extract i (i + 8)).foldl (fun n b => n * 256 + b.toNat) 0
    if bytes.size < i + 8 + n then throw FRAME
    out := out.push (bytes.extract (i + 8) (i + 8 + n))
    i := i + 8 + n
  pure out

end Protocol

/-! A list's texts: its parameters and its statement are arrays, one entry each, and the prover's input is each
entry's input after its length (`Protocol.frame`). -/

namespace Hosteds

def specs (hs : List Hosted) : List Spec := hs.map (·.spec)

def LENGTH : String := "all: it has not one text for each entry"

def params : (hs : List Hosted) → List Json → V (Specs.Params (specs hs))
  | [], [] => pure ()
  | h :: rest, j :: js => do pure (← h.params j, ← params rest js)
  | _, _ => throw LENGTH

def statement : (hs : List Hosted) → List Json → V (Specs.Statement (specs hs))
  | [], [] => pure ()
  | h :: rest, j :: js => do pure (← h.statement j, ← statement rest js)
  | _, _ => throw LENGTH

def input : (hs : List Hosted) → List ByteArray → V (Specs.Input (specs hs))
  | [], [] => pure ()
  | h :: rest, b :: bs => do pure (← h.input b, ← input rest bs)
  | _, _ => throw LENGTH

end Hosteds

/-- The list of `entries`, with its texts. -/
def Hosted.all (entries : List Hosted) : Hosted where
  spec := .all (Hosteds.specs entries)
  params j := do Hosteds.params entries (← Flock.J.asArr j "all.params").toList
  statement j := do Hosteds.statement entries (← Flock.J.asArr j "all.statement").toList
  input bytes := do Hosteds.input entries (← Protocol.unframe bytes).toList
  entries := entries.map (·.spec.id)

def ADAPTIVE_INPUT : String := "adaptive: the prover's input is not the statement's text and then the spec's input"

/-- `h` with its statement said in the run (`Spec.adaptive`), under `id`: the statement's bytes are the JSON text that
`h` reads, at most `most` of them. The prover's input is the statement's text and then `h`'s input, each after its
length (`Protocol.frame`). -/
def Hosted.adaptive (h : Hosted) (id : String) (most : h.spec.Params → Nat) : Hosted where
  spec := h.spec.adaptive id most fun bytes => do
    h.statement (← Flock.JsonParse.parse ((String.fromUTF8? bytes).getD ""))
  params := h.params
  statement _ := pure ()
  input bytes := do
    match ← Protocol.unframe bytes with
    | #[statement, input] => pure (statement, ← h.input input)
    | _ => throw ADAPTIVE_INPUT
  entries := h.entries
  takes := h.takes

/-- The most bytes of a message on the runtime (`verity.runtime.loop.MAX_BODY`): the most a statement's text is where
nothing of its spec's parameters bounds it, a list's among them, since what serving made, the registered Program among
it, is in it. -/
def Hosted.MESSAGE : Nat := 1 <<< 28

/-- `h` with its statement said in the run (`Hosted.adaptive`), under `adaptive(ID)` of `h`'s id `ID`. -/
def Hosted.asAdaptive (h : Hosted) (most : h.spec.Params → Nat) : Hosted := h.adaptive s!"adaptive({h.spec.id})" most

/-- `h` on another statement (`Spec.on`), read from JSON by `statement`. -/
def Hosted.on (h : Hosted) (id : String) {X : Type} (statement : Json → V X) (each : X → h.spec.Statement) : Hosted where
  spec := h.spec.on id each
  params := h.params
  statement := statement
  input := h.input
  entries := h.entries
  takes := h.takes

/-- `h` taking its parameters and its statement from others (`Spec.taking`), read from JSON by `params` and
`statement`. -/
def Hosted.taking (h : Hosted) (id : String) {P X : Type} (params : Json → V P) (statement : Json → V X)
    (each : P → X → V (h.spec.Params × h.spec.Statement)) : Hosted where
  spec := h.spec.taking id each
  params := params
  statement := statement
  input := h.input
  entries := h.entries
  takes := h.takes

end Core

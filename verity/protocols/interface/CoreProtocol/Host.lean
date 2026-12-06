/-
The loop as the runtime asks for it: a party's next move, one line of JSON for the request and one for the answer.
-/
module

public import CoreProtocol.Build
public import Base.Canon
public import Base.JsonParse
public import Lean.Data.Json

@[expose] public section

namespace Core

open Lean (Json)
open Flock (V)

namespace Party

def name : Party → String
  | .prover => "prover"
  | .verifier => "verifier"
  | .attester name => "attester:" ++ name

def ATTESTER : String := "attester:"

def ofName (s : String) : V Party :=
  if s == "prover" then pure .prover
  else if s == "verifier" then pure .verifier
  else if s.startsWith ATTESTER then pure (.attester (String.ofList (s.toList.drop ATTESTER.length)))
  else throw s!"party: {s} is none"

end Party

/-- A spec with its texts: its parameters and its statement read from JSON, and the prover's input from bytes. -/
structure Hosted where
  spec : Spec
  params : Json → V spec.Params
  statement : Json → V spec.Statement
  input : ByteArray → V spec.Input

namespace Hosted

/-- What party `p` is given, from its bytes. -/
def given (h : Hosted) : (p : Party) → ByteArray → V (p.Reads h.spec.Input)
  | .prover, bytes => h.input bytes
  | .attester _, bytes => pure bytes
  | .verifier, _ => pure ()

end Hosted

def Entry.ofJson (j : Json) : V Entry := do
  let run ← (← Flock.J.arr j "run" "entry").mapM (Flock.J.asNat · "entry.run")
  let receivers ← (← Flock.J.arr j "receivers" "entry").mapM fun r => do
    Party.ofName (← Flock.J.asStr r "entry.receivers")
  pure {
    run := run.toList
    place := ← Flock.J.nat j "place" "entry"
    sender := ← Party.ofName (← Flock.J.str j "sender" "entry")
    receivers := receivers.toList
    bytes := ← Flock.unhex (← Flock.J.str j "bytes" "entry")
    time := ← Flock.J.nat j "time" "entry" }

def Hosted.text (s : Option String) : Json := (s.map Json.str).getD .null

def Hosted.path (run : Path) : Json := Json.arr (run.toArray.map fun (n : Nat) => (n : Json))

def Entry.json (e : Entry) : Json :=
  Json.mkObj [("run", Hosted.path e.run), ("place", e.place), ("sender", e.sender.name),
    ("receivers", .arr (e.receivers.toArray.map fun r => (r.name : Json))), ("bytes", Flock.hexOf e.bytes),
    ("time", e.time)]

def Move.json : Move → Json
  | .send run place receivers bytes program kept =>
    Json.mkObj [("move", "send"), ("run", Hosted.path run), ("place", place),
      ("receivers", .arr (receivers.toArray.map fun r => (r.name : Json))), ("bytes", Flock.hexOf bytes),
      ("program", Hosted.text program), ("kept", Hosted.text kept)]
  | .output run place result =>
    Json.mkObj [("move", "output"), ("run", Hosted.path run), ("place", place), ("bit", result.isOk),
      ("reason", match result with
        | .error reason => reason
        | .ok _ => Json.null)]
  | .abort run place reason =>
    Json.mkObj [("move", "abort"), ("run", Hosted.path run), ("place", place), ("reason", reason)]
  | .draw bytes => Json.mkObj [("move", "draw"), ("bytes", bytes)]
  | .wait wake => Json.mkObj [("move", "wait"), ("wake", (wake.map fun t => (t : Json)).getD .null)]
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

/-- **A party's next move**, from one request: the party, what it is given, what it holds (`log`), and what its
device gives it, its clock's reading (`now`), the fresh bytes it drew (`randomness`) and what it stores (`kept`). -/
def move (h : Hosted) (request : Json) : V Move := do
  let pp ← h.params (← Flock.J.get request "params" "request")
  let x ← h.statement (← Flock.J.get request "statement" "request")
  let p ← Party.ofName (← Flock.J.str request "party" "request")
  let given ← h.given p ((← bytesAt request "given").getD .empty)
  let log ← (← Flock.J.arr request "log" "request").mapM Entry.ofJson
  let drawn ← bytesAt request "randomness"
  let device : Device := {
    randomness := fun n => drawn.filter (·.size == n)
    now := ← Flock.J.nat request "now" "request"
    kept := keptOf request }
  pure (build h.spec pp p x given log device)

/-- **The verifier's bit**, from what it holds. -/
def verdict (h : Hosted) (request : Json) : V Json := do
  let pp ← h.params (← Flock.J.get request "params" "request")
  let x ← h.statement (← Flock.J.get request "statement" "request")
  let log ← (← Flock.J.arr request "log" "request").mapM Entry.ofJson
  pure <| match h.spec.verdict pp x log (2 * log.size + 16) (keptOf request) with
    | .ok _ => Json.mkObj [("bit", true), ("reason", Json.null)]
    | .error reason => Json.mkObj [("bit", false), ("reason", reason)]

/-- **The honest run** in the model, where each fresh byte is `coins` and each clock reads the number of messages so
far: its bit, its log and its refusals. -/
def honest (h : Hosted) (request : Json) : V Json := do
  let pp ← h.params (← Flock.J.get request "params" "request")
  let x ← h.statement (← Flock.J.get request "statement" "request")
  let input ← h.input ((← bytesAt request "given").getD .empty)
  let coins ← Flock.J.nat request "coins" "request"
  let run := h.spec.honest pp x (Party.given input)
    (fun _ i => { randomness := fun n => some ⟨Array.replicate n coins.toUInt8⟩, now := i })
    (← Flock.J.nat request "fuel" "request")
  pure <| Json.mkObj [("bit", run.bit), ("log", .arr (run.log.map (·.json))),
    ("refusals", .arr (run.refusals.map fun r =>
      Json.mkObj [("run", path r.run), ("party", r.party.name), ("reason", r.reason)]))]

/-- One request's answer, as a line. -/
def answer (specs : List Hosted) (line : String) : String :=
  let result : V Json := do
    let request ← Flock.JsonParse.parse line
    let id ← Flock.J.str request "spec" "request"
    let some h := specs.find? (·.spec.id == id) | throw s!"spec: {id} is none here"
    match ← Flock.J.str request "ask" "request" with
    | "move" => pure (← h.move request).json
    | "verdict" => h.verdict request
    | "honest" => h.honest request
    | ask => throw s!"ask: {ask} is none of move, verdict, honest"
  match result with
  | .ok j => j.compress
  | .error e => (Json.mkObj [("error", e)]).compress

partial def serve (specs : List Hosted) (stdin stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then return
  stdout.putStrLn (answer specs line)
  stdout.flush
  serve specs stdin stdout

/-- The command of an executable that hosts `specs`: `ids`, or `serve`, which answers each line of its input. -/
def main (specs : List Hosted) (args : List String) : IO UInt32 := do
  match args with
  | ["ids"] => specs.forM (fun h => IO.println h.spec.id) *> pure 0
  | ["serve"] => serve specs (← IO.getStdin) (← IO.getStdout) *> pure 0
  | _ => IO.eprintln "usage: ids | serve" *> pure 64

end Hosted

/-! A list's texts: its parameters and its statement are arrays, one entry each, and the prover's input is the JSON
array of each entry's input in hex. -/

namespace Hosteds

def specs (hs : List Hosted) : List Spec := hs.map (·.spec)

def LENGTH : String := "list: it has not one text for each entry"

def params : (hs : List Hosted) → List Json → V (Specs.Params (specs hs))
  | [], [] => pure ()
  | h :: rest, j :: js => do pure (← h.params j, ← params rest js)
  | _, _ => throw LENGTH

def statement : (hs : List Hosted) → List Json → V (Specs.Statement (specs hs))
  | [], [] => pure ()
  | h :: rest, j :: js => do pure (← h.statement j, ← statement rest js)
  | _, _ => throw LENGTH

def input : (hs : List Hosted) → List Json → V (Specs.Input (specs hs))
  | [], [] => pure ()
  | h :: rest, j :: js => do pure (← h.input (← Flock.unhex (← Flock.J.asStr j "list.input")), ← input rest js)
  | _, _ => throw LENGTH

end Hosteds

/-- The list of `entries`, with its texts. -/
def Hosted.list (entries : List Hosted) : Hosted where
  spec := .list (Hosteds.specs entries)
  params j := do Hosteds.params entries (← Flock.J.asArr j "list.params").toList
  statement j := do Hosteds.statement entries (← Flock.J.asArr j "list.statement").toList
  input bytes := do
    let text ← (String.fromUTF8? bytes).elim (throw "list.input: it is not UTF-8") pure
    Hosteds.input entries (← Flock.J.asArr (← Flock.JsonParse.parse text) "list.input").toList

end Core

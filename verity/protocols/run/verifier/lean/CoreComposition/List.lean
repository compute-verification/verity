module

public import CoreComposition.Tie
public import CoreProtocol.ProtocolSpec

/-!
A composition as a spec: the list of its subprotocols' specs, on one statement, which is the prover's first message. A
tie is no check of the list's. The list's statement holds each value that subprotocols must name alike once, each
subprotocol's statement is built from it, and each subprotocol's last round holds its own case to its own statement. The list's last round is the format's:
the verifier accepts where every subprotocol's run ended with accept, so an undecided subprotocol is no accept. The
composition's own commitment, the binding of the subprotocols' digests, is no message of the list: each subprotocol's
commitment is the first message of its own run.
-/

@[expose] public section

namespace Core.Composition

open Lean (Json)
open Flock (V)

/-- The name of the value the subprotocols of `same` commit to: their commitment's digest. -/
def RECORD : String := "record"

/-- How a subprotocol's case gives a value the list states: the value's name, and the tie's function of the case. -/
abbrev Reader := String × (Case → Option (List ByteArray))

/-- The readers of `P` in a list whose subprotocols `same` commit to one record and which `ties` tie. -/
def readers (same : List String) (ties : List Tie) (P : Protocol) : List Reader :=
  (if same.contains P.id then [(RECORD, fun k => (P.commitment k.commitment).toOption.map fun c => [P.digest c])]
   else []) ++
  ties.flatMap fun t => (t.names.filter (·.1 == P.id)).map fun n => (t.what, n.2)

/-- What a subprotocol's run states: what its check publishes, and the values the list states, by name. -/
structure Stated where
  outputs : Json
  values : List (String × ByteArray)

def UNSTATED (what : String) : String := s!"{what}: the statement does not state it"

def UNREAD (what id : String) : String := s!"{what}: {id}'s case does not give it"

def STRAY (what id : String) : String := s!"{what}: {id}'s case names another value than the statement's"

/-- The case `k` names the statement's value at each of `readers`, or the first refusal. -/
def named (readers : List Reader) (values : List (String × ByteArray)) (k : Case) : V Unit :=
  readers.forM fun (what, read) => do
    let some value := values.lookup what | throw (UNSTATED what)
    let some got := read k | throw (UNREAD what k.id)
    if got.any (· != value) then throw (STRAY what k.id)

/-- **A subprotocol's spec in a list**: `S` on the statement the list gives it, where `S`'s own is what `outputs`
gives of the outputs it states. Its last round also holds its case, which `case` reads from its parameters and what
the verifier holds of the run, to the statement's value at each of `readers`. -/
def entry (S : Spec) (outputs : Json → S.Statement) (case : S.Params → Held → V Case) (readers : List Reader) :
    Spec :=
  (S.on S.id fun (x : Stated) => outputs x.outputs).also fun pp x held => do
    named readers x.values (← case pp held)

/-- The values of a statement's text: under each name, hex. -/
def valuesOf (j : Json) (ctx : String) : V (List (String × ByteArray)) := do
  match ← Flock.J.get j "values" ctx with
  | .obj kvs => kvs.toArray.toList.mapM fun (what, value) => do
    pure (what, ← Flock.unhex (← Flock.J.asStr value s!"{ctx}.values"))
  | _ => throw s!"{ctx}.values: not an object"

/-- What a subprotocol's run states, from its text `{"outputs", "values"}`. -/
def Stated.ofJson (j : Json) : V Stated := do
  pure { outputs := ← Flock.J.get j "outputs" "statement", values := ← valuesOf j "statement" }

/-- **An entry of a list, with its texts**: a spec on the statement the list gives it. -/
structure Entry where
  hosted : Hosted
  stated : Stated → hosted.spec.Statement

/-- The entry of a subprotocol's check on a case made before the run (`Core.Protocol.checked`): the prover sends the
commitment, the evidence and the blobs, and the case is those with the parameters. -/
def Entry.ofCheck (same : List String) (ties : List Tie) (P : BlobProtocol) : Entry where
  hosted :=
    { spec := entry (Protocol.checked P.id (fun pp c _ e blobs => P.answer pp c e blobs) true) id
        (fun pp held => pure { id := P.id, params := (String.fromUTF8? pp).getD "", commitment := held.bytes 0,
                               evidence := held.bytes 1 })
        (readers same ties P.toProtocol)
      params := fun j => do pure (← Flock.canon j).toUTF8
      statement := Stated.ofJson
      input := Protocol.given }
  stated := id

/-- The entry of a subprotocol's own rounds: `h`, the spec of `P`'s run, whose statement `outputs` gives of what
`P`'s check publishes and whose case (its params, its commitment and its evidence) `case` reads from its parameters and
what the verifier holds of the run. -/
def Entry.ofRun (same : List String) (ties : List Tie) (P : Protocol) (h : Hosted) (outputs : Json → h.spec.Statement)
    (case : h.spec.Params → Held → V (ByteArray × ByteArray × ByteArray)) : Entry where
  hosted :=
    { spec := entry h.spec outputs
        (fun pp held => do
          let (params, commitment, evidence) ← case pp held
          pure { id := P.id, params := (String.fromUTF8? params).getD "", commitment, evidence })
        (readers same ties P)
      params := h.params
      statement := Stated.ofJson
      input := h.input }
  stated := id

/-- **A list's statement**: each tied value once, by name, and what each subprotocol's check publishes, by id. -/
structure Statement where
  values : List (String × ByteArray)
  outputs : List (String × Json)

/-- A list's statement from its text, `{"outputs": {ID: outputs}, "values": {NAME: HEX}}`. -/
def Statement.ofJson (j : Json) : V Statement := do
  match ← Flock.J.get j "outputs" "statement" with
  | .obj kvs => pure { values := ← valuesOf j "statement", outputs := kvs.toArray.toList }
  | _ => throw "statement.outputs: not an object"

/-- Each entry's statement, from the list's: its own outputs, and the list's values. -/
def statements (x : Statement) : (es : List Entry) → Specs.Statement (Hosteds.specs (es.map Entry.hosted))
  | [] => ()
  | e :: rest =>
    (e.stated { outputs := (x.outputs.lookup e.hosted.spec.id).getD .null, values := x.values }, statements x rest)

/-- The most bytes a list's statement may be. -/
def STATEMENT : Nat := 1 <<< 20

/-- **A list of entries, as a spec with its texts**, under `id`: the prover says the list's statement
(`Core.Spec.stated`), and then there is one run of each entry's spec, on the statement the list's statement gives it,
and the verifier's bit. The parameters are a list's (`Core.Hosted.list`), and the prover's input is the statement's
text and then a list's. -/
def listOf (id : String) (es : List Entry) : Hosted :=
  let entries := Hosted.list (es.map Entry.hosted)
  (entries.on entries.spec.id Statement.ofJson fun x => statements x es).stated id fun _ => STATEMENT

/-- **The list of a composition**, under the composition's id: each subprotocol of `cs` by its check
(`Entry.ofCheck`). The subprotocols of `same` commit to one record, `RECORD`, and each tie of `ties` is one value of
the statement. -/
def list (id : String) (same : List String) (ties : List Tie) (cs : List BlobProtocol) : Hosted :=
  listOf id (cs.map (Entry.ofCheck same ties))

end Core.Composition

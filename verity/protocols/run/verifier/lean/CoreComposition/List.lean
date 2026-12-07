module

public import CoreComposition.Tie
public import CoreProtocol.ProtocolSpec

/-!
A composition as a spec: the list of its subprotocols' specs, on one statement. A tie is no check of the list's. The
list's statement holds each value that subprotocols must name alike once, each subprotocol's statement is built from
it, and each subprotocol's last round holds its own case to its own statement. The list's last round is the format's:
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

/-- **A subprotocol's spec in a list**: its check's spec (`Core.Protocol.stated`). Its last round accepts where `P`
accepts and publishes the statement's outputs, and its case names the statement's value at each of `readers`. -/
def entry (P : BlobProtocol) (readers : List Reader) : Spec :=
  Protocol.stated P.id Stated true fun pp x commitment evidence blobs => do
    Protocol.accepted (P.answer pp commitment evidence blobs) x.outputs
    named readers x.values { id := P.id, params := (String.fromUTF8? pp).getD "", commitment, evidence }

/-- The values of a statement's text: under each name, hex. -/
def valuesOf (j : Json) (ctx : String) : V (List (String × ByteArray)) := do
  match ← Flock.J.get j "values" ctx with
  | .obj kvs => kvs.toArray.toList.mapM fun (what, value) => do
    pure (what, ← Flock.unhex (← Flock.J.asStr value s!"{ctx}.values"))
  | _ => throw s!"{ctx}.values: not an object"

/-- An entry with its texts: its parameters are the subprotocol's JSON, its statement is `{"outputs", "values"}`, and
the prover's input is `Core.Protocol.given`'s. -/
def hostedEntry (same : List String) (ties : List Tie) (P : BlobProtocol) : Hosted where
  spec := entry P (readers same ties P.toProtocol)
  params j := do pure (← Flock.canon j).toUTF8
  statement j := do pure { outputs := ← Flock.J.get j "outputs" "statement", values := ← valuesOf j "statement" }
  input := Protocol.given

/-- **A list's statement**: each tied value once, by name, and what each subprotocol's check publishes, by id. -/
structure Statement where
  values : List (String × ByteArray)
  outputs : List (String × Json)

/-- A list's statement from its text, `{"outputs": {ID: outputs}, "values": {NAME: HEX}}`. -/
def Statement.ofJson (j : Json) : V Statement := do
  match ← Flock.J.get j "outputs" "statement" with
  | .obj kvs => pure { values := ← valuesOf j "statement", outputs := kvs.toArray.toList }
  | _ => throw "statement.outputs: not an object"

/-- Each subprotocol's statement, from the list's: its own outputs, and the list's values. -/
def statements (same : List String) (ties : List Tie) (x : Statement) :
    (cs : List BlobProtocol) → Specs.Statement (Hosteds.specs (cs.map (hostedEntry same ties)))
  | [] => ()
  | P :: rest => ({ outputs := (x.outputs.lookup P.id).getD .null, values := x.values }, statements same ties x rest)

/-- **The list of a composition, as a spec with its texts**, under the composition's id: one run of each
subprotocol's spec of `cs`, on the statement the list's statement gives it, and then the verifier's bit. The
subprotocols of `same` commit to one record, `RECORD`, and each tie of `ties` is one value of the statement. The
parameters and the prover's input are a list's (`Core.Hosted.list`). -/
def list (id : String) (same : List String) (ties : List Tie) (cs : List BlobProtocol) : Hosted :=
  (Hosted.list (cs.map (hostedEntry same ties))).on id Statement.ofJson fun x => statements same ties x cs

end Core.Composition

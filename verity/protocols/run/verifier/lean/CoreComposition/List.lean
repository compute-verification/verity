module

public import CoreComposition.Tie
public import CoreProtocol.ProtocolSpec
meta import CoreComposition.Tie
meta import CoreProtocol.ProtocolSpec

/-!
A composition as a spec: the list of its subprotocols' specs, on one statement, which is the prover's first message. A
tie is no check of the list's. The list's statement holds each value that subprotocols must name alike once, and what
the prover fixed by serving, each by name and once; each subprotocol's statement is built from it, each subprotocol's
parameters are the auditor's with the keys it takes from it, and each subprotocol's last round holds its own case to its
own statement. The list's last round is the format's:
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

/-- What a subprotocol's run states: what its check publishes, the values the list states, by name, and what the
prover fixed by serving, by name. -/
structure Stated where
  outputs : Json
  values : List (String × ByteArray)
  served : List (String × Json) := []

/-- The statement's value under `name`: what the prover fixed by serving, or else a value the list states, as hex. -/
def Stated.named (x : Stated) (name : String) : Option Json :=
  (x.served.lookup name).orElse fun _ => (x.values.lookup name).map fun v => .str (Flock.hexOf v)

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

def TWICE (name : String) : String := s!"{name}: the statement states it as a value and as served"

/-- What the prover fixed by serving, from a statement's text: under each name, its JSON; none where the text has no
`served`. A name the text also gives a value under is refused. -/
def servedOf (j : Json) (values : List (String × ByteArray)) : V (List (String × Json)) :=
  match j.getObjVal? "served" with
  | .error _ => pure []
  | .ok (.obj kvs) => do
    let served := kvs.toArray.toList
    if let some (name, _) := served.find? fun (name, _) => (values.lookup name).isSome then throw (TWICE name)
    pure served
  | .ok _ => throw "statement.served: not an object"

/-- What a subprotocol's run states, from its text `{"outputs", "values", "served"}`. -/
def Stated.ofJson (j : Json) : V Stated := do
  let values ← valuesOf j "statement"
  pure { outputs := ← Flock.J.get j "outputs" "statement", values, served := ← servedOf j values }

def RESTATED (key name : String) : String :=
  s!"{key}: the parameters state it, and the statement states it as {name}"

def UNSERVED (name key : String) : String :=
  s!"{name}: the statement does not state it, which the parameters' {key} takes"

def NO_OBJECT : String := "the parameters are no object, and keys of them are taken from the statement"

/-- **An entry's parameters in a list**: the auditor's, `pp`, with each key of `takes` added from the statement's value
under its name (`Stated.named`). A key `pp` states too, a name the statement lacks, and parameters that are no object
where `takes` names a key, are refused. -/
def joined (takes : List (String × String)) (x : Stated) (pp : Json) : V Json :=
  takes.foldlM (init := pp) fun j (key, name) => do
    let .obj kvs := j | throw NO_OBJECT
    if (kvs.get? key).isSome then throw (RESTATED key name)
    let some value := x.named name | throw (UNSERVED name key)
    pure (.obj (kvs.insert key value))

/-- **An entry of a list, with its texts**: a spec on the statement the list gives it, and the keys of its parameters
it takes from that statement, each with the name the statement states it under (`joined`). -/
structure Entry where
  hosted : Hosted
  stated : Stated → hosted.spec.Statement
  takes : List (String × String) := []

/-- The entry's own parameters, from the auditor's and the statement the list gives it. -/
def Entry.paramsIn (e : Entry) (pp : Json) (x : Stated) : V e.hosted.spec.Params := do
  e.hosted.params (← joined e.takes x pp)

/-- **The entry as its list holds it**: its spec taking the auditor's parameters and the statement the list gives it
(`Core.Spec.taking`), under its own id. -/
def Entry.listed (e : Entry) : Hosted :=
  e.hosted.taking e.hosted.spec.id pure Stated.ofJson fun pp x => do pure (← e.paramsIn pp x, e.stated x)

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

/-- **A list's statement**: each tied value once, by name, what each subprotocol's check publishes, by id, and what
the prover fixed by serving, each once, by name. -/
structure Statement where
  values : List (String × ByteArray)
  outputs : List (String × Json)
  served : List (String × Json) := []

/-- A list's statement from its text, `{"outputs": {ID: outputs}, "values": {NAME: HEX}, "served": {NAME: JSON}}`. -/
def Statement.ofJson (j : Json) : V Statement := do
  match ← Flock.J.get j "outputs" "statement" with
  | .obj kvs =>
    let values ← valuesOf j "statement"
    pure { values, outputs := kvs.toArray.toList, served := ← servedOf j values }
  | _ => throw "statement.outputs: not an object"

/-- A list's statement from the bytes the prover says. -/
def Statement.read (bytes : ByteArray) : V Statement := do
  Statement.ofJson (← Flock.JsonParse.parse ((String.fromUTF8? bytes).getD ""))

/-- What the list's statement states for the entry `id`: its outputs, and the list's values and what was served. -/
def Statement.stated (x : Statement) (id : String) : Stated :=
  { outputs := (x.outputs.lookup id).getD .null, values := x.values, served := x.served }

/-- Each entry's statement, from the list's (`Statement.stated`). -/
def statements (x : Statement) : (es : List Entry) → Specs.Statement (Hosteds.specs (es.map Entry.listed))
  | [] => ()
  | e :: rest => (x.stated e.hosted.spec.id, statements x rest)

/-- The most bytes a list's statement may be: a message's most on the runtime, since what serving made, the registered
Program among it, is in it. -/
def STATEMENT : Nat := 1 <<< 28

/-- **A list of entries, as a spec with its texts**, under `id`: the prover says the list's statement
(`Core.Spec.stated`), and then there is one run of each entry's spec, on the statement the list's statement gives it,
and the verifier's bit. The parameters are a list's (`Core.Hosted.list`), each entry's the auditor's, to which the
entry adds what it takes from the statement (`Entry.listed`; the list answers them as its `takes`), and the prover's
input is the statement's text and then a list's. -/
def listOf (id : String) (es : List Entry) : Hosted :=
  let entries := Hosted.list (es.map Entry.listed)
  { (entries.on entries.spec.id Statement.ofJson fun x => statements x es).stated id fun _ => STATEMENT with
    takes := es.map fun e => (e.hosted.spec.id, e.takes) }

/-- **The list of a composition**, under the composition's id: each subprotocol of `cs` by its check
(`Entry.ofCheck`). The subprotocols of `same` commit to one record, `RECORD`, and each tie of `ties` is one value of
the statement. -/
def list (id : String) (same : List String) (ties : List Tie) (cs : List BlobProtocol) : Hosted :=
  listOf id (cs.map (Entry.ofCheck same ties))

private def refusalOf {α : Type} : V α → String
  | .error why => why
  | .ok _ => ""

private def said : Stated :=
  { outputs := .null, values := [("store", ⟨#[171]⟩)], served := [("log", Json.arr #[1])] }

-- an entry's parameters are the auditor's with each key it takes from the statement, what was served or a value as hex
#guard (joined [("log", "log"), ("root", "store")] said (Json.mkObj [("alpha", 1)])).toOption.map (·.compress) ==
  some "{\"alpha\":1,\"log\":[1],\"root\":\"ab\"}"
#guard (joined [] said (Json.str "any")).toOption.map (·.compress) == some "\"any\""
-- a key the auditor's parameters state too, a name the statement lacks, and parameters that are no object
#guard refusalOf (joined [("log", "log")] said (Json.mkObj [("log", 1)])) == RESTATED "log" "log"
#guard refusalOf (joined [("program", "program")] said (Json.mkObj [])) == UNSERVED "program" "program"
#guard refusalOf (joined [("log", "log")] said (Json.arr #[])) == NO_OBJECT
-- the statement's text: what was served, by name, and a name stated as a value and as served refused
#guard (Statement.ofJson (Json.mkObj [("outputs", Json.mkObj []), ("values", Json.mkObj [("store", "ab")]),
    ("served", Json.mkObj [("log", Json.arr #[])])])).toOption.map (·.served.map (·.1)) == some ["log"]
#guard (Statement.ofJson (Json.mkObj [("outputs", Json.mkObj []), ("values", Json.mkObj [])])).toOption.map
  (·.served.length) == some 0
#guard refusalOf (Statement.ofJson (Json.mkObj [("outputs", Json.mkObj []), ("values", Json.mkObj [("store", "ab")]),
    ("served", Json.mkObj [("store", "ab")])])) == TWICE "store"

end Core.Composition

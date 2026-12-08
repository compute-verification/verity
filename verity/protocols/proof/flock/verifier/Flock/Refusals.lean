module

public import Flock.Blake3Row
public import Flock.Comp
public import Flock.KnownRead
public import Flock.KsScope
public import Flock.ProgramRead
public import Flock.RecordText
public import Flock.RegBound
public import Flock.Zk
meta import Flock.KsScope
meta import Flock.RecordText

/-!
How `verify` sets a session up and what it refuses of it besides `verify` itself, which a run of Flock as a spec makes
too: the setup with its checks, in its order, and the refusals once its checks pass, in its order.
-/

@[expose] public section

namespace Flock

/-- A statement's identifier (`Flock.HmRow`): the public header's `identifier`, a JSON object Flock does not read, must be the
verifier's own `--identifier F` (`own`, its RFC 8785 form) in RFC 8785 form: `canon`'s, on the domain where it is RFC 8785
(`Program.domainError`). The public digest binds the header, so Σ binds the identifier; a header with one and no `F`, or
`F` and a header with none, refuses. -/
def checkIdentifier (st : Stmt) (own : Option String) : V Unit :=
  match st.pub.header.getObjVal? "identifier", own with
  | .error _, none => pure ()
  | .error _, some _ => throw "identifier: the verifier holds an identifier (--identifier F), and the public header names none"
  | .ok j, own => do
    let .obj _ := j | throw "identifier: the public header's identifier is not a JSON object"
    if let some e := Program.domainError j "identifier" then
      throw s!"identifier: the public header's identifier is outside canonical JSON's RFC 8785 domain: {e}"
    let some own := own | throw "identifier: the public header names an identifier; pass the verifier's own (--identifier F)"
    if (← canon j) != own then throw "identifier: the public header's identifier is not the verifier's own (--identifier F)"

/-- A recursive session's inner statement's registered reads (`Tags.withPlainLeaves`, a plain-leaves statement): with the verifier's own
registered reads, a circuit that names each port once (`Registered.namesOnce`) and its description read from the
developer's registration (`Registered.checkDescription`); without, a statement that names registered reads is refused, as
`Registered.check` refuses one. -/
def checkDescription (st : Stmt) (registered : Option (Array Registered.Port)) : V Unit :=
  match registered with
  | some own => Registered.namesOnce st.c >>= fun _ => Registered.checkDescription st.c st.pub own
  | none => Registered.check st.c st.pub none false

/-- The statement of `tags` from its inputs; an `hm96-sha512/row/v1` statement needs no compression circuit and, for a sampled
session, is the sampled proof blocks' statement over the registered population (`Flock.Draw`). -/
def buildStmt (tags : Tags) (circuitB pubB compB : ByteArray) (coins : Coins) (tables : List (String × ByteArray))
    (sample : Option Lean.Json := none) (partition : Option Lean.Json := none) (program : Option ByteArray := none)
    (registered : Option (Array Registered.Port) := none) (publicInputs : Option ByteArray := none)
    (identifier : Option String := none) : V Stmt :=
  if publicInputs.isSome && !tags.hiddenOutputs then
    throw s!"--public-inputs: a {tags.name} statement has no public input ports (only a statement with hidden outputs has them)"
  else if tags.hm96Rows then do
    let st ← if tags.hiddenOutputs then Stmt.setupHidden tags circuitB pubB coins tables sample partition program publicInputs
      else Stmt.setupH tags circuitB pubB coins tables sample partition program
    if tags.plainLeaves then checkDescription st registered
    else checkRegistered st (← Registered.withPositions st.c st.pub program registered)
    checkIdentifier st identifier
    return st
  else do
    if registered.isSome then throw s!"{tags.name}: registered reads are an hm96-sha512 row statement's"
    Stmt.setup tags (Blake3Row.leaf (← Comp.load Blake3Row.spec compB)) circuitB pubB coins tables

/-- `buildStmt` for a session of `count` tables (`Stmt.setupTables`): the session and each table's statement. `work` is the
verifier's own `K` and work table, which a work sample's sampling design is held to, `stratified` its own `K` for a stratified sample,
`closure` its closure map, and `publicInputs` its own recomputation of the public input words. `registered` is the
verifier's own registered reads, which every table's statement is held to (`Registered.check`), and `identifier` its own
identifier (`checkIdentifier`). -/
def buildSession (tags : Tags) (circuitB pubB compB : ByteArray) (coins : Coins) (tables : List (String × ByteArray))
    (count : Nat) (sample : Option Lean.Json := none) (partition : Option Lean.Json := none) (program : Option ByteArray := none)
    (work : Option (Nat × Array (String × Nat × Nat)) := none) (stratified : Option Nat := none)
    (closure : Option (Std.HashMap Nat (Array Nat)) := none) (registered : Option (Array Registered.Port) := none)
    (publicInputs : Option ByteArray := none) (identifier : Option String := none) : V (SessionSpec × Array Stmt) :=
  if tags.hm96Rows then do
    let (spec, sts) ← Stmt.setupTables tags circuitB pubB coins count tables sample partition program work stratified closure
      publicInputs
    for st in sts do
      checkRegistered st (← Registered.withPositions st.c st.pub program registered)
      checkIdentifier st identifier
    Registered.checkFull registered sample
    return (spec, sts)
  else if count > 1 then throw s!"{tags.name}: one table per session"
  else do
    let st ← buildStmt tags circuitB pubB compB coins tables sample partition program registered publicInputs identifier
    return (st.spec, #[st])

/-- `buildSession` on the circuit `ProvedScope.circuitOf` returns (`parsed`), which `verifyCmd` parses once for the scope
check and every setup: a statement with hidden outputs sets up on it (`Stmt.setupTablesOf`), any other as `buildSession`
does (`buildSessionOf_eq`). -/
def buildSessionOf (parsed : V Circuit) (tags : Tags) (circuitB pubB compB : ByteArray) (coins : Coins)
    (tables : List (String × ByteArray)) (count : Nat) (sample : Option Lean.Json := none) (partition : Option Lean.Json := none)
    (program : Option ByteArray := none) (work : Option (Nat × Array (String × Nat × Nat)) := none)
    (stratified : Option Nat := none) (closure : Option (Std.HashMap Nat (Array Nat)) := none)
    (registered : Option (Array Registered.Port) := none) (publicInputs : Option ByteArray := none)
    (identifier : Option String := none) : V (SessionSpec × Array Stmt) :=
  if tags.hiddenOutputs && tags.hm96Rows then do
    let (spec, sts) ← Stmt.setupTablesOf parsed tags circuitB pubB coins count tables sample partition program work stratified
      closure publicInputs
    for st in sts do
      checkRegistered st (← Registered.withPositions st.c st.pub program registered)
      checkIdentifier st identifier
    Registered.checkFull registered sample
    return (spec, sts)
  else buildSession tags circuitB pubB compB coins tables count sample partition program work stratified closure registered
    publicInputs identifier

/-- `buildSessionOf`, the verifier's program read by `readDesc` and `readProg` where a statement with hidden outputs sets up
(`Stmt.setupTablesBy`); any other sets up as `buildSession` does. -/
def buildSessionBy (readDesc : ByteArray → V TemplateQuery.Desc) (readProg : ByteArray → V Program.Prog)
    (parsed : V Circuit) (tags : Tags) (circuitB pubB compB : ByteArray) (coins : Coins)
    (tables : List (String × ByteArray)) (count : Nat) (sample : Option Lean.Json := none) (partition : Option Lean.Json := none)
    (program : Option ByteArray := none) (work : Option (Nat × Array (String × Nat × Nat)) := none)
    (stratified : Option Nat := none) (closure : Option (Std.HashMap Nat (Array Nat)) := none)
    (registered : Option (Array Registered.Port) := none) (publicInputs : Option ByteArray := none)
    (identifier : Option String := none) : V (SessionSpec × Array Stmt) :=
  if tags.hiddenOutputs && tags.hm96Rows then do
    let (spec, sts) ← Stmt.setupTablesBy readDesc readProg parsed tags circuitB pubB coins count tables sample partition
      program work stratified closure publicInputs
    for st in sts do
      checkRegistered st (← Registered.withPositions st.c st.pub program registered)
      checkIdentifier st identifier
    Registered.checkFull registered sample
    return (spec, sts)
  else buildSession tags circuitB pubB compB coins tables count sample partition program work stratified closure registered
    publicInputs identifier

namespace Refusals

open Lean (Json)

/-- **The setup and its checks**, in `verify`'s order: the program's registered reads, `inner`, the session
(`buildSessionBy`), the verifier's registered bounds and cover, its known reads, `recursive`, `--zk`'s shape, `links`,
then a sampled session's sampling design. `inner`, `recursive` and `links` are the recursion's checks at their places,
which this library cannot import; a run of Flock as a spec passes none. A refusal of the setup or of a check before the
sampling design reads `setup: `. -/
def setup (readDesc : ByteArray → V TemplateQuery.Desc) (readProg : ByteArray → V Program.Prog) (zk plainTables : Bool)
    (parsed : V Circuit) (tags : Tags) (circuitB pubB compB : ByteArray) (coins : Coins)
    (tables : List (String × ByteArray)) (count : Nat) (sample partition : Option Json) (program : Option ByteArray)
    (work : Option (Nat × Array (String × Nat × Nat))) (stratified : Option Nat)
    (closure : Option (Std.HashMap Nat (Array Nat))) (registered : Option (Array Registered.Port))
    (publicInputs : Option ByteArray) (identifier : Option String)
    (known : Array (String × Array (Array Nat × ByteArray))) (params : Array String) (bound : Array RegBound.Bound)
    (declared : Option (Array (String × String))) (inner : V Unit) (recursive links : Array Stmt → V Unit) :
    V (SessionSpec × Array Stmt) :=
  match (do
      Registered.checkProgramBy readDesc program registered.isSome
      inner
      let r ← buildSessionBy readDesc readProg parsed tags circuitB pubB compB coins tables count sample partition
        program work stratified closure registered publicInputs identifier
      if let some own := registered then r.2.forM fun (st : Stmt) => RegBound.check st.c st.pub program own bound declared
      r.2.forM fun (st : Stmt) => Registered.checkCoverBy readProg st.c program partition registered params
      r.2.forM fun (st : Stmt) => KnownRead.check st.c known
      recursive r.2
      if zk then r.2.forM Zk.shapeOk
      links r.2
      pure r) with
  | .ok r => (if sample.isSome then ProvedScope.sampleDesign zk tags plainTables sample else .ok ()).map fun () => r
  | .error e => .error s!"setup: {e}"

/-- **The refusals after the checks**, in `verify`'s order, so that a reason is a refusal's only when every check
passed. `scope` is the statement's form check (`ProvedScope.checkOf`, or `checkPOf` under `--plain-tables`) and `files`
the `--zk` files' (`PortRoots.checkOf`), each made once for all sessions. `tags` are the tags the session is set up
under, `stmtTags` the statement's, and `sample` the record's. `recursive` is the recursion's refusals, after the
sample's. `ks`: `KsScope.checkOf` applies (`--zk` without `--rec-inner`). `coins` is none where the run's own verifier
flipped the coins, which no record file carries, so only the version part of `ProvedScope.servedForm` reads the
session. -/
def after (scope : V Unit) (zk plainTables : Bool) (tags stmtTags : Tags) (ms : Array Nat) (sample : Option Json)
    (recursive : V Unit) (program : Option ByteArray) (parsed ksParsed : V Circuit) (handed : Option (Option String))
    (record : String) (files : V Unit) (ks : Bool) (publicFile : ByteArray) (count : Nat) (coins : Option Coins) :
    V Unit := do
  scope
  ProvedScope.sizesOk zk ms
  if sample.isNone then ProvedScope.sampleDesign zk tags plainTables sample
  recursive
  ProvedScope.programHeld program
  ProvedScope.programBound parsed handed
  RecordText.check record
  files
  if ks then KsScope.checkOf ksParsed tags publicFile count sample
  match coins with
  | some c => ProvedScope.servedForm stmtTags c
  | none => if let some why := ProvedScope.versionWhy stmtTags then throw why

/-! Each refusal by its name, at the arguments a run of Flock as a spec gives: no recursion, no `--plain-tables`, and
the coins none where its verifier flipped them. -/

private def errorOf (v : V Unit) : String := match v with
  | .ok _ => ""
  | .error e => e

private def at_ (scope : V Unit := pure ()) (stmtTags : Tags := Tags.circuit) (ms : Array Nat := #[])
    (sample : Option Json := some Json.null) (program : Option ByteArray := some .empty)
    (parsed : V Circuit := .ok default) (record : String := "{}") (coins : Option Coins := none) : V Unit :=
  after scope false false Tags.circuit stmtTags ms sample (pure ()) program parsed parsed none record (pure ()) false
    .empty 1 coins

#guard errorOf (at_) == ""
#guard errorOf (at_ (scope := .error "form")) == "form"
#guard (errorOf (at_ (ms := #[3]))).startsWith "refused: m = 3, below"
#guard errorOf (at_ (sample := none)) == errorOf (ProvedScope.sampleDesign false Tags.circuit false none)
#guard errorOf (ProvedScope.sampleDesign false Tags.circuit false none) != ""
#guard errorOf (at_ (program := none)) == ProvedScope.NO_PROGRAM
#guard (errorOf (at_ (parsed := .error "x"))).startsWith "refused: a circuit that does not parse"
#guard errorOf (at_ (record := "{ }")) == RecordText.refusal
#guard (errorOf (at_ (stmtTags := { Tags.circuit with name := "verity/flock-circuit/v0" }))).endsWith
  s!"verify takes only {", ".intercalate ProvedScope.served.dropLast} and {ProvedScope.served.getLastD ""}"
#guard errorOf (at_ (coins := some .fresh)) == ProvedScope.FRESH_COINS
#guard errorOf (at_ (coins := some .seed)) == ProvedScope.SEED_COINS

-- `verify --zk` refuses a statement with plain SHA-512 leaves, which the plain verifier takes
#guard (ProvedScope.plainLeavesWhy Tags.circuitPlainLeaves true).isSome
#guard (ProvedScope.plainLeavesWhy Tags.circuitPlainLeaves false).isNone && (ProvedScope.plainLeavesWhy Tags.circuit true).isNone

end Refusals

end Flock

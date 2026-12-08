module

public import Flock.KsScope
public import Flock.RecordText

/-!
What `verify` refuses of one session besides `verify` itself that a run of Flock as a spec refuses too: the statement's
identifier at setup, and the refusals once its checks pass, in its order.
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

namespace Refusals

open Lean (Json)

/-- **The refusals after the checks**, in `verify`'s order, so that a reason is a refusal's only when every check passed.
`scope` is the statement's form check (`ProvedScope.checkOf`, or `checkPOf` under `--plain-tables`) and `files` the `--zk`
files' (`PortRoots.checkOf`), each made once for all sessions. `tags` are the tags the session is set up under and
`stmtTags` the statement's. `recursive` is the recursion's refusals, after the sample's. `ks`: `KsScope.checkOf` applies
(`--zk` without `--rec-inner`). `coins` is none where the run's own verifier flipped the coins, which no record file
carries, so only the version part of `ProvedScope.servedForm` reads the session. -/
def after (scope : V Unit) (zk plainTables : Bool) (tags stmtTags : Tags) (ms : Array Nat) (draw : Option Json)
    (recursive : V Unit) (program : Option ByteArray) (parsed ksParsed : V Circuit) (handed : Option (Option String))
    (record : String) (files : V Unit) (ks : Bool) (publicFile : ByteArray) (count : Nat) (coins : Option Coins) :
    V Unit := do
  scope
  ProvedScope.sizesOk zk ms
  if draw.isNone then ProvedScope.sampleDesign zk tags plainTables draw
  recursive
  ProvedScope.programHeld program
  ProvedScope.programBound parsed handed
  RecordText.check record
  files
  if ks then KsScope.checkOf ksParsed tags publicFile count draw
  match coins with
  | some c => ProvedScope.servedForm stmtTags c
  | none => if let some why := ProvedScope.versionWhy stmtTags then throw why

end Refusals

end Flock

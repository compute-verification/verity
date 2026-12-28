import Proofs.Constructions.Pouw.Prove
import PouwPearlPlus.Tie

/-!
# The window record, in two parts

A window record at version 2 registers every fixed operand's rows and every call's rows and output (`Tie.tieOf`). A call's
entry names the salt and the ticket's roots, so it can't be stated before the challenge. The declaration carries the header
and the operands' entries (`declaration`), the ticket the calls' entries beside the manifests (`commitRecorded`), and
`assemble` joins them into the record the deployed check reads.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Prove

open PouwCommit PouwVerifier.PearlPlus
open Lean (Json)

/-- A registered value's entry. -/
def registered (value : String) (e : TieEntry) : Json :=
  Json.mkObj (("value", .str value) :: e.map fun (k, x) => (k, match x with | .str s => .str s | .nat n => num n))

/-- **The declaration's part**, from the operands and their hiding salts alone: the header and one entry an operand, equal to
the deployed `tieWeights`' for any pass on them. -/
def declaration (w : Workload) (t : Tapes) : Except String Json := do
  let entries ← (← operands w t.operands).trees.mapM fun (b, tree) => do
    let d ← rowsDomain (weightBinding b.id) (-2) b.n HM96 false
    pure (registered s!"pearl-b/{b.id}" [("root", .str (hex tree.root)), ("leaves", .nat b.n), ("words", .nat (kUnit b.k)),
      ("word_bits", .nat 32), ("domain", .str (hex d.frame.id))])
  pure (Json.mkObj [("format", .str Flock.WindowRecord.FORMAT_V2), ("window", Json.mkObj [("version", num W_VERSION)]),
    ("registered", .arr entries.toArray)])

/-- The calls' entries, each call's A rows then its output: the deployed `tieEntries` on the loaded passes. -/
def callEntries (commitment : CoinCommitment) (manifests : List Json) : Except String (List Json) := do
  let passes ← manifests.mapM fun m => match load commitment m with
    | .ok p => pure (m, p)
    | .error r => throw r.reason
  pure ((← tieEntries passes none false).map fun (v, e) => registered v e)

/-- **The ticket with a window record**: the canonical JSON of the manifests and the calls' entries. -/
def commitRecorded (d : Declared) (w : Workload) (t : Tapes) (challenge : ByteArray) : Except String ByteArray := do
  let coins ← epoch challenge
  let manifests := (← retained id d w t coins).map (·.manifest)
  let entries ← callEntries coins.1 manifests
  pure (← Flock.canon (Json.mkObj [("manifests", .arr manifests.toArray), ("registered", .arr entries.toArray)])).toUTF8

/-- The record: the ticket's entries, then the declaration's own. The ticket may register calls only: an operand registered
there would pass the check without having been declared. -/
def assemble (declaration : Json) (entries : Array Json) : Except String Json := do
  let isCall (e : Json) : Bool := ((str? e "value").map fun v => TIE_CALLS.any (v.startsWith ·)).getD false
  if !entries.all isCall then throw "the ticket registers a value that is no call's"
  let own := match get? declaration "registered" with | some (.arr es) => es | _ => #[]
  pure (declaration.setObjVal! "registered" (.arr (entries ++ own)))

end Verity.Constructions.Pouw.Prove

module

public import Proofs.Constructions.PearlPlus.Prove
public import Proofs.Constructions.PearlPlus.Graph

/-!
# The window record, in two parts

A window record at version 2 registers every fixed operand's rows and every call's rows and output (`Tie.tieOf`). A call's
entry names the salt and the ticket's roots, so it can't be stated before the challenge. The declaration carries the header
and the operands' entries (`declaration`), the ticket the calls' entries beside the manifests (`commitRecorded`), and
`assemble` joins them into the record the deployed check reads.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Prove

open PouwCommit PouwVerifier.PearlPlus
open Lean (Json)

/-- **The declaration's part**, from the operands and their hiding salts alone: the header and one entry an operand, equal to
the deployed `tieWeights`' for any pass on them. -/
def declaration (w : Workload) (t : Tapes) : Except String Json := do
  let entries ← (← operands w t.operands).trees.mapM fun (b, tree) => do
    let d ← rowsDomain (weightBinding b.id) (-2) b.n HM96 false
    pure (registered s!"pearl-b/{b.id}" [("root", .str (hex tree.root)), ("leaves", .nat b.n), ("words", .nat (kUnit b.k)),
      ("word_bits", .nat 32), ("domain", .str (hex d.frame.id))])
  pure (Json.mkObj [("format", .str Flock.WindowRecord.FORMAT_V2), ("window", Json.mkObj [("version", num W_VERSION)]),
    ("registered", .arr entries.toArray)])

end Verity.Constructions.PearlPlus.Prove

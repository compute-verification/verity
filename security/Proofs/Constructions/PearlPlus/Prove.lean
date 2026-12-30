module

public import PouwPearlPlus.Protocol
public import Proofs.Constructions.PearlPlus.Prove.Ticket

/-!
# Pearl+'s honest prover

`commit` answers the salt with the ticket and `open_` answers the sample with the openings, as the bytes the deployed check
decodes. Both are pure functions. Every rule the deployed verifier has a function for is that function.

* `Prove/Coins.lean`: the epoch's coins from the challenge.
* `Prove/Tree.lean`: hiding salts and committed tables.
* `Prove/Product.lean`: the salted product, the useful output, and the rows that earn no credit.
* `Prove/Ticket.lean`: a pass's manifest and files.
* `Prove/Record.lean`: the window record, part declared and part sent with the ticket.
* `Prove/Runs.lean`, `Prove/Play.lean`, `Prove/Main.lean`: an honest run and a wrong one, the honest one through Core's
  graph, and the program that evaluates them.
* `Prove/Recorded.lean`: the prover agrees with the Python prover's recorded digests of the test tile.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Prove

open PouwCommit PouwVerifier.PearlPlus
open Lean (Json)

/-- The run's passes under the epoch's coins, with each call's product changed by `edit`: the identity for the honest prover. -/
def retained (edit : Computed → Computed) (d : Declared) (w : Workload) (t : Tapes)
    (coins : CoinCommitment × (ByteArray → CoinOpening)) : Except String (List Retained) := do
  let (commitment, opens) := coins
  let bs ← operands w t.operands
  let opening := opens bs.root
  let salt ← saltOf commitment opening.coin bs.root
  let calls ← multiply d w bs salt
  calls.zipIdx.mapM fun (cs, s) => retain d bs commitment opening salt (cs.map edit) (t.passes s)

/-- The ticket: the canonical JSON list of the passes' manifests. -/
def ticket (passes : List Retained) : Except String ByteArray := do
  pure (← Flock.canon (.arr (passes.map (·.manifest)).toArray)).toUTF8

/-- A byte string after its length as eight big-endian bytes. -/
def framed (b : ByteArray) : ByteArray := be8 b.size ++ b

/-- The openings the sample asks for: the deployed `plan` names the tiles, and the evidence names, per pass, the SHA-512 of
every file those tiles open from. The files follow it, each once. -/
def openings (d : Declared) (commitment : CoinCommitment) (passes : List Retained) (sample : ByteArray) :
    Except String ByteArray := do
  let input : Input :=
    { coins := commitment, manifests := passes.map (·.manifest), draws := d.draws, source := some sample,
      testInstance := d.scheme != {} }
  let pl ← match plan input with
    | .ok pl => pure pl
    | .error r => throw r.reason
  let mut names : Array Json := #[]
  let mut blobs : List (String × ByteArray) := []
  for (r, i) in passes.zipIdx do
    let tiles := ((pl.todo.filter (·.1 == i)).map (·.2)).eraseDups
    let paths := (tiles.flatMap fun tid => (filesOf r.manifest pl.passes[i]! tid).filterMap (str? · "path")).eraseDups
    let mut held : List (String × Json) := []
    for path in paths do
      let some data := r.files.lookup path | throw s!"no file {path}"
      let digest := Flock.hexOf (Flock.Sha512.hash data)
      held := held ++ [(path, .str digest)]
      if (blobs.lookup digest).isNone then blobs := blobs ++ [(digest, data)]
    names := names.push (Json.mkObj held)
  let evidence := (← Flock.canon (Json.mkObj [("files", .arr names)])).toUTF8
  pure (blobs.foldl (fun out (_, data) => out ++ framed data) (framed evidence))

/-- **The prover's first answer**: the ticket for the challenge. -/
def commit (d : Declared) (w : Workload) (t : Tapes) (challenge : ByteArray) : Except String ByteArray := do
  ticket (← retained id d w t (← epoch challenge))

/-- **The prover's second answer**: the openings of the tiles the sample names, under the ticket `commit` gives. -/
def open_ (d : Declared) (w : Workload) (t : Tapes) (challenge sample : ByteArray) : Except String ByteArray := do
  let coins ← epoch challenge
  openings d coins.1 (← retained id d w t coins) sample

end Verity.Constructions.PearlPlus.Prove

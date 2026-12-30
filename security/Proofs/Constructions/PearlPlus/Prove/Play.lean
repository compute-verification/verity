module

public import Proofs.Constructions.PearlPlus.Graph
public import Proofs.Constructions.PearlPlus.Prove.Runs

/-!
# The honest prover in the graph

The prover's two functions as the replies of `pearl`, played by Core's `play` with every party answering by its own action.
Both verifier messages are fresh bytes: the salt coin with its hiding salt, then the sample's source. The boundary is the
deployed one with the coins' commitment derived from the first message (`epoch`).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Prove

open Rounds Rounds.Execution
open PouwCommit PouwVerifier.PearlPlus

/-- What the prover holds: the workload and its hiding salts. -/
structure Held where
  workload : Workload
  tapes : Tapes

inductive Ask : Party → Type → Type
  | salt : Ask "verifier" Message
  | sample : Ask "verifier" Message
  | held : Ask "prover" Held

/-- What the check reads in the declaration's message: nothing in an empty one, else the window record's declared part as
canonical JSON. -/
def declared (m : Message) : Option Declaration :=
  if m.isEmpty then some {} else do some { window := some (← (Core.canonicalJson (← bytes? m)).toOption) }

/-- Pearl+, the prover answering by `commit` and `open_`. -/
def graph (d : Declared) (sampleBytes : Nat) : Protocol (Local Ask) (Fin 1) Unit :=
  pearl Boundary.bytes { draws := d.draws } declared "prover" "verifier" .held (.salt, 8 * CHALLENGE_BYTES)
    (.sample, 8 * sampleBytes)
    (fun x salt => do ((commit d x.workload x.tapes (← bytes? salt)).toOption).map bitsOf)
    (fun x salt sample => do ((open_ d x.workload x.tapes (← bytes? salt) (← bytes? sample)).toOption).map bitsOf)

/-- The graph's output on the verifier's two messages, every party answering by its own action. -/
def played (d : Declared) (x : Held) (challenge sample : ByteArray) (declaration : Message := []) : Option Message :=
  let provider : Provider Ask Id := fun q => match q with
    | .salt => some (bitsOf challenge)
    | .sample => some (bitsOf sample)
    | .held => some x
  ((play ⟨"none", fun _ => provider, fun _ => none⟩ (graph d sample.size) fun _ => some declaration).run []).1 ()

end Verity.Constructions.PearlPlus.Prove

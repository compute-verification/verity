import Proofs.Constructions.Pouw.Graph
import Proofs.Constructions.Pouw.Prove.Runs

/-!
# The honest prover in the graph

The prover's two functions as the replies of `pearl`, played by Core's `play` with every party answering by its own action.
Both verifier messages are fresh bytes: the salt coin with its hiding salt, then the sample's source. The boundary is the
deployed one with the coins' commitment derived from the first message (`epoch`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Prove

open Rounds Rounds.Execution
open PouwCommit PouwVerifier.PearlPlus

/-- The deployed boundary, its first message the salt coin and its hiding salt. -/
def boundary : Boundary :=
  { Boundary.bytes with coins := fun m => do pure (.inproc (← (epoch (← bytes? m)).toOption).1) }

/-- What the prover holds: the workload and its hiding salts. -/
structure Held where
  workload : Workload
  tapes : Tapes

inductive Ask : Party → Type → Type
  | salt : Ask "verifier" Message
  | sample : Ask "verifier" Message
  | held : Ask "prover" Held

def bits (b : ByteArray) : Message := List.ofFn (Verity.bitsOfBytes b)

/-- Pearl+, the prover answering by `commit` and `open_`. -/
def graph (d : Declared) (sampleBytes : Nat) : Graph Ask 1 :=
  pearl boundary (fun _ => some { draws := d.draws }) "prover" "verifier" .held (.salt, 8 * CHALLENGE_BYTES)
    (.sample, 8 * sampleBytes)
    (fun x salt => do ((commit d x.workload x.tapes (← bytes? salt)).toOption).map bits)
    (fun x salt sample => do ((open_ d x.workload x.tapes (← bytes? salt) (← bytes? sample)).toOption).map bits)

/-- The graph's output on the verifier's two messages, every party answering by its own action. -/
def played (d : Declared) (x : Held) (challenge sample : ByteArray) : Option Message :=
  let provider : Provider Ask Id := fun q => match q with
    | .salt => some (bits challenge)
    | .sample => some (bits sample)
    | .held => some x
  ((play ⟨"none", fun _ => provider, fun _ => none⟩ (graph d sample.size) fun _ => some []).run []).1 ()

end Verity.Constructions.Pouw.Prove

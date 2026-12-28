import Proofs.Constructions.Pouw.Graph
import Proofs.Constructions.Pouw.Prove.Runs

/-!
# The honest prover in the graph

The prover's two functions as the replies of `pearl Boundary.bytes`, played by Core's `play` with every party answering by
its own action. The verifier's first message is the coins' commitment, so the prover holds the 448 bytes behind it.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Prove

open Rounds Rounds.Execution
open PouwCommit PouwVerifier.PearlPlus

/-- What the prover holds: the workload, its hiding salts, and the bytes behind the coins' commitment. -/
structure Held where
  workload : Workload
  tapes : Tapes
  challenge : ByteArray

inductive Ask : Party → Type → Type
  | salt : Ask "verifier" Message
  | sample : Ask "verifier" Message
  | held : Ask "prover" Held

def bits (b : ByteArray) : Message := List.ofFn (Verity.bitsOfBytes b)

/-- The coins' commitment as `EpochCoins.ofJson` reads it. -/
def saltMessage (challenge : ByteArray) : Option Message := do
  let c ← (coins challenge).toOption
  pure (bits (← (Flock.canon (commitmentJson c.1)).toOption).toUTF8)

/-- The ticket, where the salt is the commitment to the coins the prover holds. -/
def ticketReply (d : Declared) (x : Held) (salt : Message) : Option Message :=
  if some salt = saltMessage x.challenge then
    ((commit d x.workload x.tapes x.challenge).toOption).map bits else none

/-- The openings, where the salt is the commitment to the coins the prover holds. -/
def openingsReply (d : Declared) (x : Held) (salt sample : Message) : Option Message :=
  if some salt = saltMessage x.challenge then do
    ((open_ d x.workload x.tapes x.challenge (← bytes? sample)).toOption).map bits else none

/-- Pearl+ over the deployed boundary, the prover answering by `commit` and `open_`. -/
def graph (d : Declared) (saltBits sampleBits : Nat) : Graph Ask 1 :=
  pearl Boundary.bytes (fun _ => some { draws := d.draws }) "prover" "verifier" .held (.salt, saltBits) (.sample, sampleBits)
    (ticketReply d) (openingsReply d)

/-- The graph's output when every party answers by its own action. -/
def played (d : Declared) (x : Held) (sample : ByteArray) : Option Message :=
  let salt := (saltMessage x.challenge).getD []
  let provider : Provider Ask Id := fun q => match q with
    | .salt => some salt
    | .sample => some (bits sample)
    | .held => some x
  ((play ⟨"none", fun _ => provider, fun _ => none⟩ (graph d salt.length (8 * sample.size)) fun _ => some []).run []).1 ()

end Verity.Constructions.Pouw.Prove

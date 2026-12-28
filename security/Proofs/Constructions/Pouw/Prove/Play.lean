import Proofs.Constructions.Pouw.Graph
import Proofs.Constructions.Pouw.Prove.Runs

/-!
# The honest prover in the graph

The prover's two functions as the replies of `pearl Boundary.bytes`, played by Core's `play` with every party answering by
its own action. The verifier's first message is the coins' commitment, so the prover holds the 448 bytes behind it.

`Boundary.bytes` reads each bit of a message by its place in a list, which is quadratic in the message. `quick` reads
them from an array; `quick_eq` proves it is the same boundary.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Prove

open Rounds Rounds.Execution
open PouwCommit PouwVerifier.PearlPlus

def packed (a : Array Bool) : ByteArray := Verity.bytesOfBits fun i : Fin a.size => a[i]

/-- `bytes?`, in time linear in the message. -/
def quickBytes? (m : Message) : Option ByteArray :=
  if m.length % 8 = 0 then some (packed m.toArray) else none

theorem quickBytes?_eq : bytes? = quickBytes? := by
  funext m
  unfold bytes? quickBytes? packed
  rfl

/-- `Boundary.bytes`, in time linear in each message. -/
def quick : Boundary where
  coins m := do (EpochCoins.ofJson (← (Core.canonicalJson (← quickBytes? m)).toOption)).toOption
  manifests m := do
    match ← (Core.canonicalJson (← quickBytes? m)).toOption with
    | .arr ms => if ms.isEmpty then none else some ms.toList
    | _ => none
  source := quickBytes?
  opener m := do
    match ← frames? (← quickBytes? m) with
    | [] => none
    | e :: blobs =>
      let e ← (Protocol.evidenceOf e).toOption
      some fun manifests pl => Protocol.opener
        { manifests, record := .empty, window := .null, windowDigest := .empty, rounds := none, dropped := [],
          bytes := .empty } e (Core.Blobs.ofArray blobs.toArray) pl

theorem quick_eq : Boundary.bytes = quick := by
  unfold Boundary.bytes quick
  rw [quickBytes?_eq]
  rfl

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
    ((open_ d x.workload x.tapes x.challenge (← quickBytes? sample)).toOption).map bits else none

/-- Pearl+ over the boundary `b`, the prover answering by `commit` and `open_`. -/
def graph (b : Boundary) (d : Declared) (saltBits sampleBits : Nat) : Graph Ask 1 :=
  pearl b (fun _ => some { draws := d.draws }) "prover" "verifier" .held (.salt, saltBits) (.sample, sampleBits)
    (ticketReply d) (openingsReply d)

/-- The graph's output when every party answers by its own action. -/
def played (b : Boundary) (d : Declared) (x : Held) (sample : ByteArray) : Option Message :=
  let salt := (saltMessage x.challenge).getD []
  let provider : Provider Ask Id := fun q => match q with
    | .salt => some salt
    | .sample => some (bits sample)
    | .held => some x
  ((play ⟨"none", fun _ => provider, fun _ => none⟩ (graph b d salt.length (8 * sample.size)) fun _ => some []).run []).1 ()

/-- What `played quick` evaluates to is what the graph over `Boundary.bytes` gives. -/
theorem played_quick (d : Declared) (x : Held) (sample : ByteArray) :
    played Boundary.bytes d x sample = played quick d x sample := by rw [quick_eq]

end Verity.Constructions.Pouw.Prove

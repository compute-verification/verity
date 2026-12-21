import security.Proofs.Examples.Product
import verity.Semantics.Period
import security.Proofs.Examples.Memory
import verity.Constructions.Traffic

namespace Verity.Example
open Party Protocol Salted

/-- One measured link, one tick, thirteen fixed lanes. Each frame here
    carries one of the initial commitment strings in order. -/
def slots : List Traffic.Slot := (List.range 13).map fun lane => ⟨0,0,lane⟩
abbrev Obs (k : Nat) := Memory.Obs (Bits (13*k))

variable {k r : Nat}

def network (k : Nat) : Protocol (Obs k) (Period.Report (Declaration k)) Done :=
  Traffic.protocol slots k (fun _ observed => .pure observed) Declaration.sent

def paths := [[0],[1],[2],[3]]

/-- This construction issues the work salt before fixing the declaration. -/
def start {O : Inputs} (commit : Commit r k) :
    Protocol O (Parties (Option (Bits k)) (Witness r)) (Parties (Option (Declaration k)) (Witness r)) :=
  route reg with
    salt ← Parties.random (O := O) 1;
    sent ← Parties.publish (13*k) := declare commit (salt 0);
    return Parties.mapShared => decode (sent,salt,reg)

variable (commit : Commit r k) (child : ProductProof (Obs k) r k)

def system (n : Nat) (products := paths) :=
  Period.period (start commit) (validProducts products) (audit commit child)
    (Memory.storage n) Memory.bandwidth (network k)

/-- Three independent choices precede any randomness used by the proof.
    The sample i records the two bits in group, member order. -/
def choices {n : Nat} (salt : Bool) (i : Fin 4) (proof : Bits n) : Bits (1 + (2 + n)) :=
  Fin.addCases (m := 1) (fun _ => salt)
    (Fin.addCases (m := 2) (fun j => if j == 0 then i.val ≥ 2 else i.val % 2 == 1) proof)

abbrev Transcript := (system commit child 2).order.Seen verifier

def observe (sends : ∀ p, (system commit child 2).order.Sends (Obs k) p)
    (coins : Bits (Schedule.challengeBits (system commit child 2).order))
    (frames : Bits (13*k)) (time : Memory.Clocks) : Transcript commit child :=
  let s := (system commit child 2).order
  s.visible verifier (s.play sends (Memory.tape frames time s coins))

def senders (reg : Option (Bits k)) (w : Witness r)
    (dev : ∀ p, Memory.Dev p := Memory.inputs) (products := paths) :=
  fun p => (system commit child 2 products).sends p (Parties.inputs reg w p,dev p)

def run (reg : Option (Bits k)) (w : Witness r)
    (coins : Bits (Schedule.challengeBits (system commit child 2).order)) (frames : Bits (13*k)) (time : Memory.Clocks)
    (dev : ∀ p, Memory.Dev p := Memory.inputs) (products := paths) : Bool :=
  let p := system commit child 2 products
  p.run (fun i => (Parties.inputs reg w i,dev i)) (Memory.tape frames time p.order coins)

/-- Construction of the example reference prover, including its response
    to the verifier's salt. Opening randomness is an explicit private input. -/
def prover (left : Opening r) (other : Bits 4) (blinds : Fin 19 → Bits r) :
    Witness r := fun s g =>
  if g == 0 then left else ⟨trace left.value other s g, blinds g⟩


theorem agreement (commit : Commit r k) :
    Parties.agree (start (O := O) commit) := fun _ _ _ => rfl
end Verity.Example

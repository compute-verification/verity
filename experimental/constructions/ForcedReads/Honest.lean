import constructions.ForcedReads.Protocol
import security.Properties.Execution

/-! A prover as a strategy on Core's execution, the honest one, and runs by evaluation. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Rounds Rounds.Execution

/-- A prover: its reply to everything delivered to its turns so far, this turn's arguments last.

    This and `Strategy.play` are, definition for definition, those of
    `evidence/Proofs/Reference/Play.lean`, which no library of the lake package holds. -/
abbrev Strategy := List (List Message) → Option Message

/-- The arguments of party p's reached turns, in order. -/
def delivered (p : Party) (h : Log) : List (List Message) := h.filterMap fun
  | .turn _ q (some xs) _ => if q = p then some xs else none
  | _ => none

/-- One action against the strategy. Every other party follows the graph. -/
def Strategy.record {I : Inputs} (σ : Strategy) (p : Party) (input : Nat → Provider I Id) {n : Nat}
    (op : Action I n) (args : Option (List Message)) : StateM Log (Option Message) := fun h =>
  let i := nextTurn h op.party
  let y := args.bind fun xs => if op.party == p then σ (delivered p h ++ [xs]) else op.respond (input i) xs
  (y,h ++ [.turn i op.party args y])

/-- The run of a graph against the strategy, on Core's interpreter. -/
def Strategy.play {I : Inputs} {X Y : Type} (σ : Strategy) (p : Party) (input : Nat → Provider I Id)
    (g : Dataflow (Action I) WireFn X Y) (x : X → Option Message) :=
  interactFlow g (fun op => op) (σ.record p input) select x

/-- The verifier's coins by its turn's number, and no plan: the prover is the strategy. -/
def coins (ω : Nat → Nat) (i : Nat) : Provider Ask Id := fun
  | .coin _ => some (word (ω i))
  | .plan _ => none

/-- The honest prover as a strategy: it answers from the messages of its latest turn. -/
def honestStrategy (S : Scheme) (events : List Event) (plan : Plan) : Strategy :=
  fun d => d.getLast?.bind fun xs => (honest S plan events (xs.tail.map dec) {}).map enc

/-- The verdict of a strategy's run under the given coins. -/
def verdict (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat) : Option Message :=
  ((σ.play "prover" (coins ω) (graph S events "prover" "verifier") (fun _ => some [])).run []).1 ()

namespace Toy

/-- Toy parameters: two square roots, and a sample of one read. -/
def scheme : Scheme := ⟨sloth 2,hash,commit,fun coin n => if n = 0 then [] else [coin % n]⟩

/-- Two blocks written, one re-keyed, three reads. -/
def events : List Event := [.write 0,.write 1,.read,.rekey 0,.read,.read]

def plan : Plan := ⟨fun k => 1000 + 77 * k,fun k => 5 + k,fun t => t % 2⟩

def coin (i : Nat) : Nat := 7919 * (i + 1) + 13

-- An honest run is accepted.
#guard verdict scheme events (honestStrategy scheme events plan) coin = some [true]

-- A prover that sends a fixed digest at each read is rejected.
#guard verdict scheme events (fun d => (honestStrategy scheme events plan d).map fun m =>
    if d.length = 4 ∨ d.length = 6 ∨ d.length = 8 then word 0 else m) coin = some [false]

-- A run that names a block never written is not accepted: the honest prover has nothing to send and aborts.
#guard verdict scheme events (honestStrategy scheme events {plan with index := fun _ => 9}) coin = none

end Toy
end Verity.ForcedReads

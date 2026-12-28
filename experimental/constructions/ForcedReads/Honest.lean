import constructions.ForcedReads.Protocol
import security.Proofs.Protocols.Strategy

/-! The honest prover as a strategy (`Rounds.Execution.Strategy`) on Core's execution, and runs by evaluation. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
open Rounds Rounds.Execution

/-- The verifier's coins by its turn's number, and no plan: the prover is the strategy. -/
def coins (ω : Nat → Nat) (i : Nat) : Provider Ask Id := fun
  | .coin _ w => some (word w (ω i))
  | .plan _ => none

/-- The honest prover as a strategy: it answers from the messages of its latest turn. -/
def honestStrategy (S : Scheme) (events : List Event) (plan : Plan) : Strategy :=
  fun d => d.getLast?.bind fun xs => (honest S plan events (decs (widths S.widths events) xs.tail) {}).map
    (encAt (widths S.widths events) xs.tail)

/-- The verdict of a strategy's run under the given coins. -/
def verdict (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat) : Option Message :=
  ((σ.play "prover" (coins ω) (graph S events "prover" "verifier") (fun _ => some [])).run []).1 ()

/-- The honest prover over passes, as a strategy. -/
def honestPassesStrategy (S : Scheme) (passes : List (List Event)) (plan : Plan) : Strategy :=
  fun d => d.getLast?.bind fun xs => (honestPasses S plan (closed passes) (decs (passWidths S.widths passes) xs.tail) {}).map
    (encAt (passWidths S.widths passes) xs.tail)

/-- The verdict of a strategy's run of passes under the given coins. -/
def passVerdict (S : Scheme) (passes : List (List Event)) (σ : Strategy) (ω : Nat → Nat) : Option Message :=
  ((σ.play "prover" (coins ω) (passGraph S passes "prover" "verifier") (fun _ => some [])).run []).1 ()

namespace Toy

/-- Toy parameters: two square roots, and a sample of one read. -/
def scheme : Scheme := ⟨sloth 2,hash,commit,fun coin n => if n = 0 then [] else [coin % n],.all 64⟩

/-- Two blocks written, one re-keyed, three reads. -/
def events : List Event := [.write 0,.write 1,.read,.rekey 0,.read,.read]

def plan : Plan := ⟨fun k => 1000 + 77 * k,fun k => 5 + k,fun t => t % 2⟩

def coin (i : Nat) : Nat := 7919 * (i + 1) + 13

-- An honest run is accepted.
#guard verdict scheme events (honestStrategy scheme events plan) coin = some [true]

-- A prover that sends a fixed digest at each read is rejected.
#guard verdict scheme events (fun d => (honestStrategy scheme events plan d).map fun m =>
    if d.length = 4 ∨ d.length = 6 ∨ d.length = 8 then word 64 0 else m) coin = some [false]

-- A run that names a block never written is not accepted: the honest prover has nothing to send and aborts.
#guard verdict scheme events (honestStrategy scheme events {plan with index := fun _ => 9}) coin = none

/-- Two passes: the second writes nothing; it re-keys block 1 and reads the blocks of the first. -/
def twoPasses : List (List Event) := [events,[.rekey 1,.read,.read]]

-- An honest run of two passes is accepted; one pass of the pass graph is the graph's run.
#guard passVerdict scheme twoPasses (honestPassesStrategy scheme twoPasses plan) coin = some [true]
#guard passVerdict scheme [events] (honestPassesStrategy scheme [events] plan) coin = some [true]

-- A prover that sends a fixed digest at each read of the second pass is rejected.
#guard passVerdict scheme twoPasses (fun d => (honestPassesStrategy scheme twoPasses plan d).map fun m =>
    if d.length = 11 ∨ d.length = 13 then word 64 0 else m) coin = some [false]

end Toy
end Constructions.ForcedReads

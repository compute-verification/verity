module

public import constructions.ForcedReads.Protocol
public import constructions.Common.Commit
public import security.Proofs.Protocols.Strategy
meta import constructions.ForcedReads.Protocol
meta import constructions.Common.Commit
meta import security.Proofs.Protocols.Strategy

/-! The honest prover (`Rounds.Execution.Strategy`) on Core's execution, and runs by evaluation. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Rounds Rounds.Execution

/-- The verifier's coins by its turn's number, and no plan: the prover is Core's. -/
def coins (ω : Nat → Nat) (i : Nat) : Provider Ask Id := fun
  | .coin _ w => some (word w (ω i))
  | .plan _ => none

/-- The honest prover: it answers from the messages of its latest turn. -/
def honestPasses (S : Scheme) (passes : List (List Event)) (plan : Witness) : Strategy :=
  answering (widthAt (passWidths S.widths passes)) (honestReply S plan (closed passes) · {})

/-- The verdict of a prover's run of passes under the given coins. -/
def passVerdict (S : Scheme) (passes : List (List Event)) (σ : Strategy) (ω : Nat → Nat) : Option Message :=
  outcome σ "prover" (coins ω) [] (passGraph S passes "prover" "verifier")

namespace Toy

/-- Toy parameters: two square roots, and a sample of one read. -/
def scheme : Scheme := ⟨sloth 2,hash,commit,fun coin n => if n = 0 then [] else [coin % n],.all 64⟩

/-- Two blocks written, one re-keyed, three reads. -/
def events : List Event := [.write 0,.write 1,.read,.rekey 0,.read,.read]

def plan : Witness := ⟨fun k => 1000 + 77 * k,fun k => 5 + k,fun t => t % 2⟩

-- An honest run is accepted.
#guard passVerdict scheme [events] (honestPasses scheme [events] plan) Toy.coin = some [true]

-- A prover that sends a fixed digest at each read is rejected.
#guard passVerdict scheme [events] (fun d => (honestPasses scheme [events] plan d).map fun m =>
    if d.length = 4 ∨ d.length = 6 ∨ d.length = 8 then word 64 0 else m) Toy.coin = some [false]

-- A run that names a block never written is not accepted: the honest prover has nothing to send and aborts.
#guard passVerdict scheme [events] (honestPasses scheme [events] {plan with index := fun _ => 9}) Toy.coin = none

/-- Two passes: the second writes nothing; it re-keys block 1 and reads the blocks of the first. -/
def twoPasses : List (List Event) := [events,[.rekey 1,.read,.read]]

-- An honest run of two passes is accepted.
#guard passVerdict scheme twoPasses (honestPasses scheme twoPasses plan) Toy.coin = some [true]

-- A prover that sends a fixed digest at each read of the second pass is rejected.
#guard passVerdict scheme twoPasses (fun d => (honestPasses scheme twoPasses plan d).map fun m =>
    if d.length = 11 ∨ d.length = 13 then word 64 0 else m) Toy.coin = some [false]

end Toy
end Constructions.ForcedReads

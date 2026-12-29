module

public import constructions.Spot.Instance
public import constructions.Common.Chain
meta import constructions.Spot.Instance
meta import constructions.Common.Chain

/-! The honest prover of the stages as a function from what it has seen to its next message
    (`Rounds.Execution.Strategy`), on Core's execution, and accepted runs by evaluation. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Spot
open Verity Rounds Rounds.Execution Common
variable {I : Inputs} {v : Party} {X : Type}

/-- The honest prover: at its k-th turn it sends the reply of the k-th stage that has one, computed
    from its private input and the messages delivered to that turn, every earlier message in order.
    Its turns after the stages are the base argument's, answered by `base`. -/
def honest (x : X) (ss : List (Stage I v X)) (base : Strategy) : Strategy := fun seen =>
  match (ss.filterMap (·.reply))[seen.length - 1]? with
  | some r => seen.getLast?.bind (r.message x)
  | none => base (seen.drop (ss.filterMap (·.reply)).length)

namespace Toy

/-- The verifier's coins by its turn's number. The prover's private input is its own. -/
def coins (ω : Nat → Bool) (i : Nat) : Provider Ask Id := fun
  | .coin => some [ω i]
  | .work => none

/-- The verdict of a prover's run of the graph of the stages on a declaration. -/
def verdict (ss : List (Stage Ask "V" Unit)) (σ : Strategy) (d : Message) (ω : Nat → Bool) : Option Message :=
  outcome σ "P" (coins ω) d ((spot Ask.work ss select 8 fun _ => base).mapActions Move.action)

/-- The honest prover of the instance: the base argument has no turn of the prover. -/
def prover (ss : List (Stage Ask "V" Unit)) : Strategy := Spot.honest () ss fun _ => none

-- The honest prover is accepted on an honest declaration, whatever the challenges.
#guard verdict [inner, closing] (prover [inner, closing]) Toy.honest (fun _ => true) = some [true]
#guard verdict [inner, closing] (prover [inner, closing]) Toy.honest (fun i => i == 1) = some [true]
#guard verdict [inner, inner, closing] (prover [inner, inner, closing]) Toy.honest (fun _ => false) = some [true]
#guard verdict [inner, inner, closing] (prover [inner, inner, closing]) Toy.honest (fun i => i != 1) = some [true]

-- On the declaration with an incorrect bit it is rejected exactly when the challenges select that bit.
#guard verdict [inner, inner, closing] (prover [inner, inner, closing]) cheating (fun i => i == 1) = some [false]
#guard verdict [inner, inner, closing] (prover [inner, inner, closing]) cheating (fun _ => true) = some [true]

end Toy
end Constructions.Spot

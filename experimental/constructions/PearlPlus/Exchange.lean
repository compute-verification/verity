module

public import security.Proofs.Protocols.Strategy
public import verity.runtime.Endpoint
public import verity.protocols.accounting.compute.PoUW

/-! A declaration and two private verifier inputs. Projection determines the messages. -/
@[expose] public section
set_option autoImplicit false
open Rounds Rounds.Execution

namespace Constructions.PearlPlus
open Verity Verity.Dataflow

-- Only the verifier receives the declaration and the two challenge inputs.
-- The prover may keep private state in σ. It sees each challenge on delivery.
def program (challengeBits sampleBits : Nat) (σ : Strategy) (check : List Message → Bool) :
    Dataflow (Placed Party (LocalFn (Option Message))) (Fin 3) Unit :=
  ticketAndOpening "prover" "verifier" (0 : Fin 3)
    (.atom fun x _ => (x 1).bind (Move.sized challengeBits))
    (.atom fun x _ => (x 0).bind fun c => σ [[c]])
    (.atom fun x _ => (x (.inl 2)).bind (Move.sized sampleBits))
    (.atom fun x _ => do
      let c ← x 0
      let s ← x 1
      σ [[c], [c,s]]) ≫
  place "verifier" (.atom fun x _ => do
    let transcript ← (List.ofFn x).mapM id
    return [check transcript])

variable (a b : Nat) (σ : Strategy) (check : List Message → Bool) (d c s : Message)

def run : List (Party × Option Message) × Option Message :=
  let (sent, result) := (program a b σ check).runPair "prover" "verifier"
    (fun _ => "verifier") (fun _ => "verifier") (fun f => f) (fun _ => false)
    (some ∘ #v[d,c,s].get) Option.isSome
  (sent, result.bind fun z => z.2 ⟨(),rfl⟩)

end Constructions.PearlPlus

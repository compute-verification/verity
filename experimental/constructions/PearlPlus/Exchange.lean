module

public import security.Proofs.Protocols.Strategy
public import verity.runtime.Endpoint
public import constructions.PearlPlus.Protocol

/-! A declaration and two private verifier inputs. Projection determines the messages. -/
@[expose] public section
set_option autoImplicit false
open Rounds Rounds.Execution

namespace Constructions.PearlPlus
open Verity Verity.Dataflow

local notation "Op" => Instruction (Move Ask "prover" "verifier" PoUWReply) WireFn

def verifierInputs (c s : Option Message) : Provider Ask Id := fun
  | .salt _ => c
  | .sample _ => s
  | .work _ => none

def respond (σ : Strategy) (args : List (Option Message)) : Option Message := do
  let cs ← args.mapM id
  σ ((List.range cs.length).map fun i => cs.take (i+1))

/-- The verifier reads its private wires. At each reply the prover has seen
    exactly the successive nonempty prefixes of the challenges it receives. -/
def evaluate (σ : Strategy) : ∀ {A B}, Op A B → (A → Option Message) → B → Option Message
  | _, _, .action (.challenge (request, width)), x, _ => do
    let inputs := List.ofFn x
    let coin ← verifierInputs inputs[1]?.join inputs[2]?.join request
    Move.sized width coin
  | _, _, .action (.reply ..), x, _ => respond σ (List.ofFn x)
  | _, _, .action (.compute f), x, _ =>
    (localResults (m := Id) (fun xs => .pure fun _ : Unit => f xs) x).get ()
  | _, _, .compute f, x, i => (localResults (m := Id) f x).get i

/-- The verifier receives all five outputs. Only a missing remote input
    stops delivery. The check itself can reject a complete transcript. -/
def run (g : Dataflow (Placed Party Op) (Fin 3) (Fin 5))
    (σ : Strategy) (check : List Message → Bool) (d c s : Message) :
    List (Party × Option Message) × Option Message :=
  let (sent, result) := g.runPair "prover" "verifier"
    (fun _ => "verifier") (fun _ => "verifier") (evaluate σ) (fun _ => false)
    (some ∘ #v[d,c,s].get) Option.isSome
  (sent, result.bind fun z => do
    let transcript ← (List.ofFn fun i => z.2 ⟨i,rfl⟩).mapM id
    return [check transcript])

/-- **The honest prover**: the ticket from the first challenge, the openings from both. -/
def honest (S : Scheme) (w : Witness) : Strategy
  | [[c1]] => w.form S c1
  | [_, [c1, c2]] => w.openings S c1 c2
  | _ => none

/-- The verdict of a prover's run on a declaration under the two challenges. -/
def verdict (S : Scheme) (saltBits sampleBits : Nat) (σ : Strategy) (d c1 c2 : Message) : Option Message :=
  (run (program S "prover" "verifier" saltBits sampleBits) σ (test S) d c1 c2).2

/-- The ticket of the run: the prover's first reply in the log. -/
def ticketOf (S : Scheme) (saltBits sampleBits : Nat) (σ : Strategy) (d c1 c2 : Message) : Option Message :=
  (run (program S "prover" "verifier" saltBits sampleBits) σ (test S) d c1 c2).1[1]?.bind Prod.snd

/-- The verifier's two challenges. The honest work is absent: the prover is a `Strategy`. -/
def coins (c1 c2 : Message) (_ : Nat) : Provider Ask Id := verifierInputs (some c1) (some c2)

end Constructions.PearlPlus

import constructions.Spot.Sound
import constructions.Spot.Protocol
import security.Proofs.Protocols.SPOTExecution

/-! What is open, each item as a `Prop`, with the caller that needs it. -/
set_option autoImplicit false
namespace Spot
open Verity Rounds Rounds.Normalize

/-- The verifier's transcript of the stages on the messages that follow the declaration: a challenge
    with its coin request, a reply with none. -/
def transcript {I : Inputs} {v : Party} {X : Type} :
    List (Stage I v X) → List Message → Option (Transcript I v)
  | [], [] => some []
  | ⟨c, none⟩ :: ss, x :: ms => (transcript ss ms).map ((some c, x) :: ·)
  | ⟨c, some _⟩ :: ss, x :: t :: ms => (transcript ss ms).map fun rest => (some c, x) :: (none, t) :: rest
  | _, _ => none

/-- ONE execution, no assumption on the prover. An accepting replay of SPOT over any stages makes
    exactly the calls of the base argument that the messages select, on the rest of the transcript.
    At Core's two stages this is Core's `spot_calls` (through `spot_core`). It joins `sound` to
    `play`: with it, `accepted` is acceptance of the graph's replay and the trials are the tails.
    The proof is Core's, by induction on the stages, once Core's private `invoked` is stated for
    `check` after any number of messages instead of `checkStatements` after four. -/
def StageCalls : Prop :=
  ∀ (I : Inputs) (p v : Party) (X : Type) (n : Nat) (witness : I p X) (ss : List (Stage I v X))
    (select : List Message → Option (List Message))
    (argument : Fin n → Interaction I p v (Fin 1) (Fin 1))
    (d : Message) (ms : List Message) (stage tail : Transcript I v),
    transcript ss ms = some stage →
    (replay (spot witness ss select n argument) (fun _ => d)).run (stage ++ tail) =
      some (fun _ => [true], []) →
    ∃ qs, select (d :: ms) = some qs ∧ Calls argument qs tail

/-- Core's `spot_calls` is `StageCalls` at Core's stages. -/
theorem StageCalls.core (calls : StageCalls) {I : Inputs} {p v : Party} {X A R B : Type} {n : Nat}
    {witness : I p X} {first second : I v Message × Nat} {width : Nat}
    {commit : X → A → List B → Option Message}
    {design : Message → Option ((m : B → Nat) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → Nat → Option Message}
    {argument : Fin n → Interaction I p v (Fin 1) (Fin 1)} {pack : Option Nat}
    {d x t y : Message} {ts : Transcript I v}
    (yes : (replay (Rounds.spot witness first second width commit design decode₁ decode₂
      encode n argument pack) (fun _ => d)).run
        ((some first,x) :: (none,t) :: (some second,y) :: ts) = some (fun _ => [true],[])) :
    ∃ qs, spotRequests design decode₁ decode₂ encode pack d x t y = some qs ∧ Calls argument qs ts :=
  calls I p v X n witness (coreStages first second width commit design decode₁)
    (coreSelect design decode₁ decode₂ encode pack) argument d [x, t, y]
    [(some first,x), (none,t), (some second,y)] ts rfl yes

end Spot

module

public import Proofs.Constructions.FlockTyped.ConversationLaw
public import Proofs.Constructions.FlockTyped.MaskedDrawsBack

/-! Challenge order for masked Flock against an arbitrary prover. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {E : Type} (coin : Codec E) (numberBits : Nat)

/-- The initial commitment precedes every challenge. Once the link points
and first repetition are fixed, the rest of the challenges cannot affect
that prefix. Only the first repetition needs its prescribed lengths. -/
theorem masked_session_order (S : Constraints) (σ : Strategy) (c c' : MaskedSessionCoins E S) :
    let log := fun x : MaskedSessionCoins E S =>
      recordTurns (maskedSessionTurns S numberBits) σ (maskedSessionDraws coin numberBits x)
    let n := 2 + (maskedRepetitionTurns S numberBits).length
    (log c).take 1 = (log c').take 1 ∧
      (c.points = c'.points → c.first = c'.first → c.first.Fit → (log c).take n = (log c').take n) := by
  intro log n
  have order := twicePhase_order coin numberBits .nothing 0 S (maskedRepetitionPhase coin numberBits .nothing 0 S)
    (.maskedReply coin numberBits .nothing 0) σ c.points c'.points c.first c'.first c.second c'.second
  exact ⟨order.1,fun points first fit => order.2 points first ((maskedRepetitionPhase_fits ..).mpr fit)⟩

end Constructions.FlockTyped

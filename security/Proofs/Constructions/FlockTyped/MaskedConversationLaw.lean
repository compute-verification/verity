module

public import Proofs.Constructions.FlockTyped.ConversationLaw
public import Proofs.Constructions.FlockTyped.MaskedDrawsBack

/-! The check and challenge order for masked Flock against an arbitrary prover. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest] [Inhabited Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat)

/-- The masked verifier accepts exactly the complete responses passing masked Flock. -/
theorem maskedVerdictAt_iff (s : DecidedStatement D commit) (σ : Strategy)
    (c : MaskedSessionCoins E (constraints s))
    (codecs : Codecs coin numberBits digest digestBits) (fit : c.Fit) :
    maskedVerdictAt coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω padding
      node leaf tauLeaf saltBits point low s σ c = some [true] ↔
    (maskedRunResponse coin numberBits digest digestBits D commit constraints s σ c).any fun r =>
      maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
        s r c := by
  exact accepted_iff _ _ _ _ σ c _ (masked_draws_back coin numberBits (constraints s) c fit)
    (readMaskedSessionCoins_back coin numberBits codecs.long codecs.back (constraints s) c fit)

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  [Inhabited Digest] [DecidableEq Digest] in
/-- The initial commitment precedes every challenge. Once the link points
and first repetition are fixed, the rest of the challenges cannot affect
that prefix. Only the first repetition needs its prescribed lengths. -/
theorem masked_session_order (S : Constraints) (σ : Strategy) (c c' : MaskedSessionCoins E S) :
    let log := fun x : MaskedSessionCoins E S =>
      chainMessages (maskedSessionTurns S numberBits) σ (maskedSessionDraws coin numberBits x)
    let n := 2 + (maskedRepetitionTurns S numberBits).length
    (log c).take 1 = (log c').take 1 ∧
      (c.points = c'.points → c.first = c'.first → c.first.Fit → (log c).take n = (log c').take n) := by
  intro log n
  have order := twicePhase_order coin numberBits .nothing 0 S (maskedRepetitionPhase coin numberBits .nothing 0 S)
    (.maskedReply coin numberBits .nothing 0) σ c.points c'.points c.first c'.first c.second c'.second
  exact ⟨order.1,fun points first fit => order.2 points first ((maskedRepetitionPhase_fits ..).mpr fit)⟩

end Constructions.FlockTyped

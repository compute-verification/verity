module

public import Proofs.Constructions.FlockTyped.ConversationLaw
public import Proofs.Constructions.FlockTyped.MaskedDrawsBack

/-! Masked Flock's conversation, the laws of its run against any prover, from Flock's (`accepted_iff`,
`twicePhase_order`): the run is accepted exactly where its response reads and `maskedFlock` accepts it
(`maskedVerdictAt_iff`), and the cap and the first repetition are fixed by the coins before them (`masked_session_order`). -/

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
/-- **The masked session's order** (`MaskedSessionOrder`). -/
theorem masked_session_order : MaskedSessionOrder (E := E) coin numberBits := fun S σ c c' fit _ =>
  twicePhase_order coin numberBits .nothing 0 S (maskedRepetitionPhase coin numberBits .nothing 0 S)
    (.maskedReply coin numberBits .nothing 0) σ c.points c'.points
    c.first c'.first c.second c'.second ((maskedRepetitionPhase_fits coin numberBits .nothing 0 S c.first).mpr fit.1)

end Constructions.FlockTyped

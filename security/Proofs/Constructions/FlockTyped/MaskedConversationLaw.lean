import Proofs.Constructions.FlockTyped.ConversationLaw
import Proofs.Constructions.FlockTyped.MaskedDrawsBack

/-! Masked Flock's conversation, the laws of its run against any prover, from Flock's (`accepted_iff`,
`prefix_order`): the run is accepted exactly where its response reads and `maskedFlock` accepts it
(`masked_run_law`), and the cap and the first repetition are fixed by the coins before them (`masked_session_order`). -/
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

/-- **Any prover's run** (`MaskedRunLaw`). -/
theorem masked_run_law : MaskedRunLaw coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω
    padding node leaf tauLeaf saltBits point low := by
  intro s σ c codecs fit
  exact accepted_iff _ _ _ _ σ c _ (masked_draws_back coin numberBits (constraints s) c fit)
    (readMaskedSessionCoins_back coin numberBits codecs.long codecs.back (constraints s) c fit)

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  [Inhabited Digest] [DecidableEq Digest] in
/-- **The masked session's order** (`MaskedSessionOrder`). -/
theorem masked_session_order : MaskedSessionOrder (E := E) coin numberBits := by
  intro S σ c c' fc fc'
  constructor
  · refine order_law _ σ _ _ 0 ?_
    have : drawsIn (maskedSessionTurns S numberBits) 1 = 0 := by simp [maskedSessionTurns_eq, drawsIn, Move.isDraw]
    rw [this]; rfl
  · intro hp hf
    have len : 2 + (maskedRepetitionTurns S numberBits).length =
        ([Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ maskedRepetitionTurns S numberBits).length := by
      simp; omega
    have fits := fun (c : MaskedSessionCoins E S) f => ((maskedSessionPhase_fits coin numberBits .nothing 0 S c).mpr
        f).1.2.2.1
    have n : (([Format.vector (Format.vector (Format.number coin numberBits) (24 + S.blocksLog)) 2 |>.write c.points] ++
        (maskedRepetitionPhase coin numberBits .nothing 0 S).draws c.first)).length = drawCount
          ([Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ maskedRepetitionTurns S numberBits) := by
      rw [List.length_append, drawCount_append, Phase.length_draws _ _ (fits c fc)]
      rfl
    rw [len, maskedSessionTurns_eq]
    refine prefix_order _ _ σ _ _ ?_
    have draws : ∀ c : MaskedSessionCoins E S, maskedSessionDraws coin numberBits c =
        ([Format.vector (Format.vector (Format.number coin numberBits) (24 + S.blocksLog)) 2 |>.write c.points] ++
          (maskedRepetitionPhase coin numberBits .nothing 0 S).draws c.first) ++
          (maskedRepetitionPhase coin numberBits .nothing 0 S).draws c.second := fun c => by
      simp [maskedSessionDraws, maskedSessionPhase, Phase.draws]
    rw [← n, draws, draws, ← hp, ← hf, List.take_left, List.take_left]

end Constructions.FlockTyped

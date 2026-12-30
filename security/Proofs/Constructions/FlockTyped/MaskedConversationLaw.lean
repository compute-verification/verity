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
  exact accepted_iff _ _ _ _ σ c _ (masked_draws_back coin numberBits (constraints s) numberBits c fit)
    (readMaskedSessionCoins_back coin numberBits codecs.long codecs.back (constraints s) c fit)

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  [Inhabited Digest] [DecidableEq Digest] in
/-- **The masked session's order** (`MaskedSessionOrder`). -/
theorem masked_session_order : MaskedSessionOrder (E := E) coin numberBits := by
  intro S σ c c' fc fc'
  constructor
  · refine order_law _ σ _ _ 0 ?_
    have : drawsIn (maskedSessionTurns S numberBits) 1 = 0 := by simp [maskedSessionTurns, drawsIn, Move.isDraw]
    rw [this]; rfl
  · intro hp hf
    have shape : maskedSessionTurns S numberBits =
        ([Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ maskedRepetitionTurns S numberBits) ++
          (maskedRepetitionTurns S numberBits ++ [.send, .send]) := by simp [maskedSessionTurns]
    have len : 2 + (maskedRepetitionTurns S numberBits).length =
        ([Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ maskedRepetitionTurns S numberBits).length := by
      simp; omega
    rw [len, shape]
    refine prefix_order _ _ σ _ _ ?_
    rw [drawCount_append, drawCount_maskedRepetition coin numberBits S numberBits c.first fc.1.1]
    simp only [drawCount, Move.isDraw, List.countP_cons, List.countP_nil, maskedSessionDraws, ← hp, ← hf]
    rw [Nat.add_comm]
    simp [List.take_succ_cons]

end Constructions.FlockTyped

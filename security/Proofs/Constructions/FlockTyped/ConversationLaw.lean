import Proofs.Constructions.FlockTyped.TurnsLaw
import Proofs.Constructions.FlockTyped.DrawsBack

/-! Flock's conversation, the laws of its run against any prover: (a) the run is accepted exactly where its response
reads and `flock` accepts it (`run_law`); (b) is `order_law` (`TurnsLaw.lean`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : CircuitStatement D commit → Constraints)
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

/-- **(a) Any prover's run** (`RunLaw`). -/
theorem run_law : RunLaw coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω node leaf
    saltBits low := by
  intro s σ c codecs fit
  have coins := readSessionCoins_back coin numberBits codecs.long codecs.back (constraints s) c fit
  -- where every message comes, the draws are the coins drawn
  have drawn : ∀ ms, chainMessages (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c) =
      ms.map some → (split (sessionTurns (constraints s) numberBits) ms).2 = sessionDraws coin numberBits c := by
    intro ms sent
    have := (split_draws σ (sessionDraws coin numberBits c) (sessionTurns (constraints s) numberBits) 0 0 [] [] ms rfl
      (by simpa [chainMessages] using sent)).1
    rw [this, draws_back coin numberBits (constraints s) numberBits c fit, List.drop_zero, List.take_length]
  unfold verdictAt response
  rw [verdict_true]
  constructor
  · rintro ⟨ms, sent, ok⟩
    rw [sent, mapM_map_some, Option.bind_some]
    unfold decideSession at ok
    rw [drawn ms sent, coins] at ok
    revert ok
    cases (readSession coin numberBits digest digestBits (constraints s)).all
      (split (sessionTurns (constraints s) numberBits) ms).1 with
    | none => simp
    | some r => simp
  · intro ok
    cases all : (chainMessages (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c)).mapM id with
    | none => simp [all] at ok
    | some ms =>
      have sent := eq_map_some all
      refine ⟨ms, sent, ?_⟩
      rw [all, Option.bind_some] at ok
      unfold decideSession
      rw [drawn ms sent, coins]
      revert ok
      cases (readSession coin numberBits digest digestBits (constraints s)).all
        (split (sessionTurns (constraints s) numberBits) ms).1 with
      | none => simp
      | some r => simp

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
/-- **(b) at Flock** (`SessionOrder`). -/
theorem session_order : SessionOrder (E := E) coin numberBits := by
  intro S σ c c' fc fc'
  constructor
  · refine order_law _ σ _ _ 0 ?_
    have : drawsIn (sessionTurns S numberBits) 1 = 0 := by simp [sessionTurns, drawsIn, Move.isDraw]
    rw [this]; rfl
  · intro hp hf
    have shape : sessionTurns S numberBits =
        ([Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ repetitionTurns S numberBits) ++
          (repetitionTurns S numberBits ++ [.send, .send]) := by simp [sessionTurns]
    have len : 2 + (repetitionTurns S numberBits).length =
        ([Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ repetitionTurns S numberBits).length := by
      simp; omega
    have count : drawsIn (sessionTurns S numberBits) (1 + (repetitionTurns S numberBits).length + 1) =
        1 + (repetitionDraws coin numberBits c.first).length := by
      rw [show 1 + (repetitionTurns S numberBits).length + 1 = 2 + (repetitionTurns S numberBits).length by omega,
        len, shape, drawsIn_prefix, drawCount_append,
        drawCount_repetition coin numberBits S numberBits c.first fc.1]
      simp [drawCount, Move.isDraw]
    rw [show 2 + (repetitionTurns S numberBits).length = 1 + (repetitionTurns S numberBits).length + 1 by omega]
    refine order_law _ σ _ _ _ ?_
    rw [count]
    simp only [sessionDraws, ← hp, ← hf, List.cons_append]
    rw [Nat.add_comm]
    simp [List.take_succ_cons]

end Constructions.FlockTyped

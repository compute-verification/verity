import Proofs.Flock.Argument.Prover.Ligerito
import Proofs.Flock.Claims.Complete.Zk.Inner
import evidence.Constructions.Flock.Prover.InnerGraph

/-!
# The inner proof is the deployed prover model's

`padsCommitted` and `innerOf` (`evidence/Constructions/Flock/Prover/Inner.lean`) are the deployed model's commitment to
the pads and its inner prover (`FlockComplete.innerCommitP`, `innerP`) through SHA-512. Both refuse the same coins.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript
open Verity.Flock.Argument.Prover

variable {C : Type} (ch : Channel C)

theorem tauCommitment_eq (tau : F128) (salt : ByteArray) :
    (StateT.lift (Zk.tauCommitmentWith (Hashes.ofSha512 Sha512.hash) tau salt) : PM C ByteArray) =
      pure (Zk.tauCommitment tau salt) := rfl

/-- A test ahead of the model's text is a step that may refuse. -/
theorem refuse_or {α β : Type} {c : Prop} [Decidable c] {e : String} {a : α} {K : α → PM C β} {y : PM C β} (h : y = K a) :
    (if c then throw e >>= fun (_ : PUnit) => y else y) = liftM (if c then throw e else pure a : V α) >>= K := by
  subst h
  split <;> rfl

/-- **The inner proof is the model's.** -/
theorem innerP_inner (lay : Zk.PadLayout) (p : PadsZk) (ic : InnerCommit) (finalC : F128) (cons : Array (String × Zk.Lin)) :
    FlockComplete.innerP (asksOf ch) (Hashes.ofSha512 Sha512.hash) lay p ic finalC cons =
      innerOf ch lay p ic finalC cons := by
  unfold FlockComplete.innerP
  simp only [innerOf, epsilon, batching, betaAfter, columnCoins, sampleP_eq, sampleVecP_eq, tauCommitment_eq, bind_assoc, pure_bind]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun eps => bind_congr fun _ => bind_congr fun gammas => ?_
  refine refuse_or ?_
  refine bind_congr fun _ => bind_congr fun beta => ?_
  exact refuse_or rfl

theorem columns_pow (p : PadsZk) : columns p = 2 ^ Nat.log2 (columns p) := by
  obtain ⟨k, hk⟩ := Nat.isPowerOfTwo_nextPowerOfTwo (p.h ++ p.padH).size
  have e : columns p = 2 ^ (k + Zk.INNER_LOG_INV_RATE) := by rw [columns, hk, Nat.pow_add]
  rw [e, Nat.log2_two_pow]

/-- **The pads' commitment is the model's**, through SHA-512. -/
theorem innerCommitP_eq {M : Type → Type} [Monad M] [LawfulMonad M] [MonadExceptOf String M] [MonadLiftT V M] (p : PadsZk)
    (salt : Nat → ByteArray) :
    FlockComplete.innerCommitP (Hashes.ofSha512 Sha512.hash : Hashes M) p salt = pure (padsCommitted p salt) := by
  unfold FlockComplete.innerCommitP
  simp only [Hm96.Default512.leafWith, Hashes.ofSha512, MerkleOps.hm96With, pure_bind]
  simp only [Array.mapM_pure, pure_bind]
  have hp := columns_pow p
  unfold columns at hp
  rw [Verity.Local.forIn_steps (m := M) _ _
      (fun _ (s : Array (Array ByteArray) × Array ByteArray) => pure (ForInStep.yield
        (s.1.push ((Array.range (s.2.size / 2)).map fun i => Sha512.hash (s.2[2 * i]! ++ s.2[2 * i + 1]!)),
        (Array.range (s.2.size / 2)).map fun i => Sha512.hash (s.2[2 * i]! ++ s.2[2 * i + 1]!))))
      (fun _ (s : Array (Array ByteArray) × Array ByteArray) =>
        pure (s.1.push ((Array.range (s.2.size / 2)).map fun i => Sha512.hash (s.2[2 * i]! ++ s.2[2 * i + 1]!)),
        (Array.range (s.2.size / 2)).map fun i => Sha512.hash (s.2[2 * i]! ++ s.2[2 * i + 1]!)))
      (fun _ _ => (map_pure _ _).symm),
    Verity.Local.steps_pure]
  erw [layers_model .hm96Sha512 _ _ (by simp only [Array.size_map, Array.size_range]; exact hp) _ (Nat.le_refl _)]
  simp only [pure_bind]
  rfl

end FlockArgument.Prover

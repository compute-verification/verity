import Proofs.Flock.Argument.Prover.Ligerito
import Proofs.Flock.Claims.Complete.Zk.Ligerito
import evidence.Constructions.Flock.Prover.OpenMasked

/-!
# The masked opening is the deployed prover model's

`maskedOpening` (`evidence/Constructions/Flock/Prover/OpenMasked.lean`), the shared opening from masked level 0's start,
is the deployed model's masked Ligerito prover (`FlockComplete.ligeritoPZk`), with level 0's hiding messages and the lane
phase's record. Both refuse dependent coins of the pair.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript
open FlockComplete (LP LigState)
open Verity.Flock.Argument.Prover hiding tableOf
open Verity.Flock.Argument.Verifier (lvl remaining positions_size)
open Verity.Local (steps steps_map)

variable {C : Type} (ch : Channel C) (nonce : Nat → Nat → UInt64) (ms : MerkleScheme) (sch : Schedule) (mk : Masking)

theorem maskMsg_eq (j : Nat) (m : F256 × F256) : FlockComplete.maskMsg mk.lay mk.h j m = maskMsg mk j m := rfl
theorem dotK_eq : FlockComplete.dotK = dotK := rfl

/-- **Masked level 0's codeword** is the model's. -/
theorem maskedCodeword_eq (lv : Level) (g : Array F128) :
    maskedCodeword mk lv g = FlockComplete.encodeRowsZk lv mk.tPad g mk.extra mk.lanePad := rfl

/-- **Masked level 0's commitment** is the model's. -/
theorem commitPZk_eq {hs : Hashes (StateT C V)} (hashed : Hashed hs ms) (lv : Level) (g : Array F128)
    (salt : Nat → ByteArray) : FlockComplete.commitPZk hs ms lv mk.tPad g mk.extra mk.lanePad salt =
      pure (committed ms lv.cap lv.d (maskedCodeword mk lv g)
        ((Array.range (2 ^ lv.d)).map fun q => FlockComplete.fitBytes ms.saltBytes (salt q))).model :=
  commitRowsP_eq ms hs lv (maskedCodeword mk lv g) salt hashed.leaf hashed.node

theorem within_blinded (word : Array F256) (f : Front) :
    within (modify fun st : LigState => { st with tab := word, w := lifted st.w } : LP (StateT C V) PUnit) f =
      pure (⟨⟩, ⟨word, lifted f.weight⟩) := rfl

/-- A refusal ends both. -/
theorem within_refuse {α β : Type} (e : String) (k : α → LP (StateT C V) β) (f : Front) :
    within (throw e >>= k) f = throw e := rfl
theorem refuse_bind {α β : Type} (e : String) (k : α → OM C β) : (liftM (throw e : V α) : OM C α) >>= k = throw e := rfl

/-- **The masked opening is the deployed prover model's**: from any transcript, the modelled masked Ligerito prover over
the channel's answers runs `maskedOpening` with nothing sent. -/
theorem ligeritoPZk_opening {hs : Hashes (StateT C V)} (hashed : Hashed hs ms) (levels : 2 ≤ sch.levels.size) (T : F128)
    (cm : Committed) (g basis : Array F128) (salt : Nat → Nat → ByteArray) :
    FlockComplete.ligeritoPZk (asksOf ch) hs ms sch T cm.model g basis mk.lay mk.h mk.rep mk.tPad mk.extra mk.lanePad salt
        nonce = bare (maskedOpening mk ch sch ms (fitted ms sch salt) T cm g basis) := by
  unfold FlockComplete.ligeritoPZk
  simp only [maskedOpening, maskedStart, begin_, Masking.cover, bind_assoc, pure_bind, ← flat_eq, bare_put, run_bare]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => congrArg bare ?_
  translate [maskMsg_eq, dotK_eq, oodIntroP_sampled, queryP_asked, commitP_commitTo ms hashed sch salt 1 (by omega)]
  refine bind_congr fun z => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun b => ?_
  refine bind_congr fun _ => ?_
  rw [range_forIn]
  refine loop_bind (fun _ (s : Started) => (s.coins, s.rho, s.msgs)) (·.front)
    (fun j => maskedLane mk ch (2 ^ (lvl sch 0).lanes) (j + 1 == sch.k0) j) (s := { front := _ }) rfl rfl (fun j s _ => ?_) ?_
  · cases j + 1 == sch.k0
    · translate [maskedLane, foldWord, foldWeight, Bool.false_eq_true, ↓reduceIte]
    · translate [maskedLane, blind, ↓reduceIte, sendSums, sendHiding]
      refine bind_congr fun c => bind_congr fun _ => bind_congr fun _ => bind_congr fun r₀ => bind_congr fun r₁ => ?_
      by_cases dependent : (!Zk.rhoIndependent (coinOf r₀, coinOf r₁)) = true
      · rw [show pairCoins r₀ r₁ = throw _ from ite_eq_left dependent, ite_eq_left dependent, within_refuse, refuse_bind]
      · rw [show pairCoins r₀ r₁ = pure _ from ite_eq_right dependent, ite_eq_right dependent, liftM_pure]
        translate [within_blinded, hidingMsgs, pairSums, blinded, pairLane, padding, lvl, Nat.add_zero]
  translate [List.forIn_nil]
  refine bind_congr fun s => ?_
  opening_rest

end FlockArgument.Prover

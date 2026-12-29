import Proofs.Constructions.FlockTyped.Game
import Proofs.Flock.Soundness.RepSound

/-! Soundness of `zerocheck`: against any prover, a false claim that goes in comes out true only with the phase's
error. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.InGame
open FlockSoundness FlockSoundness.Game FlockSoundness.Model FlockSoundness.Accounting

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]

theorem zerocheck_sound (A : Arith F K) (hA : A.Correct) (S : Statement) (sch : Schedule)
    (hsch : fast100 S.m = some sch) (hm : 13 ≤ S.m) (mPts : ℕ) (C : Oracle F) (extra : List (Model.Claim F S.m))
    (hdoom : RepDoomed A S sch C extra) :
    value (fun o => ¬ DZc A S sch C extra o) (do
      let _ ← draw (Fin 6 → F)
      let coins ← draw (Fin (S.m - 13) → F)
      let rows ← recv ((Fin 64 → F) × (Fin 64 → F))
      let z ← draw F
      let m ← exchange F (S.m - 6)
      let v ← recv (F × F)
      pure (zerochecked A S.m coins rows z m v)) ≤
      ENNReal.ofReal (εZc sch (S.shape mPts)) :=
  zerocheck_eq A S.m ▸ zerocheck_phase A hA S sch hsch hm mPts C extra hdoom

end Constructions.FlockTyped.InGame

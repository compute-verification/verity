module

public import Proofs.Core.Game.StatClose
public import Proofs.Flock.Claims.ZK.Prefix

@[expose] public section
set_option autoImplicit false
namespace Claims.ZKMal.Proto
open Verity
open FlockSoundness.ZK (Responder prCoin_ne_top)
open scoped ENNReal

/-- Convert a bound on adaptive interactions to the prefix hypothesis of
the rewinding theorem. The nonce and verifier state are fixed throughout. -/
theorem prefixHides_of_statClose {W : Type} (G : Proto W) (H : Msg → Msg) (R : Rel W)
    (ε : Msg → ℝ≥0∞) (finite : ∀ x, ε x ≠ ⊤)
    (h : ∀ x w, R x w → ∀ (ν : G.Nonce) (V : Responder Msg Out (G.K x + 1)),
      let view := fun P => (PMF.uniformOfFintype G.Rand).map (FlockSoundness.ZK.run P V)
      StatClose (ε x) (view (G.preStrat H x ν (G.msg x w ν))) (view (G.preStrat H x ν (G.dmsg x ν)))) :
    G.PrefixHides H R (fun x => (ε x).toReal) := by
  apply G.prefixHides_of_runs
  intro x w hw ν V E
  have bound := h x w hw ν V {m | E m}
  simp only [toOuterMeasure_uniform_map, Set.mem_ofPred_eq] at bound
  have a := FlockSoundness.ZK.GK.toReal_le_add (prCoin_ne_top _) (finite x) bound.1
  have b := FlockSoundness.ZK.GK.toReal_le_add (prCoin_ne_top _) (finite x) bound.2
  rw [Pr_eq_prCoin, Pr_eq_prCoin, abs_le]
  constructor <;> linarith

end Claims.ZKMal.Proto

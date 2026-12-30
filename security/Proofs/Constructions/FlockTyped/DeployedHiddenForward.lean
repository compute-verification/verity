import Proofs.Constructions.FlockTyped.DeployedHiddenLanes
import Proofs.Constructions.FlockTyped.DeployedHiddenLevel

/-! The forward direction of masked Flock's opening: when the deployed `Flock.Zk.ligerito` accepts, its level 0 is the
typed masked level 0 from the hand-over's start (`hidden_tracks`), and the levels above and the final check are the
plain opening's (`hidden_run_forward`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Transcript Poly MerkleScheme)
open FlockSoundness.Refine

/-- **Level 0's claim tracks the deployed one**: from the blinded claim with the pair's and the padding's sum `more`
batched at the queries' coin, the typed level 0's two samples and queries' batch is the deployed claim, which starts
from the blinded word's claim alone and adds `more` to the queries' sum. -/
theorem hidden_tracks (blinded more e : Wide F128) (after m₁ m₂ mq : Said F128) (y₁ y₂ β₁ β₂ βq : F128) :
    Tracks (join (join (join (blinded + more * βq, after) ⟨y₁, Sent.zero F128⟩ m₁ β₁) ⟨y₂, Sent.zero F128⟩ m₂ β₂)
        (Wide.lift (A := F128) e) mq βq)
      (wide blinded + (F256.ofF y₁).smul β₁ + (F256.ofF y₂).smul β₂ + (wide e + wide more).smul βq)
      ((((Poly.ofMsg (said after) (wide blinded)).addScaled (Poly.ofMsg (said m₁) (F256.ofF y₁)) β₁).addScaled
        (Poly.ofMsg (said m₂) (F256.ofF y₂)) β₂).addScaled (Poly.ofMsg (said mq) (wide e + wide more)) βq) := by
  have t := join_tracks (join_tracks (join_tracks (s := (blinded, after)) ⟨rfl, rfl⟩ ⟨y₁, Sent.zero F128⟩ m₁ β₁)
    ⟨y₂, Sent.zero F128⟩ m₂ β₂) (Wide.lift (A := F128) e + more) mq βq
  rw [wide_add, wide_lift] at t
  have e₁ : join (join (join (blinded + more * βq, after) ⟨y₁, Sent.zero F128⟩ m₁ β₁) ⟨y₂, Sent.zero F128⟩ m₂ β₂)
      (Wide.lift (A := F128) e) mq βq = join (join (join (blinded, after) ⟨y₁, Sent.zero F128⟩ m₁ β₁)
        ⟨y₂, Sent.zero F128⟩ m₂ β₂) (Wide.lift (A := F128) e + more) mq βq := by
    simp only [join, Prod.mk.injEq, and_true]
    ext <;> simp only [Constructions.FlockTyped.wide_add, Constructions.FlockTyped.wide_smul] <;> ring
  rw [e₁]
  exact t

end Constructions.FlockTyped.Deployed

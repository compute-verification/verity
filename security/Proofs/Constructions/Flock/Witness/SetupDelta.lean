module

public import Proofs.Constructions.Flock.Witness.FilesFacts
public import Proofs.Constructions.Flock.Witness.BlockTrace
public import Proofs.Flock.Soundness.Discharge.Hidden.Delta

/-!
# Δ of the committed-output circuit is the copies `copiesH`

Both halves are evaluated by the kernel, at the opaque data `argsO`.
-/

@[expose] public section

set_option autoImplicit false
set_option maxHeartbeats 0 -- the closed checks below are left to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock _root_.Flock.ZkServer RecDeploy.VStarNets FlockVBridge.Names
open FlockDeploy.Concrete hiding lines bytesOf metaText metaChars wC rC insC
open Lean (Json)

/-- Δ_A and Δ_B of a hidden-output circuit, named so that no walk evaluates them. -/
def dA (c : Circuit) (pin : Nat) : Array (Nat × Nat) := (HmOut.delta c pin).1
def dB (c : Circuit) (pin : Nat) : Array (Nat × Nat) := (HmOut.delta c pin).2

theorem delta_in (c : Circuit) (pin : Nat) : HmIn.delta c {} pin = (dA c pin, dB c pin) := rfl

theorem pinned_circ : HmRow.pinnedCount (cirO).metaJ = 0 := by kernel_rfl'

theorem rowDelta_circ :
    HmRow.deltaL cirO PINH =
      ((Rows.deltaOf rowCopiesH).reverse, (Rows.deltaOf rowCopiesH).reverse) := by kernel_rfl'

theorem outDelta_circ :
    FlockSoundness.Discharge.Hidden.outPairs cirO = Rows.deltaOf outCopiesH := by kernel_rfl'

/-- **Δ is the copies `copiesH`**, in A and in B. -/
theorem delta_circ : (dA cirO PINH).toList = Rows.deltaOf copiesH ∧
    (dB cirO PINH).toList = Rows.deltaOf copiesH := by
  have h := deltaL_eq cirO PINH
  rw [rowDelta_circ] at h
  have h1 := congrArg Prod.fst h
  have h2 := congrArg Prod.snd h
  simp only [Φ, φ, List.reverse_inj] at h1 h2
  have hd := FlockSoundness.Discharge.Hidden.hidden_delta_unpinned pinned_circ PINH
  unfold dA dB copiesH
  rw [hd, Rows.deltaOf_append, ← outDelta_circ]
  exact ⟨by rw [Array.toList_append, h1], by rw [Array.toList_append, h2]⟩

end FlockArgument.Witness.Copy16

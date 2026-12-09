module

public import Proofs.Properties.Remote.PolicyList

/-!
# Remote's spec is sound for the policy's run: the proofs

The list of remote's entries is sound for `RunHeld` of the policy's run at the parameters the policy's entry takes from
the statement (`listHolds`), and what the verifier holds of a run it holds of every run of which it holds more
(`runHeld_prefix`), so remote's spec is sound for `RemoteHeld` (`Properties.Remote.remoteSound`, `remoteHolds`).
-/

@[expose] public section

namespace Properties.Remote.Policy

open Core Core.Spec
open Lean (Json)

theorem runHeld_prefix {pp : ByteArray} {X Y : Log} (h : ∃ C, X.of .verifier ++ C = Y.of .verifier)
    (hX : RunHeld pp { log := X }) : RunHeld pp { log := Y } := by
  obtain ⟨C, hC⟩ := h
  obtain ⟨c, e, h0, h1, rest⟩ := hX
  refine ⟨c, e, ?_, ?_, rest⟩
  · rw [← hC, message_append_of C (by simp [h0])]; exact h0
  · rw [← hC, message_append_of C (by simp [h1])]; exact h1

theorem remoteHolds : RemoteHolds := fun pp x device fuel =>
  remoteSound 0 (fun pp x R => ∃ q, policy.paramsIn pp.1 (x.stated policy.hosted.spec.id) = .ok q ∧ RunHeld q R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, runHeld_prefix h hR⟩) (fun pp _ device fuel => listHolds pp _ device fuel)
    pp x device fuel

end Properties.Remote.Policy

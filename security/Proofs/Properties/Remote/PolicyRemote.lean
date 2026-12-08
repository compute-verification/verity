module

public import Proofs.Properties.Remote.PolicyList
public import Proofs.Properties.Spec.StatedList

/-!
# Remote's spec is sound for the policy's run: the proofs

Remote's spec is its list of entries on the statement its first round says, stated (`listOn`, `readOf`), between the
prover and the verifier. The list is sound for `RunHeld` of the policy's run at the parameters the policy's entry takes
from the statement (`listHolds`), so the stated spec is sound for it of the policy's run inside the list's run up to its
bit, on the statement the verifier read (`Core.Spec.statedListSound`); what the verifier holds of that prefix it holds
of the whole run (`Properties.Remote.held_inside`, `runHeld_prefix`), which is `RemoteHeld` (`remoteHolds`).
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

/-- What the verifier holds of the policy's run up to its bit, inside the list's run up to its bit, it holds of the
policy's run inside the list's run. -/
theorem runHeld_inside {pp : ByteArray} (L : Log)
    (h : RunHeld pp (resultOf ((resultOf L).log.inside 0))) : RunHeld pp { log := L.inside 0 } :=
  runHeld_prefix (held_inside L 0) h

theorem remoteHolds : RemoteHolds := by
  intro pp x device fuel
  have h := statedListSound specs _ (fun x => Composition.statements x Remote.V1.entries) "verity/remote/v1"
    (fun _ => Composition.STATEMENT) readOf pp 0
    (fun x R => ∃ q, policy.paramsIn pp.1 (x.stated policy.hosted.spec.id) = .ok q ∧ RunHeld q R) 0 rfl
    remote_parties (by decide) (fun x device fuel => listHolds pp _ device fuel) device fuel
  exact soundForMono remote pp x device fuel _ _ 0 0
    (fun run ⟨e, he, x, hx, q, hq, hR⟩ => ⟨e, he, x, hx, q, hq, runHeld_inside (run.log.inside 1) hR⟩) le_rfl h

end Properties.Remote.Policy

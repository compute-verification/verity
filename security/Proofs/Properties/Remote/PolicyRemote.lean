module

public import Proofs.Properties.Remote.PolicyList
public import Proofs.Properties.Spec.StatedList

/-!
# Remote's spec is sound for the policy's run: the proofs

Remote's spec is its list of entries on the statement its first round says, stated (`listOn`, `readOf`), between the
prover and the verifier. The list is sound for `RunHeld` of the policy's run at the parameters the policy's entry takes
from the statement (`listHolds`), so the stated spec is sound for it of the policy's run inside the list's run up to its
bit, on the statement the verifier read (`Core.Spec.statedListSound`); what the verifier holds of that prefix it holds
of the whole run (`runHeld_prefix`), which is `RemoteHeld` (`remoteHolds`).
-/

@[expose] public section

namespace Properties.Remote.Policy

open Core Core.Spec
open Lean (Json)

/-- The list of remote's entries on the statement its text gives. -/
abbrev listOn : Hosted :=
  (Hosted.list (Remote.V1.entries.map Composition.Entry.listed)).on
    (Hosted.list (Remote.V1.entries.map Composition.Entry.listed)).spec.id Composition.Statement.ofJson
    fun x => Composition.statements x Remote.V1.entries

/-- How remote's spec reads the statement the prover says. -/
abbrev readOf (bytes : ByteArray) : Flock.V listOn.spec.Statement := do
  listOn.statement (← Flock.JsonParse.parse ((String.fromUTF8? bytes).getD ""))

theorem remote_parties : (listOn.spec.parties ++ [Party.prover, Party.verifier]).eraseDups.length ≤ 2 := by decide

theorem toBit_prefix (L : Log) : ∃ C, toBit L ++ C = L := by
  unfold toBit
  split
  · rename_i j _
    refine ⟨L.extract (L.size - j) L.size, ?_⟩
    rw [Array.extract_append_extract, Nat.zero_min, Nat.max_eq_right (Nat.sub_le _ _)]
    simp
  · exact ⟨L, by simp⟩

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
    (h : RunHeld pp (resultOf ((resultOf L).log.inside 0))) : RunHeld pp { log := L.inside 0 } := by
  refine runHeld_prefix ?_ h
  obtain ⟨C₁, h₁⟩ := toBit_prefix (shared L)
  obtain ⟨C₂, h₂⟩ := toBit_prefix (shared ((resultOf L).log.inside 0))
  refine ⟨C₂.of .verifier ++ (C₁.inside 0).of .verifier, ?_⟩
  have hL : (((resultOf L).log.inside 0).of .verifier) ++ (C₁.inside 0).of .verifier = (L.inside 0).of .verifier := by
    rw [← of_append, ← inside_append, show (resultOf L).log = toBit (shared L) from rfl, h₁, ← ListSim.of_inside,
      of_shared, ListSim.of_inside]
  rw [← hL, ← Array.append_assoc, ← of_append]
  change (toBit (shared ((resultOf L).log.inside 0)) ++ C₂).of _ ++ _ = _
  rw [h₂, of_shared]

theorem remoteHolds : RemoteHolds := by
  intro pp x device fuel
  have h := statedListSound specs _ (fun x => Composition.statements x Remote.V1.entries) "verity/remote/v1"
    (fun _ => Composition.STATEMENT) readOf pp 0
    (fun x R => ∃ q, policy.paramsIn pp.1 (x.stated policy.hosted.spec.id) = .ok q ∧ RunHeld q R) 0 rfl
    remote_parties (by decide) (fun x device fuel => listHolds pp _ device fuel) device fuel
  exact soundForMono remote pp x device fuel _ _ 0 0
    (fun run ⟨e, he, x, hx, q, hq, hR⟩ => ⟨e, he, x, hx, q, hq, runHeld_inside (run.log.inside 1) hR⟩) le_rfl h

end Properties.Remote.Policy

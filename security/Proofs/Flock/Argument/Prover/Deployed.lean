import Proofs.Flock.Argument.Prover.Session
import Proofs.Flock.Argument.Complete.Built
import Proofs.Flock.Argument.Masked.Setup

/-!
# The deployed profile meets the headlines' premises

`inputs_circuit`: what `Plain.inputs` accepts has the plain tags and one table.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript FlockSoundness
open Verity.Flock.Argument (Setting)
open Verity.Flock.Argument.Prover

variable {C : Type} (ch : Channel C) (trs : Array Trace) {p : Verity.Flock.Plain.Profile} {sample : Lean.Json}
  {spec : SessionSpec} {t : Stmt}

/-- **The deployed profile's files satisfy what the headlines ask of a profile.** -/
theorem inputs_circuit {circuit publicFile partition program : ByteArray} {i : Witness.Inputs}
    (h : Verity.Flock.Plain.inputs circuit publicFile partition program = .ok i) : PlainTags i.tags ∧ i.count ≤ 1 := by
  unfold Verity.Flock.Plain.inputs at h
  rw [show Tags.byName? "verity/flock-circuit" = some Tags.circuit from rfl] at h
  dsimp only at h
  have done : ∀ {x : V Lean.Json}, (x >>= fun j => (pure ⟨Tags.circuit, circuit, publicFile, 1, [], some j, some program⟩ :
      V Witness.Inputs)) = .ok i → PlainTags i.tags ∧ i.count ≤ 1 := fun h => by
    obtain ⟨j, -, h⟩ := except_bind_ok h
    cases h
    exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl⟩, le_rfl⟩
  split at h
  · cases h
  · split at h
    · exact done h
    · cases h

end FlockArgument.Prover

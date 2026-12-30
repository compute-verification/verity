module

public import Proofs.Constructions.Flock.Witness.Reduce
public import Proofs.Constructions.Flock.Masked.PlayComplete

/-!
# One setup accept and one witness meet completeness's hypotheses

`masked_complete_at` applies `complete_of_masked_fitted_play` at the statement `Masked.setup` returned and a witness of it.
`Witness/Hypotheses.lean` says the same of soundness and SHVZK.
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Witness

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockArgument.Masked FlockDeploy
open FlockSoundness FlockSoundness.Discharge
open Rounds (Message)
open scoped ENNReal

variable {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : _root_.Flock.SessionSpec} {t : _root_.Flock.Stmt}

/-- **Masked completeness at one setup accept and one witness of its statement.** `hV` asks `ServedZk` of the one
setting `Masked.fitted` builds at this profile and sample, whose sample is this `sample`. -/
theorem masked_complete_at (hT : FlockTags p.files.tags) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Masked.setup p sample = .ok (spec, t))
    (hf : Verity.Flock.Masked.frameBytes p spec t < 2 ^ 32)
    (hV : ∀ s, Verity.Flock.Masked.fitted p sample = .ok s → ServedZk s) {w : Claims.Flock.Wit} (hw : Traced t w) :
    ∃ s, Verity.Flock.Masked.fitted p sample = .ok s ∧ s.spec = spec ∧
      ∀ first : Message, first.length = 8 * 320 - 1 → ∀ ρ : ByteArray × FlockComplete.TapeZk,
        1 - δZk t ≤ Claims.Pr (fun ω : Live s =>
          (playAtWith Verity.Flock.Masked.ops s first
            (Rounds.Execution.Strategy.last (honestArgsZk sha512 s t w ρ)) ω).1 () = some [true]) := by
  obtain ⟨s, hs, rfl, rfl, rfl⟩ := masked_fitted_of_setup hT hc h hf
  have hC := at_statement h (complete_of_masked_fitted_play hs hT hc (hV s hs))
  exact ⟨s, hs, rfl, fun first hfirst ρ => hC first hfirst w hw ρ⟩

end FlockArgument.Witness

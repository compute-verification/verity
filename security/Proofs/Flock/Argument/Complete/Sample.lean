import Proofs.Flock.Argument.Complete.Built

/-!
# The honest record's sample is the setting's

`sample_reads`: the record's canonical text parses to a value alike the one written, whose `unit_draw` is the
setting's sample, and alike values have one canonical text (`Plain.sameSample_iff`).
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument
open FlockComplete (Tape)
open FlockComplete.JsonRT (Same canon_ok canon_same parse_canon getObjVal?_mkObj)
open Lean (Json)
open _root_.Flock (canon)
open Rounds (Message)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- **A record's sample compares equal to the setting's**, for any record Core's verifier writes. -/
theorem record_sample {tg : _root_.Flock.Tags} (B : Stated tg s t) {m files : Array ByteArray} {text : String}
    (h : record s m files = .ok text) :
    Plain.sameSample (_root_.Flock.Witness.recordDraw text) (some (_root_.Flock.norm s.sample)) = true := by
  obtain ⟨hU, hsample⟩ := B.sample_ok
  have hne : _root_.Flock.norm s.sample ≠ .null := by
    unfold FlockComplete.JsonRT.SampleOk at hsample
    rw [hU] at hsample
    exact hsample.1
  rw [record_eq] at h
  generalize canon _ = c at h
  rcases c with e | hello
  · cases h
  replace h : canon (.mkObj (recordL s _ _ hello)) = .ok text := h
  obtain ⟨j, hj, hjs⟩ := parse_canon _ _ (good_recordL s _ _ hello B.good) h
  obtain ⟨d, hd, hds⟩ := hjs.getObjVal (getObjVal?_mkObj (recordL_distinct s _ _ hello) (k := "unit_draw")
    (v := s.sample) (by simp [recordL]))
  have hdn : d ≠ .null := by
    rintro rfl
    generalize s.sample = x at hds hne
    cases hds
    exact hne FlockDeploy.norm_null
  have hr : _root_.Flock.Witness.recordDraw text = some (_root_.Flock.norm d) := by
    unfold _root_.Flock.Witness.recordDraw
    rw [hj]
    simp only [hd]
  have hgd := hds.good B.good
  obtain ⟨x, hx, -⟩ := canon_ok _ (good_norm B.good)
  refine (Plain.sameSample_iff _ _).2 (.inr ⟨_, _, x, hr, rfl, ?_, hx⟩)
  rw [← canon_same _ _ (same_norm hgd), ← canon_same _ _ hds, canon_same _ _ (same_norm B.good), hx]

/-- **The honest record's sample compares equal to the setting's.** -/
theorem sample_reads (B : Built s t) :
    ∀ (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (first : Message) (ω : Live s) (text : String),
      honestRecord s t w ρ ω first = .ok text →
        Plain.sameSample (_root_.Flock.Witness.recordDraw text) (some (_root_.Flock.norm s.sample)) = true :=
  fun _ _ _ _ _ h => record_sample B.stated h

end FlockArgument

import Proofs.Flock.Argument.Witness.Reduce
import Proofs.Flock.Argument.Masked.PlayZk
import Proofs.Flock.Argument.Complete.Play

/-!
# One setup accept and one witness meet the headlines' hypotheses

From `Masked.setup p sample = .ok (spec, t)`, a witness `w` with `Traced t w` at that same `t`, and the parameter
conditions below, every hypothesis of the masked headlines holds at the setting setup's accept builds, and the
statement each headline's `∃ t` returns is this `t`:

* `masked_hypotheses`: soundness and knowledge soundness (`sound_of_masked_setting_play`,
  `knowledge_sound_of_masked_setting_play`) at `Masked.setting p sample bound`, every `bound`.
* `masked_complete_at`: completeness (`complete_of_masked_fitted_play`) applied at `w`.
* `masked_shvzk_at`: SHVZK (`shvzk_of_masked_fitted_play`) at the same setting and `t`.

The parameter conditions: `PlainTags p.files.tags`, `p.files.count ≤ 1`, the proof frame under `2^32` bytes,
`Claims.Json.Good sample` (soundness only) and `ServedZk` (completeness only), each decidable or a size bound; none
is an assumption. No step here reads the circuit file, so none of these shows that some files make the setup accept.
-/

set_option autoImplicit false

namespace FlockArgument.Witness

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockArgument.Masked FlockDeploy
open FlockSoundness FlockSoundness.Discharge
open Rounds (Message)
open scoped ENNReal

variable {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : _root_.Flock.SessionSpec} {t : _root_.Flock.Stmt}

/-- Two accepts of one setup on one profile and sample return one statement. -/
theorem setup_det {spec' : _root_.Flock.SessionSpec} {t' : _root_.Flock.Stmt}
    (h : Verity.Flock.Masked.setup p sample = .ok (spec, t)) (h' : Verity.Flock.Masked.setup p sample = .ok (spec', t')) :
    spec' = spec ∧ t' = t := by
  have := h'.symm.trans h
  obtain ⟨h1, h2⟩ := Prod.mk.inj (Except.ok.inj this)
  exact ⟨h1, h2⟩

/-- **The masked soundness and knowledge-soundness headlines' hypotheses hold at every frame length**, at the setting
`Masked.setup`'s accept builds, and its setup returns `t` there. -/
theorem masked_hypotheses (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Masked.setup p sample = .ok (spec, t)) (hg : Claims.Json.Good sample) (bound : ℕ) :
    ∃ s, Verity.Flock.Masked.setting p sample bound = .ok s ∧ PlainTags s.profile.files.tags ∧
      s.profile.files.count ≤ 1 ∧ Claims.Json.Good s.sample ∧ s.spec = spec ∧
      Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) := by
  obtain ⟨s, hs, hp, hsa, hsp, -⟩ := masked_setting_of_setup hT hc h bound
  subst hp hsa hsp
  exact ⟨s, hs, hT, hc, hg, rfl, h⟩

/-- **Masked completeness at one setup accept and one witness of its statement.** -/
theorem masked_complete_at (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Masked.setup p sample = .ok (spec, t))
    (hf : Verity.Flock.Masked.frameBytes p spec t < 2 ^ 32)
    (hV : ∀ s : Setting, s.profile = p → ServedZk s) {w : Claims.Flock.Wit} (hw : Traced t w) :
    ∃ s, Verity.Flock.Masked.fitted p sample = .ok s ∧ s.spec = spec ∧
      ∀ first : Message, first.length = 8 * 320 - 1 → ∀ ρ : ByteArray × FlockComplete.TapeZk,
        1 - δZk t ≤ Claims.Pr (fun ω : Live s =>
          (playAtWith Verity.Flock.Masked.ops s first
            (Rounds.Execution.Strategy.last (honestArgsZk sha512 s t w ρ)) ω).1 () = some [true]) := by
  obtain ⟨s, hs, hp, hsa, hsp⟩ := masked_fitted_of_setup hT hc h hf
  obtain ⟨t', hs', hC⟩ := complete_of_masked_fitted_play hs (hp ▸ hT) (hp ▸ hc) (hV s hp)
  rw [hp, hsa, hsp] at hs'
  obtain ⟨-, rfl⟩ := setup_det h hs'
  exact ⟨s, hs, hsp, fun first hfirst ρ => hC first hfirst w hw ρ⟩

/-- **Masked SHVZK at one setup accept**: the setting `Masked.fitted` builds there, at the statement `t` the setup
returned, over the witnesses `Traced t` admits. -/
theorem masked_shvzk_at (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Masked.setup p sample = .ok (spec, t))
    (hf : Verity.Flock.Masked.frameBytes p spec t < 2 ^ 32) :
    ∃ s, Verity.Flock.Masked.fitted p sample = .ok s ∧ s.spec = spec ∧
      ∃ y : ZkHidden.SampleSetupZKH (Recursion.Witness.toExec s.profile.files) s.spec.mPts (∅ : Finset (Fin 0))
        (_root_.Flock.norm s.sample), y.x.st = t ∧
        ∀ {δ : ℝ≥0∞}, Claims.Hm96Hiding ZkView.My ZkView.saltHash δ → ∀ w0 : FlockSoundness.Model.Witness (tabZk y.table t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => Rounds.Execution.Strategy.last (honestArgsZk sha512 s t w (windowZk.tape x)))
          (fun c : Message × Live s => c)
          (fun σ c _ => viewPlay s σ c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = fun u => messagesOf <$> simZk (readingZk s t y.table) w0 u)
          (StatClose (2 * (nPreZk t : ℝ≥0∞) * δ)) := by
  obtain ⟨s, hs, hp, hsa, hsp⟩ := masked_fitted_of_setup hT hc h hf
  obtain ⟨t', hs', hK⟩ := shvzk_of_masked_fitted_play hs (hp ▸ hT) (hp ▸ hc)
  rw [hp, hsa, hsp] at hs'
  obtain ⟨-, rfl⟩ := setup_det h hs'
  exact ⟨s, hs, hsp, hK⟩

end FlockArgument.Witness

import Proofs.Flock.Argument.Complete.Assembly
import Proofs.Flock.Argument.Complete.Sample
import Proofs.Flock.Argument.Complete.Run

/-!
# Completeness of Flock at Core's run

`complete_of_setting`: for a setting `Session.setting` builds, Core's run against the honest replies is accepted except
where a zerocheck outer coin is one: probability `2 (m - 13) / 2^128` over the live coins.
-/

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument
open FlockDeploy (sha512)
open Rounds (Message)

/-- A setting `Session.setting` builds is `Built`, at the circuit profile's tag class, one table, a printable sample and
a round schedule that is the game's coins. -/
theorem built_of_setting {p : Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1)
    (hgood : Claims.Json.Good s.sample) :
    ∃ t, Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      (PlanAgrees t.m t.c.kLog (2 + s.spec.points * t.regions.size) → Built s t) := by
  have h' := h
  unfold setting at h'
  obtain ⟨⟨spec, t⟩, hs, h'⟩ := FlockSoundness.except_bind_ok h'
  obtain ⟨hello, hhello, h'⟩ := FlockSoundness.except_bind_ok h'
  split at h'
  · rename_i rounds hr
    obtain rfl := Except.ok.inj h'
    refine ⟨t, hs, fun ha => ⟨hT, hc, hs, ?_, hhello, ⟨rounds, hr, rfl⟩, ha, hgood⟩⟩
    unfold _root_.Flock.RecVStar.repRounds at hr
    cases hf : _root_.Flock.fast100 t.m with
    | none => rw [hf] at hr; cases hr
    | some sch => rfl
  · cases h'

/-- Completeness of Flock at Core's run, over the live coins, on every witness that satisfies the statement and at every
tape. `PlanAgrees`, `Served` and `FramesFit` are conditions on the setting that running it checks. -/
theorem complete_of_setting {p : Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1)
    (hserved : Served s) :
    ∃ t, Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      (PlanAgrees t.m t.c.kLog (2 + s.spec.points * t.regions.size) → FramesFit s t →
        ∀ first : Message, first.length = 8 * 320 - 1 →
          RunComplete s (Traced t) (honestReply sha512 s t) first (2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128)) := by
  obtain ⟨t, hs, hB⟩ := built_of_setting h hT hc hserved.written.sample.good
  obtain ⟨t', -, hs', -, hp, hw⟩ := setting_schedule h
  obtain rfl : t' = t := (Prod.mk.inj (Except.ok.inj (hs'.symm.trans hs))).2
  have hp2 : s.schedule.points = 2 := hp.trans (plain_linkLayout hT.hidden hT.hm96 hc hs).2.1
  refine ⟨t', hs, fun ha hfit first hfirst => ?_⟩
  have B := hB ha
  refine RunComplete.of_refused (outerOne s t') (pr_outerOne_le s t') fun z hz x ω hω => ?_
  have hran := session_ran B hfit hz x ω
  refine (accepts_honest_verify hp2 hw hfirst hran).2 ?_
  obtain ⟨text, hrec, hk⟩ := kernel_accepts B hserved hz x hfirst hω
  refine ⟨text, hrec, (Plain.verify_eq _ _ _ _).trans ?_⟩
  exact verifyWith_of (setup := Plain.setupWith false fun i => i.tags) (sample_reads B z x first ω text hrec) hs hk
    (after_accepts B hserved (record_canonical B hserved z hz x first hfirst ω text hrec))

end FlockArgument

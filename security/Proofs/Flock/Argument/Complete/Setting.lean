import Proofs.Flock.Argument.Complete.Assembly
import Proofs.Flock.Argument.Complete.Sample
import Proofs.Flock.Argument.Complete.Run

/-!
# Completeness of the plain argument at Core's run

`complete_of_setting`: for a setting `Session.setting` builds, Core's run against the honest replies is accepted
on every witness that satisfies the table's statement (`Traced`), at every first message of its turn's length,
except with probability `2 (m - 13) / 2^128` over the live coins: the probability that a zerocheck outer coin is
one (`pr_outerOne_le`). Its premises on the setting are listed at the theorem.
-/

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument
open FlockDeploy (sha512)
open Rounds (Message)

/-- **What a setting `Session.setting` builds gives a completeness proof**: at the plain profile's tag class, one table,
a printable sample and a round schedule that is the game's coins. -/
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

/-- **Completeness of the plain argument at Core's run.**

Who discharges each premise, and how. The caller builds the setting: `h` is `Session.setting`'s accept, a run of the
executable; `hT` and `hc` are read off the profile, its tags the plain circuit profile's class and its tables one.
`Served`, the checks `Plain.verify` makes and `Plain.setup` does not, is decidable (`Complete/Conditions.lean`), and its
sample is printable where `Plain.subset` writes it. `PlanAgrees`, that the round schedule is the game's coins, is
decidable and the kernel evaluates it. `FramesFit`, that the honest proof files fit the frame length the caller gave, is
the inequality `frameSize s t ≤ s.schedule.bound` (`framesFit_of_size`), and holds of every session `Session.fitted`
builds, whose frame length is computed from the circuit (`complete_of_fitted`). The parts that parse the circuit file, `h`,
`Served.scope` and `Served.bound`, are evaluated by running them: the parser's loops do not reduce in the kernel. The
length of `first` is the verifier's own: a first message of another length is not delivered, and no run at it is
accepted.

On every witness that satisfies the statement `t` the setup returned and at every tape, Core's run against the
honest replies is accepted with probability at least `1 - 2 (m - 13) / 2^128` over the live coins. -/
theorem complete_of_setting {p : Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1)
    (hserved : Served s) :
    ∃ t, Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      (PlanAgrees t.m t.c.kLog (2 + s.spec.points * t.regions.size) → FramesFit s t →
        ∀ first : Message, first.length = 8 * 320 - 1 →
          RunComplete s (Traced t) (honestReply sha512 s t) first (2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128)) := by
  obtain ⟨t, hs, hB⟩ := built_of_setting h hT hc hserved.sample.good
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

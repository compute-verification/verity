import Proofs.Flock.Argument.Complete.Assembly
import Proofs.Flock.Argument.Complete.Run

/-!
# Completeness of the plain argument at Core's run, from what is left to prove

`complete_of_setting`: for a setting `Session.setting` builds, Core's run against the honest replies is accepted
on every witness that satisfies the table's statement (`Traced`), at every first message of its turn's length,
except with probability `2 (m - 13) / 2^128` over the live coins: the probability that a zerocheck outer coin is
one (`pr_outerOne_le`). It is proved from the pieces `Complete/Kernel.lean` states (`Pieces`), none of them proved,
and from two conditions on the setting its caller checks (`FramesFit`, `Served`).

**This is not completeness while a field of `Pieces` stands.**
-/

set_option autoImplicit false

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

/-- **The pieces of the kernel's accept that are not proved**, each stated in `Complete/Kernel.lean`. -/
structure Pieces (s : Setting) (t : _root_.Flock.Stmt) : Prop where
  returns : SessionReturns s t
  sends : SessionSends s t
  root : SessionRoot s t
  files : SessionFiles s t
  sample : SampleReads s t
  decodes : RecordDecodes s t
  checks : SessChecks s t
  rounds : RoundsRecorded s t
  repDecodes : RepDecodes s t
  params : RepParams s t
  zerocheck : RepZerocheck s t
  lincheck : RepLincheck s t
  ringSwitch : RepRingSwitch s t
  ligerito : RepLigerito s t
  consumed : RepConsumed s t
  cap : RepCap s t
  canonical : RecordCanonical s t

/-- **Completeness of the plain argument at Core's run**, from the pieces left to prove.

About the setting: `Session.setting` built `s` (`h`); its profile's tags are the plain circuit profile's class (`hT`)
with one table (`hc`); its sample is a printable JSON value (`hgood`; `good_subset` for one `Plain.subset` writes); its
round schedule is the game's coins (`PlanAgrees`, decidable); the honest proof files fit the frame length it was given
(`FramesFit`); and the executable's later refusals take its files (`Served`).

About `first`: it has its turn's length. A first message of another length is not delivered and no run at it is
accepted (`RunComplete.one_le_of_refused`).

Unproved: every field of `Pieces`. **While `Pieces.sample` (`SampleReads`) stands this is not completeness**: no proof
evaluates the executable's sample comparison, so nothing discharges it.

Then, on every witness that satisfies the statement `t` the setup returned and at every tape, Core's run against the
honest replies is accepted with probability at least `1 - 2 (m - 13) / 2^128` over the live coins. -/
theorem complete_of_setting {p : Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1)
    (hgood : Claims.Json.Good s.sample) (hserved : Served s) :
    ∃ t, Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      (PlanAgrees t.m t.c.kLog (2 + s.spec.points * t.regions.size) → FramesFit s t → Pieces s t →
        ∀ first : Message, first.length = 8 * 320 - 1 →
          RunComplete s (Traced t) (honestReply sha512 s t) first (2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128)) := by
  obtain ⟨t, hs, hB⟩ := built_of_setting h hT hc hgood
  obtain ⟨t', -, hs', -, hp, hw⟩ := setting_schedule h
  obtain rfl : t' = t := (Prod.mk.inj (Except.ok.inj (hs'.symm.trans hs))).2
  have hp2 : s.schedule.points = 2 := hp.trans (plain_linkLayout hT.hidden hT.hm96 hc hs).2.1
  refine ⟨t', hs, fun ha hfit P first hfirst => ?_⟩
  have B := hB ha
  refine RunComplete.of_refused (outerOne s t') (pr_outerOne_le s t') fun z hz x ω hω => ?_
  have hran := session_ran P.returns P.sends P.root hfit hz x ω
  refine (accepts_honest_verify hp2 hw hfirst hran).2 ?_
  obtain ⟨text, hrec, hk⟩ := kernel_accepts B P.decodes P.checks (fun w hw ρ first hfirst ω hω r hr =>
    rep_accepts B P.root P.files P.rounds P.repDecodes P.params P.zerocheck P.lincheck P.ringSwitch P.ligerito
      P.consumed P.cap hw ρ hfirst hω hr) hz x hfirst hω
  exact ⟨text, hrec, verify_of (P.sample z x first ω text hrec) hs hk
    (after_accepts B hserved (P.canonical z hz x first hfirst ω text hrec))⟩

end FlockArgument

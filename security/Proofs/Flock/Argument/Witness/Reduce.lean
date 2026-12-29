import Proofs.Flock.Argument.Masked.Setup
import Proofs.Flock.Argument.Complete.Built
import Proofs.Flock.Argument.Statement.Plain
import Proofs.Flock.Argument.Run.TableCoins
import Proofs.Flock.Claims.ZK.MaskedTables

/-!
# A setting is built wherever its setup accepts

The headlines start from a setting (`Session.setting`, `Masked.setting`, `Masked.fitted`). Here: a setting is
built wherever the setup of Flock, or of Flock with masking, accepts, so the settings exist exactly where the setups accept.

* `settingWith_of`: `settingWith o` returns at a setup's accept and a round schedule, for either mode.
* `masked_setting_of_setup`, `masked_fitted_of_setup`: at the plain tag class and one table, `Masked.setup`'s
  accept alone builds `Masked.setting` at every frame length, and `Masked.fitted` where the frame is under
  `2^32` bytes.
* `plain_setting_of_setup`: `Plain.setup`'s accept and `PlanAgrees` build `Session.setting`.
-/

set_option autoImplicit false

namespace FlockArgument.Witness

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Discharge
open _root_.Flock (SessionSpec Stmt V)

variable {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : SessionSpec} {t : Stmt}

/-- **`settingWith o` returns** at every frame length where `o.setup` accepts with the statement `Stmt.setupHidden`
returns, whose session's `Hello` parses, and `o.repRounds` has a schedule for it: the setting of that profile, sample
and session. -/
theorem settingWith_of (o : Verity.Flock.Argument.Ops) {tags : _root_.Flock.Tags} {c pub : ByteArray}
    {coins : _root_.Flock.CoinTree.Spec} {tables : List (String × ByteArray)} {draw partition : Option Lean.Json}
    {program : Option ByteArray} (hst : Stmt.setupHidden tags c pub (.tree coins) tables draw partition program = .ok t)
    (hs : o.setup p sample = .ok (t.spec, t))
    (hr : ∃ rounds, o.repRounds t (2 + t.spec.points * t.regions.size) = some rounds) (bound : ℕ) :
    ∃ s, settingWith o p sample bound = .ok s ∧ s.profile = p ∧ s.sample = sample ∧ s.spec = t.spec ∧
      s.schedule.bound = bound := by
  obtain ⟨m, _, hh, -⟩ := FlockComplete.JsonRT.helloZk_of (Hidden.setupHidden_spec' hst).hello
  obtain ⟨rounds, hr⟩ := hr
  change _root_.Flock.JsonParse.parse t.spec.hello = _ at hh
  refine ⟨⟨p, sample, t.spec, .obj m, ⟨((rounds.map (·.1)).filter (· != 0)).toList, t.spec.points, t.spec.mPts, bound⟩⟩,
    ?_, rfl, rfl, rfl, rfl⟩
  unfold settingWith
  rw [hs]
  simp only [bind, Except.bind, hh, hr]
  rfl

/-- The masked rounds of a statement the `--zk` shape check passes. -/
theorem masked_repRounds (hz : _root_.Flock.Zk.shapeOk t = .ok ()) (claims : ℕ) :
    ∃ rounds, Verity.Flock.Masked.repRounds t claims = some rounds := by
  obtain ⟨⟨sch, tPad⟩, hs⟩ := FlockSoundness.Discharge.ZkHidden.schedule_ok_of_shapeOk hz
  unfold Verity.Flock.Masked.repRounds _root_.Flock.ZkServer.Session.repCoins
  rw [hs]
  exact ⟨_, rfl⟩

/-- **`Masked.setting` is built wherever `Masked.setup` accepts**, at the plain tag class and one table, at every
frame length: the setting of that profile, sample and session. -/
theorem masked_setting_of_setup (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Masked.setup p sample = .ok (spec, t)) (bound : ℕ) :
    ∃ s, Verity.Flock.Masked.setting p sample bound = .ok s ∧ s.profile = p ∧ s.sample = sample ∧
      s.spec = spec ∧ s.schedule.bound = bound := by
  obtain ⟨hst, rfl, hz⟩ := FlockArgument.Masked.masked_setupHidden hT hc h
  rw [FlockArgument.Masked.zkCoins_toExec hc] at hst
  exact settingWith_of Verity.Flock.Masked.ops hst h (masked_repRounds hz _) bound

/-- **`Masked.fitted` is built wherever `Masked.setup` accepts** and the statement's proof frame is under `2^32`
bytes, at the plain tag class and one table. -/
theorem masked_fitted_of_setup (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Masked.setup p sample = .ok (spec, t))
    (hf : Verity.Flock.Masked.frameBytes p spec t < 2 ^ 32) :
    ∃ s, Verity.Flock.Masked.fitted p sample = .ok s ∧ s.profile = p ∧ s.sample = sample ∧ s.spec = spec := by
  obtain ⟨s, hs, h1, h2, h3, -⟩ := masked_setting_of_setup hT hc h (Verity.Flock.Masked.frameBytes p spec t)
  refine ⟨s, ?_, h1, h2, h3⟩
  unfold Verity.Flock.Masked.fitted fittedWith
  have h' : Verity.Flock.Masked.ops.setup p sample = .ok (spec, t) := h
  have hf' : Verity.Flock.Masked.ops.frameBytes p spec t < 2 ^ 32 := hf
  rw [h']
  simp only [bind, Except.bind, hf', ↓reduceIte]
  exact hs

/-- **`Session.setting` is built wherever `Plain.setup` accepts** and the executable's rounds are the game's
coins (`PlanAgrees`), at the plain tag class and one table, at every frame length. -/
theorem plain_setting_of_setup (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Plain.setup p sample = .ok (spec, t))
    (ha : PlanAgrees t.m t.c.kLog (2 + spec.points * t.regions.size)) (bound : ℕ) :
    ∃ s, setting p sample bound = .ok s ∧ s.profile = p ∧ s.sample = sample ∧ s.spec = spec ∧
      s.schedule.bound = bound := by
  obtain ⟨hst, rfl⟩ := FlockArgument.setupHidden_of_plain hT.hidden hT.hm96 hc h
  obtain ⟨-, rounds, -, hr, -⟩ := ha
  exact settingWith_of Verity.Flock.Plain.ops hst h ⟨rounds, hr⟩ bound

/-- **What `Masked.fitted`'s accept holds**: the setup's accept on the setting's own profile and sample, and a
proof frame under `2^32` bytes. -/
theorem masked_setup_of_fitted {s : Setting} (h : Verity.Flock.Masked.fitted p sample = .ok s) :
    s.profile = p ∧ s.sample = sample ∧ ∃ t, Verity.Flock.Masked.setup p sample = .ok (s.spec, t) ∧
      Verity.Flock.Masked.frameBytes p s.spec t < 2 ^ 32 := by
  unfold Verity.Flock.Masked.fitted fittedWith at h
  obtain ⟨⟨spec, t⟩, hs, h⟩ := FlockSoundness.Refine.ebind_ok h
  have hs' : Verity.Flock.Masked.setup p sample = .ok (spec, t) := hs
  dsimp only at h
  by_cases hf : Verity.Flock.Masked.ops.frameBytes p spec t < 2 ^ 32
  · simp only [hf, ↓reduceIte] at h
    obtain ⟨t', -, hs2, hp, hsa, -⟩ := FlockArgument.settingWith_ok Verity.Flock.Masked.ops h
    rw [hp, hsa] at hs2
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj (hs'.symm.trans hs2))
    exact ⟨hp, hsa, t, hs', hf⟩
  · simp only [hf, ↓reduceIte] at h
    cases h

/-- **The masked completeness and zero-knowledge headlines' hypotheses hold of some setting with a satisfying
witness exactly where `Masked.setup` accepts some files and sample, of the plain tag class and one table, with a
proof frame under `2^32` bytes and a witness that satisfies its statement.** The left side is what
`complete_of_masked_fitted` and `shvzk_of_masked_fitted` take of a setting, with a witness in their scope; the
right side is about the deployed setup alone. -/
theorem masked_hypotheses_iff :
    (∃ (p : Verity.Flock.Plain.Profile) (sample : Lean.Json) (s : Setting) (t : Stmt) (w : Claims.Flock.Wit),
      Verity.Flock.Masked.fitted p sample = .ok s ∧ PlainTags s.profile.files.tags ∧ s.profile.files.count ≤ 1 ∧
        Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧ Traced t w) ↔
    ∃ (p : Verity.Flock.Plain.Profile) (sample : Lean.Json) (spec : SessionSpec) (t : Stmt) (w : Claims.Flock.Wit),
      PlainTags p.files.tags ∧ p.files.count ≤ 1 ∧ Verity.Flock.Masked.setup p sample = .ok (spec, t) ∧
        Verity.Flock.Masked.frameBytes p spec t < 2 ^ 32 ∧ Traced t w := by
  constructor
  · rintro ⟨p, sample, s, t, w, h, hT, hc, hs, hw⟩
    obtain ⟨hp, hsa, t', hs', hf⟩ := masked_setup_of_fitted h
    rw [hp, hsa] at hs
    obtain ⟨-, rfl⟩ := Prod.mk.inj (Except.ok.inj (hs'.symm.trans hs))
    exact ⟨p, sample, s.spec, t', w, hp ▸ hT, hp ▸ hc, hs', hf, hw⟩
  · rintro ⟨p, sample, spec, t, w, hT, hc, hs, hf, hw⟩
    obtain ⟨s, h, hp, hsa, hsp⟩ := masked_fitted_of_setup hT hc hs hf
    exact ⟨p, sample, s, t, w, h, hp ▸ hT, hp ▸ hc, by rw [hp, hsa, hsp]; exact hs, hw⟩

/-- **The plain headlines' hypotheses hold of some setting, with a witness of the same statement, exactly where
`Plain.setup` accepts some files and sample** of the plain tag class and one table, at a statement whose rounds
are the game's coins (`PlanAgrees`) and which a witness satisfies. The statement `t` is one on both sides: the
one the setup returns. -/
theorem plain_hypotheses_iff :
    (∃ (p : Verity.Flock.Plain.Profile) (sample : Lean.Json) (bound : ℕ) (s : Setting) (t : Stmt)
        (w : Claims.Flock.Wit),
      setting p sample bound = .ok s ∧ PlainTags s.profile.files.tags ∧ s.profile.files.count ≤ 1 ∧
        Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
        PlanAgrees t.m t.c.kLog (2 + s.spec.points * t.regions.size) ∧ Traced t w) ↔
    ∃ (p : Verity.Flock.Plain.Profile) (sample : Lean.Json) (spec : SessionSpec) (t : Stmt) (w : Claims.Flock.Wit),
      PlainTags p.files.tags ∧ p.files.count ≤ 1 ∧ Verity.Flock.Plain.setup p sample = .ok (spec, t) ∧
        PlanAgrees t.m t.c.kLog (2 + spec.points * t.regions.size) ∧ Traced t w := by
  constructor
  · rintro ⟨p, sample, bound, s, t, w, -, hT, hc, hs, ha, hw⟩
    exact ⟨s.profile, s.sample, s.spec, t, w, hT, hc, hs, ha, hw⟩
  · rintro ⟨p, sample, spec, t, w, hT, hc, hs, ha, hw⟩
    obtain ⟨s, h, hp, hsa, hsp, -⟩ := plain_setting_of_setup hT hc hs ha 0
    exact ⟨p, sample, 0, s, t, w, h, hp ▸ hT, hp ▸ hc, by rw [hp, hsa, hsp]; exact hs, hsp ▸ ha, hw⟩

end FlockArgument.Witness

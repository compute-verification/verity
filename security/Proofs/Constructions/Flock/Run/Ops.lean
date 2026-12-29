module

public import Proofs.Constructions.Flock.Run.Session
public import Proofs.Flock.Soundness.Refine.Rep

/-!
# What a profile's setting and decision accept

Flock and masked Flock differ in one record, `Ops`. What `settingWith`, `decisionWith` and `Plain.verifyWith` accept is
stated here at every `Ops`.
-/

@[expose] public section

namespace FlockArgument

open Verity Verity.Flock.Argument FlockSoundness.Refine
open _root_.Flock (SessionSpec Stmt V Setup)
open Rounds (Message)

/-- **A setup's accept returns one statement**: what holds of some statement the setup returns holds of `t`, the one
it returned. A theorem about a setting names its statement under `∃`; this reads it as the `t` at hand. -/
theorem at_statement {setup : V (SessionSpec × Stmt)} {spec : SessionSpec} {t : Stmt} {P : Stmt → Prop}
    (h : setup = .ok (spec, t)) (hP : ∃ t', setup = .ok (spec, t') ∧ P t') : P t := by
  obtain ⟨t', h', hP⟩ := hP
  obtain rfl : t' = t := (Prod.mk.inj (Except.ok.inj (h'.symm.trans h))).2
  exact hP

/-- A setting holds the setup's accept on the profile and sample it was built from; its plan is the coins of one
repetition's rounds, the rounds that draw none dropped. -/
theorem settingWith_ok (o : Verity.Flock.Argument.Ops) {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : settingWith o p sample bound = .ok s) :
    ∃ t rounds, o.setup s.profile s.sample = .ok (s.spec, t) ∧ s.profile = p ∧ s.sample = sample ∧
      o.repRounds t (2 + s.spec.points * t.regions.size) = some rounds ∧
      s.schedule.plan = ((rounds.map (·.1)).filter (· != 0)).toList ∧
      s.schedule.points = s.spec.points ∧ s.schedule.mPts = s.spec.mPts ∧ s.schedule.bound = bound := by
  unfold settingWith at h
  obtain ⟨⟨spec, t⟩, hs, h⟩ := ebind_ok h
  obtain ⟨hello, -, h⟩ := ebind_ok h
  split at h
  · rename_i rounds hr
    obtain rfl := Except.ok.inj h
    exact ⟨t, rounds, hs, rfl, rfl, hr, rfl, rfl, rfl, rfl⟩
  · cases h

/-- A setting's schedule has two link points, each of its session's width. -/
theorem settingWith_points (o : Verity.Flock.Argument.Ops) {p : Verity.Flock.Plain.Profile} {sample : Lean.Json}
    {bound : ℕ} {s : Setting} (h : settingWith o p sample bound = .ok s) {t : Stmt} (hspec : s.spec = t.spec) :
    s.schedule.points = 2 ∧ s.schedule.mPts = s.spec.mPts := by
  obtain ⟨-, -, -, -, -, -, -, hp, hw, -⟩ := settingWith_ok o h
  exact ⟨hp.trans (congrArg (·.points) hspec), hw⟩

/-- The decision accepts only if the profile's verifier accepts the record written from the messages' bytes, with the
proof files the two frames decode to. -/
theorem decisionWith_verify (o : Verity.Flock.Argument.Ops) {s : Setting} {messages : List Message}
    (h : (decisionWith o s messages).isOk = true) :
    ∃ m text, bytes messages = some m ∧
      record s m.toArray (proofsOf s (m.toArray.getD (s.schedule.place 2 0) .empty)
        (m.toArray.getD (s.schedule.place 2 0 + 1) .empty)) = .ok text ∧
      o.verify s.profile s.sample text
        (proofsOf s (m.toArray.getD (s.schedule.place 2 0) .empty)
          (m.toArray.getD (s.schedule.place 2 0 + 1) .empty)) = .ok () := by
  cases e : decisionWith o s messages with
  | error => rw [e] at h; cases h
  | ok =>
    unfold decisionWith at e
    split at e
    case h_2 => cases e
    rename_i m parsed
    dsimp only at e
    split at e
    case isFalse => cases e
    rename_i hsz
    obtain ⟨proofs, hdecode, e⟩ := ebind_ok e
    obtain ⟨text, written, e⟩ := ebind_ok e
    have hp : proofsOf s (m.toArray.getD (s.schedule.place 2 0) .empty)
        (m.toArray.getD (s.schedule.place 2 0 + 1) .empty) = proofs := by
      unfold proofsOf
      rw [dite_eq_left hsz, hdecode]
    exact ⟨m, text, parsed, hp ▸ written, hp ▸ e⟩

/-- `Plain.verifyWith` accepts only if its check accepts the statement its setup returns. -/
theorem verifyWith_ok {zk : Bool} {tags : _root_.Flock.Witness.Inputs → _root_.Flock.Tags}
    {check : SessionSpec → Array Setup → String → Array ByteArray → V Unit}
    {files : V _root_.Flock.Circuit → _root_.Flock.Witness.Inputs → V Unit}
    {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {text : String} {proofs : Array ByteArray}
    {setup : Verity.Flock.Plain.Profile → Lean.Json → V (SessionSpec × Stmt)} {spec : SessionSpec} {t : Stmt}
    (h : Verity.Flock.Plain.verifyWith zk tags check files p sample text proofs setup = .ok ())
    (hs : setup p sample = .ok (spec, t)) : check spec #[Setup.ofCircuit t] text proofs = .ok () := by
  unfold Verity.Flock.Plain.verifyWith at h
  dsimp only at h
  split at h
  case isFalse => cases h
  obtain ⟨⟨_, _⟩, ready, h⟩ := ebind_ok h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj (hs.symm.trans ready))
  obtain ⟨_, verified, _⟩ := ebind_ok h
  exact verified

end FlockArgument

import Proofs.Flock.Argument.Run.Session
import Proofs.Flock.Soundness.Refine.Rep

/-!
# What a profile's setting and decision accept, for every profile

The plain and the masked profile differ in one record, `Ops` (`experimental/evidence/Constructions/Flock/Session.lean`).
What `settingWith o`, `decisionWith o` and `Plain.verifyWith` accept is stated here once, at every `o`:

* `settingWith_ok`: a setting holds its profile's setup on its own profile and sample, and its plan is the
  profile's rounds of one repetition, their rounds without a coin dropped.
* `decisionWith_verify`: the decision accepts only if the profile's verifier accepts the record written from the
  messages' bytes, with the proof files their two frames decode to (`proofsOf`).
* `verifyWith_ok`: `Plain.verifyWith` accepts only if its setup accepts and its check accepts the setup's statement.

The plain chain's `setting_schedule`, `decision_verify` and `plain_verify` read these at `Plain.ops`.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument FlockSoundness.Refine
open _root_.Flock (SessionSpec Stmt V Setup)
open Rounds (Message)

/-- **A setting `settingWith o` builds** holds `o.setup`'s accept on its own profile and sample, which are the ones
it was built from, and its plan is `o.repRounds`' coins of one repetition at the statement's claims, with the rounds
that draw no coin dropped; its points and width are the session's and its frame length is the one it was given. -/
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

/-- **The decision accepts only if the profile's verifier does**, on the record written from the messages' bytes
with the proof files the two frames decode to. -/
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

/-- **`Plain.verifyWith` accepts only if its setup and its check do**: the setup accepts the profile and the sample,
and the check accepts the record and the proof files at the setup's statement. -/
theorem verifyWith_ok {zk : Bool} {tags : _root_.Flock.Witness.Inputs → _root_.Flock.Tags}
    {check : SessionSpec → Array Setup → String → Array ByteArray → V Unit}
    {files : V _root_.Flock.Circuit → _root_.Flock.Witness.Inputs → V Unit}
    {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {text : String} {proofs : Array ByteArray}
    {setup : Verity.Flock.Plain.Profile → Lean.Json → V (SessionSpec × Stmt)}
    (h : Verity.Flock.Plain.verifyWith zk tags check files p sample text proofs setup = .ok ()) :
    ∃ spec t, setup p sample = .ok (spec, t) ∧ check spec #[Setup.ofCircuit t] text proofs = .ok () := by
  unfold Verity.Flock.Plain.verifyWith at h
  dsimp only at h
  split at h
  case isFalse => cases h
  obtain ⟨⟨spec, t⟩, ready, h⟩ := ebind_ok h
  obtain ⟨_, verified, _⟩ := ebind_ok h
  exact ⟨spec, t, ready, verified⟩

end FlockArgument

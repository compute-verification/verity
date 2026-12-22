import Proofs.Flock.Argument.Complete.Built

/-!
# The verifier's accept of the honest run, assembled from its pieces

From the pieces `Complete/Kernel.lean` states, each a hypothesis here:

* `session_ran`: the honest session is what Core's run needs (`Ran`), from what it returns, sends and commits
  (`SessionReturns`, `SessionSends`, `SessionRoot`) and the setting's frames (`FramesFit`).
* `rep_accepts`: `Flock.verifyRep` returns the committed root on each repetition's file, against the session decoded
  from the record.
* `kernel_accepts`: `Flock.verify` accepts the honest record and proof files.
* `after_accepts`: the refusals after it pass, from the record's canonical text and the setting's own checks (`Served`).
* `verify_of`: `Plain.verify`'s accept from its four steps.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open FlockDeploy (sha512)
open FlockComplete (Tape flat)
open _root_.Flock (V)
open Rounds (Message)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-! ## The session -/

/-- **The honest session is what Core's run needs**, from the session's pieces and the setting's frames. -/
theorem session_ran (hret : SessionReturns s t) (hsend : SessionSends s t) (hroot : SessionRoot s t)
    (hfit : FramesFit s t) {w : Claims.Flock.Wit} (hw : Traced t w) (ρ : ByteArray × Tape) (ω : Live s) :
    Ran s (honestSession sha512 s t w ρ ω) where
  ok := hret w hw ρ ω
  sends := hsend w hw ρ ω
  root := by rw [hroot w hw ρ ω]; rfl
  frames := hfit w hw ρ ω

/-! ## One repetition -/

/-- **Each repetition's check returns the committed root**, on the session decoded from the record. -/
theorem rep_accepts (B : Built s t) (hroot : SessionRoot s t) (hfile : SessionFiles s t) (hrounds : RoundsRecorded s t)
    (hdec : RepDecodes s t) (hpar : RepParams s t) (hzc : RepZerocheck s t) (hlc : RepLincheck s t)
    (hrs : RepRingSwitch s t) (hlg : RepLigerito s t) (hk : RepConsumed s t) (hcap : RepCap s t)
    {w : Claims.Flock.Wit} (hw : Traced t w) (ρ : ByteArray × Tape) {first : Message}
    (hfirst : first.length = 8 * 320 - 1) {ω : Live s} (hω : ¬ outerOne s t ω) {r : ℕ} (hr : r < 2) :
    _root_.Flock.verifyRep s.spec (_root_.Flock.Setup.ofCircuit t) (levelsOf t) (honestSess s t w ρ ω first) 0 r
      (honestSession sha512 s t w ρ ω).files[r]! = .ok (honestRoot t w ρ) := by
  have hrb := honestBytes_root (first := first) (hroot w hw ρ ω)
  have hpts : (honestSess s t w ρ ω first).points = linkPoints s ω := by
    show FlockComplete.JsonRT.ptsOf s.spec (FlockComplete.coinOf (Claims.toMsg _)) = _
    rw [honestBytes_getD (by rw [turns_length]; omega)]
    unfold honestByte honestMsg honestAt coinAt linkPoints liveAnswers
    simp
  have hstream : ∃ stream, (honestSess s t w ρ ω first).streams.find?
      (·.name == s!"{s.spec.tables[0]!}/rep{r}") = some stream ∧
      stream.rounds = (honestRounds s t w ρ ω r).map
        (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash) := by
    have h0 := hrounds w hw ρ first hfirst ω 0 (by omega)
    have h1 := hrounds w hw ρ first hfirst ω 1 (by omega)
    unfold honestSess recordSess FlockComplete.JsonRT.sessOf
    simp only [FlockComplete.JsonRT.repStreams_one B.tables, B.tables, List.zip_toArray, List.zip_cons_cons,
      List.zip_nil_right, List.map_toArray, List.map_cons, List.map_nil, List.find?_toArray,
      FlockComplete.JsonRT.streamRec, h0, h1]
    rcases (show r = 0 ∨ r = 1 by omega) with rfl | rfl <;> simp
  obtain ⟨stream, hfind, hsr⟩ := hstream
  obtain ⟨hex, hfiles⟩ := hfile w hw ρ ω
  rw [← _root_.Flock.With.verifyRepWith_std _ _ B.named, hfiles r hr, ← hcap w hw ρ ω r hr]
  refine FlockComplete.verifyRepWith_ok _ s.spec _ _ _ 0 r _ hfind (by rw [hpts]; exact hex) (hdec w hw ρ ω r hr)
    (hpar w hw ρ ω r hr) (by rw [hsr]; exact hzc w hw ρ ω hω r hr) (hlc w hw ρ ω hω r hr) (hrs w hw ρ ω hω r hr)
    (hlg w hw ρ ω hω r hr) (by rw [hsr, Array.size_map]; exact hk w hw ρ ω hω r hr) ?_
  rw [hcap w hw ρ ω r hr, ← hrb]
  show (!(_ == _)) = false
  rw [Bool.not_eq_false']
  exact FlockComplete.JsonRT.bytes_beq_self _

/-! ## The kernel -/

/-- **`Flock.verify` accepts the honest record and proof files**, where no zerocheck outer coin is one: from the
record's decoding, the session's checks, and each repetition's accept. -/
theorem kernel_accepts (B : Built s t) (hdecode : RecordDecodes s t) (hchecks : SessChecks s t)
    (hrep : ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (first : Message), first.length = 8 * 320 - 1 →
      ∀ ω : Live s, ¬ outerOne s t ω → ∀ r < 2,
        _root_.Flock.verifyRep s.spec (_root_.Flock.Setup.ofCircuit t) (levelsOf t) (honestSess s t w ρ ω first) 0 r
          (honestSession sha512 s t w ρ ω).files[r]! = .ok (honestRoot t w ρ))
    {w : Claims.Flock.Wit} (hw : Traced t w) (ρ : ByteArray × Tape) {first : Message}
    (hfirst : first.length = 8 * 320 - 1) {ω : Live s} (hω : ¬ outerOne s t ω) :
    ∃ text, honestRecord s t w ρ ω first = .ok text ∧
      _root_.Flock.verify s.spec #[_root_.Flock.Setup.ofCircuit t] text (honestSession sha512 s t w ρ ω).files =
        .ok () := by
  obtain ⟨text, hrec, hd⟩ := bind_ok (hdecode w hw ρ first hfirst ω)
  refine ⟨text, hrec, ?_⟩
  obtain ⟨hpub, hcount, hlist, hdig⟩ := hchecks w hw ρ first hfirst ω
  rw [_root_.Flock.verify_eq_verifyWith _ _ _ _ fun st hst => by
    obtain rfl := List.mem_singleton.1 (List.mem_toArray.1 hst)
    exact B.named]
  refine FlockComplete.verifyWith_ok _ _ _ _ _ (by rw [B.tables]; rfl)
    ((_root_.Flock.With.decodeWith_std _ _).trans hd) hpub (fun st hst => ?_) hcount hlist hdig fun i hi => ?_
  · obtain rfl := List.mem_singleton.1 hst
    exact B.sch
  · obtain rfl : i = 0 := by simpa using hi
    have hl : (FlockComplete.schedsOf #[_root_.Flock.Setup.ofCircuit t])[0]! = levelsOf t := by
      have h := B.levels
      simp [FlockComplete.schedsOf, _root_.Flock.Setup.ofCircuit, h]
    rw [hl]
    refine ⟨honestRoot t w ρ, ?_, ?_⟩
    · exact (_root_.Flock.With.verifyRepWith_std _ _ B.named _ _ _ _ _).trans (hrep w hw ρ first hfirst ω hω 0 (by omega))
    · exact (_root_.Flock.With.verifyRepWith_std _ _ B.named _ _ _ _ _).trans (hrep w hw ρ first hfirst ω hω 1 (by omega))

/-! ## After the kernel -/

/-- **The refusals after `Flock.verify` pass** on a record in its canonical text, for a setting whose own checks do. -/
theorem after_accepts (B : Built s t) (V : Served s) {text : String}
    (hc : _root_.Flock.RecordText.check text = .ok ()) : afterOf s.profile s.sample t text = .ok () := by
  have hsize : _root_.Flock.ProvedScope.sizesOk false #[(_root_.Flock.Setup.ofCircuit t).m] = .ok () := by
    have h22 : ¬ t.m < 22 := Nat.not_lt.2 B.size.1
    simp [_root_.Flock.ProvedScope.sizesOk, _root_.Flock.ProvedScope.mMin, _root_.Flock.Setup.ofCircuit, h22]
  have hform : _root_.Flock.ProvedScope.servedForm s.profile.files.tags
      (.tree (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table])) = .ok () := by
    simp [_root_.Flock.ProvedScope.servedForm, V.version, _root_.Flock.ProvedScope.coinsWhy]
  unfold afterOf _root_.Flock.Refusals.after
  dsimp only
  rw [V.scope, hsize, V.held, V.bound, hc, hform]
  rfl

/-- **`Plain.verify` accepts when its four steps do**: the sample comparison, the setup, `Flock.verify` and the
refusals after it. -/
theorem verify_of {p : Plain.Profile} {sample : Lean.Json} {record : String} {proofs : Array ByteArray}
    {spec : _root_.Flock.SessionSpec} {t : _root_.Flock.Stmt}
    (hD : Plain.sameSample (_root_.Flock.Witness.recordDraw record) (some (_root_.Flock.norm sample)) = true)
    (hs : Plain.setup p sample = .ok (spec, t))
    (hK : _root_.Flock.verify spec #[_root_.Flock.Setup.ofCircuit t] record proofs = .ok ())
    (hR : afterOf p sample t record = .ok ()) :
    Plain.verify p sample record proofs = .ok () := by
  unfold Plain.verify
  simp only [hs, bind, Except.bind, pure, Except.pure]
  rw [ite_eq_left hD, hK]
  exact hR

end FlockArgument

import Proofs.Constructions.Flock.Complete.Decodes
import Proofs.Constructions.Flock.Direct.SettlesRun
import Proofs.Constructions.Flock.Complete.Sample

/-!
# The verifier's accept of the honest run

`kernel_accepts`: `Flock.verify` accepts the honest record and proof files wherever no zerocheck outer coin is one.
`verifyWith_served`: a mode's verifier accepts a record written at a setting it serves where its check does.
-/

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open FlockDeploy (sha512)
open FlockComplete (Tape flat)
open _root_.Flock (V)
open Rounds (Message)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The honest session returned, sent every body and fits the frames, where the frames hold its files. -/
theorem session_ran (B : Built s t) (hfit : FramesFit s t) {w : Claims.Flock.Wit} (hw : Traced t w)
    (ρ : ByteArray × Tape) (ω : Live s) : Ran s (honestSession sha512 s t w ρ ω) where
  ok := session_returns B w ρ ω
  sends := session_sends B w hw ρ ω
  root := by rw [session_root_eq B w ρ ω]; rfl
  frames := hfit w hw ρ ω

/-- The recorded link points are the live coins', for any session's run. -/
theorem recordSess_points {first : Message} {n : ByteArray} {run : Session} {ω : Live s} (files : Array ByteArray) :
    (recordSess s (runBytes s first ω n run) files).points = linkPoints s ω := by
  show FlockComplete.JsonRT.ptsOf s.spec (FlockComplete.coinOf (Claims.toMsg _)) = _
  rw [runBytes_getD (by rw [turns_length]; omega)]
  unfold runByte honestAt coinAt linkPoints liveAnswers
  simp

/-- A repetition's stream is found under its name in the session a decoder reads of two repetitions' rounds. -/
theorem sessOf_stream {tg : _root_.Flock.Tags} (B : Stated tg s t) (rb : ByteArray)
    (pts : Array (Array _root_.Flock.F128)) (p0 p1 : ByteArray) (S : ℕ → Array _root_.Flock.Round) {r : ℕ} (hr : r < 2) :
    ∃ stream, (FlockComplete.JsonRT.sessOf s.spec _root_.Flock.Sha512.hash #[rb] pts #[S 0, S 1] #[p0, p1]).streams.find?
        (·.name == s!"{s.spec.tables[0]!}/rep{r}") = some stream ∧
      stream.rounds = (S r).map (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash) := by
  unfold FlockComplete.JsonRT.sessOf
  simp only [FlockComplete.JsonRT.repStreams_one B.tables, B.tables, List.zip_toArray, List.zip_cons_cons,
    List.zip_nil_right, List.map_toArray, List.map_cons, List.map_nil, List.find?_toArray,
    FlockComplete.JsonRT.streamRec]
  rcases (show r = 0 ∨ r = 1 by omega) with rfl | rfl <;> simp

/-- A recorded repetition's stream holds the prover's rounds, for any session's run whose recorded rounds are the
prover's. -/
theorem recordSess_stream {tg : _root_.Flock.Tags} (B : Stated tg s t) {m : Array ByteArray} (p0 p1 : ByteArray)
    {R : ℕ → Array _root_.Flock.Round}
    (hR : ∀ r < 2, (recordRounds s m r).map (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash) =
      (R r).map (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash)) {r : ℕ} (hr : r < 2) :
    ∃ stream, (recordSess s m #[p0, p1]).streams.find? (·.name == s!"{s.spec.tables[0]!}/rep{r}") = some stream ∧
      stream.rounds = (R r).map (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash) := by
  obtain ⟨stream, h, e⟩ := sessOf_stream B (m.getD 2 .empty) _ p0 p1 (recordRounds s m) hr
  exact ⟨stream, h, e.trans (hR r hr)⟩

/-- Each repetition's check returns the committed root, on the session decoded from the record: the verifier's
repetition mirrors the prover's (`Direct.plain_rep_mirrors`), so it reads the record's stream to its end. -/
theorem rep_accepts (B : Built s t)
    {w : Claims.Flock.Wit} (hw : Traced t w) (ρ : ByteArray × Tape) {first : Message}
    (hfirst : first.length = 8 * 320 - 1) {ω : Live s} (hω : ¬ outerOne s t ω) {r : ℕ} (hr : r < 2) :
    _root_.Flock.verifyRep s.spec (_root_.Flock.Setup.ofCircuit t) (levelsOf t) (honestSess s t w ρ ω first) 0 r
      (honestSession sha512 s t w ρ ω).files[r]! = .ok (honestRoot t w ρ) := by
  have hrb := runBytes_root (first := first) (ω := ω) (n := FlockComplete.fitBytes 32 ρ.1) (session_root_eq B w ρ ω)
  have hpts : (honestSess s t w ρ ω first).points = linkPoints s ω := recordSess_points _
  obtain ⟨stream, hfind, hsr⟩ := recordSess_stream B.stated ((honestSession sha512 s t w ρ ω).proofs.getD 0 .empty)
    ((honestSession sha512 s t w ρ ω).proofs.getD 1 .empty) (R := honestRounds s t w ρ ω)
    (fun r hr => rounds_recorded B w hw ρ first hfirst ω r hr) hr
  obtain ⟨hex, hfiles⟩ := session_files B w hw ρ ω
  obtain ⟨t', hrr, hm⟩ := Direct.plain_rep_mirrors B hw ρ hω hr
  have hreads : Direct.Reads (honestRounds s t w ρ ω r) stream.rounds := by
    intro j q h
    obtain ⟨hj, rfl⟩ := Array.getElem?_eq_some_iff.1 h
    obtain ⟨q', hq, hn, hc, hb⟩ := kept_agrees B w ρ ω r j hj (Nat.zero_le _)
    exact ⟨q', by rw [hsr]; exact hq, hn, hc, hb⟩
  rw [← hrr] at hreads
  obtain ⟨-, hsync, hrun⟩ := hm rfl
  replace hrun := hrun _ hreads
  obtain ⟨red, u₁, h₁, hrun⟩ := Direct.run_bind_ok hrun
  obtain ⟨sw, u₂, h₂, hrun⟩ := Direct.run_bind_ok hrun
  obtain ⟨op, u₃, h₃, h₄⟩ := Direct.run_bind_ok hrun
  rw [Verifier.plain_rep f128_comm f128_assoc s.spec _ (levelsOf t) 0 r]
  unfold Verifier.repCheck
  have e₁ : Verifier.streamOf s.spec r (honestSess s t w ρ ω first) = .ok stream := by
    have hf : (honestSess s t w ρ ω first).streams.find? (·.name == s!"{s.spec.tables[0]!}/rep{r}") = some stream :=
      hfind
    unfold Verifier.streamOf Verifier.repName
    rw [hf]
    rfl
  have e₂ : (_root_.Flock.Setup.ofCircuit t).extra (honestSess s t w ρ ω first).points = .ok (honestExtras s t ω) := by
    rw [hpts]; exact hex
  have e₃ : Verifier.plain.decode (Verifier.shapeOf Verifier.plain (_root_.Flock.Setup.ofCircuit t) (levelsOf t)
      (honestExtras s t ω).size) (honestSession sha512 s t w ρ ω).files[r]! = .ok (honestProof s t w ρ ω r) := by
    rw [Verifier.plain_decode, hfiles r hr]
    exact rep_decodes B w hw ρ ω r hr
  have e₄ : Verifier.plain.admit (_root_.Flock.Setup.ofCircuit t) (levelsOf t) (honestProof s t w ρ ω r) = .ok () := by
    show (if _ then _ else _) = _
    rw [rep_params B w hw ρ ω r hr]
    rfl
  have hstart : Verifier.startOf s.spec r stream =
      Direct.view stream.rounds (_root_.Flock.Transcript.init #[] (s.spec.domain s.spec.tables[0]! r).toUTF8) := rfl
  have hk : (t'.k != stream.rounds.size) = false := by
    rw [hsync, hsr, Array.size_map, hrr]
    simp
  have hcapped : ((honestProof s t w ρ ω r).cap.foldl (· ++ ·) ByteArray.empty !=
      (honestSess s t w ρ ω first).rootB[0]!) = false := by
    rw [show (honestProof s t w ρ ω r).cap.foldl (· ++ ·) ByteArray.empty = honestRoot t w ρ from
      rep_cap B w hw ρ ω r hr, ← hrb]
    show (!(_ == _)) = false
    rw [Bool.not_eq_false']
    exact FlockComplete.JsonRT.bytes_beq_self _
  rw [e₁, FlockComplete.ok_bind, e₂, FlockComplete.ok_bind, e₃, FlockComplete.ok_bind, e₄, FlockComplete.ok_bind, hstart]
  simp only [StateT.run]
  rw [h₁, FlockComplete.ok_bind, h₂, FlockComplete.ok_bind, h₃, FlockComplete.ok_bind, h₄]
  change (Verifier.consumed s.spec r stream (Direct.view stream.rounds t') >>= fun _ =>
    Verifier.rootOk Verifier.plain s.spec r (honestProof s t w ρ ω r) (honestSess s t w ρ ω first)) = _
  simp only [Verifier.consumed, Verifier.rootOk, Direct.view, id, hk, hcapped]
  rw [show (honestProof s t w ρ ω r).cap.foldl (· ++ ·) ByteArray.empty = honestRoot t w ρ from rep_cap B w hw ρ ω r hr]
  rfl

/-- `Flock.verify` accepts the honest record and proof files, where no zerocheck outer coin is one. -/
theorem kernel_accepts (B : Built s t) (V : Served s)
    {w : Claims.Flock.Wit} (hw : Traced t w) (ρ : ByteArray × Tape) {first : Message}
    (hfirst : first.length = 8 * 320 - 1) {ω : Live s} (hω : ¬ outerOne s t ω) :
    ∃ text, honestRecord s t w ρ ω first = .ok text ∧
      _root_.Flock.verify s.spec #[_root_.Flock.Setup.ofCircuit t] text (honestSession sha512 s t w ρ ω).files =
        .ok () := by
  obtain ⟨text, hrec, hd⟩ := bind_ok (record_decodes B V w hw ρ first hfirst ω)
  refine ⟨text, hrec, ?_⟩
  obtain ⟨hpub, hcount, hlist, hdig⟩ := sess_checks B w hw ρ first hfirst ω
  rw [_root_.Flock.verify_eq_verifyWith _ _ _ _ fun st hst => by
    obtain rfl := List.mem_singleton.1 (List.mem_toArray.1 hst)
    exact B.stated.named]
  refine FlockComplete.verifyWith_ok _ _ _ _ _ (by rw [B.stated.tables]; rfl)
    ((_root_.Flock.With.decodeWith_std _ _).trans hd) hpub (fun st hst => ?_) hcount hlist hdig fun i hi => ?_
  · obtain rfl := List.mem_singleton.1 hst
    exact B.sch
  · obtain rfl : i = 0 := by simpa using hi
    have hl : (FlockComplete.schedsOf #[_root_.Flock.Setup.ofCircuit t])[0]! = levelsOf t := by
      have h := B.levels
      simp [FlockComplete.schedsOf, _root_.Flock.Setup.ofCircuit, h]
    rw [hl]
    refine ⟨honestRoot t w ρ, ?_, ?_⟩
    · exact (_root_.Flock.With.verifyRepWith_std _ _ B.stated.named _ _ _ _ _).trans (rep_accepts B hw ρ hfirst hω (by omega))
    · exact (_root_.Flock.With.verifyRepWith_std _ _ B.stated.named _ _ _ _ _).trans (rep_accepts B hw ρ hfirst hω (by omega))

/-- The refusals a mode's verifier runs after its check, on a record (`Plain.verifyWith`'s last step). -/
def afterWith (zk : Bool) (tags : _root_.Flock.Witness.Inputs → _root_.Flock.Tags)
    (files : V _root_.Flock.Circuit → _root_.Flock.Witness.Inputs → V Unit) (p : Plain.Profile) (sample : Lean.Json)
    (t : _root_.Flock.Stmt) (record : String) : V Unit :=
  let i := p.files
  let parsed := _root_.Flock.ProvedScope.circuitOf (tags i) i.circuitFile i.tables
  let ks := if (tags i).hiddenOutputs then parsed else _root_.Flock.HmOut.parse (tags i) i.circuitFile i.tables
  _root_.Flock.Refusals.after (_root_.Flock.ProvedScope.checkOf parsed (tags i) zk i.publicFile i.count false false)
    zk false (tags i) i.tags #[(_root_.Flock.Setup.ofCircuit t).m] (some (_root_.Flock.norm sample)) (pure ())
    i.program parsed ks (i.program.map _root_.Flock.ProvedScope.programDigest) record (files ks i) zk i.publicFile
    i.count (some (.tree (_root_.Flock.Zk.coinSpec #[i.tags.table])))

/-- A mode's verifier accepts when its four steps do: the sample comparison, the setup, the mode's check and the
refusals after it. -/
theorem verifyWith_of {zk : Bool} {tags : _root_.Flock.Witness.Inputs → _root_.Flock.Tags}
    {check : _root_.Flock.SessionSpec → Array _root_.Flock.Setup → String → Array ByteArray → V Unit}
    {files : V _root_.Flock.Circuit → _root_.Flock.Witness.Inputs → V Unit} {p : Plain.Profile} {sample : Lean.Json}
    {record : String} {proofs : Array ByteArray} {spec : _root_.Flock.SessionSpec} {t : _root_.Flock.Stmt}
    {setup : Plain.Profile → Lean.Json → V (_root_.Flock.SessionSpec × _root_.Flock.Stmt)}
    (hD : Plain.sameSample (_root_.Flock.Witness.recordDraw record) (some (_root_.Flock.norm sample)) = true)
    (hs : setup p sample = .ok (spec, t))
    (hK : check spec #[_root_.Flock.Setup.ofCircuit t] record proofs = .ok ())
    (hR : afterWith zk tags files p sample t record = .ok ()) :
    Plain.verifyWith zk tags check files p sample record proofs setup = .ok () := by
  unfold Plain.verifyWith
  simp only [hs, bind, Except.bind, pure, Except.pure]
  rw [ite_eq_left hD, hK]
  exact hR

/-- **A mode's verifier accepts a record written at a setting it serves** where its check accepts the setup's statement,
of at least the size its claims cover. `hfiles` and `hform` are the two refusals only the masked mode makes. -/
theorem verifyWith_served {zk : Bool} {tags : _root_.Flock.Witness.Inputs → _root_.Flock.Tags}
    {check : _root_.Flock.SessionSpec → Array _root_.Flock.Setup → String → Array ByteArray → V Unit}
    {files : V _root_.Flock.Circuit → _root_.Flock.Witness.Inputs → V Unit}
    {setup : Plain.Profile → Lean.Json → V (_root_.Flock.SessionSpec × _root_.Flock.Stmt)}
    (B : Stated (tags s.profile.files) s t) (V : ServedAt (tags s.profile.files) zk s)
    (hver : _root_.Flock.ProvedScope.versionWhy s.profile.files.tags = none)
    (hm : _root_.Flock.ProvedScope.mMin zk ≤ t.m) (hs : setup s.profile s.sample = .ok (s.spec, t))
    (hfiles : files (_root_.Flock.ProvedScope.circuitOf (tags s.profile.files) s.profile.files.circuitFile
      s.profile.files.tables) s.profile.files = .ok ())
    (hform : zk = true → _root_.Flock.KsScope.checkOf (_root_.Flock.ProvedScope.circuitOf (tags s.profile.files)
      s.profile.files.circuitFile s.profile.files.tables) (tags s.profile.files) s.profile.files.publicFile
      s.profile.files.count (some (_root_.Flock.norm s.sample)) = .ok ())
    {m proofs : Array ByteArray} {text : String} (hrec : record s m proofs = .ok text)
    (hK : check s.spec #[_root_.Flock.Setup.ofCircuit t] text proofs = .ok ()) :
    Plain.verifyWith zk tags check files s.profile s.sample text proofs setup = .ok () := by
  refine verifyWith_of (record_sample B hrec) hs hK ?_
  have hsize : _root_.Flock.ProvedScope.sizesOk zk #[(_root_.Flock.Setup.ofCircuit t).m] = .ok () := by
    simp [_root_.Flock.ProvedScope.sizesOk, _root_.Flock.Setup.ofCircuit, Nat.not_lt.2 hm]
  have hserved : _root_.Flock.ProvedScope.servedForm s.profile.files.tags
      (.tree (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table])) = .ok () := by
    simp [_root_.Flock.ProvedScope.servedForm, hver, _root_.Flock.ProvedScope.coinsWhy]
  unfold afterWith _root_.Flock.Refusals.after
  dsimp only
  rw [B.tags.hidden]
  simp only [↓reduceIte]
  rw [V.scope, hsize, V.held, V.bound, record_check B V.written hrec, hfiles, hserved]
  cases zk
  · rfl
  · rw [hform rfl]; rfl

end FlockArgument

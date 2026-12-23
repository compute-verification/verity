import Proofs.Flock.Argument.Complete.Built
import Proofs.Flock.Claims.Complete.Files
import Proofs.Flock.Claims.DeployReads
import Proofs.Flock.Claims.Complete.Replay

/-!
# The honest session at Core's run

The honest session at a built setting (`Built`), at every witness, tape and live coins:

* `session_returns`: it returns its record and proof files.
* `honest_reps`: it is the level-0 commitment, the extra claims at the link points and two repetitions' runs
  (`honestRep`), each of which returns; its files are their proofs' encodings.
* `session_sends`: it sends the link message and one body per round of the schedule.
* `session_root`: its link message holds the committed root.

None of them reads the statement: they hold at every witness.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument FlockSoundness
open FlockDeploy (sha512 linkOf linkBody)
open FlockComplete (Tape val flat packed coinOf PS)
open FlockComplete.JsonRT
open _root_.Flock (F128 Proof Transcript Hashes V)

variable {s : Setting} {t : _root_.Flock.Stmt} (B : Built s t) (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (ω : Live s)

/-- The honest session is the deployed session program's run at the live coins, at SHA-512. -/
theorem session_go (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (ω : Live s) :
    honestSession sha512 s t w ρ ω =
      (FlockComplete.sessionP (FlockComplete.asksS (liveAnswers s ω)) (Hashes.ofSha512 _root_.Flock.Sha512.hash) s.spec
        #[_root_.Flock.Setup.ofCircuit t] (FlockComplete.tracesOf #[t] w) ρ.2).go #[] := by
  unfold honestSession FlockComplete.sessionS
  rw [FlockDeploy.hOf_sha512, show FlockDeploy.tabsOf #[t] = #[_root_.Flock.Setup.ofCircuit t] by
    simp [FlockDeploy.tabsOf]]

theorem honestCommit_ok : FlockComplete.commitP _root_.Flock.With.std (_root_.Flock.Setup.ofCircuit t).merkle
    ((levelsOf t).levels.getD 0 default) (packed (honestTrace t w) t.m) (ρ.2.salt 0 0 0) = .ok (honestCommit t w ρ) := by
  obtain ⟨cm, h⟩ := commitP_ok _root_.Flock.Sha512.hash (_root_.Flock.Setup.ofCircuit t).merkle
    ((levelsOf t).levels.getD 0 default) (packed (honestTrace t w) t.m) (ρ.2.salt 0 0 0)
  unfold honestCommit
  rw [h]
  rfl

theorem packs_eq (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) :
    ((#[0] : Array ℕ).map fun i => packed (FlockComplete.tracesOf #[t] w)[i]!
      (#[_root_.Flock.Setup.ofCircuit t] : Array _root_.Flock.Setup)[i]!.m)[0]! = packed (honestTrace t w) t.m := by
  simp [honestTrace, _root_.Flock.Setup.ofCircuit]

include B

theorem honestExtras_ok : (_root_.Flock.Setup.ofCircuit t).extra (linkPoints s ω) = .ok (honestExtras s t ω) := by
  obtain ⟨e, h⟩ := extraClaims_ok t B.stated.regions_fit (linkPoints s ω)
  have h' : (_root_.Flock.Setup.ofCircuit t).extra (linkPoints s ω) = .ok e := h
  unfold honestExtras
  rw [h']
  rfl

/-- **A repetition returns**, from any sends. -/
theorem runRep_ok (r : ℕ) (l : Array Hash.Msg) :
    ∃ p t' l', runRep s t w ρ ω r l = (.ok (p, t'), l') := by
  obtain ⟨⟨p, t'⟩, l', e, -⟩ := repP_tot (liveAnswers s ω) _root_.Flock.Sha512.hash t B.wf.1.hk6 B.wf.1.hk B.stated.slots
    (levelsOf t) (honestTrace t w) (packed (honestTrace t w) t.m) (honestCommit t w ρ) (honestExtras s t ω)
    (ρ.2.salt 0 r) (ρ.2.nonce 0 r)
    (_root_.Flock.Transcript.init #[] (s.spec.domain s.spec.tables[0]! r).toUTF8) l
  exact ⟨p, t', l', e⟩

/-- Repetition `r`'s run in the honest session returns its proof and rounds, with the sends before the next. -/
theorem honestRep_ok (r : ℕ) : ∃ t', honestRep s t w ρ ω r = (.ok (honestProof s t w ρ ω r, t'),
    sendsBefore s t w ρ ω (r + 1)) ∧ t'.rounds = honestRounds s t w ρ ω r := by
  obtain ⟨p, t', l', e⟩ := runRep_ok B w ρ ω r (sendsBefore s t w ρ ω r)
  have e' : honestRep s t w ρ ω r = (.ok (p, t'), l') := e
  refine ⟨t', ?_, ?_⟩
  · unfold honestProof
    show honestRep s t w ρ ω r = (_, (runRep s t w ρ ω r (sendsBefore s t w ρ ω r)).2)
    rw [e', e]
    rfl
  · unfold honestRounds
    rw [e']
    rfl

/-- **The honest session returns.** -/
theorem session_returns : ∃ record proofs, (honestSession sha512 s t w ρ ω).1 = .ok (record, proofs) := by
  suffices h : Runs (FlockComplete.sessionP (FlockComplete.asksS (liveAnswers s ω))
      (Hashes.ofSha512 _root_.Flock.Sha512.hash) s.spec #[_root_.Flock.Setup.ofCircuit t]
      (FlockComplete.tracesOf #[t] w) ρ.2) #[] fun _ _ => True by
    obtain ⟨⟨record, proofs⟩, bodies, e, -⟩ := h
    exact ⟨record, proofs, by rw [session_go, e]⟩
  unfold FlockComplete.sessionP
  refine Runs.bind (Q := fun schs l => schs = #[levelsOf t] ∧ l = #[]) (Runs.mapM_singleton _ _ ?_) fun schs l hq => ?_
  · have h := B.levels
    simp only [_root_.Flock.Setup.ofCircuit, h]
    exact Runs.pure ⟨rfl, rfl⟩
  obtain ⟨rfl, rfl⟩ := hq
  dsimp only
  refine Runs.bind (Q := fun cms l => cms = #[honestCommit t w ρ] ∧ l = #[]) ?_ fun cms l hq => ?_
  · rw [show Array.range (#[_root_.Flock.Setup.ofCircuit t] : Array _root_.Flock.Setup).size = #[0] from rfl]
    refine Runs.mapM_singleton _ _ ⟨honestCommit t w ρ, #[], ?_, rfl, rfl⟩
    rw [commitP_pureS]
    rw [packs_eq]
    exact congrArg (·, _) (honestCommit_ok w ρ)
  obtain ⟨rfl, rfl⟩ := hq
  refine Runs.bind (Q := fun c1 _ => c1 = coinOf (liveAnswers s ω 0)) (Runs.of_go (link_go _ _ _ _) rfl)
    fun c1 l hq => ?_
  subst hq
  refine Runs.bind (Q := fun _ _ => True) (Runs.forIn_array _ _ (fun _ _ => True) ?_ trivial) fun b l _ => ?_
  · rintro ⟨i, r, name⟩ hmem ⟨ss, ps⟩ l -
    have hi : i = 0 := by
      rw [repStreams_one B.stated.tables] at hmem
      simp at hmem
      omega
    subst hi
    dsimp only
    refine Runs.bind (Q := fun ex _ => ex = honestExtras s t ω) ⟨_, l, ?_, rfl⟩ fun ex l hq => ?_
    · rw [monadLift_go]
      show ((_root_.Flock.Setup.ofCircuit t).extra (linkPoints s ω), l) = _
      rw [honestExtras_ok B ω]
    subst ex
    refine Runs.bind (Q := fun _ _ => True) ?_ fun pt l _ => ?_
    · obtain ⟨p, t', l', e'⟩ := runRep_ok B w ρ ω r l
      refine ⟨(p, t'), l', ?_, trivial⟩
      rw [show Array.range (#[_root_.Flock.Setup.ofCircuit t] : Array _root_.Flock.Setup).size = #[0] from rfl, packs_eq]
      exact e'
    obtain ⟨p, t⟩ := pt
    exact Runs.pure ⟨_, rfl, trivial⟩
  obtain ⟨ss, ps⟩ := b
  dsimp only
  obtain ⟨hc, hh⟩ := B.stated.helloOf_ok
  refine Runs.bind (Q := fun _ _ => True) ?_ fun rec l _ => Runs.pure trivial
  obtain ⟨record, e⟩ := recordJson_returns _root_.Flock.Sha512.hash s.spec
    (Array.map (fun c => flat c.cap) #[honestCommit t w ρ]) (linkPoints s ω) ss ps hh l
  exact ⟨record, l, by simpa [linkPoints, ptsOf] using e, trivial⟩

/-- **The honest session is its two repetitions**: it ends with the sends after repetition 1, and its files are the
repetitions' proofs, encoded. -/
theorem honest_reps : (honestSession sha512 s t w ρ ω).2 = sendsBefore s t w ρ ω 2 ∧
    ∀ r < 2, (honestSession sha512 s t w ρ ω).files[r]! =
      FlockVBridge.Family.encodeProof (FlockComplete.shapeOf (_root_.Flock.Setup.ofCircuit t) (levelsOf t)
        (honestExtras s t ω).size) (honestProof s t w ρ ω r) := by
  obtain ⟨record, proofs, hok⟩ := session_returns B w ρ ω
  have hgo := session_go s t w ρ ω
  obtain ⟨bodies, hrun⟩ : ∃ bodies, honestSession sha512 s t w ρ ω = (.ok (record, proofs), bodies) :=
    ⟨_, Prod.ext hok rfl⟩
  rw [hrun] at hgo ⊢
  rw [← FlockDeploy.hOf_sha512] at hgo
  obtain ⟨sch, cm, e, hsch, hcm, he, p₀, t₀, l₁, p₁, t₁, h₀, h₁, hfiles⟩ :=
    sessionP_reps_keyed sha512 (liveAnswers s ω) B.stated.tables (_root_.Flock.Setup.ofCircuit t) _ _ hgo.symm
  rw [FlockDeploy.hOf_sha512] at hcm h₀ h₁
  obtain rfl : sch = levelsOf t := Option.some.inj (hsch.symm.trans B.levels)
  obtain rfl : cm = honestCommit t w ρ := Except.ok.inj (hcm.symm.trans (honestCommit_ok w ρ))
  obtain rfl : e = honestExtras s t ω := Except.ok.inj (he.symm.trans (honestExtras_ok B ω))
  have e₀ : honestRep s t w ρ ω 0 = (.ok (p₀, t₀), l₁) := h₀
  have hs1 : sendsBefore s t w ρ ω 1 = l₁ := congrArg Prod.snd e₀
  have e₁ : honestRep s t w ρ ω 1 = (.ok (p₁, t₁), bodies) := by
    unfold honestRep
    rw [hs1]
    exact h₁
  have hp0 : honestProof s t w ρ ω 0 = p₀ := by unfold honestProof; rw [e₀]; rfl
  have hp1 : honestProof s t w ρ ω 1 = p₁ := by unfold honestProof; rw [e₁]; rfl
  refine ⟨(congrArg Prod.snd e₁).symm, fun r hr => ?_⟩
  dsimp only at hfiles
  rcases (show r = 0 ∨ r = 1 by omega) with rfl | rfl
  · rw [hp0]
    simp [Session.files, Session.proofs, hfiles]
  · rw [hp1]
    simp [Session.files, Session.proofs, hfiles]

/-- **The session's files and extra claims**. -/
theorem session_files :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s),
      (_root_.Flock.Setup.ofCircuit t).extra (linkPoints s ω) = .ok (honestExtras s t ω) ∧
        ∀ r < 2, (honestSession sha512 s t w ρ ω).files[r]! =
          FlockVBridge.Family.encodeProof (FlockComplete.shapeOf (_root_.Flock.Setup.ofCircuit t) (levelsOf t)
            (honestExtras s t ω).size) (honestProof s t w ρ ω r) := fun w _ ρ ω => ⟨honestExtras_ok B ω, (honest_reps B w ρ ω).2⟩

/-! ## The sends -/

omit B in
/-- The table game's Ligerito coins are the executable's schedule's: `k0 + 5` rounds and eleven a recursive level. -/
theorem ligeritoCoins_length {m : ℕ} {a : FlockSoundness.Accounting.Schedule} {b : _root_.Flock.Schedule}
    (ha : FlockSoundness.Accounting.fast100 m = some a) (hb : _root_.Flock.fast100 m = some b) :
    (ligeritoCoins a).length = b.k0 + 5 + 11 * (b.levels.size - 1) := by
  have key : ∀ m : Fin 40, ∀ a ∈ FlockSoundness.Accounting.fast100 m.val, ∀ b ∈ _root_.Flock.fast100 m.val,
      decide ((ligeritoCoins a).length = b.k0 + 5 + 11 * (b.levels.size - 1)) = true := by decide +kernel
  exact of_decide_eq_true (key ⟨m, FlockComplete.Replay.fast100_lt hb⟩ a ha b hb)

/-- **The plan's length** is the rounds of one repetition. -/
theorem plan_length : s.schedule.plan.length = (3 + (t.m - 6)) + (3 + (t.c.kLog - 6)) +
    (2 + (s.spec.points * t.regions.size) + 1) + ((levelsOf t).k0 + 5 + 11 * ((levelsOf t).levels.size - 1)) := by
  obtain ⟨rounds, hr, hplan⟩ := B.plan
  obtain ⟨sch, rounds', hs, hr', e⟩ := B.agrees
  obtain rfl := Option.some.inj (hr.symm.trans hr')
  rw [hplan, ← e]
  simp only [repCoins, zerocheckCoins, lincheckCoins, openingCoins, List.length_append, List.length_replicate,
    List.length_cons, List.length_nil, ligeritoCoins_length hs B.levels]
  omega

/-- **A repetition sends one body per entry of the plan.** -/
theorem rep_sends (r : ℕ) :
    (sendsBefore s t w ρ ω (r + 1)).size = (sendsBefore s t w ρ ω r).size + s.schedule.plan.length := by
  obtain ⟨t', h, -⟩ := honestRep_ok B w ρ ω r
  have hc := FlockComplete.Replay.repP_count (liveAnswers s ω) _root_.Flock.Sha512.hash (_root_.Flock.Setup.ofCircuit t)
    (levelsOf t) _ _ _ _ _ _ (by have := B.size.1; show 14 ≤ t.m; omega) B.levels _ _ h
  have hx : (honestExtras s t ω).size = s.spec.points * t.regions.size := by
    rw [FlockComplete.JsonRT.extraClaims_size (honestExtras_ok B ω)]
    simp [linkPoints, ptsOf, Nat.mul_comm]
  rw [hc, plan_length B, hx]
  rfl

theorem sendsBefore_size (r : ℕ) : (sendsBefore s t w ρ ω r).size = 1 + r * s.schedule.plan.length := by
  induction r with
  | zero => simp [sendsBefore]
  | succ r ih => rw [rep_sends B, ih]; ring

/-- **The honest session sends the link message and one body per round**. -/
theorem session_sends :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s),
      (honestSession sha512 s t w ρ ω).2.size = 1 + (rounds s).length := fun w _ ρ ω => by
  rw [(honest_reps B w ρ ω).1, sendsBefore_size B, rounds_length]

/-! ## The root -/

/-- The sends before a repetition begin with the link message. -/
theorem sendsBefore_first (r : ℕ) :
    (sendsBefore s t w ρ ω r)[0]? = some (linkBody [honestRoot t w ρ] [ByteArray.empty]) := by
  induction r with
  | zero => rfl
  | succ r ih =>
    obtain ⟨t', h, -⟩ := honestRep_ok B w ρ ω r
    obtain ⟨rs, bs, -, hl, -⟩ := Rec.go (repP_rec (liveAnswers s ω) _root_.Flock.Sha512.hash _ _ _ _ _ _ _ _) h
    have : (sendsBefore s t w ρ ω (r + 1)).toList[0]? = (sendsBefore s t w ρ ω r)[0]? := by
      rw [hl, List.getElem?_append_left (by rw [Array.length_toList, sendsBefore_size B]; omega), Array.getElem?_toList]
    rwa [Array.getElem?_toList, ih] at this

/-- The committed root is non-empty and under `2^64` bytes. -/
theorem root_size : 0 < (honestRoot t w ρ).size ∧ (honestRoot t w ρ).size < 2 ^ 64 := by
  have h := honestCommit_ok (t := t) w ρ
  unfold _root_.Flock.With.std at h
  rw [← FlockDeploy.hOf_sha512] at h
  exact FlockComplete.Replay.commitP_cap FlockDeploy.out64_sha512 B.stated.registered B.levels h

theorem session_root_eq : (honestSession sha512 s t w ρ ω).root = some (honestRoot t w ρ) := by
  unfold Session.root
  rw [(honest_reps B w ρ ω).1, sendsBefore_first B]
  simp only [Option.bind_some]
  rw [FlockComplete.linkOf_linkBody (by simp) (by simp) (by simpa using (root_size B w ρ).2) (by simp)]
  rfl

/-- **The honest session's link message holds the committed root**. -/
theorem session_root :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s),
      (honestSession sha512 s t w ρ ω).root = some (honestRoot t w ρ) := fun w _ ρ ω => session_root_eq B w ρ ω

/-! ## The proofs' fields -/

/-- **A repetition's proof carries the committed cap and the pinned PCS parameters.** -/
theorem proof_fields (r : ℕ) : (honestProof s t w ρ ω r).cap = (honestCommit t w ρ).cap ∧
    (honestProof s t w ρ ω r).params = _root_.Flock.pcsParams (_root_.Flock.Setup.ofCircuit t).merkle (levelsOf t) := by
  obtain ⟨t', h, -⟩ := honestRep_ok B w ρ ω r
  have k := Ret.go (repP_fields (liveAnswers s ω) _root_.Flock.Sha512.hash (_root_.Flock.Setup.ofCircuit t) (levelsOf t)
    (honestTrace t w) (packed (honestTrace t w) t.m) (honestCommit t w ρ) (honestExtras s t ω) (ρ.2.salt 0 r)
    (ρ.2.nonce 0 r) (_root_.Flock.Transcript.init #[] (s.spec.domain s.spec.tables[0]! r).toUTF8)) h
  exact k

/-- **A repetition's proof names the pinned PCS parameters.** -/
theorem rep_params :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ∀ r < 2,
      ((honestProof s t w ρ ω r).params != _root_.Flock.pcsParams (_root_.Flock.Setup.ofCircuit t).merkle (levelsOf t)) =
        false := fun w _ ρ ω r _ => by
  rw [(proof_fields B w ρ ω r).2]
  exact FlockVBridge.Family.pcs_bne_self _

/-- **A repetition's proof opens the committed root.** -/
theorem rep_cap :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ∀ r < 2,
      flat (honestProof s t w ρ ω r).cap = honestRoot t w ρ := fun w _ ρ ω r _ => by
  rw [(proof_fields B w ρ ω r).1]
  rfl

end FlockArgument

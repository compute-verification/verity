import Proofs.Flock.Argument.Masked.Session
import Proofs.Flock.Argument.Masked.Reading

/-!
# The honest masked prover is accepted, and masked completeness at Core's run

* `stated_of_fitted`: a masked setting's statement, in the form the record's lemmas read (`Stated`).
* `honest_masked`: outside `RefusedZk`, the honest masked session at Core's coins: it returns, sends the link message and
  one body a round, its files fit the frames, its rounds draw the plan, and each repetition's check returns the committed
  root on any recorded session that holds them (`HonestAt`).
* `sends_refusing`: outside `OuterOneZk` the honest prover that refuses an outer coin `1` (`honestReplyZkR`) sends the
  pure session's messages along its run.
* `accepts_off`: **outside `RefusedZk` Core's run of `Masked.protocol s` against `honestReplyZkR` is accepted**
  (`accepts_off_pure`: against the pure session's replies too).
* `complete_of_masked_fitted`: **masked completeness at Core's run** for `honestReplyZkR`, within `δZk t`.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument
open FlockDeploy (sha512 out64_sha512 hOf_sha512 tabsOf linkBody)
open FlockComplete FlockComplete.ZkTables FlockComplete.JsonRT
open FlockSoundness.Discharge (ZkView.encZk)
open _root_.Flock (V Hashes Setup)
open Rounds (Message)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The masked session is causal. -/
theorem causal_masked (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ω : TapeZk) : Causal fun A => sessionSZk H A s.spec #[t] w ω :=
  causal_of_sim (x := (sessionPZk asks Hashes.pi s.spec (tabsOf #[t]) (MaskRank.masksOf #[t]) (tracesOf #[t] w) ω).run)
    H (g := id) fun A => by
      obtain ⟨bs, h1, h2⟩ := sessionPZk_sim H A s.spec (tabsOf #[t]) (MaskRank.masksOf #[t]) (tracesOf #[t] w) ω #[]
      unfold sessionSZk
      rw [h2]
      simpa using h1.symm

/-! ## The statement -/

/-- The masked tags are of the plain circuit profile's class, and name the profile's table. -/
theorem masked_tags (hT : PlainTags s.profile.files.tags) :
    PlainTags (Verity.Flock.Masked.tags s.profile.files) :=
  ⟨hT.hidden, hT.hm96, hT.leaf, hT.untyped, hT.flat, hT.retain⟩

/-- **A masked setting's statement**, in the form the record's lemmas read. -/
theorem stated_of_masked {p : Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    (h : Verity.Flock.Masked.setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hg : Claims.Json.Good s.sample)
    (ht : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) :
    Stated (Verity.Flock.Masked.tags s.profile.files) s t := by
  obtain ⟨hst, hspec, -⟩ := masked_setupHidden hT hc ht
  rw [zkCoins_toExec hc] at hst
  refine ⟨masked_tags hT, rfl, hst, hspec, ?_, hg⟩
  change settingWith Verity.Flock.Masked.ops p sample bound = .ok s at h
  unfold settingWith at h
  obtain ⟨⟨spec, t'⟩, -, h⟩ := FlockSoundness.except_bind_ok h
  obtain ⟨hello, hhello, h⟩ := FlockSoundness.except_bind_ok h
  split at h
  · obtain rfl := Except.ok.inj h
    exact hhello
  · cases h

/-- A masked statement pins no outputs. -/
theorem masked_pinned (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1)
    (ht : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) :
    _root_.Flock.HmRow.pinnedCount t.c.metaJ = 0 := by
  unfold Verity.Flock.Masked.setup Plain.setupWith at ht
  obtain ⟨⟨spec', sts⟩, hs, h⟩ := FlockSoundness.except_bind_ok ht
  have hh : (Verity.Flock.Masked.tags s.profile.files).hiddenOutputs = true := hT.hidden
  have hm : (Verity.Flock.Masked.tags s.profile.files).hm96Rows = true := hT.hm96
  have hr := setupTables_of_setup hh hm hs
  obtain ⟨t', -, rfl, rfl⟩ := setupHidden_of_setup hh hm hc hs
  have key : ∀ b : Bool, (if b = true then (pure (t'.spec, t') : V (_root_.Flock.SessionSpec × _root_.Flock.Stmt))
      else (throw "different proof dimensions" : V PUnit) >>= fun _ => pure (t'.spec, t')) = .ok (s.spec, t) →
      (t'.spec, t') = (s.spec, t) := fun b hb => by
    cases b
    · cases hb
    · exact Except.ok.inj hb
  obtain ⟨-, rfl⟩ := Prod.mk.inj (key _ h)
  exact FlockSoundness.Discharge.HiddenExec.setupTables_pinnedH hh hr 0 (by simp)

/-! ## The honest session at Core's coins -/

/-- The shape a masked repetition's file is encoded at. -/
abbrev shapeOf' (s : Setting) (t : _root_.Flock.Stmt) (sch : _root_.Flock.Schedule) : _root_.Flock.Shape :=
  shapeZk (Setup.ofCircuit t) sch (s.spec.points * t.regions.size)

/-- **What the honest masked session is** at live coins `ω`: with the schedule `sch`, the root `rb`, and repetition `r`'s
rounds `R r` and file `b r`. -/
structure HonestAt (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (run : Session) (sch : _root_.Flock.Schedule)
    (tPad : ℕ) (rb : ByteArray) (R : ℕ → Array _root_.Flock.Round) (b : ℕ → ByteArray) : Prop where
  schedule : _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad)
  returns : ∃ rec, run.1 = .ok (rec, #[b 0, b 1])
  size : run.2.size = 1 + 2 * s.schedule.plan.length
  link : run.2[0]? = some (linkBody [rb] [ByteArray.empty])
  root : 0 < rb.size ∧ rb.size < 2 ^ 64
  file : ∀ r < 2, (b r).size ≤ Verity.Flock.Masked.proofBytes (shapeOf' s t sch) tPad
  counts : ∀ r < 2, (R r).toList.map (·.n) = s.schedule.plan
  sends : ∀ r < 2, ∀ (k : ℕ) (hk : k < (R r).size), ∃ a,
    run.2[1 + (r * s.schedule.plan.length + k)]? = some a ∧
      RoundIs (liveAnswers s ω) (1 + (r * s.schedule.plan.length + k)) a (R r)[k]
  accepts : ∀ r < 2, ∀ (sess : _root_.Flock.RunRecord) (stream : _root_.Flock.StreamRec),
    sess.streams.find? (·.name == s!"{s.spec.tables[0]!}/rep{r}") = some stream →
    stream.rounds = (R r).map (roundRec s.spec _root_.Flock.Sha512.hash) → sess.points = linkPoints s ω →
    sess.rootB[0]! = rb →
      _root_.Flock.Zk.verifyRepWith (Hashes.ofSha512 _root_.Flock.Sha512.hash : Hashes V) s.spec (Setup.ofCircuit t) sch
        tPad sess 0 r (b r) = .ok rb

set_option maxHeartbeats 1000000 in
/-- **Outside `RefusedZk` the honest masked session is `HonestAt`.** -/
theorem honest_masked {tg : _root_.Flock.Tags} (B : Stated tg s t)
    (hpin : _root_.Flock.HmRow.pinnedCount t.c.metaJ = 0) (hG : CountsFit s ∧ RankReads s t)
    {sch : _root_.Flock.Schedule} {tPad : ℕ} (hs : _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad))
    (hplan : s.schedule.plan = planZk t sch (2 + s.spec.points * t.regions.size)) {w : Claims.Flock.Wit}
    (hw : Traced t w) (tape : TapeZk) {ω : Live s} (hω : ¬ RefusedZk s t ω) :
    ∃ rb R b, HonestAt s t ω (sessionSZk sha512 (liveAnswers s ω) s.spec #[t] w tape) sch tPad rb R b := by
  have h64 := out64_sha512
  obtain ⟨h1, h2⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range hs
  have hT := tableT_of_traced B hpin h1 h2 hw
  have hk6 : 6 ≤ t.c.kLog := (FlockSoundness.Discharge.HiddenExec.setupHidden_wf B.hidden).1.hk6
  -- the session's inputs
  have hcoin : ∀ j, coinOf (Claims.coinSeq (coinsR s ω) j).bytes = coinOf (liveAnswers s ω j) := fun j => by
    funext a
    rw [coinOf_bytes, coinsR_at hG.1]
    rfl
  have hpts : ptsOf s.spec (coinOf (Claims.coinSeq (coinsR s ω) 0).bytes) = linkPoints s ω := by
    unfold linkPoints
    rw [hcoin]
  obtain ⟨e, he⟩ := extraClaims_ok t B.regions_fit (linkPoints s ω)
  replace he : (Setup.ofCircuit t).extra (linkPoints s ω) = .ok e := he
  have hx : e.size = s.spec.points * t.regions.size := by
    rw [FlockComplete.JsonRT.extraClaims_size he]
    simp [linkPoints, ptsOf, Nat.mul_comm]
  have hx' : e.size ≤ 2048 := by
    have := B.regions_le
    rw [hx, B.points]
    omega
  obtain ⟨cm, hcm⟩ := commitPZk_ok (Claims.hOf sha512) (Setup.ofCircuit t).merkle (sch.levels.getD 0 default) tPad
    (packed (traceOf t w.hid.toArray 0) (Setup.ofCircuit t).m) (tape.extra 0) (tape.lanePad 0) (tape.salt 0 0 0)
  let ic : ℕ → InnerCommit := fun r => (innerCommitP_ok (Claims.hOf sha512)
    (padsOf tape 0 r (_root_.Flock.Zk.PadLayout.new (Setup.ofCircuit t).m (Setup.ofCircuit t).kLog sch.k0))
    (tape.innerSalt 0 r)).choose
  have hin : ∀ q, RepIn sha512 t (traceOf t w.hid.toArray 0) tape 0 (sch, tPad) cm (linkPoints s ω) e q (ic q) :=
    fun q => ⟨hs, hcm, fun a ha => by
      obtain ⟨j, -, rfl⟩ := Array.mem_map.1 ha
      simp only [Array.size_map, Array.size_range]
      rw [B.spec_eq]
      rfl, he, (innerCommitP_ok _ _ _).choose_spec⟩
  have hplan' : s.schedule.plan = planZk t sch (2 + e.size) := by rw [hx]; exact hplan
  have hlen := plan_length hs hk6 hplan'
  have hco : ∀ q < 2, CoinsT t (sch, tPad) e (coinsR s ω) (repAt s q) := fun q hq =>
    coinsT_live hs hk6 hplan' hx hG hω hq
  obtain ⟨hr1, hr0⟩ := maskRankT_live hG.1 hω
  -- repetition 0
  let l₀ : Array Hash.Msg := #[linkBody [flat cm.cap] [ByteArray.empty]]
  have hl0 : l₀.size = repAt s 0 := by simp [l₀, repAt]
  obtain ⟨⟨p₀, t₀⟩, l₁, hgo0⟩ := (runsRest sha512 L0.proverRuns L0.lanes L0.verifier h64 t _ hT tape 0
    (s.spec.domain s.spec.tables[0]! 0).toUTF8 (coinsR s ω) (sch, tPad) cm _ e 0 (ic 0) (hin 0) (by omega)).1 l₀ #[]
    (by simp [l₀]) (by rw [hl0]; exact hco 0 (by omega)) (by rw [hl0]; exact hr0)
  obtain ⟨-, -, -, hsz0, bs0, hb0, hrec0⟩ := rep_fields h64 hT (hin 0) (by omega) hgo0
  have hl1 : l₁.size = repAt s 1 := by
    have h := congrArg List.length hb0
    rw [List.length_append, Array.length_toList, Array.length_toList, ← Recs.length_eq hrec0, Array.length_toList,
      hsz0, hl0] at h
    rw [h, ← hlen]
    unfold repAt
    omega
  have hpr : MaskRank.roundPoints t.m t.c.kLog t₀.rounds = MaskRank.claimsAt t (coinsR s ω) (repAt s 0) := by
    rw [← hl0]
    exact repT_points sha512 (coinsR s ω) t _ tape 0 _ (sch, tPad) cm e 0 (ic 0) #[] _ (by omega) hgo0
      (by rw [hsz0]; exact repRoundsT_ge _ _ _)
  -- repetition 1
  obtain ⟨⟨p₁, t₁⟩, l₂, hgo1⟩ := (runsRest sha512 L0.proverRuns L0.lanes L0.verifier h64 t _ hT tape 0
    (s.spec.domain s.spec.tables[0]! 1).toUTF8 (coinsR s ω) (sch, tPad) cm _ e 1 (ic 1) (hin 1) (by omega)).1 l₁
    (MaskRank.roundPoints t.m t.c.kLog t₀.rounds) (by rw [hl1]; unfold repAt; omega)
    (by rw [hl1]; exact hco 1 (by omega)) (by rw [hl1, hpr]; exact hr1)
  obtain ⟨-, -, -, hsz1, bs1, hb1, hrec1⟩ := rep_fields h64 hT (hin 1) (by omega) hgo1
  have hl2 : l₂.size = 1 + 2 * s.schedule.plan.length := by
    have h := congrArg List.length hb1
    rw [List.length_append, Array.length_toList, Array.length_toList, ← Recs.length_eq hrec1, Array.length_toList,
      hsz1, hl1] at h
    rw [h, ← hlen]
    unfold repAt
    omega
  -- the session
  obtain ⟨own, kvs, hown, hm, hkv, hco', hg⟩ := B.hello_obj
  obtain ⟨hz, hc, -⟩ := canon_ok _ hg
  obtain ⟨rec, hrun⟩ := session_run sha512 B.tables B.coinTree (B.hello.trans (congrArg Except.ok hown)) hc
    (w := w) (tape := tape) (r := coinsR s ω) (v := (sch, tPad)) (cm := cm) (e := e) (ic := ic)
    (fun q => by rw [hpts]; exact hin q) hgo0 hgo1
  have hsess : sessionSZk sha512 (liveAnswers s ω) s.spec #[t] w tape =
      sessionSZk sha512 (fun j => (Claims.coinSeq (coinsR s ω) j).bytes) s.spec #[t] w tape := by
    unfold sessionSZk
    rw [asks_live hG.1]
  rw [hsess, hrun]
  -- each repetition is accepted
  have hacc : ∀ r < 2, ∀ (sess : _root_.Flock.RunRecord) (stream : _root_.Flock.StreamRec),
      sess.streams.find? (·.name == s!"{s.spec.tables[0]!}/rep{r}") = some stream →
      stream.rounds = (if r = 0 then t₀.rounds else t₁.rounds).map (roundRec s.spec _root_.Flock.Sha512.hash) →
      sess.points = linkPoints s ω → sess.rootB[0]! = flat cm.cap →
        _root_.Flock.Zk.verifyRepWith (Hashes.ofSha512 _root_.Flock.Sha512.hash : Hashes V) s.spec (Setup.ofCircuit t)
          sch tPad sess 0 r (if r = 0 then ZkView.encZk (shapeZk (Setup.ofCircuit t) sch e.size) p₀
            else ZkView.encZk (shapeZk (Setup.ofCircuit t) sch e.size) p₁) = .ok (flat cm.cap) := by
    intro r hr sess stream hf hrd hp hrt
    rw [← hOf_sha512] at hrd ⊢
    rcases (show r = 0 ∨ r = 1 by omega) with rfl | rfl
    · exact rep_accepts h64 hT (hin 0) hx' (by omega) (by rw [hl0]; unfold repAt; omega)
        (by rw [hl0]; exact hco 0 (by omega)) rfl hgo0 hf hrd hp hrt
    · exact rep_accepts h64 hT (hin 1) hx' (by omega) (by rw [hl1]; unfold repAt; omega)
        (by rw [hl1]; exact hco 1 (by omega)) rfl hgo1 hf hrd hp hrt
  have hbytes : ∀ r < 2, FlockSoundness.Refine.AllRetained
      ((if r = 0 then t₀.rounds else t₁.rounds).map (roundRec s.spec _root_.Flock.Sha512.hash)) := by
    intro r _ i hi
    rw [getElem!_pos _ i hi, Array.getElem_map]
    exact ⟨_, rfl⟩
  have hcnt : ∀ r < 2, (if r = 0 then t₀.rounds else t₁.rounds).toList.map (·.n) = s.schedule.plan := by
    intro r hr
    obtain ⟨stream, hf, hrd⟩ := sessOf_stream B (flat cm.cap) (linkPoints s ω) .empty .empty
      (fun r => if r = 0 then t₀.rounds else t₁.rounds) hr
    have h := hacc r hr _ stream hf hrd rfl rfl
    have hstd := (_root_.Flock.With.zk_verifyRepWith_std s.spec _ B.named sch tPad
      (sessOf s.spec _root_.Flock.Sha512.hash #[flat cm.cap] (linkPoints s ω) #[t₀.rounds, t₁.rounds]
        #[.empty, .empty]) 0 r _).symm.trans h
    have := rep_counts_of_accept hs hstd hf he (by rw [hrd]; exact hbytes r hr)
    rw [hrd] at this
    rw [hplan', ← this]
    simp [roundRec, Function.comp_def]
  have hb : ∀ r, (if r = 0 then ZkView.encZk (shapeZk (Setup.ofCircuit t) sch e.size) p₀
      else ZkView.encZk (shapeZk (Setup.ofCircuit t) sch e.size) p₁) =
      ZkView.encZk (shapeZk (Setup.ofCircuit t) sch e.size) (if r = 0 then p₀ else p₁) := fun r => by split <;> rfl
  refine ⟨flat cm.cap, fun r => if r = 0 then t₀.rounds else t₁.rounds,
    fun r => if r = 0 then ZkView.encZk (shapeZk (Setup.ofCircuit t) sch e.size) p₀
      else ZkView.encZk (shapeZk (Setup.ofCircuit t) sch e.size) p₁,
    ⟨hs, ⟨rec, rfl⟩, hl2, ?_, ?_, ?_, hcnt, ?_, hacc⟩⟩
  · show l₂[0]? = _
    rw [← Array.getElem?_toList, hb1, hb0]
    rfl
  · have hmk : (Setup.ofCircuit t).merkle = _root_.Flock.MerkleScheme.hm96Sha512 := B.leaves
    rw [hmk] at hcm
    exact commitPZk_cap (hOf_size h64) h1 h2 hs hcm
  · intro r hr
    have hsh : shapeOf' s t sch = shapeZk (Setup.ofCircuit t) sch e.size := by unfold shapeOf'; rw [hx]
    rw [hsh]
    have f0 := file_size_le h64 hT (hin 0) hx' hgo0
    have f1 := file_size_le h64 hT (hin 1) hx' hgo1
    rcases (show r = 0 ∨ r = 1 by omega) with rfl | rfl
    · simpa only [↓reduceIte] using f0
    · simpa only [one_ne_zero, ↓reduceIte] using f1
  · intro r hr k hk
    have conv : ∀ {i : ℕ} {a : Hash.Msg} {x : _root_.Flock.Round},
        RoundIs (fun j => (Claims.coinSeq (coinsR s ω) j).bytes) i a x → RoundIs (liveAnswers s ω) i a x := by
      rintro i a x ⟨c, g1, g2, g3, g4⟩
      exact ⟨c, g1, g2, g3, by rw [g4]; dsimp only; rw [hcoin]⟩
    rcases (show r = 0 ∨ r = 1 by omega) with rfl | rfl
    · obtain ⟨a, ha, hR⟩ := recs_get hrec0 k (by simpa using hk)
      have hlt : k < bs0.length := (List.getElem?_eq_some_iff.1 ha).1
      refine ⟨a, ?_, ?_⟩
      · show l₂[_]? = _
        rw [← Array.getElem?_toList, hb1, hb0, List.append_assoc,
          List.getElem?_append_right (by simp [l₀]), List.getElem?_append_left (by simpa [l₀] using hlt)]
        simpa [l₀] using ha
      · have := conv hR
        rw [hl0] at this
        simpa [repAt] using this
    · obtain ⟨a, ha, hR⟩ := recs_get hrec1 k (by simpa using hk)
      refine ⟨a, ?_, ?_⟩
      · show l₂[_]? = _
        have h1' : l₁.toList.length = 1 + s.schedule.plan.length := by
          rw [Array.length_toList, hl1]; unfold repAt; omega
        rw [← Array.getElem?_toList, hb1, List.getElem?_append_right (by rw [h1']; omega), h1',
          show 1 + (1 * s.schedule.plan.length + k) - (1 + s.schedule.plan.length) = k by omega]
        exact ha
      · have := conv hR
        rw [hl1] at this
        have e' : repAt s 1 + k = 1 + (1 * s.schedule.plan.length + k) := by unfold repAt; omega
        rw [e'] at this
        simpa using this

/-! ## The verifier accepts -/

/-- **The refusals `Masked.verify` runs after `Zk.verify` pass**, on a record in its canonical text. -/
theorem after_masked (hT : PlainTags s.profile.files.tags) (h25 : 25 ≤ t.m) (hV : ServedZk s) {text : String}
    (hc : _root_.Flock.RecordText.check text = .ok ()) :
    afterWith true Verity.Flock.Masked.tags (fun c i => _root_.Flock.PortRoots.checkOf c (Verity.Flock.Masked.tags i)
      i.publicFile) s.profile s.sample t text = .ok () := by
  have hsize : _root_.Flock.ProvedScope.sizesOk true #[(Setup.ofCircuit t).m] = .ok () := by
    have h : ¬ t.m < 25 := Nat.not_lt.2 h25
    simp [_root_.Flock.ProvedScope.sizesOk, _root_.Flock.ProvedScope.mMin, Setup.ofCircuit, h]
  have hver : _root_.Flock.ProvedScope.versionWhy s.profile.files.tags = none := hV.version
  have hform : _root_.Flock.ProvedScope.servedForm s.profile.files.tags
      (.tree (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table])) = .ok () := by
    simp [_root_.Flock.ProvedScope.servedForm, hver, _root_.Flock.ProvedScope.coinsWhy]
  have hh : (Verity.Flock.Masked.tags s.profile.files).hiddenOutputs = true := hT.hidden
  unfold afterWith _root_.Flock.Refusals.after
  dsimp only
  rw [hh]
  simp only [↓reduceIte]
  rw [hV.scope, hsize, hV.held, hV.bound, hc, hV.ports, hV.form, hform]
  rfl

/-- **On the honest run the refusing prover sends the pure session's messages**, outside `OuterOneZk`: at a history of
the run the answers it has had are the live ones, and none of those holds an outer coin `1`, so it has not stopped
(`StopsAt`). -/
theorem sends_refusing {H : Hash.Msg → Hash.Msg} {w : Claims.Flock.Wit} {ρ : ByteArray × TapeZk} {first : Message}
    {ω : Live s} (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hran : Ran s (sessionSZk H (liveAnswers s ω) s.spec #[t] w ρ.2)) (hω : ¬ OuterOneZk s t ω) :
    Sends s first ω (fitBytes 32 ρ.1) (sessionSZk H (liveAnswers s ω) s.spec #[t] w ρ.2) (honestReplyZkR H s t w ρ) := by
  have hS := sends_honest (first := first) (nonce := ρ.1) (causal_masked H s t w ρ.2) hp hw hran
  refine ⟨fun i r xs => ?_, fun {p xs} r ht hlen hxs => ?_⟩
  · unfold honestReplyZkR
    split
    · exact ⟨_, rfl⟩
    · exact hS.total i r xs
  · have hle : p ≤ 6 + 2 * (rounds s).length := by
      have := reply_position hp hw ht
      omega
    have hno : ¬ StopsAt s t (answers xs) p := by
      rintro ⟨q, hq, hpos, i, hi, hc, h1⟩
      refine hω ⟨q, hq, i, hi, hc, ?_⟩
      have ha : answers xs (repAt s q + 1) = liveAnswers s ω (repAt s q + 1) :=
        answers_eq (sess := fun A => sessionSZk H A s.spec #[t] w ρ.2) (nonce := ρ.1) (first := first) hxs hle _
          (fun h0 => by omega) (fun j hj => by unfold outerPos at hpos; omega)
      rw [ha] at h1
      exact h1
    unfold honestReplyZkR
    rw [ite_eq_right hno]
    exact hS.at_ r ht hlen hxs

/-- **Outside `RefusedZk` Core's run against a prover that sends the honest masked session's messages is accepted**, at a
setting `Masked.fitted` builds of the plain tag class and one table, served, on every witness satisfying the statement, at every nonce, masked
tape and first message of its turn's length. -/
theorem accepts_of_sends {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hV : ServedZk s) {t : _root_.Flock.Stmt}
    (ht : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) {w : Claims.Flock.Wit} (hw : Traced t w)
    (ρ : ByteArray × TapeZk) {first : Message} (hfirst : first.length = 8 * 320 - 1) {ω : Live s}
    (hω : ¬ RefusedZk s t ω) {prover : Rounds.Reply Ask}
    (hP : s.schedule.points = 2 → s.schedule.mPts = s.spec.mPts → Ran s (sessionSZk sha512 (liveAnswers s ω) s.spec #[t] w ρ.2) →
      Sends s first ω (fitBytes 32 ρ.1) (sessionSZk sha512 (liveAnswers s ω) s.spec #[t] w ρ.2) prover) :
    acceptsWith Verity.Flock.Masked.ops s prover first ω := by
  have hG := refusedZk_guards h hT hc ht
  obtain ⟨bound, hset, hbound, hlt, t', ht', hfr⟩ := settingWith_of_fitted Verity.Flock.Masked.ops h
  obtain rfl : t' = t := (Prod.mk.inj (Except.ok.inj (ht'.symm.trans ht))).2
  obtain ⟨-, -, -, -, -, -, -, hp, hmw, -⟩ := settingWith_ok Verity.Flock.Masked.ops hset
  have B := stated_of_masked hset hT hc hV.sample.good ht
  have W : Written (Verity.Flock.Masked.tags s.profile.files) s := ⟨hV.table, hV.domain, hV.sample⟩
  obtain ⟨sch, tPad, hs, h1, h2, hplan, -⟩ := plan_of_setting hset ht
  obtain ⟨rb, R, b, HA⟩ := honest_masked B (masked_pinned hT hc ht) hG hs hplan hw ρ.2 hω
  obtain ⟨sess, hsess⟩ : ∃ sess : (ℕ → Hash.Msg) → Session,
      sessionSZk sha512 (liveAnswers s ω) s.spec #[t'] w ρ.2 = sess (liveAnswers s ω) :=
    ⟨fun A => sessionSZk sha512 A s.spec #[t'] w ρ.2, rfl⟩
  rw [hsess] at HA hP
  obtain ⟨rec, hret⟩ := HA.returns
  have hproofs : (Session.proofs (sess (liveAnswers s ω))) = #[b 0, b 1] := by unfold Session.proofs; rw [hret]
  have hfiles : (Session.files (sess (liveAnswers s ω))) = #[b 0, b 1] := by unfold Session.files; rw [hproofs]; rfl
  have hroot : (Session.root (sess (liveAnswers s ω))) = some rb := by
    unfold Session.root
    rw [HA.link]
    simp only [Option.bind_some]
    rw [linkOf_linkBody (by simp) (by simp) (by simpa using HA.root.2) (by simp)]
    rfl
  have hran : Ran s (sess (liveAnswers s ω)) := by
    refine ⟨⟨⟨rec, _, hret⟩, by rw [HA.size, rounds_length], by rw [hroot]; rfl⟩, fun r hr => ?_⟩
    refine frame_fits hr ?_ (by rw [hbound]; exact hlt)
    have hf := HA.file r hr
    have hb : (Session.proofs (sess (liveAnswers s ω))).getD r .empty = b r := by
      rw [hproofs]
      rcases (show r = 0 ∨ r = 1 by omega) with rfl | rfl <;> rfl
    have hshape : _root_.Flock.repFileShape (Setup.ofCircuit t') sch (s.spec.points * t'.regions.size) =
        shapeOf' s t' sch := by
      have hm : (Setup.ofCircuit t').merkle = _root_.Flock.MerkleScheme.hm96Sha512 := B.leaves
      unfold _root_.Flock.repFileShape shapeOf' shapeZk
      rw [hm]
      rfl
    have he : Verity.Flock.Masked.ops.frameBytes s.profile s.spec t' =
        13 + s.profile.files.tags.table.toUTF8.size + Verity.Flock.Masked.proofBytes (shapeOf' s t' sch) tPad := by
      show Verity.Flock.Masked.frameBytes s.profile s.spec t' = _
      unfold Verity.Flock.Masked.frameBytes
      rw [hs, ← hshape]
      rfl
    rw [hb, hbound, hfr, he]
    omega
  refine (acceptsWith_sends_verify Verity.Flock.Masked.ops (hP (hp.trans B.points) hmw hran) (hp.trans B.points) hmw hfirst
    hran).2 ?_
  rw [hfiles]
  -- the record
  have hrec : ∀ r < 2, (recordRounds s (runBytes s first ω (fitBytes 32 ρ.1) (sess (liveAnswers s ω))) r).map
      (roundRec s.spec _root_.Flock.Sha512.hash) = (R r).map (roundRec s.spec _root_.Flock.Sha512.hash) :=
    fun r hr => recorded_of ω hr (HA.counts r hr) (HA.sends r hr)
  have hpn : 0 < s.schedule.plan.length ∧ ∀ c ∈ s.schedule.plan, 1 ≤ c ∧ c ≤ 65536 := by
    refine ⟨by rw [hplan]; simp [planZk], fun c hc' => ⟨?_, hG.1 c ?_⟩⟩
    · rw [hplan] at hc'
      exact Nat.one_le_iff_ne_zero.2 (planZk_ne_zero hs (by omega) c hc')
    · rw [answerCounts_eq]
      exact List.mem_cons_of_mem _ (List.mem_append_left _ hc')
  have hdec := record_decodes_run B hfirst ω (n := fitBytes 32 ρ.1) W (fitBytes_size ρ.1) hroot HA.root.1 hpn.1 hpn.2
    (b 0) (b 1)
  have hrb := runBytes_root (first := first) (ω := ω) (n := fitBytes 32 ρ.1) hroot
  have hpt := recordSess_points (first := first) (ω := ω) (n := fitBytes 32 ρ.1) (run := sess (liveAnswers s ω))
    #[b 0, b 1]
  generalize runBytes s first ω (fitBytes 32 ρ.1) (sess (liveAnswers s ω)) = m at hrec hdec hrb hpt ⊢
  obtain ⟨text, htext, hd⟩ := bind_ok hdec
  refine ⟨text, htext, ?_⟩
  -- the kernel
  have hrep : ∀ r < 2, _root_.Flock.Zk.verifyRepWith (Hashes.ofSha512 _root_.Flock.Sha512.hash : Hashes V) s.spec
      (Setup.ofCircuit t') sch tPad (recordSess s m #[b 0, b 1]) 0 r (b r) = .ok rb := by
    intro r hr
    obtain ⟨stream, hf, hrd⟩ := recordSess_stream B (b 0) (b 1) hrec hr
    exact HA.accepts r hr _ stream hf hrd hpt hrb
  have hK : _root_.Flock.Zk.verify s.spec #[Setup.ofCircuit t'] text #[b 0, b 1] = .ok () := by
    obtain ⟨hpub, hcount, hlist, hdig⟩ := sess_checks_of B m (b 0) (b 1)
    rw [_root_.Flock.Zk.verify_eq_verifyWith _ _ _ _ fun st hst => by
      obtain rfl := List.mem_singleton.1 (List.mem_toArray.1 hst)
      exact B.named]
    refine zk_verifyWith_ok _ _ _ _ _ (by rw [B.tables]; rfl) (by rw [B.coinTree]; rfl)
      ((_root_.Flock.With.decodeWith_std _ _).trans hd) hpub (fun st hst => ?_) hcount hlist hdig fun i hi => ?_
    · obtain rfl := List.mem_singleton.1 hst
      exact ⟨_, hs⟩
    · obtain rfl : i = 0 := by simpa using hi
      have hsch : (zkSchedsOf #[Setup.ofCircuit t'])[0]! = (sch, tPad) := by
        have : _root_.Flock.Zk.schedule (Setup.ofCircuit t').wideLeaf (Setup.ofCircuit t').m = .ok (sch, tPad) := hs
        simp [zkSchedsOf, schedZkOf, this]
      rw [hsch]
      exact ⟨rb, hrep 0 (by omega), hrep 1 (by omega)⟩
  show Verity.Flock.Masked.verify s.profile s.sample text _ = _
  exact verifyWith_of (setup := Verity.Flock.Masked.setup) (record_sample B htext) ht hK
    (after_masked hT h1 hV (record_check B W htext))

/-- The pure session's replies, which never refuse, are accepted outside `RefusedZk`. -/
theorem accepts_off_pure {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hV : ServedZk s) {t : _root_.Flock.Stmt}
    (ht : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) {w : Claims.Flock.Wit} (hw : Traced t w)
    (ρ : ByteArray × TapeZk) {first : Message} (hfirst : first.length = 8 * 320 - 1) {ω : Live s}
    (hω : ¬ RefusedZk s t ω) :
    acceptsWith Verity.Flock.Masked.ops s (honestReplyZk sha512 s t w ρ) first ω :=
  accepts_of_sends h hT hc hV ht hw ρ hfirst hω fun hp hm hran => sends_honest (causal_masked sha512 s t w ρ.2) hp hm hran

/-- **Outside `RefusedZk` Core's run against the honest masked prover is accepted**: the prover that refuses an outer
coin `1` (`honestReplyZkR`), whose refusals `OuterOneZk` holds, inside `RefusedZk`. -/
theorem accepts_off {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hV : ServedZk s) {t : _root_.Flock.Stmt}
    (ht : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) {w : Claims.Flock.Wit} (hw : Traced t w)
    (ρ : ByteArray × TapeZk) {first : Message} (hfirst : first.length = 8 * 320 - 1) {ω : Live s}
    (hω : ¬ RefusedZk s t ω) :
    acceptsWith Verity.Flock.Masked.ops s (honestReplyZkR sha512 s t w ρ) first ω :=
  accepts_of_sends h hT hc hV ht hw ρ hfirst hω fun hp hm hran => sends_refusing hp hm hran fun ho => hω (.inl ho)

/-- **Completeness of the masked argument at Core's run, for a fitted masked session.** For a setting `Masked.fitted`
builds, at the plain profile's tag class and one table, served: on every witness that satisfies the statement `t`
`Masked.setup` returns (`Traced t`), at every nonce and masked tape and every first message of its turn's length, Core's
run of `Masked.protocol s` against `honestReplyZkR sha512 s t`, the honest prover that refuses an outer coin `1` as the deployed one does, ends with the verdict one with probability at least
`1 − δZk t` over the live coins. Every refused coin vector is counted in `δZk`: a run where the prover stops is a run
that is not accepted. -/
def CompleteOfMaskedFitted : Prop :=
  ∀ {p : Plain.Profile} {sample : Lean.Json} {s : Setting}, Verity.Flock.Masked.fitted p sample = .ok s →
    PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 → ServedZk s →
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ first : Message, first.length = 8 * 320 - 1 →
        RunCompleteWith Verity.Flock.Masked.ops s (Traced t) (honestReplyZkR sha512 s t) first (δZk t)

/-- **Completeness of the masked argument at Core's run, for a fitted masked session**: the coins the honest prover is
refused on have probability at most `δZk t` (`pr_refusedZk_le`), and off them the run is accepted (`accepts_off`). -/
theorem complete_of_masked_fitted : CompleteOfMaskedFitted := by
  intro p sample s h hT hc hV
  obtain ⟨t, hs⟩ := setup_of_fitted h
  exact ⟨t, hs, fun first hfirst => RunCompleteWith.of_refused (RefusedZk s t)
    (pr_refusedZk_le (refusedZk_guards h hT hc hs)) fun w hw ρ ω hω => accepts_off h hT hc hV hs hw ρ hfirst hω⟩

end FlockArgument.Masked

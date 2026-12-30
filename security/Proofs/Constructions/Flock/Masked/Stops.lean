module

public import Proofs.Constructions.Flock.Masked.Sources.Reads
public import Proofs.Flock.Claims.ZK.PrefixLive
public import Proofs.Flock.Claims.ZK.CutPrefix
public import Proofs.Flock.Claims.Complete.ZkTables.Pass
public import Proofs.Constructions.Flock.Masked.Stops.Cut

/-!
# The stopped runs' prefixes and the throws

`prefixZ`: a run's body `n` is that of its run stopped at round `n`. `hon_stop`, `cut_stop`: where Core's coins before
round `i` show a throw, neither session sends body `i`, and neither returns.
-/

@[expose] public section

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open FlockComplete.PrefixAgree (Couple Agree agreeS)
open _root_.Flock (Hashes Setup)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000

variable {s : Setting} {t : _root_.Flock.Stmt}

theorem couple_getElem? {α : Type} {n : ℕ} {a b : Except String α × Array Hash.Msg} (h : Couple n a b) {i : ℕ}
    (hi : i ≤ n) : a.2[i]? = b.2[i]? := by
  rcases h with ⟨rfl, -⟩ | ⟨-, hs, bs, hbs⟩
  · rfl
  · rw [hbs, Array.getElem?_append_left (by omega)]

theorem couple_eq_of_size {α : Type} {n : ℕ} {a b : Except String α × Array Hash.Msg} (h : Couple n a b)
    (hs : a.2.size ≤ n) : a = b := by
  rcases h with ⟨rfl, -⟩ | ⟨-, hsz, bs, hbs⟩
  · rfl
  · have := congrArg Array.size hbs
    simp only [Array.size_append] at this
    omega

/-- What holds of `t` as table `0` holds of every table of the session. -/
theorem one_table (P : ℕ → _root_.Flock.Stmt → Prop) (h : P 0 t) (j : ℕ)
    (hj : j < (#[t] : Array _root_.Flock.Stmt).size) : P j (#[t] : Array _root_.Flock.Stmt)[j] := by
  obtain rfl : j = 0 := by simpa using hj
  exact h

/-- What a fitted masked setting gives the sessions: one table of `25 ≤ m ≤ 35`, `6 ≤ k_log` and at most 1,024 regions,
two link points of at most 64 coordinates, and the honest session's send count. -/
theorem ctx_facts (hc : CtxZ s t) :
    s.spec.tables.size = 1 ∧ s.spec.points = 2 ∧ s.spec.mPts ≤ 64 ∧ 25 ≤ t.m ∧ t.m ≤ 35 ∧
      t.regions.size ≤ 1024 ∧ 6 ≤ t.c.kLog ∧ SendsFitZk s t := by
  obtain ⟨sch, tPad, -, h1, h2, -⟩ := hc.plan
  have S := FlockSoundness.Discharge.Hidden.setupHidden_spec' hc.hidden
  have hspec := hc.spec_eq
  obtain ⟨-, -, hm⟩ := (_root_.Flock.checkInRange_ok _ _ _).1 S.inRange
  refine ⟨by rw [hspec]; rfl, by rw [hspec]; rfl, ?_, h1, h2, FlockVBridge.Family.spec_regions_le S, hc.wf.1.hk6,
    hc.sendsFit⟩
  rw [hspec]
  show t.mPts ≤ 64
  rw [S.mPts]
  exact hm

theorem honRun_go (c : Rounds.Message × Live s) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    honRun s t c w cell = (FlockComplete.sessionPZk (FlockComplete.asksS (liveAnswers s c.2))
      Claims.ZKMal.Masked.hsE s.spec (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t])
      (FlockComplete.tracesOf #[t] (maskWZ t w cell)) (maskTape cell)).go #[] := by
  unfold honRun FlockComplete.sessionSZk
  rw [FlockDeploy.hOf_sha512]

/-- The honest session and its run stopped after round `n ≥ 1` are coupled at `n`. -/
theorem honest_couple (hc : CtxZ s t) (c : Rounds.Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : 0 < n) :
    Couple n (honRun s t c w cell) (runZ s t c w cell n) := by
  obtain ⟨htab, hp, hmp, h1, h2, hreg, -, -⟩ := ctx_facts hc
  rw [honRun_go]
  exact FlockComplete.PrefixAgree.sessionPZk_agree (liveAnswers s c.2) (liveCoin s c.2) (fun _ _ _ _ => rfl)
    _root_.Flock.Sha512.hash s.spec #[t] _ _ _ hn (by simpa using htab) hp hmp
    (one_table (fun _ t => 25 ≤ t.m ∧ t.m ≤ 35) ⟨h1, h2⟩) (one_table (fun _ t => t.regions.size ≤ 1024) hreg)

section CutWalk

variable (coin : ℕ → ℕ → _root_.Flock.F128) {n N : ℕ} (hnN : n ≤ N)

include hnN

/-- The link keeps the coupling: below `n` both answer with `coin`, and at `n` the stopped run throws. -/
theorem link_cut_agree (a b : Array ByteArray) :
    (agreeS n).R ((FlockComplete.asksCut coin N).link a b) ((FlockComplete.asksCut coin n).link a b) := by
  refine ⟨fun l => ⟨#[FlockDeploy.linkBody a.toList b.toList], ?_⟩, fun l hl => ?_⟩
  · rw [FlockComplete.PrefixAgree.cut_link_go]
    by_cases hN : N ≤ l.size
    · simp only [hN, ↓reduceIte]
      rfl
    · simp only [hN, ↓reduceIte]
      rfl
  · rw [FlockComplete.PrefixAgree.cut_link_go, FlockComplete.PrefixAgree.cut_link_go]
    by_cases hn : n ≤ l.size
    · simp only [hn, ↓reduceIte]
      refine .inr ⟨⟨_, rfl⟩, by simp; omega, #[], ?_⟩
      by_cases hN : N ≤ l.size
      · simp [hN]
      · simp [hN]
    · simp only [hn, ↓reduceIte, show ¬ N ≤ l.size by omega]
      exact .inl ⟨rfl, by simp; omega⟩

/-- The reading's session stopped at body `n` is coupled with the one stopped at `N ≥ n`. -/
theorem sessionCut_cut_agree (spec : _root_.Flock.SessionSpec) (tabs : Array Setup) (words : Array (List ℕ))
    (src : ℕ → FlockComplete.TabSrc) :
    (agreeS n).R (FlockComplete.sessionCut (FlockComplete.asksCut coin N) Claims.ZKMal.Masked.hsE spec tabs words src)
      (FlockComplete.sessionCut (FlockComplete.asksCut coin n) Claims.ZKMal.Masked.hsE spec tabs words src) := by
  have hq0 := fun ms lv src => FlockComplete.PrefixAgree.agree_still (n := n)
    (FlockComplete.CutEq.commit0Cut_quiet _root_.Flock.Sha512.hash ms lv src)
  have hq1 := fun N' src => FlockComplete.PrefixAgree.agree_still (n := n)
    (FlockComplete.CutEq.padsTreeCut_quiet _root_.Flock.Sha512.hash N' src)
  have hq2 := fun spec rootB points streams proofs => FlockComplete.PrefixAgree.agree_still (n := n)
    (FlockComplete.PrefixAgree.recordJson_quietZ _root_.Flock.Sha512.hash spec rootB points streams proofs)
  unfold FlockComplete.sessionCut
  sim_walk [link_cut_agree coin hnN, FlockComplete.CutPrefix.repCut_cut_agree coin hnN, hq0, hq1, hq2]

end CutWalk

/-- Body `0` of the honest session is its run stopped at round `0`'s. -/
theorem honest_zero (hc : CtxZ s t) (c : Rounds.Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : (honRun s t c w cell).2[0]? = (runZ s t c w cell 0).2[0]? := by
  obtain ⟨htab, hp, -, h1, h2, hreg, -, -⟩ := ctx_facts hc
  rw [honRun_go]
  unfold runZ
  rw [FlockComplete.sessionPZk_eq, FlockComplete.sessionPZk_eq, FlockComplete.go_bind, FlockComplete.go_bind,
    FlockComplete.schedsPZk_quiet]
  cases hs : (FlockComplete.schedsPZk (FlockDeploy.tabsOf #[t]) : _root_.Flock.V _) with
  | error e => rfl
  | ok schs =>
    dsimp only
    obtain ⟨v, hv, rfl⟩ := FlockComplete.schedsPZk_one (st := t) (by
      rw [← hs]
      simp [FlockDeploy.tabsOf])
    rw [FlockComplete.go_bind, FlockComplete.go_bind, FlockComplete.commitsPZk_quiet]
    cases hc' : (FlockComplete.commitsPZk (Hashes.ofSha512 _root_.Flock.Sha512.hash) (FlockDeploy.tabsOf #[t]) #[v]
        (FlockComplete.tablesP (FlockDeploy.tabsOf #[t]) (FlockComplete.tracesOf #[t] (maskWZ t w cell))) (maskTape cell) :
        _root_.Flock.V _) with
    | error e => rfl
    | ok cms =>
      dsimp only
      rw [FlockComplete.go_bind, FlockComplete.go_bind, FlockComplete.JsonRT.link_go, FlockComplete.PrefixAgree.cut_link_go]
      simp only [Array.size_empty, Nat.le_refl, ↓reduceIte]
      obtain ⟨bs, hbs⟩ := (FlockComplete.PrefixAgree.afterLinkPZk_agree (n := 1) (liveAnswers s c.2) (liveCoin s c.2)
        (fun _ _ _ _ => rfl) _root_.Flock.Sha512.hash s.spec #[t] (FlockComplete.MaskRank.masksOf #[t]) #[v]
        (FlockComplete.tracesOf #[t] (maskWZ t w cell)) (maskTape cell) _ cms _ (by simpa using htab) hp
        (one_table (fun _ t => 25 ≤ t.m ∧ t.m ≤ 35) ⟨h1, h2⟩) (one_table (fun _ t => t.regions.size ≤ 1024) hreg)
        (one_table (fun j t => _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (#[v] : Array _)[j]!) hv)).1 _
      rw [hbs]
      simp

/-- The honest session is its run stopped at Core's last round. -/
theorem honRun_eq_runZ (hc : CtxZ s t) (c : Rounds.Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : honRun s t c w cell = runZ s t c w cell (answerCounts s).length := by
  obtain ⟨-, -, -, -, -, -, -, hfit⟩ := ctx_facts hc
  have hsz : (honRun s t c w cell).2.size ≤ (answerCounts s).length := by
    have := hfit (liveAnswers s c.2) (maskWZ t w cell) (maskTape cell)
    simp only [answerCounts, List.length_cons, List.length_map]
    unfold honRun
    omega
  exact couple_eq_of_size (honest_couple hc c w cell (by simp [answerCounts])) hsz

/-- Body `n` of a session is that of its run stopped after round `n`'s send: of the reading's for `n` at most Core's
rounds, of the honest one at every `n`. -/
theorem prefixZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Rounds.Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ) :
    (n ≤ (answerCounts s).length →
      (cutZ s t z c w cell (answerCounts s).length).2[n]? = (cutZ s t z c w cell n).2[n]?) ∧
      (honRun s t c w cell).2[n]? = (runZ s t c w cell n).2[n]? := by
  refine ⟨fun hnN => ?_, ?_⟩
  · have hA := sessionCut_cut_agree (liveCoin s c.2) hnN s.spec (FlockDeploy.tabsOf #[t])
      (FlockComplete.MaskRank.masksOf #[t]) (srcZk s t z c w cell)
    exact couple_getElem? (hA.2 #[] (by simp)) le_rfl
  · rcases Nat.eq_zero_or_pos n with rfl | hn
    · exact honest_zero hc c w cell
    · exact couple_getElem? (honest_couple hc c w cell hn) le_rfl

/-- A repetition's deployed rounds are the plan's. -/
theorem repRounds_ctx (hc : CtxZ s t) : FlockDeploy.repRounds true s.spec t = s.schedule.plan.length := by
  obtain ⟨sch, tPad, hz, -, -, hplan⟩ := hc.plan
  exact repRounds_eq hz hplan

/-- Repetition `q`'s first answer is the deployed repetition `q`'s first coin. -/
theorem repStart_eq (hc : CtxZ s t) {q : ℕ} (hq : q < 2) : FlockComplete.repStartZk s.spec #[t] q = repAt s q := by
  have := repRounds_ctx hc
  interval_cases q
  · simp [FlockComplete.repStartZk, repAt]
  · simp [FlockComplete.repStartZk, repAt, this]

theorem ptsAt_eq (hc : CtxZ s t) (ω : Live s) {q : ℕ} (hq : q < 2) :
    FlockComplete.ZkTables.ptsAt (liveAnswers s ω) s.spec #[t] 0 q = ptsZ s t ω q := by
  unfold FlockComplete.ZkTables.ptsAt ptsZ
  rw [repStart_eq hc hq]
  rfl

theorem masksOf_one : (FlockComplete.MaskRank.masksOf #[t])[0]! = Composed.maskWordsOf t := by
  simp [FlockComplete.MaskRank.masksOf]

/-- A session that throws at each repetition's failing check, within the sends that check's round leaves, throws where
Core's coins before round `i` show a throw, having sent at most `i` bodies. -/
theorem stop_of_checks (hc : CtxZ s t) (ω : Live s) {R : Except String (String × Array ByteArray)}
    {L : Array Hash.Msg}
    (stops : ∀ q < 2, ∀ {v : _root_.Flock.Schedule × ℕ},
      _root_.Flock.Zk.schedule (#[t] : Array _root_.Flock.Stmt)[q / 2]!.wideLeaf
        (#[t] : Array _root_.Flock.Stmt)[q / 2]!.m = .ok v →
      (FlockComplete.MaskRank.maskRankOk
        ((if q % 2 = 1 then FlockComplete.ZkTables.ptsAt (liveAnswers s ω) s.spec #[t] (q / 2) (q - 1) else #[]) ++
          FlockComplete.ZkTables.ptsAt (liveAnswers s ω) s.spec #[t] (q / 2) q)
          (FlockComplete.MaskRank.masksOf #[t])[q / 2]! = false →
        (∃ e, R = .error e) ∧ L.size ≤ FlockComplete.repStartZk s.spec #[t] q +
          ((#[t] : Array _root_.Flock.Stmt)[q / 2]!.m + (#[t] : Array _root_.Flock.Stmt)[q / 2]!.c.kLog - 6)) ∧
      (_root_.Flock.Zk.rhoIndependent
        (FlockComplete.coinKOf (liveAnswers s ω (FlockComplete.repStartZk s.spec #[t] q +
          FlockComplete.piopRoundsZk s.spec (#[t] : Array _root_.Flock.Stmt)[q / 2]! + (v.1.k0 + 2))),
        FlockComplete.coinKOf (liveAnswers s ω (FlockComplete.repStartZk s.spec #[t] q +
          FlockComplete.piopRoundsZk s.spec (#[t] : Array _root_.Flock.Stmt)[q / 2]! + (v.1.k0 + 2) + 1))) = false →
        (∃ e, R = .error e) ∧ L.size ≤ FlockComplete.repStartZk s.spec #[t] q +
          (FlockComplete.piopRoundsZk s.spec (#[t] : Array _root_.Flock.Stmt)[q / 2]! + (v.1.k0 + 4))) ∧
      ((FlockComplete.coinOf (liveAnswers s ω (FlockComplete.repStartZk s.spec #[t] q +
        FlockComplete.piopRoundsZk s.spec (#[t] : Array _root_.Flock.Stmt)[q / 2]! +
          (v.1.k0 + 7 + 11 * (v.1.levels.size - 1)) + 2)) 0).isZero = true →
        (∃ e, R = .error e) ∧ L.size ≤ FlockComplete.repStartZk s.spec #[t] q +
          (FlockComplete.piopRoundsZk s.spec (#[t] : Array _root_.Flock.Stmt)[q / 2]! +
            (v.1.k0 + 7 + 11 * (v.1.levels.size - 1)) + 3)))
    {i : ℕ} (hT : ThrownZ s t ω i) : (∃ e, R = .error e) ∧ L.size ≤ i := by
  obtain ⟨sch, tPad, hz, -⟩ := hc.plan
  obtain ⟨q, hq, hbad⟩ := hT
  have hst := repStart_eq hc hq
  have hz' : _root_.Flock.Zk.schedule (#[t] : Array _root_.Flock.Stmt)[q / 2]!.wideLeaf
      (#[t] : Array _root_.Flock.Stmt)[q / 2]!.m = .ok (sch, tPad) := by interval_cases q <;> exact hz
  have h0 : (#[t] : Array _root_.Flock.Stmt)[q / 2]! = t := by interval_cases q <;> rfl
  obtain ⟨hrank, hrho, hbeta⟩ := stops q hq hz'
  rw [h0, hst] at hrank hrho hbeta
  rw [rhoOff, betaOff, ligOff_eq hz, ligOff_eq hz] at hbad
  rcases hbad with ⟨-, hi, hbad⟩ | ⟨hi, hbad⟩ | ⟨hi, hbad⟩
  · obtain ⟨he, hL⟩ := hrank (by
      interval_cases q
      · simp only [Nat.reduceMod, Nat.reduceDiv, zero_ne_one, ↓reduceIte] at hbad ⊢
        rwa [ptsAt_eq hc ω (by decide), masksOf_one]
      · simp only [Nat.reduceMod, Nat.reduceDiv, Nat.reduceSub, ↓reduceIte] at hbad ⊢
        rwa [ptsAt_eq hc ω (by decide), ptsAt_eq hc ω (by decide), masksOf_one])
    exact ⟨he, le_trans hL hi⟩
  · obtain ⟨he, hL⟩ := hrho (by simpa [coreK, liveCoin, FlockComplete.coinKOf, Nat.add_assoc] using hbad)
    dsimp only at hL
    exact ⟨he, by omega⟩
  · obtain ⟨he, hL⟩ := hbeta (by simpa [liveCoin, Nat.add_assoc] using hbad)
    dsimp only at hL
    exact ⟨he, by omega⟩

/-- The honest session throws where Core's coins before round `i` show a throw, having sent no body `i`. -/
theorem hon_stop (hc : CtxZ s t) (c : Rounds.Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) {i : ℕ} (hT : ThrownZ s t c.2 i) :
    (honRun s t c w cell).2[i]? = none ∧ (honRun s t c w cell).1.toOption = none := by
  obtain ⟨htab, -, -, h1, -, -, hk6, -⟩ := ctx_facts hc
  have hsts := one_table (fun _ t => 14 ≤ t.m ∧ 6 ≤ t.c.kLog) ⟨le_trans (by decide) h1, hk6⟩
  have hspec : s.spec.tables.size = (#[t] : Array _root_.Flock.Stmt).size := by simpa using htab
  rw [honRun_go]
  rcases e : (FlockComplete.sessionPZk (FlockComplete.asksS (liveAnswers s c.2)) Claims.ZKMal.Masked.hsE s.spec
    (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t]) (FlockComplete.tracesOf #[t] (maskWZ t w cell))
    (maskTape cell)).go #[] with ⟨R, L⟩
  obtain ⟨⟨er, rfl⟩, hL⟩ := stop_of_checks hc c.2
    (fun q hq _ hz => ⟨fun hbad => FlockComplete.ZkTables.sessionPZk_rank_stop (liveAnswers s c.2)
        _root_.Flock.Sha512.hash s.spec #[t] _ _ _ hspec hsts (q := q) (by simpa using hq) hbad e,
      fun hbad => FlockComplete.ZkTables.sessionPZk_rho_stop (liveAnswers s c.2) _root_.Flock.Sha512.hash s.spec
        #[t] _ _ _ hspec hsts (q := q) (by simpa using hq) hz hbad e,
      fun hbad => FlockComplete.ZkTables.sessionPZk_beta_stop (liveAnswers s c.2) _root_.Flock.Sha512.hash s.spec
        #[t] _ _ _ hspec hsts (q := q) (by simpa using hq) hz hbad e⟩) hT
  exact ⟨Array.getElem?_eq_none (by omega), rfl⟩

/-- Core's rounds leave room for both repetitions' sends. -/
theorem repStart_room (hc : CtxZ s t) :
    FlockComplete.repStartZk s.spec #[t] (2 * (#[t] : Array _root_.Flock.Stmt).size) ≤ (answerCounts s).length := by
  have h1 := repStart_eq hc (q := 1) (by decide)
  have hr := repRounds_ctx hc
  rw [show 2 * (#[t] : Array _root_.Flock.Stmt).size = 1 + 1 by rfl, FlockComplete.ZkTables.repStart_succ, h1]
  simp only [Nat.reduceDiv] at hr ⊢
  simp [repAt, answerCounts, rounds, hr]
  omega

/-- The reading's session throws where Core's coins before round `i` show a throw, having sent no body `i`. -/
theorem cut_stop (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Rounds.Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) {i : ℕ} (hT : ThrownZ s t c.2 i) :
    (cutZ s t z c w cell (answerCounts s).length).2[i]? = none ∧
      (cutZ s t z c w cell (answerCounts s).length).1.toOption = none := by
  obtain ⟨htab, -, -, -, -, -, -, -⟩ := ctx_facts hc
  have hspec : s.spec.tables.size = (#[t] : Array _root_.Flock.Stmt).size := by simpa using htab
  have hsts := one_table (fun _ t => FlockSoundness.Refine.StmtWF t ∧
    ∀ r ∈ t.c.ranges.toList, FlockComplete.JsonRT.SlotOk t.c r)
    ⟨hc.wf.1, slots_ctx hc⟩
  have hroom := repStart_room hc
  unfold cutZ
  rcases e : (FlockComplete.sessionCut (FlockComplete.asksCut (liveCoin s c.2) (answerCounts s).length)
    Claims.ZKMal.Masked.hsE s.spec (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t])
    (srcZk s t z c w cell)).go #[] with ⟨R, L⟩
  obtain ⟨⟨er, rfl⟩, hL⟩ := stop_of_checks hc c.2
    (fun q hq _ hz => FlockComplete.CutThrow.sessionCut_check_stop (liveCoin s c.2) (answerCounts s).length
      (resp := liveAnswers s c.2) (fun _ => rfl) s.spec #[t] _ hsts hroom (by simpa using hq) _ hspec e hz) hT
  exact ⟨Array.getElem?_eq_none (by omega), rfl⟩

end FlockArgument.Masked

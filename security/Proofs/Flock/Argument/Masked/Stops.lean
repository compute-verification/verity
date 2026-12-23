import Proofs.Flock.Argument.Masked.Point
import Proofs.Flock.Claims.ZK.PrefixLive
import Proofs.Flock.Claims.ZK.CutPrefix
import Proofs.Flock.Claims.Complete.ZkTables.Pass
import Proofs.Flock.Argument.Masked.Stops.Cut

/-!
# The stopped runs' prefixes and the throws (`PrefixZ`, `StopZ`)

* `prefixZ`: a run's body `i ≤ n` is the run stopped after round `n`'s: the reading's session for `n` at most Core's
  `N` rounds (`sessionCut_cut_agree`, from `CutPrefix.repCut_cut_agree`), the honest session at every `n`
  (`PrefixAgree.sessionPZk_agree`), and past `N` wholly (`SendsFitZk`).
* `stop_of_checks`: a session that throws at each repetition's failing check sends no body past a seen throw and
  does not return. `hon_stop` is it at the honest session (the deployed `sessionPZk_rank_stop`, `_rho_stop`,
  `_beta_stop` at Core's answers), `cutStopZ` at the reading's (`CutThrow.sessionCut_rank_stop`, `_rho_stop`,
  `_beta_stop`, `Stops/Cut.lean`), and `stopZ` is `StopZ` from both.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open FlockComplete.PrefixAgree (Couple Agree agreeS)
open _root_.Flock (Hashes Setup)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000

variable {s : Setting} {t : _root_.Flock.Stmt}

/-! ## What the coupling gives -/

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

/-! ## The headline's setting's facts -/

/-- **What `CtxZ` gives the sessions**: one table of `25 ≤ m ≤ 35`, `6 ≤ k_log` and at most 1,024 regions, two link
points of at most 64 coordinates, and the honest session's send count (`SendsFitZk`). -/
theorem ctx_facts (hc : CtxZ s t) :
    s.spec.tables.size = 1 ∧ s.spec.points = 2 ∧ s.spec.mPts ≤ 64 ∧ 25 ≤ t.m ∧ t.m ≤ 35 ∧
      t.regions.size ≤ 1024 ∧ 6 ≤ t.c.kLog ∧ SendsFitZk s t := by
  obtain ⟨p, sample, h, hT, hcnt, ht⟩ := hc
  have hset : ∃ b, Verity.Flock.Masked.setting p sample b = .ok s := by
    unfold Verity.Flock.Masked.fitted fittedWith at h
    obtain ⟨⟨spec, t⟩, -, h⟩ := FlockSoundness.except_bind_ok h
    dsimp only at h
    split at h
    case isFalse => cases h
    exact ⟨_, h⟩
  obtain ⟨b, hset⟩ := hset
  obtain ⟨sch, tPad, -, h1, h2, -, -, -⟩ := plan_of_setting hset ht
  obtain ⟨hst, hspec, -⟩ := masked_setupHidden hT hcnt ht
  have S := FlockSoundness.Discharge.Hidden.setupHidden_spec' hst
  obtain ⟨-, -, hm⟩ := (_root_.Flock.checkInRange_ok _ _ _).1 S.inRange
  refine ⟨by rw [hspec]; rfl, by rw [hspec]; rfl, ?_, h1, h2, FlockVBridge.Family.spec_regions_le S,
    (FlockSoundness.Discharge.HiddenExec.setupHidden_wf hst).1.hk6, sendsFitZk_of_fitted h hT hcnt ht⟩
  rw [hspec]
  show t.mPts ≤ 64
  rw [S.mPts]
  exact hm

/-! ## The honest session -/

theorem honRun_go (c : Rounds.Message × Live s) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    honRun s t c w cell = (FlockComplete.sessionPZk (FlockComplete.asksS (liveAnswers s c.2))
      Claims.ZKMal.Masked.hsE s.spec (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t])
      (FlockComplete.tracesOf #[t] (maskWZ t w cell)) (maskTape cell)).go #[] := by
  unfold honRun FlockComplete.sessionSZk
  rw [FlockDeploy.hOf_sha512]

/-- **The honest session and its run stopped after round `n ≥ 1` are coupled at `n`.** -/
theorem honest_couple (hc : CtxZ s t) (c : Rounds.Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : 0 < n) :
    Couple n (honRun s t c w cell) (runZ s t c w cell n) := by
  obtain ⟨htab, hp, hmp, h1, h2, hreg, -, -⟩ := ctx_facts hc
  rw [honRun_go]
  exact FlockComplete.PrefixAgree.sessionPZk_agree (liveAnswers s c.2) (liveCoin s c.2) (fun _ _ _ _ => rfl)
    _root_.Flock.Sha512.hash s.spec #[t] _ _ _ hn (by simpa using htab) hp hmp
    (fun j hj => by obtain rfl : j = 0 := by simpa using hj
                    exact ⟨h1, h2⟩)
    (fun j hj => by obtain rfl : j = 0 := by simpa using hj
                    exact hreg)

/-! ## The reading's session -/

section CutWalk

variable (coin : ℕ → ℕ → _root_.Flock.F128) {n N : ℕ} (hnN : n ≤ N)

include hnN

/-- **The link keeps the coupling**: below `n` both answer with `coin`, and at `n` the stopped run throws. -/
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

/-- **The reading's session stopped at body `n` is coupled with the one stopped at `N ≥ n`.** -/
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

/-- **Body `0` of the honest session is its run stopped at round `0`'s**: the link's body, after the quiet schedules
and commitments. -/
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
    have htabs : (FlockDeploy.tabsOf #[t]).size = 1 := FlockComplete.ZkTables.tabsOf_size #[t]
    obtain ⟨hssz, hsf⟩ : schs.size = (FlockDeploy.tabsOf #[t]).size ∧
        ∀ i (h₁ : i < (FlockDeploy.tabsOf #[t]).size) (h₂ : i < schs.size),
          _root_.Flock.Zk.schedule (FlockDeploy.tabsOf #[t])[i].wideLeaf (FlockDeploy.tabsOf #[t])[i].m =
            .ok schs[i] := by
      have hA : (FlockComplete.schedsPZk (FlockDeploy.tabsOf #[t]) : FlockComplete.PS _).go #[] = (.ok schs, #[]) := by
        rw [FlockComplete.schedsPZk_quiet, hs]
      exact FlockComplete.JsonRT.Ret.go (FlockComplete.JsonRT.Ret.mapM_array _
        (fun st' v => _root_.Flock.Zk.schedule st'.wideLeaf st'.m = .ok v) _ fun a _ =>
          FlockComplete.JsonRT.Ret.monadLift (_root_.Flock.Zk.schedule a.wideLeaf a.m)) hA
    have hschs : ∀ i (hi : i < (#[t] : Array _root_.Flock.Stmt).size),
        _root_.Flock.Zk.schedule (#[t] : Array _root_.Flock.Stmt)[i].wideLeaf (#[t] : Array _root_.Flock.Stmt)[i].m =
          .ok schs[i]! := fun i hi => by
      have := hsf i (by simp at hi ⊢; omega) (by simp at hi; omega)
      rw [← getElem!_pos schs i (by simp at hi; omega)] at this
      simp only [FlockDeploy.tabsOf, Array.getElem_map] at this
      exact this
    rw [FlockComplete.go_bind, FlockComplete.go_bind, FlockComplete.commitsPZk_quiet]
    cases hc' : (FlockComplete.commitsPZk (Hashes.ofSha512 _root_.Flock.Sha512.hash) (FlockDeploy.tabsOf #[t]) schs
        (FlockComplete.tablesP (FlockDeploy.tabsOf #[t]) (FlockComplete.tracesOf #[t] (maskWZ t w cell))) (maskTape cell) :
        _root_.Flock.V _) with
    | error e => rfl
    | ok cms =>
      dsimp only
      rw [FlockComplete.go_bind, FlockComplete.go_bind, FlockComplete.JsonRT.link_go, FlockComplete.PrefixAgree.cut_link_go]
      simp only [Array.size_empty, Nat.le_refl, ↓reduceIte]
      obtain ⟨bs, hbs⟩ := (FlockComplete.PrefixAgree.afterLinkPZk_agree (n := 1) (liveAnswers s c.2) (liveCoin s c.2)
        (fun _ _ _ _ => rfl) _root_.Flock.Sha512.hash s.spec #[t] (FlockComplete.MaskRank.masksOf #[t]) schs
        (FlockComplete.tracesOf #[t] (maskWZ t w cell)) (maskTape cell) _ cms _ (by simpa using htab) hp
        (fun j hj => by obtain rfl : j = 0 := by simpa using hj
                        exact ⟨h1, h2⟩)
        (fun j hj => by obtain rfl : j = 0 := by simpa using hj
                        exact hreg) hschs).1 _
      rw [hbs]
      simp

/-- **`PrefixZ` holds.** -/
theorem prefixZ (z : ZkHidden.ZkTab t) : PrefixZ s t z := by
  intro hc w hw c cell n i
  refine ⟨fun hin hnN => ?_, fun h => ?_⟩
  · rw [cutRun_eq]
    have hA := sessionCut_cut_agree (liveCoin s c.2) hnN s.spec (FlockDeploy.tabsOf #[t])
      (FlockComplete.MaskRank.masksOf #[t]) (srcZk s t z c w cell)
    exact couple_getElem? (hA.2 #[] (by simp)) hin
  · obtain ⟨-, -, -, -, -, -, -, hfit⟩ := ctx_facts hc
    have hsz : (honRun s t c w cell).2.size ≤ (answerCounts s).length := by
      have := hfit (liveAnswers s c.2) (maskWZ t w cell) (maskTape cell)
      simp only [answerCounts, List.length_cons, List.length_map]
      unfold honRun
      omega
    have hN1 : 1 ≤ (answerCounts s).length := by simp [answerCounts]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · rcases h with h | h
      · obtain rfl : i = 0 := by omega
        exact honest_zero hc c w cell
      · omega
    · have hC := honest_couple hc c w cell hn
      rcases h with h | h
      · exact couple_getElem? hC h
      · rw [couple_eq_of_size hC (by omega)]

/-! ## The honest session's throws -/

/-- **A repetition's deployed rounds are the plan's.** -/
theorem repRounds_eq (hc : CtxZ s t) : FlockDeploy.repRounds true s.spec t = s.schedule.plan.length := by
  obtain ⟨p, sample, h, hT, hcnt, ht⟩ := hc
  have hset : ∃ b, Verity.Flock.Masked.setting p sample b = .ok s := by
    unfold Verity.Flock.Masked.fitted fittedWith at h
    obtain ⟨⟨spec, t⟩, -, h⟩ := FlockSoundness.except_bind_ok h
    dsimp only at h
    split at h
    case isFalse => cases h
    exact ⟨_, h⟩
  obtain ⟨b, hset⟩ := hset
  obtain ⟨sch, tPad, hz, h1, h2, hplan, -, -⟩ := plan_of_setting hset ht
  have hk6 := (ctx_facts ⟨p, sample, h, hT, hcnt, ht⟩).2.2.2.2.2.2.1
  have hL := ligCoinsSeam_all t.wideLeaf t.m h1 h2
  unfold ligCoinsSeam at hL
  rw [hz] at hL
  simp only [beq_iff_eq] at hL
  rw [hplan]
  simp only [FlockDeploy.repRounds, hz, ↓reduceIte, planZk, replayCoins_toList, tailCoins, List.length_append,
    List.length_cons, List.length_nil, List.length_replicate, Array.toList_append, Array.length_toList, hL]
  simp
  omega

/-- **Repetition `q`'s first answer** is the deployed rep `q`'s first coin. -/
theorem repStart_eq (hc : CtxZ s t) {q : ℕ} (hq : q < 2) : FlockComplete.repStartZk s.spec #[t] q = repAt s q := by
  have := repRounds_eq hc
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

/-- **A session that throws at each repetition's failing check throws where Core's coins before round `i` show a
throw**, having sent at most `i` bodies: its rank check's, pair's and `β`'s throws each within the sends that check's
round leaves (the deployed `sessionPZk_rank_stop`, `_rho_stop`, `_beta_stop` for the honest session, and
`CutThrow.sessionCut_rank_stop`, `_rho_stop`, `_beta_stop` for the reading's). -/
theorem stop_of_checks (hc : CtxZ s t) (ω : Live s) {R : Except String (String × Array ByteArray)}
    {L : Array Hash.Msg}
    (hrank : ∀ q < 2, FlockComplete.MaskRank.maskRankOk
      ((if q % 2 = 1 then FlockComplete.ZkTables.ptsAt (liveAnswers s ω) s.spec #[t] (q / 2) (q - 1) else #[]) ++
        FlockComplete.ZkTables.ptsAt (liveAnswers s ω) s.spec #[t] (q / 2) q)
        (FlockComplete.MaskRank.masksOf #[t])[q / 2]! = false →
      (∃ e, R = .error e) ∧ L.size ≤ FlockComplete.repStartZk s.spec #[t] q +
        ((#[t] : Array _root_.Flock.Stmt)[q / 2]!.m + (#[t] : Array _root_.Flock.Stmt)[q / 2]!.c.kLog - 6))
    (hrho : ∀ q < 2, ∀ {v : _root_.Flock.Schedule × ℕ},
      _root_.Flock.Zk.schedule (#[t] : Array _root_.Flock.Stmt)[q / 2]!.wideLeaf
        (#[t] : Array _root_.Flock.Stmt)[q / 2]!.m = .ok v →
      _root_.Flock.Zk.rhoIndependent
        (FlockComplete.coinKOf (liveAnswers s ω (FlockComplete.repStartZk s.spec #[t] q +
          FlockComplete.piopRoundsZk s.spec (#[t] : Array _root_.Flock.Stmt)[q / 2]! + (v.1.k0 + 2))),
        FlockComplete.coinKOf (liveAnswers s ω (FlockComplete.repStartZk s.spec #[t] q +
          FlockComplete.piopRoundsZk s.spec (#[t] : Array _root_.Flock.Stmt)[q / 2]! + (v.1.k0 + 2) + 1))) = false →
      (∃ e, R = .error e) ∧ L.size ≤ FlockComplete.repStartZk s.spec #[t] q +
        (FlockComplete.piopRoundsZk s.spec (#[t] : Array _root_.Flock.Stmt)[q / 2]! + (v.1.k0 + 4)))
    (hbeta : ∀ q < 2, ∀ {v : _root_.Flock.Schedule × ℕ},
      _root_.Flock.Zk.schedule (#[t] : Array _root_.Flock.Stmt)[q / 2]!.wideLeaf
        (#[t] : Array _root_.Flock.Stmt)[q / 2]!.m = .ok v →
      (FlockComplete.coinOf (liveAnswers s ω (FlockComplete.repStartZk s.spec #[t] q +
        FlockComplete.piopRoundsZk s.spec (#[t] : Array _root_.Flock.Stmt)[q / 2]! +
          (v.1.k0 + 7 + 11 * (v.1.levels.size - 1)) + 2)) 0).isZero = true →
      (∃ e, R = .error e) ∧ L.size ≤ FlockComplete.repStartZk s.spec #[t] q +
        (FlockComplete.piopRoundsZk s.spec (#[t] : Array _root_.Flock.Stmt)[q / 2]! +
          (v.1.k0 + 7 + 11 * (v.1.levels.size - 1)) + 3))
    {i : ℕ} (hT : ThrownZ s t ω i) : (∃ e, R = .error e) ∧ L.size ≤ i := by
  have h0 : (#[t] : Array _root_.Flock.Stmt)[0]! = t := rfl
  obtain ⟨q, hq, hA | ⟨a, ha, hi, hbad⟩ | ⟨b, hb, hi, hbad⟩⟩ := hT
  · obtain ⟨-, hi, hbad⟩ := hA
    have hst := repStart_eq hc hq
    obtain ⟨he, hL⟩ := hrank q hq (by
        interval_cases q
        · simp only [Nat.reduceMod, Nat.reduceDiv, zero_ne_one, ↓reduceIte] at hbad ⊢
          rw [ptsAt_eq hc ω (by decide), masksOf_one]
          exact hbad
        · simp only [Nat.reduceMod, Nat.reduceDiv, Nat.reduceSub, ↓reduceIte] at hbad ⊢
          rw [ptsAt_eq hc ω (by decide), ptsAt_eq hc ω (by decide), masksOf_one]
          exact hbad)
    refine ⟨he, le_trans hL ?_⟩
    interval_cases q <;> simp [rankSlotZ, hst] at hi ⊢ <;> omega
  · unfold rhoOff at ha
    rcases hz : _root_.Flock.Zk.schedule t.wideLeaf t.m with _ | v
    · rw [hz] at ha; cases ha
    · rw [hz] at ha
      obtain ⟨sch, tp⟩ := v
      obtain rfl := Option.some.inj ha
      have hst := repStart_eq hc hq
      obtain ⟨he, hL⟩ := hrho q hq (v := (sch, tp))
        (by interval_cases q <;> simpa [h0] using hz)
        (by interval_cases q <;> simpa [hst, h0, coreK, liveCoin, FlockComplete.coinKOf, Nat.add_assoc] using hbad)
      refine ⟨he, le_trans hL ?_⟩
      interval_cases q <;> simp [hst] at hi ⊢ <;> omega
  · unfold betaOff at hb
    rcases hz : _root_.Flock.Zk.schedule t.wideLeaf t.m with _ | v
    · rw [hz] at hb; cases hb
    · rw [hz] at hb
      obtain ⟨sch, tp⟩ := v
      obtain rfl := Option.some.inj hb
      have hst := repStart_eq hc hq
      obtain ⟨he, hL⟩ := hbeta q hq (v := (sch, tp))
        (by interval_cases q <;> simpa [h0] using hz)
        (by interval_cases q <;> simpa [hst, h0, liveCoin, Nat.add_assoc] using hbad)
      refine ⟨he, le_trans hL ?_⟩
      interval_cases q <;> simp [hst] at hi ⊢ <;> omega

/-- **The honest session throws where Core's coins before round `i` show a throw**, having sent no body `i`. -/
theorem hon_stop (hc : CtxZ s t) (c : Rounds.Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) {i : ℕ} (hT : ThrownZ s t c.2 i) :
    (honRun s t c w cell).2[i]? = none ∧ (honRun s t c w cell).1.toOption = none := by
  obtain ⟨htab, -, -, h1, -, -, hk6, -⟩ := ctx_facts hc
  have hsts : ∀ j (hj : j < (#[t] : Array _root_.Flock.Stmt).size),
      14 ≤ (#[t] : Array _root_.Flock.Stmt)[j].m ∧ 6 ≤ (#[t] : Array _root_.Flock.Stmt)[j].c.kLog := fun j hj => by
    obtain rfl : j = 0 := by simpa using hj
    exact ⟨by simp; omega, by simpa using hk6⟩
  have hspec : s.spec.tables.size = (#[t] : Array _root_.Flock.Stmt).size := by simpa using htab
  rw [honRun_go]
  rcases e : (FlockComplete.sessionPZk (FlockComplete.asksS (liveAnswers s c.2)) Claims.ZKMal.Masked.hsE s.spec
    (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t]) (FlockComplete.tracesOf #[t] (maskWZ t w cell))
    (maskTape cell)).go #[] with ⟨R, L⟩
  obtain ⟨⟨er, rfl⟩, hL⟩ := stop_of_checks hc c.2
    (fun q hq hbad => FlockComplete.ZkTables.sessionPZk_rank_stop (liveAnswers s c.2) _root_.Flock.Sha512.hash s.spec
      #[t] _ _ _ hspec hsts (q := q) (by simpa using hq) hbad e)
    (fun q hq _ hz hbad => FlockComplete.ZkTables.sessionPZk_rho_stop (liveAnswers s c.2) _root_.Flock.Sha512.hash
      s.spec #[t] _ _ _ hspec hsts (q := q) (by simpa using hq) hz hbad e)
    (fun q hq _ hz hbad => FlockComplete.ZkTables.sessionPZk_beta_stop (liveAnswers s c.2) _root_.Flock.Sha512.hash
      s.spec #[t] _ _ _ hspec hsts (q := q) (by simpa using hq) hz hbad e) hT
  exact ⟨Array.getElem?_eq_none (by omega), rfl⟩

/-! ## `StopZ` from the reading's throws -/

/-- **The reading's session throws where Core's coins before round `i` show a throw**, having sent no body `i`: the
cut's `piopCut` (`rankCheckP`), `ligeritoCut` (`rhoIndependent`) and `innerCut` (`β`) make the session's checks on the
same coins. -/
def CutStopZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Rounds.Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (i : ℕ),
    ThrownZ s t c.2 i → (cutRun s t z c w cell).2[i]? = none ∧ (cutRun s t z c w cell).1.toOption = none

/-- **`StopZ` from the reading's throws**, the honest session's from the deployed stops (`hon_stop`). -/
theorem stopZ_of_cut {z : ZkHidden.ZkTab t} (h : CutStopZ s t z) : StopZ s t z := by
  intro hc w hw c cell i hT
  obtain ⟨h1, h3⟩ := h hc w hw c cell i hT
  obtain ⟨h2, h4⟩ := hon_stop hc c w cell hT
  exact ⟨h1, h2, h3, h4⟩

/-- **The headline's table is well formed and its slots fold** (`StmtWF`, `SlotOk`), from the masked setup alone. -/
theorem stmt_ctx (hc : CtxZ s t) : ∀ j (hj : j < (#[t] : Array _root_.Flock.Stmt).size),
    FlockSoundness.Refine.StmtWF (#[t] : Array _root_.Flock.Stmt)[j] ∧
      ∀ r ∈ (#[t] : Array _root_.Flock.Stmt)[j].c.ranges.toList,
        FlockComplete.JsonRT.SlotOk (#[t] : Array _root_.Flock.Stmt)[j].c r := by
  intro j hj
  obtain rfl : j = 0 := by simpa using hj
  obtain ⟨p, sample, -, hT, hcnt, hs⟩ := hc
  obtain ⟨hst, -, -⟩ := masked_setupHidden hT hcnt hs
  refine ⟨(FlockSoundness.Discharge.HiddenExec.setupHidden_wf hst).1, ?_⟩
  rw [zkCoins_toExec hcnt] at hst
  have hu : (Verity.Flock.Masked.tags s.profile.files).typed = false := hT.untyped
  obtain ⟨ls, h⟩ := FlockSoundness.Discharge.Hidden.parseCommit_check hu
    (FlockSoundness.Discharge.Hidden.setupHidden_spec' hst).parse
  exact FlockComplete.JsonRT.hm_check_kinds h

/-- **Core's rounds leave room for both repetitions' sends.** -/
theorem repStart_room (hc : CtxZ s t) :
    FlockComplete.repStartZk s.spec #[t] (2 * (#[t] : Array _root_.Flock.Stmt).size) ≤ (answerCounts s).length := by
  have h1 := repStart_eq hc (q := 1) (by decide)
  have hr := repRounds_eq hc
  rw [show 2 * (#[t] : Array _root_.Flock.Stmt).size = 1 + 1 by rfl, FlockComplete.ZkTables.repStart_succ, h1]
  simp only [Nat.reduceDiv] at hr ⊢
  simp [repAt, answerCounts, rounds, hr]
  omega

/-- **The reading's session throws where Core's coins before round `i` show a throw**, having sent no body `i`
(`stop_of_checks` at the cut's throws, `CutThrow.sessionCut_rank_stop`, `_rho_stop`, `_beta_stop`). -/
theorem cutStopZ (z : ZkHidden.ZkTab t) : CutStopZ s t z := by
  intro hc w hw c cell i hT
  obtain ⟨htab, -, -, -, -, -, -, -⟩ := ctx_facts hc
  have hspec : s.spec.tables.size = (#[t] : Array _root_.Flock.Stmt).size := by simpa using htab
  have hsts := stmt_ctx hc
  have hroom := repStart_room hc
  rw [cutRun_eq]
  unfold cutZ
  rcases e : (FlockComplete.sessionCut (FlockComplete.asksCut (liveCoin s c.2) (answerCounts s).length)
    Claims.ZKMal.Masked.hsE s.spec (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t])
    (srcZk s t z c w cell)).go #[] with ⟨R, L⟩
  obtain ⟨⟨er, rfl⟩, hL⟩ := stop_of_checks hc c.2
    (fun q hq hbad => FlockComplete.CutThrow.sessionCut_rank_stop (liveCoin s c.2) (answerCounts s).length
      (resp := liveAnswers s c.2) (fun _ => rfl) s.spec #[t] _ _ hspec hsts hroom (q := q) (by simpa using hq) hbad e)
    (fun q hq _ hz hbad => FlockComplete.CutThrow.sessionCut_rho_stop (liveCoin s c.2) (answerCounts s).length
      (resp := liveAnswers s c.2) (fun _ => rfl) s.spec #[t] _ _ hspec hsts hroom (q := q) (by simpa using hq) hz hbad
      e)
    (fun q hq _ hz hbad => FlockComplete.CutThrow.sessionCut_beta_stop (liveCoin s c.2) (answerCounts s).length
      (resp := liveAnswers s c.2) (fun _ => rfl) s.spec #[t] _ _ hspec hsts hroom (q := q) (by simpa using hq) hz hbad
      e) hT
  exact ⟨Array.getElem?_eq_none (by omega), rfl⟩

/-- **`StopZ` holds.** -/
theorem stopZ (z : ZkHidden.ZkTab t) : StopZ s t z := stopZ_of_cut (cutStopZ z)

end FlockArgument.Masked

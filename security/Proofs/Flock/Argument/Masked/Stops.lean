import Proofs.Flock.Argument.Masked.Point
import Proofs.Flock.Claims.ZK.PrefixLive
import Proofs.Flock.Claims.ZK.CutPrefix
import Proofs.Flock.Claims.Complete.ZkTables.Pass

/-!
# The stopped runs' prefixes and the throws (`PrefixZ`, `StopZ`)

* `prefixZr`: a run's body `i ≤ n` is the run stopped after round `n`'s: the reading's session for `n` at most Core's
  `N` rounds (`sessionCut_cut_agree`, from `CutPrefix.repCut_cut_agree`), the honest session at every `n`
  (`PrefixAgree.sessionPZk_agree`), and past `N` wholly (`SendsFitZk`).
* `bodiesZ_of_r`: `BodiesZ` from `SessionZ`, `PrefixZr` and `StopZ`.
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

/-- **`PrefixZ` where the reading's run is stopped at most at Core's last round**: a run's body `i ≤ n` is the run
stopped after round `n`'s, for the reading's session at `n ≤ N` (`N` Core's rounds, at which `cutRun` stops), and for
the honest session at every `n`, and past `N` at every body (it sends at most `N`, `SendsFitZk`). -/
def PrefixZr (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Rounds.Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n i : ℕ),
    (i ≤ n → n ≤ (answerCounts s).length → (cutRun s t z c w cell).2[i]? = (cutZ s t z c w cell n).2[i]?) ∧
      (i ≤ n ∨ (answerCounts s).length ≤ n → (honRun s t c w cell).2[i]? = (runZ s t c w cell n).2[i]?)

theorem cutRun_eq (z : ZkHidden.ZkTab t) (c : Rounds.Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : cutRun s t z c w cell = cutZ s t z c w cell (answerCounts s).length := rfl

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

/-- **`PrefixZr` holds.** -/
theorem prefixZr (z : ZkHidden.ZkTab t) : PrefixZr s t z := by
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

/-- A refusal seen before round `n` is seen before every later round. -/
theorem refBeforeZ_mono {ω : Live s} {n n' : ℕ} (h : n ≤ n') (hR : RefBeforeZ s t ω n) : RefBeforeZ s t ω n' := by
  rcases hR with ⟨q, hq, hpos, hO⟩ | hT
  · exact .inl ⟨q, hq, by omega, hO⟩
  · exact .inr (thrownZ_mono h hT)

/-- **`BodiesZ` from the stopped runs, at `PrefixZr`**: as `bodiesZ_of`; past Core's rounds the reading's session is
its run stopped at `N` (`cutRun_eq`), which sends the honest session's bodies stopped there (`SessionZ`), the honest
session's own. -/
theorem bodiesZ_of_r {z : ZkHidden.ZkTab t} (hS : SessionZ s t z) (hP : PrefixZr s t z) (hT : StopZ s t z) :
    BodiesZ s t z := by
  intro hc w hw c cell i hi
  by_cases hR : RefBeforeZ s t c.2 i
  · rcases hR with ⟨q, hq, hpos, hO⟩ | hR
    · exact absurd hO (hi q hq (by omega))
    · obtain ⟨h1, h2, -, -⟩ := hT hc w hw c cell i hR
      rw [h1, h2]
  · by_cases hiN : i ≤ (answerCounts s).length
    · rw [(hP hc w hw c cell i i).1 le_rfl hiN, (hP hc w hw c cell i i).2 (.inl le_rfl), hS hc w hw c cell i hR]
    · have hR' : ¬ RefBeforeZ s t c.2 (answerCounts s).length := fun h => hR (refBeforeZ_mono (by omega) h)
      rw [(hP hc w hw c cell _ i).2 (.inr le_rfl), cutRun_eq, hS hc w hw c cell _ hR']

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
  have h0 : (#[t] : Array _root_.Flock.Stmt)[0]! = t := rfl
  rw [honRun_go]
  rcases e : (FlockComplete.sessionPZk (FlockComplete.asksS (liveAnswers s c.2)) Claims.ZKMal.Masked.hsE s.spec
    (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t]) (FlockComplete.tracesOf #[t] (maskWZ t w cell))
    (maskTape cell)).go #[] with ⟨R, L⟩
  suffices hs : (∃ e, R = .error e) ∧ L.size ≤ i by
    obtain ⟨⟨er, rfl⟩, hL⟩ := hs
    exact ⟨Array.getElem?_eq_none (by omega), rfl⟩
  obtain ⟨q, hq, hA | ⟨a, ha, hi, hbad⟩ | ⟨b, hb, hi, hbad⟩⟩ := hT
  · obtain ⟨-, hi, hbad⟩ := hA
    have hst := repStart_eq hc hq
    obtain ⟨he, hL⟩ := FlockComplete.ZkTables.sessionPZk_rank_stop (liveAnswers s c.2) _root_.Flock.Sha512.hash s.spec
      #[t] _ _ _ hspec hsts (q := q) (by simpa using hq) (by
        interval_cases q
        · simp only [Nat.reduceMod, Nat.reduceDiv, zero_ne_one, ↓reduceIte] at hbad ⊢
          rw [ptsAt_eq hc c.2 (by decide), masksOf_one]
          exact hbad
        · simp only [Nat.reduceMod, Nat.reduceDiv, Nat.reduceSub, ↓reduceIte] at hbad ⊢
          rw [ptsAt_eq hc c.2 (by decide), ptsAt_eq hc c.2 (by decide), masksOf_one]
          exact hbad) e
    refine ⟨he, le_trans hL ?_⟩
    interval_cases q <;> simp [rankSlotZ, hst] at hi ⊢ <;> omega
  · unfold rhoOff at ha
    rcases hz : _root_.Flock.Zk.schedule t.wideLeaf t.m with _ | v
    · rw [hz] at ha; cases ha
    · rw [hz] at ha
      obtain ⟨sch, tp⟩ := v
      obtain rfl := Option.some.inj ha
      have hst := repStart_eq hc hq
      obtain ⟨he, hL⟩ := FlockComplete.ZkTables.sessionPZk_rho_stop (liveAnswers s c.2) _root_.Flock.Sha512.hash
        s.spec #[t] _ _ _ hspec hsts (q := q) (by simpa using hq) (v := (sch, tp))
        (by interval_cases q <;> simpa [h0] using hz)
        (by interval_cases q <;> simpa [hst, h0, coreK, liveCoin, FlockComplete.coinKOf, Nat.add_assoc] using hbad) e
      refine ⟨he, le_trans hL ?_⟩
      interval_cases q <;> simp [hst] at hi ⊢ <;> omega
  · unfold betaOff at hb
    rcases hz : _root_.Flock.Zk.schedule t.wideLeaf t.m with _ | v
    · rw [hz] at hb; cases hb
    · rw [hz] at hb
      obtain ⟨sch, tp⟩ := v
      obtain rfl := Option.some.inj hb
      have hst := repStart_eq hc hq
      obtain ⟨he, hL⟩ := FlockComplete.ZkTables.sessionPZk_beta_stop (liveAnswers s c.2) _root_.Flock.Sha512.hash
        s.spec #[t] _ _ _ hspec hsts (q := q) (by simpa using hq) (v := (sch, tp))
        (by interval_cases q <;> simpa [h0] using hz)
        (by interval_cases q <;> simpa [hst, h0, liveCoin, Nat.add_assoc] using hbad) e
      refine ⟨he, le_trans hL ?_⟩
      interval_cases q <;> simp [hst] at hi ⊢ <;> omega

/-! ## `StopZ` from the reading's throws -/

/-- **The reading's session throws where Core's coins before round `i` show a throw**, having sent no body `i`: the
cut's `piopCut` (`rankCheckP`), `ligeritoCut` (`rhoIndependent`) and `innerCut` (`β`) make the session's checks on the
same coins. Open: the tree has no throw lemma for the cut's phases (its `CutFree.*_ret` are the returning ones). -/
def CutStopZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Rounds.Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (i : ℕ),
    ThrownZ s t c.2 i → (cutRun s t z c w cell).2[i]? = none ∧ (cutRun s t z c w cell).1.toOption = none

/-- **`StopZ` from the reading's throws**, the honest session's from the deployed stops (`hon_stop`). -/
theorem stopZ_of_cut {z : ZkHidden.ZkTab t} (h : CutStopZ s t z) : StopZ s t z := by
  intro hc w hw c cell i hT
  obtain ⟨h1, h3⟩ := h hc w hw c cell i hT
  obtain ⟨h2, h4⟩ := hon_stop hc c w cell hT
  exact ⟨h1, h2, h3, h4⟩

end FlockArgument.Masked

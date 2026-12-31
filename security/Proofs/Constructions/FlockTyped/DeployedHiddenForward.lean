module

public import Proofs.Constructions.FlockTyped.DeployedHiddenStart

/-! The forward direction of masked Flock's opening: when the deployed `Flock.Zk.ligerito` accepts, its level 0 is the
typed masked level 0 from the hand-over's start, and the levels above and the final check are the plain opening's
(`hidden_run_forward`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Transcript Poly MerkleScheme)
open FlockSoundness.Refine

section run
variable {ms : MerkleScheme} {word : F128 → Word} {leaf : List Word → List Bool → ByteArray}

open FlockSoundness.Discharge.ZkExec (finalProgZ kOf queryLevel0_val consE0 extraE) in
/-- **The deployed masked opening's run beside the typed masked level 0**: when `Flock.Zk.ligerito` accepts on well
formed rounds at a schedule that is the typed masked one, the initial cap is the commitment's, the padding has the
schedule's length, the repetition is one of two and the pair's coins are independent; the level loop from level 1
ends in `LastFrom` on the typed fold from the typed masked level 0, and the final check passes there. -/
theorem hidden_run_forward (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0)
    (hpw : ∀ x, packing.pack (word x) = x) (m : ℕ) (low : 25 ≤ m) (high : m ≤ 35) (sch : _root_.Flock.Schedule)
    (tPad : ℕ) (hH : HiddenMatches m sch tPad) (T : F128) (cap : Array ByteArray) (p : LigeritoProof)
    (basisAtD : Array F256 → ℕ → Array F256) (zl : _root_.Flock.Zk.Level0) (htp : zl.tPad = tPad)
    {t t' : Transcript} {rec : _root_.Flock.Zk.L0Rec} (hwf : RoundsWF t.rounds)
    (h : _root_.Flock.Zk.ligerito ms sch T cap p basisAtD zl t = .ok (rec, t')) :
    let L0 := hiddenLevel0T m word p zl.msgs t.rounds t.k zl.rep
    (p.initialCap == cap) = true ∧ zl.msgs.ybar.size = tPad ∧ zl.rep < 2 ∧
      independent (hiddenCoins m t.rounds t.k).pair = true ∧
      ∃ (out : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st st' : LState) (tr : Transcript),
        LastFrom m ms.node leaf (8 * ms.saltBytes) word cap p t.rounds (t.k + 2) out st tr
          ((List.range' 1 (levelsAt m - 2)).foldl (stepT m word p t.rounds (t.k + 2))
            (L0.1, [cap.toList, (foldAt m p 0).cap], [L0.2])) L0.2
          (Paths0 m ms.node leaf (8 * ms.saltBytes) word cap p L0.2) ∧
        finalProgZ p basisAtD (m - 7) T (wides (widesFrom t.rounds (t.k + 2) (firstLanes m)))
          (wide (hiddenCoins m t.rounds t.k).pair.1, wide (hiddenCoins m t.rounds t.k).pair.2) out.2.2.1 out.2.2.2
          st tr = .ok ((rec, st'), t') := by
  intro L0
  obtain ⟨hM, hseam0, hq0, hcols0, hla0, hd0, hc0, hs0, hq2, hfl, hcc, h13, h4c, htP⟩ := hH
  have hM' := hM
  obtain ⟨hn, hk0, hext, hsize, ⟨hn7, h2, hl0, hc0', hl4, hcols, hext'⟩, h3, hlv⟩ := hM
  have hk0' : 1 ≤ sch.k0 := by rw [hk0]; unfold firstLanes; split_ifs <;> omega
  unfold _root_.Flock.Zk.ligerito at h
  obtain ⟨hcap, h⟩ := check_bind h
  obtain ⟨hzl, h⟩ := check_bind h
  obtain ⟨t₁, k₁, h⟩ := label_bind h
  obtain ⟨t₂, k₂, h⟩ := absorbF_bind h
  obtain ⟨t₃, k₃, h⟩ := absorbBytes_bind h
  obtain ⟨t₃', k₃', h⟩ := label_bind h
  obtain ⟨⟨rc', stF⟩, t₄, h₄, h⟩ := bind_ok h
  obtain ⟨rfl, rfl⟩ := pure_ok h
  rw [StateT.run] at h₄
  obtain ⟨z, t₅, h₅, h₄⟩ := lift_bind h₄
  obtain ⟨hn₅, rfl, hr₅, hk₅⟩ := sampleVec_ok (by omega) h₅
  obtain ⟨y₀, hy₀, h₄⟩ := nextOod_bind h₄
  obtain ⟨_, t₆, h₆, h₄⟩ := lift_bind h₄
  have k₆ := absorbF_ok h₆
  obtain ⟨t₇, k₇, h₄⟩ := claimPow_bind h₄
  obtain ⟨bc, t₈, h₈, h₄⟩ := lift_bind h₄
  obtain ⟨-, hn₈, rfl, hr₈, hk₈⟩ := sample_ok h₈
  obtain ⟨stA, hstA, h₄⟩ := lmodify_bind' h₄
  obtain ⟨m₀, t₉, hm₀, k₉, h₄⟩ := nextMsg_bind h₄
  obtain ⟨stB, hstB, h₄⟩ := lmodify_bind' h₄
  obtain ⟨lane, st₁₀, t₁₀, h₁₀, h₄⟩ := lbind_ok h₄
  rw [lforIn_range_eq] at h₁₀
  obtain ⟨hr₁₀, hk₁₀, hn₁₀, hlane1, hlane2, hs₁₀, hq₁₀, hmsg₁₀, hood₁₀, hoods₁₀, hconss₁₀, hind, hqn₁₀, hcn₁₀,
    hcbn₁₀⟩ :=
    lanes_runZ p sch zl hk0' _ _ _ _ _ _ h₁₀
  try dsimp only at h₄
  obtain ⟨_, t₁₁, h₁₁, h₄⟩ := lift_bind h₄
  have k₁₁ := absorbBytes_ok h₁₁
  obtain ⟨hnA, hnB, yA, mA, t₁₂, hyA, hmA, hr₁₂, hk₁₂, h₄⟩ :=
    oodIntro_bind (show sch.n - sch.k0 + 1 ≠ 0 by omega) h₄
  obtain ⟨hnC, hnD, yB, mB, t₁₃, hyB, hmB, hr₁₃, hk₁₃, h₄⟩ :=
    oodIntro_bind (show sch.n - sch.k0 + 1 ≠ 0 by omega) h₄
  obtain ⟨hnQ, hnQ', hmc, t₁₄, hr₁₄, hk₁₄, h₄⟩ := queryLevel0_val hseam0.q_ne_zero h₄
  dsimp only at h₄
  obtain ⟨extra, stX, tX, hX, h₄'⟩ := lbind_ok h₄
  clear h₄
  rw [lforIn_range_eq, List.forIn_pure_yield_eq_foldl] at hX
  obtain ⟨hxe, rfl, rfl⟩ := lpure_ok hX
  obtain ⟨mq, t₁₅, hmq, k₁₅, h₄⟩ := nextMsg_bind h₄'
  obtain ⟨t₁₆, k₁₆, h₄⟩ := claimPow_bind h₄
  obtain ⟨bq, t₁₇, h₁₇, h₄⟩ := lift_bind h₄
  obtain ⟨-, hn₁₇, rfl, hr₁₇, hk₁₇⟩ := sample_ok h₁₇
  obtain ⟨stL, hstL, h₄⟩ := lmodify_bind' h₄
  obtain ⟨out, st₁₈, t₁₈, hloop, hcont⟩ := lbind_ok h₄
  rw [lforIn_range_eq] at hloop
  obtain ⟨hzy, hzr⟩ : zl.msgs.ybar.size = zl.tPad ∧ zl.rep < 2 := by simpa [_root_.Flock.Zk.EXTRA_LANES] using hzl
  have er₃ : t₃'.rounds = t.rounds := by rw [k₃'.2, k₃.2, k₂.2, k₁.2]
  have ek₃ : t₃'.k = t.k := by rw [k₃'.1, k₃.1, k₂.1, k₁.1]
  have er₇ : t₇.rounds = t.rounds := by rw [k₇.2, k₆.2, hr₅, er₃]
  have ek₇ : t₇.k = t.k + 1 := by rw [k₇.1, k₆.1, hk₅, ek₃]
  have er₉ : t₉.rounds = t.rounds := by rw [k₉.2, hr₈, er₇]
  have ek₉ : t₉.k = t.k + 2 := by rw [k₉.1, hk₈, ek₇]
  have er₁₁ : t₁₁.rounds = t.rounds := by rw [k₁₁.2, hr₁₀, er₉]
  have ek₁₁ : t₁₁.k = t.k + 4 + firstLanes m := by rw [k₁₁.1, hk₁₀, ek₉, hk0]; omega
  have er₁₂ : t₁₂.rounds = t.rounds := hr₁₂.trans er₁₁
  have ek₁₂ : t₁₂.k = t.k + 6 + firstLanes m := by rw [hk₁₂, ek₁₁]; omega
  have er₁₃ : t₁₃.rounds = t.rounds := hr₁₃.trans er₁₂
  have ek₁₃ : t₁₃.k = t.k + 8 + firstLanes m := by rw [hk₁₃, ek₁₂]; omega
  have er₁₆ : t₁₆.rounds = t.rounds := by rw [k₁₆.2, k₁₅.2, hr₁₄, er₁₃]
  have ek₁₆ : t₁₆.k = t.k + 10 + firstLanes m := by rw [k₁₆.1, k₁₅.1, hk₁₄, ek₁₃]; omega
  have er₁₇ : t₁₇.rounds = t.rounds := hr₁₇.trans er₁₆
  have ek₁₇ : t₁₇.k = t.k + 11 + firstLanes m := by rw [hk₁₇, ek₁₆]; omega
  have hlane : lane.1 = wides (widesFrom t.rounds (t.k + 2) (firstLanes m)) := by
    apply Array.ext'
    rw [hlane1, er₉, ek₉, ← hk0, consumed_eq_map]
    simp [wides, widesFrom, List.range'_eq_map_range, kOf, wideAt, coinsAt, wide]
  have hpair : lane.2 = (wide (hiddenCoins m t.rounds t.k).pair.1, wide (hiddenCoins m t.rounds t.k).pair.2) := by
    rw [hlane2, er₉, ek₉, hk0]
    rw [show t.k + 2 + firstLanes m + 1 = t.k + 3 + firstLanes m by omega]
    rfl
  have hindep : independent (hiddenCoins m t.rounds t.k).pair = true := by
    rw [hpair] at hind
    unfold _root_.Flock.Zk.rhoIndependent at hind
    have := isZero_iff.mp hind
    unfold independent
    simp only [Bool.not_eq_eq_eq_not, Bool.not_true, decide_eq_false_iff_not]
    exact this
  have e3c : (t₃'.rounds[t₃'.k]!).coins = coinsAt t.rounds t.k := by rw [er₃, ek₃]; rfl
  have e7b : (t₇.rounds[t₇.k]!).coins.getD 0 0 = oneAt t.rounds (t.k + 1) := by rw [er₇, ek₇]; rfl
  have e11c : (t₁₁.rounds[t₁₁.k]!).coins = coinsAt t.rounds (t.k + 4 + firstLanes m) := by
    rw [← Nat.add_zero t₁₁.k, coins_of er₁₁ ek₁₁ 0]; rfl
  have e11b : (t₁₁.rounds[t₁₁.k + 1]!).coins.getD 0 0 = oneAt t.rounds (t.k + 5 + firstLanes m) := by
    rw [one_of er₁₁ ek₁₁ 1]; congr 1; omega
  have e12c : (t₁₂.rounds[t₁₂.k]!).coins = coinsAt t.rounds (t.k + 6 + firstLanes m) := by
    rw [← Nat.add_zero t₁₂.k, coins_of er₁₂ ek₁₂ 0]; rfl
  have e12b : (t₁₂.rounds[t₁₂.k + 1]!).coins.getD 0 0 = oneAt t.rounds (t.k + 7 + firstLanes m) := by
    rw [one_of er₁₂ ek₁₂ 1]; congr 1; omega
  have e13c : (t₁₃.rounds[t₁₃.k]!).coins = coinsAt t.rounds (t.k + 8 + firstLanes m) := by
    rw [← Nat.add_zero t₁₃.k, coins_of er₁₃ ek₁₃ 0]; rfl
  have e13a : (t₁₃.rounds[t₁₃.k + 1]!).coins = coinsAt t.rounds (t.k + 9 + firstLanes m) := by
    rw [coins_of er₁₃ ek₁₃ 1]; congr 1; omega
  have e16 : (t₁₆.rounds[t₁₆.k]!).coins.getD 0 0 = oneAt t.rounds (t.k + 10 + firstLanes m) := by
    rw [← Nat.add_zero t₁₆.k, one_of er₁₆ ek₁₆ 0]; rfl
  have hP0 : _root_.Flock.positions (sch.levels.getD 0 default) (t₁₃.rounds[t₁₃.k]!).coins =
      (positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m) (coinsAt t.rounds (t.k + 8 + firstLanes m)).toList).toArray := by
    rw [positions_deployed (hiddenLevel0 m) _ hs0.symm hd0.symm _ (by
      rw [Array.length_toList, ← e13c, RoundsWF.get (er₁₃ ▸ hwf), hnQ, hq0]), Array.toArray_toList, e13c]
  obtain ⟨hrw0, hrl0⟩ := merkleCheck_rows hmc
  rw [positions_size _ hseam0] at hrw0 hrl0
  have hα0 : (sch.levels.getD 0 default).q ≤ 2 ^ (coinsAt t.rounds (t.k + 9 + firstLanes m)).size := by
    rw [← e13a, RoundsWF.get (er₁₃ ▸ hwf), hnQ']
    have := Nat.lt_log2_self (n := (sch.levels.getD 0 default).q - 1); have := hseam0.q_ne_zero; omega
  have hE : consE0 p.initialProof.rows (sch.levels.getD 0 default).q (2 ^ (sch.levels.getD 0 default).lanes)
      (coinsAt t.rounds (t.k + 9 + firstLanes m)) lane.1 = wide (enforced packing.pack
        (widesFrom t.rounds (t.k + 2) (firstLanes m)) (coinsAt t.rounds (t.k + 9 + firstLanes m)).toList
        ((p.initialProof.rows.toList.map (·.toList.map word)).map (·.take (2 ^ firstLanes m)))) := by
    have hw : (widesFrom t.rounds (t.k + 2) (firstLanes m)).length = firstLanes m := by simp [widesFrom]
    have := enforced0_deployed packing.pack word hpw (widesFrom t.rounds (t.k + 2) (firstLanes m))
      (coinsAt t.rounds (t.k + 9 + firstLanes m)).toList p.initialProof.rows _ hrw0
      (fun j hj => by rw [hrl0 j hj, hla0, hfl, hw, _root_.Flock.Zk.EXTRA_LANES]; omega)
      (by rw [Array.length_toList]; exact hα0)
    rw [hw] at this
    rw [hlane, hla0, hfl, ← this, Array.toArray_toList]
    simp [wides]
  have hcol : (hiddenLevel0 m).cols = m - 7 - firstLanes m := hcc
  have hfl6 : firstLanes m ≤ 6 := by unfold firstLanes; split_ifs <;> omega
  have hpos0 : (positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m)
      (coinsAt t.rounds (t.k + 8 + firstLanes m)).toList).length = (sch.levels.getD 0 default).q := by
    rw [← List.size_toArray, ← hP0, positions_size _ hseam0]
  have hX : extra = wide (blindSum omega packing.pack _root_.Flock.Zk.PAD_C (hiddenLevel0 m) zl.rep
      (hiddenCoins m t.rounds t.k).pair (zl.msgs.ybar.toList.map unwide)
      (positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m) (coinsAt t.rounds (t.k + 8 + firstLanes m)).toList)
      (coinsAt t.rounds (t.k + 9 + firstLanes m)).toList (p.initialProof.rows.toList.map (·.toList.map word))) := by
    have hx : extra = extraE p.initialProof.rows (_root_.Flock.positions (sch.levels.getD 0 default)
        (t₁₃.rounds[t₁₃.k]!).coins) (2 ^ (sch.levels.getD 0 default).lanes) zl.rep (sch.levels.getD 0 default).cols
        lane.2 (t₁₃.rounds[t₁₃.k + 1]!).coins zl.msgs.ybar := by rw [hxe]; rfl
    have hyb : zl.msgs.ybar.size ≤ 2 ^ (hiddenLevel0 m).cols := by
      rw [hzy, htp, htP, hcol]
      have : hiddenQueries m ≤ 277 := by unfold hiddenQueries; split_ifs <;> omega
      have : 2 ^ 12 ≤ 2 ^ (m - 7 - firstLanes m) := Nat.pow_le_pow_right (by omega) (by omega)
      omega
    rw [hx, hP0, hla0, hcols0, e13a, hpair, ← Array.toArray_toList (xs := coinsAt t.rounds (t.k + 9 + firstLanes m)),
      extra_deployed packing.pack word hpw (hiddenLevel0 m) (by rw [hcol]; omega) p.initialProof.rows _ zl.rep hzr _ _
        _ hyb (by rw [hrw0, hpos0]) (fun j hj => by rw [hrl0 j (by rw [← hpos0]; exact hj), hla0]; rfl)
        (by rw [hpos0, Array.length_toList]; exact hα0)]
    rfl
  have hfin : finalProgZ p basisAtD sch.n T lane.1 lane.2 out.2.2.1 out.2.2.2 st₁₈ t₁₈ = .ok ((rec, stF), t') := hcont
  have hI0 : LoopFrom m ms.node leaf (8 * ms.saltBytes) word cap p t.rounds (t.k + 2) 0
      (sch.n - sch.k0 + 1, p.recursiveCaps[0]!, #[], 0) stL t₁₇ (L0.1, [cap.toList, (foldAt m p 0).cap], [L0.2])
      L0.2 (Paths0 m ms.node leaf (8 * ms.saltBytes) word cap p L0.2) := by
    subst hstL hstB hstA
    simp only at hmsg₁₀ hood₁₀ hoods₁₀ hconss₁₀ hs₁₀ hq₁₀ hqn₁₀ hcn₁₀ hcbn₁₀ hyA hmA hyB hmB hmq ⊢
    refine ⟨At.sim ?hA ?_ rfl ?_ rfl (by simp), ?_, ?_, ?_, fun l hl h1 => absurd hl (by omega), ?_⟩
    case hA =>
      refine ⟨er₁₇, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [ek₁₇]; simp [startAt]; omega
      · simp only [L0, hiddenLevel0T_eq]
        rw [e11b, e12b, e13a, e16, hs₁₀, hq₁₀, hE, hX]
        have eyA : p.oodValues[1]! = yA := by have := getElem!_of_some hyA; rwa [hood₁₀] at this
        have eyB : p.oodValues[2]! = yB := by have := getElem!_of_some hyB; rwa [hood₁₀] at this
        have emA : p.messages[firstLanes m + 1]! = mA := by
          have := getElem!_of_some hmA; rwa [hmsg₁₀, hk0, show 0 + 1 + firstLanes m = firstLanes m + 1 by omega] at this
        have emB : p.messages[firstLanes m + 2]! = mB := by
          have := getElem!_of_some hmB
          rwa [hmsg₁₀, hk0, show 0 + 1 + firstLanes m + 1 = firstLanes m + 2 by omega] at this
        have emq : p.messages[firstLanes m + 3]! = mq := by
          have := getElem!_of_some hmq
          rwa [hmsg₁₀, hk0, show 0 + 1 + firstLanes m + 1 + 1 = firstLanes m + 3 by omega] at this
        rw [eyA, eyB, emA, emB, emq, hk0, show 0 + 1 + firstLanes m - 1 = firstLanes m by omega]
        exact hidden_tracks _ _ _ _ _ _ _ yA yB _ _ _
      · rw [hmsg₁₀, hk0]; simp [msgAt]; omega
      · rw [hood₁₀]
      · rw [hcbn₁₀]
      · rw [hqn₁₀]
      · rw [hcn₁₀]
      · simp only [L0, hiddenLevel0T_eq, hiddenStartT]
        rw [hoods₁₀, e11c, e11b, e12c, e12b, e3c, e7b]
        simp [oodCtx]
      · simp only [L0, hiddenLevel0T_eq]
        rw [hconss₁₀, hP0, e13a, e16, show sch.n - sch.k0 = (hiddenLevel0 m).cols by rw [hn, hk0, hcol]]
        simp [consCtx]
    · show sch.n - sch.k0 + 1 = (levelAt m 1).cols + 4
      rw [hn, hk0]
      have : (levelAt m 0).cols = m - 7 - firstLanes m := rfl
      omega
    · simp only [L0, hiddenLevel0T_eq]; rfl
    · simp [capOf, foldAt, List.range_succ]
    · rfl
    · have hmc' := hmc
      rw [hc0, hd0, hla0, hP0] at hmc'
      obtain ⟨hw, hp⟩ := (merkleCheck_iff_at hh salted _ (hiddenLevel0 m) cap _ _ _ _).mp hmc'
      have hq0' : (hiddenLevel0 m).queries = hiddenQueries m := by
        rw [hiddenLevel0, hiddenSchedule_getD m 0 (by omega)]; rfl
      have hho : (hiddenOpenings m word p).headD ⟨[], [], []⟩ = queried word p.initialProof.rows
          p.initialProof.siblings p.initialProof.salts ((hiddenLevel0 m).d - (hiddenLevel0 m).cap) (hiddenQueries m) := by
        unfold hiddenOpenings openingsOf
        rw [show levelsAt m = (levelsAt m - 1) + 1 by omega, List.range_succ_eq_map]
        rfl
      have hpl : (positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m)
          (coinsAt t.rounds (t.k + 8 + firstLanes m)).toList).length = hiddenQueries m := by rw [hpos0, hq0, hq0']
      refine ⟨⟨hw.1, hw.2.1, ?_⟩, ?_⟩
      · rw [hw.2.2, List.size_toArray, hpl]
      · simp only [L0, hiddenLevel0T_eq]
        rw [hho, ← hpl]
        exact hp
    · exact conss_push_pos (by rw [hconss₁₀]; simp) (pos_le_alpha _ hseam0 _ _ (by
        rw [RoundsWF.get (er₁₃ ▸ hwf)]; exact hnQ'))
  have hL := loop_from hh salted hpw m sch hM' cap p t.rounds (t.k + 2) hwf L0.2 _ _ out stL st₁₈ t₁₇ t₁₈ _ hI0 hloop
  rw [show sch.levels.size - 1 - 1 = levelsAt m - 2 by omega] at hL
  refine ⟨hcap, htp ▸ hzy, hzr, hindep, out, st₁₈, stF, t₁₈, hL, ?_⟩
  rw [← hlane, ← hpair, show m - 7 = sch.n by omega]
  exact hfin

end run

end Constructions.FlockTyped.Deployed

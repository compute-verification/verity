import Proofs.Constructions.FlockTyped.DeployedOpeningForwardLoop

/-! The forward direction: when the deployed opening (`Flock.ligerito`) accepts, the typed `checkOpening` accepts on
the same proof and coins. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Transcript Poly MerkleScheme)
open FlockSoundness.Refine

section run
variable {ms : MerkleScheme} {word : F128 → Word} {node : Root → Root → Root}
  {leaf : List Word → List Bool → Root}

theorem run_forward (hh : Hashes ms word node leaf) (salted : ms.saltBytes ≠ 0)
    (hpw : ∀ x, packing.pack (word x) = x) (m : ℕ) (low : 22 ≤ m) (high : m ≤ 35) (sch : _root_.Flock.Schedule)
    (hM : Matches m sch)
    (T : F128) (cap : Array ByteArray) (p : LigeritoProof) (basisAtD : Array F256 → ℕ → Array F256)
    {t t' : Transcript} (hwf : RoundsWF t.rounds)
    (h : _root_.Flock.ligerito ms sch T cap p basisAtD t = .ok ((), t')) :
    (p.initialCap == cap) = true ∧ ∃ (out : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st st' : LState)
      (tr tr' : Transcript), LastInv m node leaf (8 * ms.saltBytes) word cap p t.rounds t.k out st tr
        ((List.range' 1 (levelsAt m - 2)).foldl (stepT m word p t.rounds t.k)
          (stepT m word p t.rounds t.k (begin T p.oodValues[0]! (unsaid p.messages[0]!)
            (coinsAt t.rounds t.k).toList (oneAt t.rounds (t.k + 1)), [cap.toList.map root], []) 0)) ∧
      finalProg p basisAtD (m - 7) (wides (widesFrom t.rounds (t.k + 2) (firstLanes m))) out.2.2.1 out.2.2.2 st tr =
        .ok (((), st'), tr') := by
  have hM' := hM
  obtain ⟨hn, hk0, hext, hsize, ⟨hn7, h2, hl0, hc0, hl4, hcols, hext'⟩, h3, hlv⟩ := hM
  unfold _root_.Flock.ligerito at h
  obtain ⟨hcap, h⟩ := check_bind h
  obtain ⟨t₁, k₁, h⟩ := label_bind h
  obtain ⟨t₂, k₂, h⟩ := absorbF_bind h
  obtain ⟨t₃, k₃, h⟩ := absorbBytes_bind h
  obtain ⟨⟨u, stF⟩, t₄, h₄, h⟩ := bind_ok h
  obtain ⟨-, rfl⟩ := pure_ok h
  rw [StateT.run] at h₄
  obtain ⟨z, t₅, h₅, h₄⟩ := lift_bind h₄
  obtain ⟨hn₅, rfl, hr₅, hk₅⟩ := sampleVec_ok (by omega) h₅
  obtain ⟨y₀, hy₀, h₄⟩ := nextOod_bind h₄
  obtain ⟨_, t₆, h₆, h₄⟩ := lift_bind h₄
  have k₆ := absorbF_ok h₆
  obtain ⟨t₇, k₇, h₄⟩ := claimPow_bind h₄
  obtain ⟨bc, t₈, h₈, h₄⟩ := lift_bind h₄
  obtain ⟨-, hn₈, rfl, hr₈, hk₈⟩ := sample_ok h₈
  have h₄ := lmodify_bind h₄
  obtain ⟨m₀, t₉, hm₀, k₉, h₄⟩ := nextMsg_bind h₄
  obtain ⟨st0, hst0, h₄⟩ := lmodify_bind' h₄
  obtain ⟨initCh, st₁₀, t₁₀, h₁₀, h₄⟩ := lbind_ok h₄
  rw [lforIn_range_eq] at h₁₀
  obtain ⟨er₁₀, ek₁₀, hn₁₀, hmsg₁₀, hch₁₀, hst₁₀⟩ := challenges_run p _ 0 _ _ _ _ _ _ h₁₀
  obtain ⟨_, t₁₁, h₁₁, h₄⟩ := lift_bind h₄
  have k₁₁ := absorbBytes_ok h₁₁
  obtain ⟨hnA, hnB, yA, mA, t₁₂, hyA, hmA, hr₁₂, hk₁₂, h₄⟩ := oodIntro_bind (by omega) h₄
  obtain ⟨hnC, hnD, yB, mB, t₁₃, hyB, hmB, hr₁₃, hk₁₃, h₄⟩ := oodIntro_bind (by omega) h₄
  have hlv0 := (hlv 0 (by omega)).1
  obtain ⟨hnQ, hnQ', hmc, t₁₄, hr₁₄, hk₁₄, h₄⟩ := queryLevel_bind hlv0.q_ne_zero h₄
  obtain ⟨mq, t₁₅, hmq, k₁₅, h₄⟩ := nextMsg_bind h₄
  obtain ⟨t₁₆, k₁₆, h₄⟩ := claimPow_bind h₄
  obtain ⟨bq, t₁₇, h₁₇, h₄⟩ := lift_bind h₄
  obtain ⟨-, hn₁₇, rfl, hr₁₇, hk₁₇⟩ := sample_ok h₁₇
  obtain ⟨stL, hstL, h₄⟩ := lmodify_bind' h₄
  obtain ⟨out, st₁₈, t₁₈, hloop, hcont⟩ := lbind_ok h₄
  rw [lforIn_range_eq] at hloop
  have hfin : finalProg p basisAtD sch.n initCh out.2.2.1 out.2.2.2 st₁₈ t₁₈ = .ok ((u, stF), t') := hcont
  subst hst₁₀
  have er₉ : t₉.rounds = t.rounds := by rw [k₉.2, hr₈, k₇.2, k₆.2, hr₅, k₃.2, k₂.2, k₁.2]
  have ek₉ : t₉.k = t.k + 2 := by rw [k₉.1, hk₈, k₇.1, k₆.1, hk₅, k₃.1, k₂.1, k₁.1]
  have er₁₁ : t₁₁.rounds = t.rounds := by rw [k₁₁.2, er₁₀, er₉]
  have ek₁₁ : t₁₁.k = t.k + 2 + sch.k0 := by rw [k₁₁.1, ek₁₀, ek₉]
  have er₁₂ : t₁₂.rounds = t.rounds := hr₁₂.trans er₁₁
  have ek₁₂ : t₁₂.k = t.k + 4 + sch.k0 := by rw [hk₁₂, ek₁₁]; omega
  have er₁₃ : t₁₃.rounds = t.rounds := hr₁₃.trans er₁₂
  have ek₁₃ : t₁₃.k = t.k + 6 + sch.k0 := by rw [hk₁₃, ek₁₂]; omega
  have er₁₆ : t₁₆.rounds = t.rounds := by rw [k₁₆.2, k₁₅.2, hr₁₄, er₁₃]
  have ek₁₆ : t₁₆.k = t.k + 8 + sch.k0 := by rw [k₁₆.1, k₁₅.1, hk₁₄, ek₁₃]; omega
  have er₁₇ : t₁₇.rounds = t.rounds := hr₁₇.trans er₁₆
  have ek₁₇ : t₁₇.k = t.k + 9 + sch.k0 := by rw [hk₁₇, ek₁₆]; omega
  have e₇ : (t₇.rounds[t₇.k]!).coins.getD 0 0 = oneAt t.rounds (t.k + 1) := by
    rw [k₇.2, k₆.2, hr₅, k₃.2, k₂.2, k₁.2, k₇.1, k₆.1, hk₅, k₃.1, k₂.1, k₁.1]; rfl
  have e₃ : (t₃.rounds[t₃.k]!).coins = coinsAt t.rounds t.k := by rw [k₃.2, k₂.2, k₁.2, k₃.1, k₂.1, k₁.1]; rfl
  have hA0 : At m p t.rounds t.k 0 st0 t₉ (begin T p.oodValues[0]! (unsaid p.messages[0]!)
      (coinsAt t.rounds t.k).toList (oneAt t.rounds (t.k + 1))) := by
    subst hst0
    refine ⟨er₉, by rw [ek₉]; rfl, ?_, rfl, rfl, rfl, rfl, rfl, ?_, rfl⟩
    · rw [e₇, ← getElem!_of_some hy₀, ← getElem!_of_some hm₀]
      exact begin_tracks T _ _ _ _
    · rw [e₃, e₇, ← getElem!_of_some hy₀]
      simp [begin, oodCtx]
  obtain ⟨hseam0, hq0, hcols0, hla0, hd0, hc0', hs0, -, -, -, -⟩ := hlv 0 (by omega)
  have hnq0 : (t₁₃.rounds[t₁₃.k]!).coins.size = (sch.levels.getD 0 default).q := by
    rw [RoundsWF.get (er₁₃ ▸ hwf)]; exact hnQ
  have hnα0 : (t₁₃.rounds[t₁₃.k + 1]!).coins.size = Nat.log2 ((sch.levels.getD 0 default).q - 1) + 1 := by
    rw [RoundsWF.get (er₁₃ ▸ hwf)]; exact hnQ'
  have hst₀ : startAt m t.k 0 = t.k + 2 := rfl
  have hla₀ : (levelAt m 0).lanes = sch.k0 := by rw [hk0]; rfl
  obtain ⟨hw0, hp0, hpos0, hrows0, hrow0⟩ := merkle_level hh salted m cap p t.rounds t.k 0 (by omega) _ hseam0 hq0
    hla0 hd0 hc0' hs0 cap (by simp [capOf]) p.initialProof.rows p.initialProof.siblings p.initialProof.salts
    (by simp [openedAt]) _ (by rw [← Nat.add_zero t₁₃.k, coins_of er₁₃ ek₁₃ 0, hst₀, hla₀, if_pos (by omega)]; congr 1; omega) hnq0 hmc
  have hP0 : _root_.Flock.positions ((fun i => sch.levels.getD i default) 0) (t₁₃.rounds[t₁₃.k]!).coins =
      (positions (fun c : F128 => c.lo.toNat) (levelAt m 0) (t₁₃.rounds[t₁₃.k]!).coins.toList).toArray :=
    positions_at m 0 _ hs0 hd0 hq0 _ hnq0
  have hcn0 : sch.n - sch.k0 = (levelAt m 0).cols := by rw [hn, hk0]; rfl
  have hA1 := level_run m word hpw p t.rounds t.k 0 st0 t₉ _ hA0 (by omega) p.initialProof.rows (by simp [openedAt])
    (by rw [hrows0, hq0]) (fun j hj => by rw [hrow0 j (by omega), hla0]) (widesFrom t₉.rounds t₉.k sch.k0)
    (by rw [er₉, ek₉, hla₀, hst₀]) (msgsFrom p st0.msg sch.k0) (by rw [hla₀]; subst hst0; rfl) initCh (by rw [hch₁₀]; simp)
    (t₁₁.rounds[t₁₁.k]!).coins (t₁₂.rounds[t₁₂.k]!).coins (t₁₃.rounds[t₁₃.k]!).coins (t₁₃.rounds[t₁₃.k + 1]!).coins
    ((t₁₁.rounds[t₁₁.k + 1]!).coins.getD 0 0) ((t₁₂.rounds[t₁₂.k + 1]!).coins.getD 0 0)
    ((t₁₆.rounds[t₁₆.k]!).coins.getD 0 0) yA yB mA mB mq
    (by rw [← Nat.add_zero t₁₁.k, coins_of er₁₁ ek₁₁ 0, hst₀, hla₀]; all_goals (congr 1 <;> omega)) (by rw [one_of er₁₁ ek₁₁ 1, hst₀, hla₀]; all_goals (congr 1 <;> omega))
    (by rw [← Nat.add_zero t₁₂.k, coins_of er₁₂ ek₁₂ 0, hst₀, hla₀]; all_goals (congr 1 <;> omega))
    (by rw [one_of er₁₂ ek₁₂ 1, hst₀, hla₀]; all_goals (congr 1 <;> omega))
    (by rw [← Nat.add_zero t₁₃.k, coins_of er₁₃ ek₁₃ 0, hst₀, hla₀]; all_goals (congr 1 <;> omega))
    (by rw [coins_of er₁₃ ek₁₃ 1, hst₀, hla₀]; all_goals (congr 1 <;> omega))
    (by rw [← Nat.add_zero t₁₆.k, one_of er₁₆ ek₁₆ 0, hst₀, hla₀]; all_goals (congr 1 <;> omega))
    (by subst hst0; exact hyA) (by subst hst0; exact hyB)
    (by rw [hla₀]; subst hst0; exact hmA) (by rw [hla₀]; subst hst0; exact hmB) (by rw [hla₀]; subst hst0; exact hmq)
    (by rw [hnα0, ← hq0]; have := Nat.lt_log2_self (n := (sch.levels.getD 0 default).q - 1); omega)
    stL t₁₇ er₁₇ (by rw [ek₁₇]; simp [startAt, hk0]; omega)
    (by subst hstL; dsimp only; rw [← hq0]) (by subst hstL; dsimp only; rw [← hq0])
    (by subst hstL hst0; simp [msgAt, hk0]; omega) (by subst hstL hst0; rfl) (by subst hstL hst0; rfl)
    (by subst hstL hst0; rfl) (by subst hstL hst0; rfl) (by subst hstL; rfl)
    (by subst hstL; dsimp only; rw [hcn0, ← hP0])
  obtain ⟨-, -, -, -, -, -, -, -, -, hcr0, -⟩ := hlv 0 (by omega)
  have hI0 : LoopInv m node leaf (8 * ms.saltBytes) word cap p t.rounds t.k 0
      (sch.n - sch.k0 + 1, p.recursiveCaps[0]!, #[], 0) stL t₁₇
      (stepT m word p t.rounds t.k (begin T p.oodValues[0]! (unsaid p.messages[0]!)
        (coinsAt t.rounds t.k).toList (oneAt t.rounds (t.k + 1)), [cap.toList.map root], []) 0) := by
    refine ⟨hA1.sim ?_ rfl ?_ rfl (by simp), ?_, ?_, ?_, ?_⟩
    · have := hcr0 (by omega); rw [hcn0]; simp only at this ⊢; omega
    · rw [level_eq packing.pack _ 0 _ _ _ _ _ _ _ _ _ _ _ _ _ rfl rfl]; rfl
    · simp [stepT, foldAt, capOf, List.range_succ]
    · simp only [stepT]; rw [level_eq packing.pack _ 0 _ _ _ _ _ _ _ _ _ _ _ _ _ rfl rfl]
      simp [query, posOf, foldCoinsAt, queryCoinsAt, if_pos (show 0 + 1 < levelsAt m by omega)]
    · intro l hl; obtain rfl : l = 0 := by omega
      exact ⟨hw0, hp0⟩
    · subst hstL
      exact conss_push_pos (by simp [hst0]) (pos_le_alpha _ hseam0 _ _ hnα0)
  have hL := loop_forward hh salted hpw m sch hM' cap p t.rounds t.k hwf _ out stL st₁₈ t₁₇ t₁₈ _ hI0 hloop
  rw [show sch.levels.size - 1 - 1 = levelsAt m - 2 by omega] at hL
  refine ⟨hcap, out, st₁₈, stF, t₁₈, t', hL, ?_⟩
  rw [← hn, show wides (widesFrom t.rounds (t.k + 2) (firstLanes m)) = initCh by
    rw [hch₁₀, er₉, ek₉, hk0]; simp [wides]]
  exact hfin

end run

end Constructions.FlockTyped.Deployed

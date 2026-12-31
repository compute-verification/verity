module

public import Proofs.Constructions.FlockTyped.DeployedOpeningForward

/-! The deployed opening's level loop (`Flock.ligerito`'s `for i in [0:R]`) beside the typed fold: its body, as the
deployed verifier elaborates it (`levelBody`), a level below the last (`mid_step`), the last level (`last_step`) and
the loop (`loop_forward`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Transcript Poly MerkleScheme)
open FlockSoundness.Refine

/-- The deployed level loop's body, as `Flock.ligerito` elaborates it: iteration i runs level i + 1. -/
def levelBody (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (p : LigeritoProof) :
    ℕ → ℕ × Array ByteArray × Array (Array F256) × ℕ →
      _root_.Flock.LM (ForInStep (ℕ × Array ByteArray × Array (Array F256) × ℕ)) := fun i __s =>
    have splitDim := __s.fst;
    have __s := __s.snd;
    have prevCap := __s.fst;
    have __s := __s.snd;
    have levels := __s.fst;
    have k := 4;
    have __do_jp := fun __r =>
      have chs := #[];
      do
      let __s ←
        forIn [:k] chs fun _ __s =>
            have chs := __s;
            do
            let __do_lift ← _root_.Flock.challenge p
            have chs : Array _root_.Flock.F256 := chs.push __do_lift
            pure (ForInStep.yield chs)
      have chs : Array _root_.Flock.F256 := __s
      have levels : Array (Array _root_.Flock.F256) := levels.push chs
      have ext : Nat := splitDim - k
      if i + 1 < (sch.levels.size - 1) then
          have splitDim := ext + 1;
          have capN := p.recursiveCaps[i + 1]!;
          do
          _root_.Flock.lift (_root_.Flock.Transcript.absorbBytes (Array.foldl (fun x1 x2 => x1 ++ x2) ByteArray.empty capN))
          _root_.Flock.oodIntro p splitDim (i + 1)
          _root_.Flock.oodIntro p splitDim (i + 1)
          have pr : _root_.Flock.LevelProof := p.recursiveProofs[i]!
          let __x ← _root_.Flock.queryLevel ms p ((fun i => sch.levels.getD i default) (i + 1)) prevCap pr.rows pr.siblings pr.salts chs
          match __x with
            | (pos, al, e) => do
              let mm ← _root_.Flock.nextMsg p
              _root_.Flock.claimPow p
              let bb ← _root_.Flock.lift _root_.Flock.Transcript.sample
              modify fun st =>
                  { s := st.s + e.smul bb, q := st.q.addScaled (_root_.Flock.Poly.ofMsg mm e) bb, msg := st.msg,
                    ood := st.ood, qn := st.qn, cn := st.cn, cbn := st.cbn, oods := st.oods,
                    conss :=
                      st.conss.push { cols := ext, pos := pos, alpha := al, beta := bb, start := i + 1 } }
              have prevCap : Array ByteArray := capN
              if splitDim < 4 then do
                  throw "ligerito: split_dim < lanes"
                  pure (ForInStep.yield (splitDim, prevCap, levels, ext))
                else pure (ForInStep.yield (splitDim, prevCap, levels, ext))
        else do
          let st ← get
          have __do_jp :
            Unit → _root_.Flock.LM (ForInStep (Nat × Array ByteArray × Array (Array _root_.Flock.F256) × Nat)) := fun __r =>
            have __do_jp := fun __r => do
              forIn p.finalProof.yr PUnit.unit fun w __s => do
                  _root_.Flock.lift (_root_.Flock.Transcript.absorbF w)
                  pure (ForInStep.yield PUnit.unit)
              let __x ←
                _root_.Flock.queryLevel ms p ((fun i => sch.levels.getD i default) (sch.levels.size - 1)) prevCap p.finalProof.rows p.finalProof.siblings
                    p.finalProof.salts chs
              match __x with
                | (pos, al, e) => do
                  _root_.Flock.claimPow p
                  let bb ← _root_.Flock.lift _root_.Flock.Transcript.sample
                  modify fun st =>
                      { s := st.s + e.smul bb, q := st.q, msg := st.msg, ood := st.ood, qn := st.qn,
                        cn := st.cn, cbn := st.cbn, oods := st.oods,
                        conss :=
                          st.conss.push { cols := ext, pos := pos, alpha := al, beta := bb, start := (sch.levels.size - 1) } }
                  pure (ForInStep.yield (splitDim, prevCap, levels, ext));
            if (p.finalProof.yr.size != 2 ^ (ext + 1)) = true then do
              let __r ← throw "ligerito: |yr|"
              __do_jp __r
            else __do_jp ()
          if (st.msg != p.messages.size) = true then do
              let __r ← throw "ligerito: leftover sumcheck messages"
              __do_jp __r
            else __do_jp ();
    if splitDim < k then do
      let __r ← throw "ligerito: split_dim < k"
      __do_jp __r
    else __do_jp ()

section loop
variable {ms : MerkleScheme} {word : F128 → Word}
  {leaf : List Word → List Bool → ByteArray}

/-- **A level below the last**: iteration i of the deployed loop, i + 1 below the last level, keeps `LoopInv` beside
the typed level i + 1. -/
theorem mid_step (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0)
    (hpw : ∀ x, packing.pack (word x) = x) (m : ℕ) (sch : _root_.Flock.Schedule) (hM : MatchesAbove m sch)
    (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k : ℕ) (hwf : RoundsWF rs) (pos0 : List ℕ)
    (zero : Prop) :
    ∀ i v st tA bv stO tO a, i + 1 < sch.levels.size - 1 →
      LoopFrom m ms.node leaf (8 * ms.saltBytes) word cap p rs k i v st tA a pos0 zero →
      levelBody ms sch p i v st tA = .ok ((bv, stO), tO) →
      ∃ v', bv = .yield v' ∧ LoopFrom m ms.node leaf (8 * ms.saltBytes) word cap p rs k (i + 1) v' stO tO
        (stepT m word p rs k a (i + 1)) pos0 zero := by
  obtain ⟨hn, hk0, hext, hsize, ⟨hn7, h2, hl0, hc0, hl4, hcols, hext'⟩, h3, hlv⟩ := hM
  intro i v st₀ tA bv stO tO a hi hinv hb
  obtain ⟨sd, pc, lvls, ex⟩ := v
  obtain ⟨hsim, hcaps, hposl, hzero, hpaths, hbound⟩ := hinv
  have hsd : sd = (levelAt m (i + 1)).cols + 4 := hsim.split
  obtain ⟨hseam, hq, -, hla, hd, hc, hs, -, hlanes, hcr, -⟩ := hlv (i + 1) (by omega) (by omega)
  have hla4 : (levelAt m (i + 1)).lanes = 4 := by rw [hlanes]; simp
  have hcr' := hcr (by omega)
  unfold levelBody at hb
  simp only [show ¬ sd < 4 by omega, ite_false] at hb
  obtain ⟨chs, st₁, t₁, h₁, hb⟩ := lbind_ok hb
  rw [lforIn_range_eq] at h₁
  rw [ite_eq_left (show i + 1 < sch.levels.size - 1 by omega)] at hb
  obtain ⟨er₁, ek₁, -, -, hch₁, hst₁⟩ := challenges_run p 4 0 _ _ _ _ _ _ h₁
  subst hst₁
  obtain ⟨_, t₂, h₂, hb⟩ := lift_bind hb
  have k₂ := absorbBytes_ok h₂
  obtain ⟨hnA, hnB, yA, mA, t₃, hyA, hmA, hr₃, hk₃, hb⟩ := oodIntro_bind (by omega) hb
  obtain ⟨hnC, hnD, yB, mB, t₄, hyB, hmB, hr₄, hk₄, hb⟩ := oodIntro_bind (by omega) hb
  obtain ⟨hnQ, hnQ', hmc, t₅, hr₅, hk₅, hb⟩ := queryLevel_bind hseam.q_ne_zero hb
  obtain ⟨mq, t₆, hmq, k₆, hb⟩ := nextMsg_bind hb
  obtain ⟨t₇, k₇, hb⟩ := claimPow_bind hb
  obtain ⟨bq, tE, h₈, hb⟩ := lift_bind hb
  obtain ⟨-, hn₈, rfl, hr₈, hk₈⟩ := sample_ok h₈
  obtain ⟨stE, hstE, hb⟩ := lmodify_bind' hb
  rw [ite_eq_right (show ¬ sd - 4 + 1 < 4 by omega)] at hb
  obtain ⟨rfl, hO, hT⟩ := lpure_ok hb
  rw [hO, hT]
  have er₂ : t₂.rounds = rs := (k₂.2.trans er₁).trans hsim.rounds
  have ek₂ : t₂.k = startAt m k (i + 1) + 4 := by rw [k₂.1, ek₁, hsim.at_]
  have er₃ : t₃.rounds = rs := hr₃.trans er₂
  have ek₃ : t₃.k = startAt m k (i + 1) + 6 := by rw [hk₃, ek₂]
  have er₄ : t₄.rounds = rs := hr₄.trans er₃
  have ek₄ : t₄.k = startAt m k (i + 1) + 8 := by rw [hk₄, ek₃]
  have er₇ : t₇.rounds = rs := by rw [k₇.2, k₆.2, hr₅, er₄]
  have ek₇ : t₇.k = startAt m k (i + 1) + 10 := by rw [k₇.1, k₆.1, hk₅, ek₄]
  have hnq : (t₄.rounds[t₄.k]!).coins.size = (sch.levels.getD (i + 1) default).q := by
    rw [RoundsWF.get (er₄ ▸ hwf)]; exact hnQ
  have hnα : (t₄.rounds[t₄.k + 1]!).coins.size = Nat.log2 ((sch.levels.getD (i + 1) default).q - 1) + 1 := by
    rw [RoundsWF.get (er₄ ▸ hwf)]; exact hnQ'
  obtain ⟨hw, hp, -, hrows, hrow⟩ := merkle_level hh salted m cap p rs k (i + 1) (by omega) _ hseam hq
    hla hd hc hs pc (hsim.prev.trans (by simp [capOf])) (p.recursiveProofs[i]!).rows
    (p.recursiveProofs[i]!).siblings (p.recursiveProofs[i]!).salts
    (by simp [openedAt, show i + 1 < levelsAt m - 1 by omega]) _
    (by rw [← Nat.add_zero t₄.k, coins_of er₄ ek₄ 0, ite_eq_left (by omega), hla4]) hnq hmc
  have hP : _root_.Flock.positions ((fun i => sch.levels.getD i default) (i + 1)) (t₄.rounds[t₄.k]!).coins =
      (positions (fun c : F128 => c.lo.toNat) (levelAt m (i + 1)) (t₄.rounds[t₄.k]!).coins.toList).toArray :=
    positions_at m (i + 1) _ hs hd hq _ hnq
  have hA := level_run m word hpw p rs k (i + 1) st₀ tA a.1 hsim.at (by omega)
    (p.recursiveProofs[i]!).rows (by simp [openedAt, show i + 1 < levelsAt m - 1 by omega]) (by rw [hrows, hq])
    (fun j hj => by rw [hrow j (by omega), hla]) (widesFrom tA.rounds tA.k 4)
    (by rw [hsim.rounds, hsim.at_, hla4]) (msgsFrom p st₀.msg 4) (by rw [hsim.msg, hla4]) chs
    (by rw [hch₁, hsim.rounds, hsim.at_]; simp)
    (t₂.rounds[t₂.k]!).coins (t₃.rounds[t₃.k]!).coins (t₄.rounds[t₄.k]!).coins (t₄.rounds[t₄.k + 1]!).coins
    ((t₂.rounds[t₂.k + 1]!).coins.getD 0 0) ((t₃.rounds[t₃.k + 1]!).coins.getD 0 0)
    ((t₇.rounds[t₇.k]!).coins.getD 0 0) yA yB mA mB mq
    (by rw [← Nat.add_zero t₂.k, coins_of er₂ ek₂ 0, hla4])
    (by rw [one_of er₂ ek₂ 1, hla4])
    (by rw [← Nat.add_zero t₃.k, coins_of er₃ ek₃ 0, hla4])
    (by rw [one_of er₃ ek₃ 1, hla4])
    (by rw [← Nat.add_zero t₄.k, coins_of er₄ ek₄ 0, hla4])
    (by rw [coins_of er₄ ek₄ 1, hla4])
    (by rw [← Nat.add_zero t₇.k, one_of er₇ ek₇ 0, hla4])
    (by rw [← hsim.ood]; exact hyA) (by rw [show 2 * (i + 1) + 2 = st₀.ood + 1 by rw [hsim.ood]]; exact hyB)
    (by rw [hla4, ← hsim.msg]; exact hmA) (by rw [hla4, ← hsim.msg]; exact hmB)
    (by rw [hla4, ← hsim.msg]; exact hmq)
    (by rw [hnα, ← hq]; have := Nat.lt_log2_self (n := (sch.levels.getD (i + 1) default).q - 1); omega)
    stE tE (hr₈.trans er₇) (by rw [hk₈, ek₇, startAt_succ m k (i + 1), hla4])
    (by subst hstE; dsimp only; rw [← hq]) (by subst hstE; dsimp only; rw [← hq])
    (by subst hstE; dsimp only; rw [hsim.msg, msgAt_succ m (i + 1), hla4])
    (by subst hstE; dsimp only; rw [hsim.ood]; omega) (by subst hstE; dsimp only; rw [hsim.cbn]; omega)
    (by subst hstE; dsimp only; rw [hsim.qn]) (by subst hstE; dsimp only; rw [hsim.cn]) (by subst hstE; rfl)
    (by subst hstE; dsimp only; rw [show sd - 4 = (levelAt m (i + 1)).cols by omega, ← hP])
  have hchs : chs = wides (widesFrom rs (startAt m k (i + 1)) 4) := by rw [hch₁, hsim.rounds, hsim.at_]; simp [wides]
  refine ⟨(sd - 4 + 1, p.recursiveCaps[i + 1]!, lvls.push chs, sd - 4), rfl, hA.sim (by show sd - 4 + 1 = _; omega) (by simp) ?_ (by simp [hsim.lsize]) ?_, ?_, ?_, hzero, ?_, ?_⟩
  · rw [level_eq packing.pack _ (i + 1) _ _ _ _ _ _ _ _ _ _ _ _ _ rfl rfl]
    simp only [Nat.add_one_ne_zero, ite_false]
    rw [levelArrays_push, ← hsim.levels, hchs]
    simp [foldCoinsAt, hla4, widesFrom]
  · intro x hx
    simp only [Array.toList_push, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hsim.lanes x hx
    · rw [hchs]; simp [wides, widesFrom]
  · simp only [stepT]
    rw [hcaps, List.range_succ (n := i + 2)]
    simp [foldAt, capOf]
  · simp only [stepT]; rw [level_eq packing.pack _ (i + 1) _ _ _ _ _ _ _ _ _ _ _ _ _ rfl rfl]
    rw [hposl, List.range'_concat, List.map_append, List.cons_append, Nat.one_mul, show 1 + i = i + 1 by omega]
    simp [posOf, foldCoinsAt, queryCoinsAt, ite_eq_left (show i + 1 + 1 < levelsAt m by omega)]
  · intro l hl hl1
    rcases Nat.lt_succ_iff_lt_or_eq.mp hl with hl | rfl
    · exact hpaths l hl hl1
    · exact ⟨hw, hp⟩
  · subst hstE
    exact conss_push_pos hbound (pos_le_alpha _ hseam _ _ hnα)

/-- What the deployed loop leaves after the last level, the typed fold having done the levels below it: the last
level's sum, samples and queries, the loop's levels and split, the caps and positions, every level's paths, and the
proof's counts the run read. -/
def LastInv (m : ℕ) (node : ByteArray → ByteArray → ByteArray) (leaf : List Word → List Bool → ByteArray) (saltBits : ℕ)
    (word : F128 → Word) (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k : ℕ)
    (v : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st : LState) (_ : Transcript)
    (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) : Prop :=
  st.s = wide (lastT m word p rs k a.1).1.claim.1 ∧
    st.oods = ((lastT m word p rs k a.1).1.samples.map oodCtx).toArray ∧
    st.conss = ((lastT m word p rs k a.1).1.cons.map consCtx).toArray ∧
    v.2.2.1 = levelArrays (lastT m word p rs k a.1).1.levels ∧ v.2.2.2 = lastCols m ∧
    a.2.1 = (List.range (levelsAt m)).map (fun l => (capOf cap p l).toList) ∧
    a.2.2 ++ [(lastT m word p rs k a.1).2] = (List.range (levelsAt m)).map (posOf m rs k) ∧
    (∀ l < levelsAt m, Widths m cap p l ∧ PathsAt m node leaf saltBits word cap p rs k l) ∧
    (∀ cs ∈ st.conss.toList, cs.pos.size ≤ 2 ^ cs.alpha.size) ∧
    p.messages.size = msgAt m (levelsAt m - 1) + 4 ∧ p.finalProof.yr.size = 2 ^ (lastCols m + 1) ∧
    st.ood = 2 * (levelsAt m - 1) + 1 ∧ st.cbn = 3 * (levelsAt m - 1) + 2 ∧ st.qn = levelsAt m ∧
    st.cn = levelsAt m

/-- `LastInv` with level 0's positions `pos0` and its paths' facts `zero` as given (`LoopFrom`). -/
def LastFrom (m : ℕ) (node : ByteArray → ByteArray → ByteArray) (leaf : List Word → List Bool → ByteArray) (saltBits : ℕ)
    (word : F128 → Word) (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k : ℕ)
    (v : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st : LState) (t : Transcript)
    (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) (pos0 : List ℕ) (zero : Prop) : Prop :=
  st.s = wide (lastT m word p rs k a.1).1.claim.1 ∧
    st.oods = ((lastT m word p rs k a.1).1.samples.map oodCtx).toArray ∧
    st.conss = ((lastT m word p rs k a.1).1.cons.map consCtx).toArray ∧
    v.2.2.1 = levelArrays (lastT m word p rs k a.1).1.levels ∧ v.2.2.2 = lastCols m ∧
    a.2.1 = (List.range (levelsAt m)).map (fun l => (capOf cap p l).toList) ∧
    a.2.2 ++ [(lastT m word p rs k a.1).2] = pos0 :: (List.range' 1 (levelsAt m - 1)).map (posOf m rs k) ∧ zero ∧
    (∀ l < levelsAt m, 1 ≤ l → Widths m cap p l ∧ PathsAt m node leaf saltBits word cap p rs k l) ∧
    (∀ cs ∈ st.conss.toList, cs.pos.size ≤ 2 ^ cs.alpha.size) ∧
    p.messages.size = msgAt m (levelsAt m - 1) + 4 ∧ p.finalProof.yr.size = 2 ^ (lastCols m + 1) ∧
    st.ood = 2 * (levelsAt m - 1) + 1 ∧ st.cbn = 3 * (levelsAt m - 1) + 2 ∧ st.qn = levelsAt m ∧
    st.cn = levelsAt m ∧ t.rounds = rs ∧ t.k = startAt m k (levelsAt m - 1) + 7

/-- `LastFrom` at Flock's own level 0 gives Flock's `LastInv`. -/
theorem lastInv_of (m : ℕ) (node : ByteArray → ByteArray → ByteArray) (leaf : List Word → List Bool → ByteArray)
    (saltBits : ℕ) (word : F128 → Word) (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k : ℕ)
    (v : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st : LState) (t : Transcript)
    (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) (h : 1 ≤ levelsAt m) :
    LastFrom m node leaf saltBits word cap p rs k v st t a (posOf m rs k 0)
        (Widths m cap p 0 ∧ PathsAt m node leaf saltBits word cap p rs k 0) →
      LastInv m node leaf saltBits word cap p rs k v st t a := by
  rintro ⟨h1, h2, h3, h4, h5, h6, h7, h0, h8, h9, h10, h11, h12, h13, h14, h15, -, -⟩
  obtain ⟨n, hn⟩ : ∃ n, levelsAt m = n + 1 := ⟨levelsAt m - 1, by omega⟩
  refine ⟨h1, h2, h3, h4, h5, h6, ?_, ?_, h9, h10, h11, h12, h13, h14, h15⟩
  · rw [h7, hn, range_map_cons (posOf m rs k), Nat.add_sub_cancel]
  · intro l hl
    rcases Nat.eq_zero_or_pos l with rfl | hp
    · exact h0
    · exact h8 l hl hp

/-- **The last level**: the deployed loop's last iteration ends in `LastInv`. -/
theorem last_step (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0)
    (hpw : ∀ x, packing.pack (word x) = x) (m : ℕ) (sch : _root_.Flock.Schedule) (hM : MatchesAbove m sch)
    (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k : ℕ) (hwf : RoundsWF rs) (pos0 : List ℕ)
    (zero : Prop) :
    ∀ i v st tA bv stO tO a, i + 1 = sch.levels.size - 1 →
      LoopFrom m ms.node leaf (8 * ms.saltBytes) word cap p rs k i v st tA a pos0 zero →
      levelBody ms sch p i v st tA = .ok ((bv, stO), tO) →
      ∃ v', bv = .yield v' ∧ LastFrom m ms.node leaf (8 * ms.saltBytes) word cap p rs k v' stO tO a pos0 zero := by
  obtain ⟨hn, hk0, hext, hsize, ⟨hn7, h2, hl0, hc0, hl4, hcols, hext'⟩, h3, hlv⟩ := hM
  intro i v st₀ tA bv stO tO a hi hinv hb
  obtain ⟨sd, pc, lvls, ex⟩ := v
  obtain ⟨hsim, hcaps, hposl, hzero, hpaths, hbound⟩ := hinv
  have hsd : sd = (levelAt m (i + 1)).cols + 4 := hsim.split
  have hiR : i + 1 + 1 = levelsAt m := by omega
  obtain ⟨hseam, hq, -, hla, hd, hc, hs, -, hlanes, -, -⟩ := hlv (i + 1) (by omega) (by omega)
  have hla4 : (levelAt m (i + 1)).lanes = 4 := by rw [hlanes]; simp
  unfold levelBody at hb
  simp only [show ¬ sd < 4 by omega, ite_false] at hb
  obtain ⟨chs, st₁, t₁, h₁, hb⟩ := lbind_ok hb
  rw [lforIn_range_eq] at h₁
  rw [ite_eq_right (show ¬ i + 1 < sch.levels.size - 1 by omega)] at hb
  obtain ⟨er₁, ek₁, -, -, hch₁, hst₁⟩ := challenges_run p 4 0 _ _ _ _ _ _ h₁
  subst hst₁
  have hb := lget_bind hb
  dsimp only at hb
  split at hb
  · obtain ⟨_, _, _, h0, _⟩ := lbind_ok hb; cases h0
  rename_i hmc₀
  split at hb
  · obtain ⟨_, _, _, h0, _⟩ := lbind_ok hb; cases h0
  rename_i hyr
  obtain ⟨_, st₂, t₂, h₂, hb⟩ := lbind_ok hb
  rw [← Array.forIn_toList] at h₂
  obtain ⟨rfl, k₂⟩ := forIn_absorbF_keeps _ h₂
  rw [show sch.levels.size - 1 = i + 1 by omega] at hb
  obtain ⟨hnQ, hnQ', hmc, t₃, hr₃, hk₃, hb⟩ := queryLevel_bind hseam.q_ne_zero hb
  obtain ⟨t₄, k₄, hb⟩ := claimPow_bind hb
  obtain ⟨bq, tE, h₅, hb⟩ := lift_bind hb
  obtain ⟨-, hn₅, rfl, hr₅, hk₅⟩ := sample_ok h₅
  obtain ⟨stE, hstE, hb⟩ := lmodify_bind' hb
  obtain ⟨rfl, hO, hT⟩ := lpure_ok hb
  rw [hO, hT]
  have er₂ : t₂.rounds = rs := (k₂.2.trans er₁).trans hsim.rounds
  have ek₂ : t₂.k = startAt m k (i + 1) + 4 := by rw [k₂.1, ek₁, hsim.at_]
  have er₄ : t₄.rounds = rs := by rw [k₄.2, hr₃, er₂]
  have ek₄ : t₄.k = startAt m k (i + 1) + 6 := by rw [k₄.1, hk₃, ek₂]
  have hnq : (t₂.rounds[t₂.k]!).coins.size = (sch.levels.getD (i + 1) default).q := by
    rw [RoundsWF.get (er₂ ▸ hwf)]; exact hnQ
  have hnα : (t₂.rounds[t₂.k + 1]!).coins.size = Nat.log2 ((sch.levels.getD (i + 1) default).q - 1) + 1 := by
    rw [RoundsWF.get (er₂ ▸ hwf)]; exact hnQ'
  have hfin : ¬ i + 1 < levelsAt m - 1 := by omega
  obtain ⟨hw, hp, -, hrows, hrow⟩ := merkle_level hh salted m cap p rs k (i + 1) (by omega) _ hseam hq
    hla hd hc hs pc (hsim.prev.trans (by simp [capOf])) p.finalProof.rows p.finalProof.siblings
    p.finalProof.salts (by simp [openedAt, hfin]) _
    (by rw [← Nat.add_zero t₂.k, coins_of er₂ ek₂ 0, ite_eq_right (by omega), hla4]) hnq hmc
  have hP : _root_.Flock.positions ((fun i => sch.levels.getD i default) (i + 1)) (t₂.rounds[t₂.k]!).coins =
      (positions (fun c : F128 => c.lo.toNat) (levelAt m (i + 1)) (t₂.rounds[t₂.k]!).coins.toList).toArray :=
    positions_at m (i + 1) _ hs hd hq _ hnq
  have hlast := last_run m word hpw p rs k (i + 1) hiR st₀ tA a.1 hsim.at p.finalProof.rows
    (by simp [openedAt, hfin]) (by rw [hrows, hq]) (fun j hj => by rw [hrow j (by omega), hla, hla4])
    (widesFrom tA.rounds tA.k 4) (by rw [hsim.rounds, hsim.at_]) (msgsFrom p st₀.msg 4) (by rw [hsim.msg]) chs
    (by rw [hch₁, hsim.rounds, hsim.at_]; simp) (t₂.rounds[t₂.k]!).coins (t₂.rounds[t₂.k + 1]!).coins
    ((t₄.rounds[t₄.k]!).coins.getD 0 0)
    (by rw [← Nat.add_zero t₂.k, coins_of er₂ ek₂ 0]) (by rw [coins_of er₂ ek₂ 1])
    (by rw [← Nat.add_zero t₄.k, one_of er₄ ek₄ 0])
    (by rw [hnα, ← hq]; have := Nat.lt_log2_self (n := (sch.levels.getD (i + 1) default).q - 1); omega)
    stE (by subst hstE; dsimp only; rw [← hq])
    (by subst hstE; rfl)
    (by subst hstE; dsimp only; rw [hP, show sd - 4 = (levelAt m (i + 1)).cols by omega])
  have hchs : chs = wides (widesFrom rs (startAt m k (i + 1)) 4) := by
    rw [hch₁, hsim.rounds, hsim.at_]; simp [wides]
  have hL1 : i + 1 = levelsAt m - 1 := by omega
  refine ⟨(sd, pc, lvls.push chs, sd - 4), rfl, ?_⟩
  simp only [bne_iff_ne, ne_eq, not_not] at hmc₀ hyr
  refine ⟨hlast.1, hlast.2.1, hlast.2.2, ?_, ?_, ?_, ?_, hzero, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hr₅.trans er₄,
    by rw [hk₅, ek₄, ← hL1]⟩
  · show lvls.push chs = _
    rw [show lvls = _ from hsim.levels, hchs]
    simp [lastT, query, levelArrays_push, ← hL1]
  · show sd - 4 = _
    rw [lastCols, ← hL1]; omega
  · rw [hcaps, hiR]
  · rw [hposl, show levelsAt m - 1 = i + 1 by omega, List.range'_concat, List.map_append, List.cons_append,
      Nat.one_mul, show 1 + i = i + 1 by omega]
    congr 3
    simp only [lastT, query, posOf, queryCoinsAt, ← hL1, hla4, ite_eq_right (show ¬ i + 1 + 1 < levelsAt m by omega),
      Nat.add_zero]
  · intro l hl hl1
    rcases Nat.lt_succ_iff_lt_or_eq.mp (show l < i + 1 + 1 by omega) with hl | rfl
    · exact hpaths l hl hl1
    · exact ⟨hw, hp⟩
  · subst hstE
    exact conss_push_pos hbound (pos_le_alpha _ hseam _ _ hnα)
  · rw [← hmc₀, hsim.msg, hL1]
  · rw [hyr, show sd - 4 = lastCols m by rw [lastCols, ← hL1]; omega]
  · subst hstE; rw [hsim.ood, hL1]
  · subst hstE; dsimp only; rw [hsim.cbn, hL1]
  · subst hstE; dsimp only; rw [hsim.qn, hiR]
  · subst hstE; dsimp only; rw [hsim.cn, hiR]

/-- **The deployed level loop beside the typed fold**, from any level 0: from `LoopFrom` before its first iteration,
a passed loop ends in `LastFrom` on the typed fold of the levels after level 0 below the last. -/
theorem loop_from (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0)
    (hpw : ∀ x, packing.pack (word x) = x) (m : ℕ) (sch : _root_.Flock.Schedule) (hM : MatchesAbove m sch)
    (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k : ℕ) (hwf : RoundsWF rs) (pos0 : List ℕ)
    (zero : Prop) (v₀ out : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st₀ st' : LState) (t₀ t' : Transcript)
    (a₀ : Carried F128 F128 × List (List ByteArray) × List (List ℕ))
    (h₀ : LoopFrom m ms.node leaf (8 * ms.saltBytes) word cap p rs k 0 v₀ st₀ t₀ a₀ pos0 zero)
    (hloop : forIn (List.range' 0 (sch.levels.size - 1)) v₀ (levelBody ms sch p) st₀ t₀ = .ok ((out, st'), t')) :
    LastFrom m ms.node leaf (8 * ms.saltBytes) word cap p rs k out st' t'
      ((List.range' 1 (sch.levels.size - 1 - 1)).foldl (stepT m word p rs k) a₀) pos0 zero := by
  have hsize := hM.2.2.2.1
  have h3 := hM.2.2.2.2.2.1
  exact loop_run (levelBody ms sch p) (sch.levels.size - 1) _ _ (stepT m word p rs k)
    (mid_step hh salted hpw m sch hM cap p rs k hwf pos0 zero)
    (last_step hh salted hpw m sch hM cap p rs k hwf pos0 zero)
    (sch.levels.size - 1) 0 v₀ st₀ st' t₀ t' out a₀ (by omega) (by omega) h₀ hloop

/-- **The deployed level loop beside the typed fold**: from `LoopInv` before its first iteration, a passed loop ends in
`LastInv` on the typed fold of the levels after level 0 below the last. -/
theorem loop_forward (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0)
    (hpw : ∀ x, packing.pack (word x) = x) (m : ℕ) (sch : _root_.Flock.Schedule) (hM : Matches m sch)
    (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k : ℕ) (hwf : RoundsWF rs)
    (v₀ out : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st₀ st' : LState) (t₀ t' : Transcript)
    (a₀ : Carried F128 F128 × List (List ByteArray) × List (List ℕ))
    (h₀ : LoopInv m ms.node leaf (8 * ms.saltBytes) word cap p rs k 0 v₀ st₀ t₀ a₀)
    (hloop : forIn (List.range' 0 (sch.levels.size - 1)) v₀ (levelBody ms sch p) st₀ t₀ = .ok ((out, st'), t')) :
    LastInv m ms.node leaf (8 * ms.saltBytes) word cap p rs k out st' t'
      ((List.range' 1 (sch.levels.size - 1 - 1)).foldl (stepT m word p rs k) a₀) :=
  lastInv_of _ _ _ _ _ _ _ _ _ _ _ _ _ (by have := hM.2.2.2.2.2.1; omega)
    (loop_from hh salted hpw m sch hM.above cap p rs k hwf _ _ v₀ out st₀ st' t₀ t' a₀
      ((loopInv_iff _ _ _ _ _ _ _ _ _ _ _ _ _ _).mp h₀) hloop)

end loop

end Constructions.FlockTyped.Deployed

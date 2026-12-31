module

public import Proofs.Constructions.FlockTyped.DeployedOpeningLoop
public import Proofs.Constructions.FlockTyped.DeployedOpeningBasis
public import Proofs.Constructions.FlockTyped.DeployedOpeningHashes

/-! The forward direction's levels: what the deployed opening (`Flock.ligerito`) holds before a level's lane rounds
(`At`), and a level below the last as the typed `level` (`level_at`), read from the facts a deployed level's run
leaves. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Transcript Poly)

/-- **What the deployed run holds before level l's lane rounds**, beside the typed state: `Sim` less the loop's
variables, at every level, level 0 included. -/
structure At (m : ℕ) (p : LigeritoProof) (rs : Array Round) (k l : ℕ) (st : LState) (t : Transcript)
    (s : Carried F128 F128) : Prop where
  rounds : t.rounds = rs
  at_ : t.k = startAt m k l
  tracks : Tracks s.claim st.s st.q
  msg : st.msg = msgAt m l
  ood : st.ood = 2 * l + 1
  cbn : st.cbn = 3 * l + 1
  qn : st.qn = l
  cn : st.cn = l
  samples : st.oods = (s.samples.map oodCtx).toArray
  cons : st.conss = (s.cons.map consCtx).toArray

/-- The typed level l of the forward fold, on the deployed proof, the record's rounds from round k and the openings. -/
def stepT (m : ℕ) (word : F128 → Word) (p : LigeritoProof) (rs : Array Round) (k : ℕ)
    (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) (l : ℕ) :
    Carried F128 F128 × List (List ByteArray) × List (List ℕ) :=
  let x := level packing.pack (fun c : F128 => c.lo.toNat) l (levelAt m l) (foldAt m p l)
    (foldCoinsAt rs (levelAt m l).lanes (startAt m k l)) ((openingsOf m word p).getD l ⟨[], [], []⟩) a.1
  (x.1, a.2.1 ++ [(foldAt m p l).cap], a.2.2 ++ [x.2])

theorem lanes_at (m l : ℕ) : (levelAt m l).lanes = if l = 0 then firstLanes m else 4 := rfl

theorem startAt_succ (m k l : ℕ) : startAt m k (l + 1) = startAt m k l + (levelAt m l).lanes + 7 := by
  rcases l with _ | l <;> simp only [startAt, lanes_at, Nat.add_one_ne_zero, ite_false, ite_true] <;> omega

theorem msgAt_succ (m l : ℕ) : msgAt m (l + 1) = msgAt m l + (levelAt m l).lanes + 3 := by
  rcases l with _ | l <;> simp only [msgAt, lanes_at, Nat.add_one_ne_zero, ite_false, ite_true] <;> omega

theorem positions_at (m l : ℕ) (dl : _root_.Flock.Level) (hs : dl.strata.toList = (levelAt m l).strata)
    (hd : dl.d = (levelAt m l).d) (hq : dl.q = (levelAt m l).queries) (coins : Array F128) (hn : coins.size = dl.q) :
    _root_.Flock.positions dl coins = (positions (fun c : F128 => c.lo.toNat) (levelAt m l) coins.toList).toArray := by
  rw [positions_deployed (levelAt m l) dl hs.symm hd.symm coins.toList (by simp; omega)]

theorem coins_of {t : Transcript} {rs : Array Round} {j : ℕ} (hr : t.rounds = rs) (hk : t.k = j) (i : ℕ) :
    (t.rounds[t.k + i]!).coins = coinsAt rs (j + i) := by rw [hr, hk]; rfl

theorem one_of {t : Transcript} {rs : Array Round} {j : ℕ} (hr : t.rounds = rs) (hk : t.k = j) (i : ℕ) :
    (t.rounds[t.k + i]!).coins.getD 0 0 = oneAt rs (j + i) := by rw [hr, hk]; rfl

theorem Sim.at {m : ℕ} {p : LigeritoProof} {rs : Array Round} {k l : ℕ}
    {v : ℕ × Array ByteArray × Array (Array F256) × ℕ} {st : LState} {t : Transcript} {s : Carried F128 F128}
    (h : Sim m p rs k l v st t s) : At m p rs k l st t s :=
  ⟨h.rounds, h.at_, h.tracks, h.msg, h.ood, h.cbn, h.qn, h.cn, h.samples, h.cons⟩

theorem At.sim {m : ℕ} {p : LigeritoProof} {rs : Array Round} {k l : ℕ}
    {v : ℕ × Array ByteArray × Array (Array F256) × ℕ} {st : LState} {t : Transcript} {s : Carried F128 F128}
    (h : At m p rs k l st t s) (split : v.1 = (levelAt m l).cols + 4) (prev : v.2.1 = p.recursiveCaps[l - 1]!)
    (levels : v.2.2.1 = levelArrays s.levels) (lsize : v.2.2.1.size = l - 1)
    (lanes : ∀ x ∈ v.2.2.1.toList, x.size = 4) : Sim m p rs k l v st t s :=
  ⟨h.rounds, h.at_, h.tracks, h.msg, h.ood, h.cbn, h.qn, h.cn, h.samples, h.cons, split, prev, levels, lsize, lanes⟩

theorem levelArrays_push (L : List (List (Wide F128))) (x : List (Wide F128)) :
    levelArrays (L ++ [x]) = (levelArrays L).push (wides x) := by simp [levelArrays]

/-- **A level below the last is the typed one**: from `At` before its lane rounds and what the deployed level leaves (its
out-of-domain values and messages read at the cursors, its queries' sum on the opened rows, the state its last batch
leaves), `At` before the next level's lane rounds, on the typed `level`. -/
theorem level_at (m : ℕ) (word : F128 → Word) (hpw : ∀ x, packing.pack (word x) = x) (p : LigeritoProof)
    (rs : Array Round) (k l : ℕ) (st : LState) (t : Transcript) (s : Carried F128 F128) (h : At m p rs k l st t s)
    (hl : l < levelsAt m) (rows : Array (Array F128)) (ho : (openedAt m p l).1 = rows) (hrows : rows.size = (levelAt m l).queries)
    (hrow : ∀ j < (levelAt m l).queries, rows[j]!.size = 2 ^ (levelAt m l).lanes)
    (halpha : (levelAt m l).queries ≤ 2 ^ (coinsAt rs (startAt m k l + (levelAt m l).lanes + 5)).size)
    (stN : LState) (tN : Transcript) (hr : tN.rounds = rs) (hk : tN.k = startAt m k (l + 1))
    (hs : stN.s = (laneFold (msgsFrom p (msgAt m l) (levelAt m l).lanes)
        (widesFrom rs (startAt m k l) (levelAt m l).lanes) (st.s, st.q)).1 +
      (F256.ofF p.oodValues[2 * l + 1]!).smul (oneAt rs (startAt m k l + (levelAt m l).lanes + 1)) +
      (F256.ofF p.oodValues[2 * l + 2]!).smul (oneAt rs (startAt m k l + (levelAt m l).lanes + 3)) +
      (FlockSoundness.Refine.consE rows (levelAt m l).queries
        (coinsAt rs (startAt m k l + (levelAt m l).lanes + 5))
        (((widesFrom rs (startAt m k l) (levelAt m l).lanes).map wide).toArray)).smul
        (oneAt rs (startAt m k l + (levelAt m l).lanes + 6)))
    (hq : stN.q = ((((laneFold (msgsFrom p (msgAt m l) (levelAt m l).lanes)
        (widesFrom rs (startAt m k l) (levelAt m l).lanes) (st.s, st.q)).2.addScaled
        (Poly.ofMsg p.messages[msgAt m l + (levelAt m l).lanes]! (F256.ofF p.oodValues[2 * l + 1]!))
        (oneAt rs (startAt m k l + (levelAt m l).lanes + 1))).addScaled
        (Poly.ofMsg p.messages[msgAt m l + (levelAt m l).lanes + 1]! (F256.ofF p.oodValues[2 * l + 2]!))
        (oneAt rs (startAt m k l + (levelAt m l).lanes + 3))).addScaled
        (Poly.ofMsg p.messages[msgAt m l + (levelAt m l).lanes + 2]!
          (FlockSoundness.Refine.consE rows (levelAt m l).queries
            (coinsAt rs (startAt m k l + (levelAt m l).lanes + 5))
            (((widesFrom rs (startAt m k l) (levelAt m l).lanes).map wide).toArray))))
        (oneAt rs (startAt m k l + (levelAt m l).lanes + 6)))
    (hmsg : stN.msg = msgAt m (l + 1)) (hood : stN.ood = 2 * (l + 1) + 1) (hcbn : stN.cbn = 3 * (l + 1) + 1)
    (hqn : stN.qn = l + 1) (hcn : stN.cn = l + 1)
    (hoods : stN.oods = (st.oods.push ⟨coinsAt rs (startAt m k l + (levelAt m l).lanes),
        oneAt rs (startAt m k l + (levelAt m l).lanes + 1), some l⟩).push
      ⟨coinsAt rs (startAt m k l + (levelAt m l).lanes + 2), oneAt rs (startAt m k l + (levelAt m l).lanes + 3),
        some l⟩)
    (hconss : stN.conss = st.conss.push ⟨(levelAt m l).cols,
        (positions (fun c : F128 => c.lo.toNat) (levelAt m l)
          (coinsAt rs (startAt m k l + (levelAt m l).lanes + 4)).toList).toArray,
        coinsAt rs (startAt m k l + (levelAt m l).lanes + 5), oneAt rs (startAt m k l + (levelAt m l).lanes + 6), l⟩) :
    At m p rs k (l + 1) stN tN (level packing.pack (fun c : F128 => c.lo.toNat) l (levelAt m l) (foldAt m p l)
      (foldCoinsAt rs (levelAt m l).lanes (startAt m k l)) ((openingsOf m word p).getD l ⟨[], [], []⟩) s).1 := by
  rw [level_eq packing.pack _ l _ _ _ _ s _ _ _ _ _ _ _ _ rfl rfl]
  have he := enforced_level packing.pack hpw (widesFrom rs (startAt m k l) (levelAt m l).lanes)
    (coinsAt rs (startAt m k l + (levelAt m l).lanes + 5)).toList rows (levelAt m l).queries hrows
    (by simpa [widesFrom] using hrow) (by simpa using halpha)
  simp only [Array.toArray_toList] at he
  have ht := level_tracks h.tracks (msgsFrom p (msgAt m l) (levelAt m l).lanes)
    (widesFrom rs (startAt m k l) (levelAt m l).lanes) (by simp [msgsFrom, widesFrom])
    p.oodValues[2 * l + 1]! p.oodValues[2 * l + 2]! (unsaid p.messages[msgAt m l + (levelAt m l).lanes]!)
    (unsaid p.messages[msgAt m l + (levelAt m l).lanes + 1]!) (oneAt rs (startAt m k l + (levelAt m l).lanes + 1))
    (oneAt rs (startAt m k l + (levelAt m l).lanes + 3))
    (enforced packing.pack (widesFrom rs (startAt m k l) (levelAt m l).lanes)
      (coinsAt rs (startAt m k l + (levelAt m l).lanes + 5)).toList
      (rows.toList.map (·.toList.map word)))
    (unsaid p.messages[msgAt m l + (levelAt m l).lanes + 2]!) (oneAt rs (startAt m k l + (levelAt m l).lanes + 6))
  refine ⟨hr, hk, ?_, hmsg, hood, hcbn, hqn, hcn, ?_, ?_⟩
  · have e2 : wide (enforced packing.pack (widesFrom rs (startAt m k l) (levelAt m l).lanes)
        (coinsAt rs (startAt m k l + (levelAt m l).lanes + 5)).toList (rows.toList.map (·.toList.map word))) =
        FlockSoundness.Refine.consE rows (levelAt m l).queries
          (coinsAt rs (startAt m k l + (levelAt m l).lanes + 5))
          (((widesFrom rs (startAt m k l) (levelAt m l).lanes).map wide).toArray) := by
      rw [← List.map_toArray, he, wide_lift]
    rw [e2] at ht
    have hoq : (openingsOf m word p).getD l ⟨[], [], []⟩ = queried word rows (openedAt m p l).2.1
        (openedAt m p l).2.2 ((levelAt m l).d - (levelAt m l).cap) (levelAt m l).queries := by
      unfold openingsOf; rw [getD_range_map _ hl, ho]
    rw [hs, hq, hoq]
    exact ht
  · rw [hoods, h.samples]
    simp [oodCtx]
  · rw [hconss, h.cons]
    simp [foldCoinsAt, queryCoinsAt, consCtx]

/-- `level_at` on the values a deployed level's run names: its lane coins and messages, its samples' points, coins,
values and messages, its query and consistency coins, its batch's coin and message. -/
theorem level_run (m : ℕ) (word : F128 → Word) (hpw : ∀ x, packing.pack (word x) = x) (p : LigeritoProof)
    (rs : Array Round) (k l : ℕ) (st : LState) (t : Transcript) (s : Carried F128 F128) (h : At m p rs k l st t s)
    (hl : l < levelsAt m) (rows : Array (Array F128)) (ho : (openedAt m p l).1 = rows)
    (hrows : rows.size = (levelAt m l).queries)
    (hrow : ∀ j < (levelAt m l).queries, rows[j]!.size = 2 ^ (levelAt m l).lanes)
    (ws : List (Wide F128)) (hws : ws = widesFrom rs (startAt m k l) (levelAt m l).lanes)
    (mss : List (Said F128)) (hms : mss = msgsFrom p (msgAt m l) (levelAt m l).lanes)
    (chs : Array F256) (hchs : chs = (ws.map wide).toArray) (zA zB cq cα : Array F128) (bA bB bq yA yB : F128)
    (mA mB mq : F256 × F256)
    (hzA : zA = coinsAt rs (startAt m k l + (levelAt m l).lanes))
    (hbA : bA = oneAt rs (startAt m k l + (levelAt m l).lanes + 1))
    (hzB : zB = coinsAt rs (startAt m k l + (levelAt m l).lanes + 2))
    (hbB : bB = oneAt rs (startAt m k l + (levelAt m l).lanes + 3))
    (hcq : cq = coinsAt rs (startAt m k l + (levelAt m l).lanes + 4))
    (hcα : cα = coinsAt rs (startAt m k l + (levelAt m l).lanes + 5))
    (hbq : bq = oneAt rs (startAt m k l + (levelAt m l).lanes + 6))
    (hyA : p.oodValues[2 * l + 1]? = some yA) (hyB : p.oodValues[2 * l + 2]? = some yB)
    (hmA : p.messages[msgAt m l + (levelAt m l).lanes]? = some mA)
    (hmB : p.messages[msgAt m l + (levelAt m l).lanes + 1]? = some mB)
    (hmq : p.messages[msgAt m l + (levelAt m l).lanes + 2]? = some mq)
    (halpha : (levelAt m l).queries ≤ 2 ^ cα.size)
    (stN : LState) (tN : Transcript) (hr : tN.rounds = rs) (hk : tN.k = startAt m k (l + 1))
    (hs : stN.s = (laneFold mss ws (st.s, st.q)).1 + (F256.ofF yA).smul bA + (F256.ofF yB).smul bB +
      (FlockSoundness.Refine.consE rows (levelAt m l).queries cα chs).smul bq)
    (hq : stN.q = ((((laneFold mss ws (st.s, st.q)).2.addScaled (Poly.ofMsg mA (F256.ofF yA)) bA).addScaled
        (Poly.ofMsg mB (F256.ofF yB)) bB).addScaled
        (Poly.ofMsg mq (FlockSoundness.Refine.consE rows (levelAt m l).queries cα chs)) bq))
    (hmsg : stN.msg = msgAt m (l + 1)) (hood : stN.ood = 2 * (l + 1) + 1) (hcbn : stN.cbn = 3 * (l + 1) + 1)
    (hqn : stN.qn = l + 1) (hcn : stN.cn = l + 1)
    (hoods : stN.oods = (st.oods.push ⟨zA, bA, some l⟩).push ⟨zB, bB, some l⟩)
    (hconss : stN.conss = st.conss.push ⟨(levelAt m l).cols,
        (positions (fun c : F128 => c.lo.toNat) (levelAt m l) cq.toList).toArray, cα, bq, l⟩) :
    At m p rs k (l + 1) stN tN (level packing.pack (fun c : F128 => c.lo.toNat) l (levelAt m l) (foldAt m p l)
      (foldCoinsAt rs (levelAt m l).lanes (startAt m k l)) ((openingsOf m word p).getD l ⟨[], [], []⟩) s).1 := by
  subst hws hms hchs hzA hbA hzB hbB hcq hcα hbq
  rw [← getElem!_of_some hyA, ← getElem!_of_some hyB] at hs hq
  rw [← getElem!_of_some hmA, ← getElem!_of_some hmB, ← getElem!_of_some hmq] at hq
  exact level_at m word hpw p rs k l st t s h hl rows ho hrows hrow halpha stN tN hr hk hs hq hmsg hood hcbn hqn hcn
    hoods hconss

/-- The typed last level: its lane rounds on the last messages, its coins appended, then its queries, unbatched. -/
def lastT (m : ℕ) (word : F128 → Word) (p : LigeritoProof) (rs : Array Round) (k : ℕ) (s : Carried F128 F128) :
    Carried F128 F128 × List ℕ :=
  query packing.pack (fun c : F128 => c.lo.toNat) (levelsAt m - 1) (levelAt m (levelsAt m - 1))
    (widesFrom rs (startAt m k (levelsAt m - 1)) 4) ((openingsOf m word p).getD (levelsAt m - 1) ⟨[], [], []⟩)
    (queryCoinsAt rs (startAt m k (levelsAt m - 1) + 4)) none
    { s with
      claim := (lanes s.claim (msgsFrom p (msgAt m (levelsAt m - 1)) 4)
        (widesFrom rs (startAt m k (levelsAt m - 1)) 4)),
      levels := s.levels ++ [widesFrom rs (startAt m k (levelsAt m - 1)) 4] }

/-- **The last level is the typed one**: from `At` before its lane rounds and the state its last batch leaves, the
deployed sum, samples and queries are the typed last level's. -/
theorem last_at (m : ℕ) (word : F128 → Word) (hpw : ∀ x, packing.pack (word x) = x) (p : LigeritoProof)
    (rs : Array Round) (k : ℕ) (st : LState) (t : Transcript) (s : Carried F128 F128)
    (h : At m p rs k (levelsAt m - 1) st t s) (hL : 1 ≤ levelsAt m) (rows : Array (Array F128))
    (ho : (openedAt m p (levelsAt m - 1)).1 = rows) (hrows : rows.size = (levelAt m (levelsAt m - 1)).queries)
    (hrow : ∀ j < (levelAt m (levelsAt m - 1)).queries, rows[j]!.size = 2 ^ 4)
    (halpha : (levelAt m (levelsAt m - 1)).queries ≤ 2 ^ (coinsAt rs (startAt m k (levelsAt m - 1) + 5)).size)
    (stN : LState)
    (hs : stN.s = (laneFold (msgsFrom p (msgAt m (levelsAt m - 1)) 4)
        (widesFrom rs (startAt m k (levelsAt m - 1)) 4) (st.s, st.q)).1 +
      (FlockSoundness.Refine.consE rows (levelAt m (levelsAt m - 1)).queries
        (coinsAt rs (startAt m k (levelsAt m - 1) + 5))
        (((widesFrom rs (startAt m k (levelsAt m - 1)) 4).map wide).toArray)).smul
        (oneAt rs (startAt m k (levelsAt m - 1) + 6)))
    (hoods : stN.oods = st.oods)
    (hconss : stN.conss = st.conss.push ⟨(levelAt m (levelsAt m - 1)).cols,
        (positions (fun c : F128 => c.lo.toNat) (levelAt m (levelsAt m - 1))
          (coinsAt rs (startAt m k (levelsAt m - 1) + 4)).toList).toArray,
        coinsAt rs (startAt m k (levelsAt m - 1) + 5), oneAt rs (startAt m k (levelsAt m - 1) + 6),
        levelsAt m - 1⟩) :
    stN.s = wide (lastT m word p rs k s).1.claim.1 ∧
      stN.oods = ((lastT m word p rs k s).1.samples.map oodCtx).toArray ∧
      stN.conss = ((lastT m word p rs k s).1.cons.map consCtx).toArray := by
  have he := enforced_level packing.pack hpw (widesFrom rs (startAt m k (levelsAt m - 1)) 4)
    (coinsAt rs (startAt m k (levelsAt m - 1) + 5)).toList rows (levelAt m (levelsAt m - 1)).queries hrows
    (by simpa [widesFrom] using hrow) (by simpa using halpha)
  simp only [Array.toArray_toList] at he
  have ht := lanes_tracks (msgsFrom p (msgAt m (levelsAt m - 1)) 4) (widesFrom rs (startAt m k (levelsAt m - 1)) 4)
    s.claim st.s st.q (by simp [msgsFrom, widesFrom]) h.tracks
  rw [← List.map_toArray] at hs
  refine ⟨?_, by rw [hoods, h.samples]; rfl, ?_⟩
  · rw [hs, he, laneFold, ht.1]
    simp only [lastT, query, openingsOf, getD_range_map _ (show levelsAt m - 1 < levelsAt m by omega), queried, ho,
      queryCoinsAt, wide_add, wide_smul, wide_lift]
  · rw [hconss, h.cons]
    simp [lastT, query, queryCoinsAt, consCtx]

/-- `last_at` on the values the deployed last level's run names. -/
theorem last_run (m : ℕ) (word : F128 → Word) (hpw : ∀ x, packing.pack (word x) = x) (p : LigeritoProof)
    (rs : Array Round) (k l : ℕ) (hlL : l + 1 = levelsAt m) (st : LState) (t : Transcript) (s : Carried F128 F128)
    (h : At m p rs k l st t s) (rows : Array (Array F128)) (ho : (openedAt m p l).1 = rows)
    (hrows : rows.size = (levelAt m l).queries) (hrow : ∀ j < (levelAt m l).queries, rows[j]!.size = 2 ^ 4)
    (ws : List (Wide F128)) (hws : ws = widesFrom rs (startAt m k l) 4)
    (mss : List (Said F128)) (hms : mss = msgsFrom p (msgAt m l) 4)
    (chs : Array F256) (hchs : chs = (ws.map wide).toArray) (cq cα : Array F128) (bq : F128)
    (hcq : cq = coinsAt rs (startAt m k l + 4)) (hcα : cα = coinsAt rs (startAt m k l + 5))
    (hbq : bq = oneAt rs (startAt m k l + 6)) (halpha : (levelAt m l).queries ≤ 2 ^ cα.size) (stN : LState)
    (hs : stN.s = (laneFold mss ws (st.s, st.q)).1 +
      (FlockSoundness.Refine.consE rows (levelAt m l).queries cα chs).smul bq)
    (hoods : stN.oods = st.oods)
    (hconss : stN.conss = st.conss.push ⟨(levelAt m l).cols,
        (positions (fun c : F128 => c.lo.toNat) (levelAt m l) cq.toList).toArray, cα, bq, l⟩) :
    stN.s = wide (lastT m word p rs k s).1.claim.1 ∧
      stN.oods = ((lastT m word p rs k s).1.samples.map oodCtx).toArray ∧
      stN.conss = ((lastT m word p rs k s).1.cons.map consCtx).toArray := by
  obtain rfl : l = levelsAt m - 1 := by omega
  subst hws hms hchs hcq hcα hbq
  exact last_at m word hpw p rs k st t s h (by omega) rows ho hrows hrow halpha stN hs hoods hconss

/-! ## The final check -/

open FlockSoundness.Refine (finalProg lbind_ok lpure_ok lget_bind lforIn_range_eq forIn_yield_fold origE oodFixed
  oodStep consFixed consStep resE lhsE) in
/-- The deployed final check (`Refine.finalProg`) passed: `Refine.finalProg_ok`'s facts, and no proof list left over. -/
theorem finalProg_left {p : LigeritoProof} {basisAt : Array F256 → ℕ → Array F256} {n : ℕ} {initCh : Array F256}
    {levels : Array (Array F256)} {ext : ℕ} {st st' : LState} {tr tr' : Transcript}
    (h : finalProg p basisAt n initCh levels ext st tr = .ok (((), st'), tr')) :
    (origE initCh levels).size + ext = n ∧ (basisAt (origE initCh levels) ext).size = 2 ^ ext ∧
      lhsE p.finalProof.yr ext (resE basisAt n initCh levels ext st) = st.s ∧ st.ood = p.oodValues.size ∧
      st.qn = p.queryNonces.size ∧ st.cn = p.consistencyNonces.size ∧ st.cbn = p.claimNonces.size := by
  unfold finalProg at h
  have h1 := lget_bind h
  clear h
  dsimp only at h1
  change ((if ((origE initCh levels).size + ext != n) = true then _ else _ : _root_.Flock.LM Unit) st tr) = _ at h1
  by_cases c1 : ((origE initCh levels).size + ext != n) = true
  · rw [ite_eq_left c1] at h1; obtain ⟨_, _, _, h0, _⟩ := lbind_ok h1; cases h0
  rw [ite_eq_right c1] at h1
  change ((if ((basisAt (origE initCh levels) ext).size != 2 ^ ext) = true then _ else _ : _root_.Flock.LM Unit) st tr) = _ at h1
  by_cases c2 : ((basisAt (origE initCh levels) ext).size != 2 ^ ext) = true
  · rw [ite_eq_left c2] at h1; obtain ⟨_, _, _, h0, _⟩ := lbind_ok h1; cases h0
  rw [ite_eq_right c2] at h1
  obtain ⟨res₁, st₁, tr₁, hl₁, h2⟩ := lbind_ok h1
  clear h1
  rw [← Array.forIn_toList] at hl₁
  obtain ⟨hres₁, rfl, rfl, -⟩ := forIn_yield_fold _
    (fun res o => oodStep ext (oodFixed levels (origE initCh levels) o) o res)
    (fun o => o.z.size = (oodFixed levels (origE initCh levels) o).1.size + ext) (by
      intro o s st tr b st' tr' hb
      change ((if (o.z.size != (oodFixed levels (origE initCh levels) o).1.size + ext) = true then _ else _ :
        _root_.Flock.LM (ForInStep (Array F256))) st tr) = _ at hb
      by_cases cz : (o.z.size != (oodFixed levels (origE initCh levels) o).1.size + ext) = true
      · rw [ite_eq_left cz] at hb; obtain ⟨_, _, _, h0, _⟩ := lbind_ok hb; cases h0
      rw [ite_eq_right cz] at hb
      obtain ⟨rfl, rfl, rfl⟩ := lpure_ok hb
      simp only [bne_iff_ne, ne_eq, not_not] at cz
      exact ⟨rfl, rfl, rfl, cz⟩) _ _ _ _ _ _ _ hl₁
  obtain ⟨res₂, st₂, tr₂, hl₂, h3⟩ := lbind_ok h2
  clear h2
  rw [← Array.forIn_toList] at hl₂
  obtain ⟨hres₂, rfl, rfl, -⟩ := forIn_yield_fold _ (consStep (_root_.Flock.svTable (n + 1)) ext levels)
    (fun cs => (consFixed levels cs.start).size + ext = cs.cols) (by
      intro cs s st tr b st' tr' hb
      change ((if ((consFixed levels cs.start).size + ext != cs.cols) = true then _ else _ :
        _root_.Flock.LM (ForInStep (Array F256))) st tr) = _ at hb
      by_cases cz : ((consFixed levels cs.start).size + ext != cs.cols) = true
      · rw [ite_eq_left cz] at hb; obtain ⟨_, _, _, h0, _⟩ := lbind_ok hb; cases h0
      rw [ite_eq_right cz] at hb
      obtain ⟨add, st₃, tr₃, hadd, hb'⟩ := lbind_ok hb
      clear hb
      rw [lforIn_range_eq, List.forIn_pure_yield_eq_foldl] at hadd
      obtain ⟨rfl, rfl, rfl⟩ := lpure_ok hadd
      obtain ⟨rfl, rfl, rfl⟩ := lpure_ok hb'
      simp only [bne_iff_ne, ne_eq, not_not] at cz
      exact ⟨rfl, rfl, rfl, cz⟩) _ _ _ _ _ _ _ hl₂
  change ((if (lhsE p.finalProof.yr ext res₂ != st₂.s) = true then _ else _ : _root_.Flock.LM Unit) st₂ tr₂) = _ at h3
  by_cases c3 : (lhsE p.finalProof.yr ext res₂ != st₂.s) = true
  · rw [ite_eq_left c3] at h3; obtain ⟨_, _, _, h0, _⟩ := lbind_ok h3; cases h0
  rw [ite_eq_right c3] at h3
  by_cases c4 : (st₂.ood != p.oodValues.size || st₂.qn != p.queryNonces.size ||
      st₂.cn != p.consistencyNonces.size || st₂.cbn != p.claimNonces.size) = true
  · rw [ite_eq_left c4] at h3; cases h3
  simp only [bne_iff_ne, ne_eq, not_not, Bool.or_eq_true, not_or] at c1 c2 c3 c4
  refine ⟨c1, c2, ?_, c4.1.1.1, c4.1.1.2, c4.1.2, c4.2⟩
  rw [← c3, hres₂, hres₁]
  rfl

/-- **The last equation holds** when the deployed final check passed on a state carrying the typed claim, samples,
queries and levels' coins: for any deployed basis that is the typed one at every original point of the right length
(`hbasis`), with fewer than 64 bits of the table (`small`) and every level's queries within its consistency coins'
table (`batching`). -/
theorem last_holds (p : LigeritoProof) (basisAtD : Array F256 → ℕ → Array F256) (n ext : ℕ) (b : ℕ → F128)
    (hbasis : ∀ (initial : List (Wide F128)) (levels : List (List (Wide F128))),
      (origT initial levels).length + ext = n →
      (basisAtD (FlockSoundness.Refine.origE (wides initial) (levelArrays levels)) ext).size = 2 ^ ext ∧
        ∀ y < 2 ^ ext, (basisAtD (FlockSoundness.Refine.origE (wides initial) (levelArrays levels)) ext)[y]! =
          wide (Constructions.FlockTyped.basisAt n b (origT initial levels ++ bitsT ext y)))
    (small : n < 64) (initial : List (Wide F128)) (s : Carried F128 F128) (st st' : LState) (tr tr' : Transcript)
    (hs : st.s = wide s.claim.1) (hoods : st.oods = (s.samples.map oodCtx).toArray)
    (hconss : st.conss = (s.cons.map consCtx).toArray)
    (batching : ∀ cs ∈ s.cons, cs.positions.length ≤ 2 ^ cs.alpha.length)
    (h : FlockSoundness.Refine.finalProg p basisAtD n (wides initial) (levelArrays s.levels) ext st tr =
      .ok (((), st'), tr')) :
    Hold (lastEquation ext (residual omega n ext b initial s.levels s.samples s.cons) p.finalProof.yr.toList
      s.claim.1) ∧ st.ood = p.oodValues.size ∧ st.qn = p.queryNonces.size ∧ st.cn = p.consistencyNonces.size ∧
      st.cbn = p.claimNonces.size := by
  obtain ⟨hsz, -, hlhs, h1, h2, h3, h4⟩ := finalProg_left h
  rw [origE_eq, wides_size] at hsz
  obtain ⟨width, basis⟩ := hbasis initial s.levels hsz
  refine ⟨(lastEquation_deployed ext _ _ (residual_deployed basisAtD n ext b initial s.levels s.samples s.cons st
    hoods hconss small batching width basis) _ _).mpr (hlhs.trans hs), h1, h2, h3, h4⟩

end Constructions.FlockTyped.Deployed

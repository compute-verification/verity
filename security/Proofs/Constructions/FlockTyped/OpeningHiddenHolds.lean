import Proofs.Constructions.FlockTyped.OpeningHiddenRest

/-! The masked opening's law, at a field of characteristic 2 (`hidden_holds`, the library's `HiddenHolds`): on a true
batched claim, coins of the masked schedule's lengths with the pair's independent, a repetition below two and a tape
that holds the salts, the check of the honest masked opening at the hidden commitment holds its hand-over and its last
equation and verifies every path. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] (ω : ℕ → F) (c : F) {Digest : Type}
  [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : ℕ) (low : F → ℕ) (pack : Word → F) (unpack : F → Word)

/-- **The masked opening's law** (`HiddenHolds`). -/
theorem hidden_holds : HiddenHolds ω c node leaf saltBits low pack unpack := by
  intro S w bl rep b k h1 h2 hfit hind hrep hsalted hpack hb r v
  refine ⟨handOver_holds ω c node leaf low saltBits pack unpack S w bl rep b k h1 h2 hfit hb, ?_⟩
  set sch := hiddenSchedule S.m with hsch
  set R := sch.length - 1 with hRdef
  set lv0 := sch.getD 0 ⟨0, 0, 0, 0⟩
  set P := hProverAt ω c node leaf saltBits low pack unpack S w bl rep b k with hPdef
  set res := hResAt ω c node leaf saltBits low pack unpack S w bl rep b k with hresdef
  set cmt := hCmtAt ω c node leaf saltBits low pack unpack S w bl rep b k with hcmtdef
  have hsl : sch.length = levelsAt S.m := hiddenSchedule_length S.m
  obtain ⟨hL3, hfl, hsum⟩ := schedule_shape S.m (by omega) h2
  have hlen : k.opening.folds.length = R := hfit.2.1
  have hlf : levelsFrom ω node leaf low saltBits unpack sch w.tape (hFront pack S w bl rep b k)
      (hiddenCommit ω c node leaf saltBits pack unpack S w bl).1
      (k.opening.folds.modifyHead fun fc => { fc with rounds := [] }) = P R := by
    show ((List.range R).zip _).foldl (lvStep ω node leaf saltBits low unpack sch w.tape) _ = _
    rw [zip_spent k R hlen]; rfl
  set hr0 := hiddenRounds lv0 bl rep (firstFront S (packed pack w) b k.opening).1 k.opening.lanes0 k.pair
  set L := lastLevel ω low sch (P R).1 (P R).2.1 k.opening with hLdef
  have hr : r = ((P R).2.2.2 ++ [L.2.2], ⟨(firstFront S (packed pack w) b k.opening).2,
      (firstFront S (packed pack w) b k.opening).1.message, hr0.2.1, hr0.2.2, (hFront pack S w bl rep b k).message,
      (P R).2.2.1, L.1, L.2.1⟩) := by
    set X := levelsFrom ω node leaf low saltBits unpack sch w.tape (hFront pack S w bl rep b k)
      (hiddenCommit ω c node leaf saltBits pack unpack S w bl).1
      (k.opening.folds.modifyHead fun fc => { fc with rounds := [] }) with hX
    have e : r = (X.2.2.2 ++ [(lastLevel ω low sch X.1 X.2.1 k.opening).2.2],
        (⟨(firstFront S (packed pack w) b k.opening).2, (firstFront S (packed pack w) b k.opening).1.message, hr0.2.1,
          hr0.2.2, (hFront pack S w bl rep b k).message, X.2.2.1, (lastLevel ω low sch X.1 X.2.1 k.opening).1,
          (lastLevel ω low sch X.1 X.2.1 k.opening).2.1⟩ : HiddenResponse Digest F F)) :=
      hiddenOpening_eq ..
    rw [hlf] at e
    exact e
  have hRpos : 1 ≤ R := by omega
  have T₀ := hidden_levels_track ω c node leaf saltBits low pack unpack S w bl rep b k
    ((List.range R).map fun l => (res l).2.2) h1 h2 hfit hsalted hpack hrep
    (fun l hl => by rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hl]; rfl) R hRpos le_rfl
  obtain ⟨tF, tO, tW, tS, tC, -⟩ := T₀
  have ho : ∀ l < R, r.1.getD l ⟨[], [], []⟩ = (res l).2.2 := fun l hl => by
    rw [hr]
    simp only
    rw [tO, List.getD_eq_getElem?_getD, List.getElem?_append_left (by simpa using hl)]
    simp [hl]
    rfl
  have T := hidden_levels_track ω c node leaf saltBits low pack unpack S w bl rep b k r.1 h1 h2 hfit hsalted hpack
    hrep ho R hRpos le_rfl
  obtain ⟨-, -, -, -, -, tCl, tCap, tPos, tPath, tLev, tSam, tCon⟩ := T
  -- the check's levels are the tracked ones
  have hr00 : (res 0).2.1.rounds = [] := by
    show (foldLevel ω node leaf low saltBits unpack sch 0 w.tape (P 0).2.1 (P 0).1 (spentAt k 0)).2.1.rounds = []
    rw [spentAt_zero]; rfl
  have hres0 : { (res 0).2.1 with rounds := [] } = (res 0).2.1 := by
    generalize (res 0).2.1 = f at hr00 ⊢
    cases f
    simp only at hr00
    subst hr00
    rfl
  have hfolds : (r.2.folds.modifyHead fun f => { f with rounds := [] }) = (List.range R).map fun l => (res l).2.1 := by
    rw [hr]
    show ((P R).2.2.1.modifyHead _) = _
    rw [tF]
    obtain ⟨R', hR'⟩ : ∃ R', R = R' + 1 := ⟨R - 1, by omega⟩
    rw [hR', List.range_succ_eq_map, List.map_cons, List.modifyHead_cons, hres0]
  have hzip : (List.range R).zip ((r.2.folds.modifyHead fun f => { f with rounds := [] }).zip k.opening.folds) =
      (List.range R).map fun l => (l, (res l).2.1, fcAt k.opening l) := by
    rw [hfolds]
    apply List.ext_getElem (by simp [hlen])
    intro i h₁ h₂
    simp only [List.getElem_zip, List.getElem_range, List.getElem_map, fcAt, List.getD_eq_getElem?_getD]
    rw [List.getElem?_eq_getElem (by simp at h₁ ⊢; omega), Option.getD_some]
  have hstart : r.2.handOver.blinded = (hFront pack S w bl rep b k).inner := by
    rw [hr]
    show hr0.2.2.blinded = hr0.1.inner
    simp only [hr0, hiddenRounds_eq, split_inner]
  have hpadding : r.2.handOver.padding = bl.padding lv0 rep k.opening.lanes0 k.pair := by
    rw [hr]
    show hr0.2.2.padding = _
    simp only [hr0, hiddenRounds_eq]
  have hafter : r.2.after = (hFront pack S w bl rep b k).message := by rw [hr]
  have hv : v.2 = hiddenRest ω node leaf saltBits low pack S rep b r.2 k r.1
      (hCheckAt ω c node leaf saltBits low pack unpack S w bl rep b k r.1 R) := by
    show (checkHidden ω pack low c node leaf saltBits S rep (hiddenCommitment ω c node leaf saltBits pack unpack S w bl)
      b r.2 k r.1).2 = _
    rw [checkHidden_eq, hzip, hstart, hpadding, hafter]
    rfl
  -- the last level
  have hR : R = levelsAt S.m - 1 := by rw [hRdef, hsl]
  have hR0 : R ≠ 0 := by omega
  set lvR := sch.getD R ⟨0, 0, 0, 0⟩ with hlvR
  have hlvR' : lvR = levelAt S.m R := by
    rw [hlvR, hsch, hiddenSchedule_getD S.m R (by omega)]; simp [hR0]
  have hext : lastCols S.m = lvR.cols := by rw [hlvR', lastCols, hR]
  have hlanes : lvR.lanes = 4 := by rw [hlvR']; simp [levelAt]; omega
  have hrl : k.opening.rounds.length = 4 := hfit.2.2.2.1
  set Q := hCheckAt ω c node leaf saltBits low pack unpack S w bl rep b k r.1 with hQdef
  set fl := Front.rounds false (P R).1 k.opening.rounds with hfl
  have hfl' : fl.1 = halveAll k.opening.rounds (P R).1 := (rounds_halves k.opening.rounds (P R).1).1
  have hflsize : fl.1.size = 2 ^ lastCols S.m := by
    rw [hfl', halveAll_size, tS, hrl]
    show 2 ^ (lvR.cols + lvR.lanes) / 2 ^ 4 = _
    rw [hlanes, hext, pow_add, Nat.mul_div_cancel _ (by positivity)]
  have hflword : fl.1.word = foldLow lvR.lanes (fun i => k.opening.rounds.getD i.val 0) (Wide.ofE ∘ (P R).1.table) := by
    rw [hfl', halveAll_word, tW, foldList_eq, hrl, hlanes]
  have hr1 : r.1 = (P R).2.2.2 ++ [(ask ω low lvR (P R).2.1 k.opening.query).2] := by rw [hr]; rfl
  have hr2 : r.2.last = fl.2 ∧ r.2.word = (List.range (2 * fl.1.size)).map (splitOf fl.1.word) ∧
      r.2.folds = (P R).2.2.1 := by rw [hr]; exact ⟨rfl, rfl, rfl⟩
  have hoR : r.1.getD R ⟨[], [], []⟩ = (ask ω low lvR (P R).2.1 k.opening.query).2 := by
    rw [hr1, tO]
    simp [List.getD_eq_getElem?_getD]
  have hcutR : (cutRows (2 ^ lv0.lanes) r.1).getD R ⟨[], [], []⟩ = (ask ω low lvR (P R).2.1 k.opening.query).2 := by
    rw [cutRows_getD]; simp only [hR0, ↓reduceIte]; exact hoR
  have hcmtR : cmt R = commitLevel ω node leaf unpack lvR (P R).1.table (saltsAt saltBits sch w.tape R) := by
    simp only [cmt, hCmtAt, hR0, ↓reduceIte]; rfl
  have hsalt' : (sch.map fun lv => 2 ^ lv.d * saltBits).sum ≤ w.tape.length := by
    rw [hsch, hiddenSchedule_sizes]; exact hsalted
  have hask := ask_correct ω node leaf saltBits low pack unpack lvR (P R).1.table (saltsAt saltBits sch w.tape R)
    k.opening.rounds k.opening.query (Level.cap_le _) (saltsAt_length _ _ _ _)
    (saltsAt_bits saltBits sch w.tape R (by omega) hsalt') (by rw [hrl, hlanes]) hpack
  have hpathR : paths node leaf saltBits lvR (commitLevel ω node leaf unpack lvR (P R).1.table
      (saltsAt saltBits sch w.tape R)).2 (positions low lvR k.opening.query.queries)
      (ask ω low lvR (P R).2.1 k.opening.query).2 = true := by
    rw [show (P R).2.1 = (commitLevel ω node leaf unpack lvR (P R).1.table (saltsAt saltBits sch w.tape R)).1 by
      rw [tC]; exact congrArg Prod.fst hcmtR]
    exact hask.1
  have henf : (enforced pack k.opening.rounds k.opening.query.alpha
      (ask ω low lvR (P R).2.1 k.opening.query).2.rows).lift (A := F) =
      (⟨2 ^ (lvR.cols + 1), Wide.ofE ∘ splitOf fl.1.word, consistency ω lvR (positions low lvR k.opening.query.queries)
        k.opening.query.alpha⟩ : Front F).inner := by
    rw [show (P R).2.1 = (commitLevel ω node leaf unpack lvR (P R).1.table (saltsAt saltBits sch w.tape R)).1 by
      rw [tC]; exact congrArg Prod.fst hcmtR, hflword]
    exact hask.2.2.trans (congrArg (fun more => (⟨_, _, more⟩ : Front F).inner) hask.2.1)
  have hdiv : 2 ^ k.opening.rounds.length ∣ (P R).1.size := by
    rw [tS]; show 2 ^ _ ∣ 2 ^ (lvR.cols + lvR.lanes); rw [hrl, hlanes, pow_add]; exact Dvd.intro_left _ rfl
  have hlast : lanes (A := F) (Q R).1.claim r.2.last k.opening.rounds = (fl.1.inner, fl.1.message) := by
    rw [tCl, hr2.1]; exact rounds_correct false (P R).1 k.opening.rounds hdiv
  set V : ℕ → Wide F := fun cc => Wide.ofE ((positions low lvR k.opening.query.queries).zipIdx.foldl (fun acc (p, j) =>
    acc + eqList k.opening.query.alpha j * xhat ω (svTable ω (lvR.cols + 1)) lvR.cols p cc) 0) with hV
  have hcons : consistency ω lvR (positions low lvR k.opening.query.queries) k.opening.query.alpha = splitW V := by
    funext i; simp only [consistency, splitW, hV]
  have hshape : ∀ l < levelsAt S.m, (sch.getD l ⟨0, 0, 0, 0⟩).cols = (levelAt S.m l).cols ∧
      (sch.getD l ⟨0, 0, 0, 0⟩).lanes = (levelAt S.m l).lanes := fun l hl => by
    obtain ⟨a, b', -⟩ := hiddenSchedule_shape S.m l hl; exact ⟨a, b'⟩
  have hne : k.opening.lanes0 ≠ [] := fun h => by
    have := (hfit.2.2.1 0 (by rw [hlen]; omega)).1
    rw [hsch, hiddenSchedule_getD S.m 0 (by omega)] at this
    simp only [↓reduceIte, levelAt] at this
    rw [lanes0_eq] at h
    simp only [fcAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show 0 < k.opening.folds.length by omega),
      Option.getD_some] at h
    rw [show k.opening.folds.get ⟨0, by omega⟩ = k.opening.folds[0] from rfl, h] at this
    simp at this; omega
  have hW := hidden_weight ω c node leaf saltBits low pack unpack S w bl rep b k R hRpos hlen hne
  rw [hv]
  simp only [hiddenRest]
  rw [← hRdef, hcutR]
  simp only [query, hlast]
  have hfolds' : k.opening.folds = (List.range R).map (fcAt k.opening) :=
    List.ext_getElem (by simp; omega) fun i h₁ _ => by simp [fcAt, List.getD_eq_getElem?_getD, h₁]
  have hzipc : (List.range R).zip k.opening.folds = (List.range R).map fun l => (l, fcAt k.opening l) := by
    rw [hfolds']
    exact List.ext_getElem (by simp) fun i _ _ => by simp
  refine ⟨?_, ?_⟩
  · rw [henf, hcons, ← hext, hr2.2.1]
    refine last_holds (lastCols S.m) _ fl.1 V k.opening.query.batch hflsize fun y hy => ?_
    have hRA := residual_at ω low S sch b k.opening (by omega) h2 hsl hshape hfit y hy
    beta_reduce at hRA
    rw [← hW, hcons, ← hext] at hRA
    rw [show fl.1.weight = roundsW false k.opening.rounds (P R).1.weight from rounds_weight _ _ _, hRA]
    refine residual_congr ω _ _ _ _ y ?_ ?_ ?_
    · rw [tLev, hfolds', ← List.map_tail, List.map_map]; rfl
    · rw [tSam, hzipc, List.flatMap_map]
    · rw [tCon, hzipc, List.map_map]; rfl
  · have hsamples : ∀ l < R, ((res l).2.1.samples.length == 2) = true := fun l hl => by
      rw [show (res l).2.1.samples.length = (spentAt k l).samples.length from
        foldLevel_samples ω node leaf saltBits low unpack sch l w.tape (P l).2.1 (P l).1 (spentAt k l)]
      obtain ⟨-, h, -⟩ := hfit.2.2.1 l (by omega)
      have hs : (spentAt k l).samples = (fcAt k.opening l).samples := by
        rcases l with _ | l
        · rw [spentAt_zero]
        · rw [spentAt_succ]
      rw [hs]
      simp only [fcAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show l < k.opening.folds.length by omega),
        Option.getD_some]
      simpa using h
    have hcutlen : (cutRows (2 ^ lv0.lanes) r.1).length = r.1.length := by
      unfold cutRows; cases r.1 <;> simp
    have hlanes0 : r.2.lanes.length + 1 = k.opening.lanes0.length := by
      rw [hr]
      show (Front.rounds false _ k.opening.lanes0.dropLast).2.length + 1 = _
      rw [rounds_length, List.length_dropLast]
      have := List.length_pos_of_ne_nil hne
      omega
    have hpad : r.2.handOver.padding.length = lv0.tPad := by rw [hr]; simp [hr0, hiddenRounds_eq, Blinds.padding]
    have hlanes0' : r.2.lanes.length + 1 = lv0.lanes := by
      rw [hlanes0, lanes0_eq]
      show _ = (sch.getD 0 ⟨0, 0, 0, 0⟩).lanes
      rw [List.getD_eq_getElem?_getD]
      have := (hfit.2.2.1 0 (by rw [hlen]; omega)).1
      simpa [fcAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show 0 < k.opening.folds.length by omega)]
        using this
    have hsends : ∀ l (hl : l < (r.2.folds.modifyHead fun f => { f with rounds := [] }).length), 1 ≤ l →
        Fold.Sends sch (r.2.folds.modifyHead fun f => { f with rounds := [] })[l] l = true := fun l hl hl1 => by
      have hl' : l < R := by rw [hfolds] at hl; simpa using hl
      rw [Fold.Sends, List.getElem_of_eq hfolds]
      simp only [List.getElem_map, List.getElem_range, beq_iff_eq]
      rw [show (res l).2.1.rounds.length = (spentAt k l).rounds.length from
        foldLevel_rounds ω node leaf saltBits low unpack sch l w.tape (P l).2.1 (P l).1 (spentAt k l)]
      obtain ⟨l', rfl⟩ : ∃ l', l = l' + 1 := ⟨l - 1, by omega⟩
      rw [spentAt_succ]
      obtain ⟨h, -⟩ := hfit.2.2.1 (l' + 1) (by omega)
      simp only [fcAt, List.getD_eq_getElem?_getD,
        List.getElem?_eq_getElem (show l' + 1 < k.opening.folds.length by omega), Option.getD_some]
      simpa using h
    have hhead : ((r.2.folds.take 1).all fun f => f.rounds.isEmpty) = true := by
      rw [hr2.2.2, tF]
      obtain ⟨R', hR'⟩ : ∃ R', R = R' + 1 := ⟨R - 1, by omega⟩
      rw [hR', List.range_succ_eq_map, List.map_cons]
      simpa using hr00
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
    refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨?_, hlen⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, zipIdx_all_drop_of _ _ 1 hsends⟩, hrep⟩, hlanes0'⟩, hhead⟩,
      hpad⟩, hind⟩, ?_⟩
    · rw [hfolds]; simp
    · rw [hcutlen, hr1, tO]; simp
    · rw [hr2.1, rounds_length, hrl]
    · rw [hr2.2.1, List.length_map, List.length_range, hflsize, pow_succ, mul_comm]
    · rw [hfolds, List.all_map, List.all_eq_true]
      intro l hl
      exact hsamples l (List.mem_range.mp hl)
    · unfold opened
      have hsch' : hiddenSchedule S.m = (List.range (R + 1)).map fun l => (hiddenSchedule S.m).getD l ⟨0, 0, 0, 0⟩ :=
        List.ext_getElem (by rw [List.length_map, List.length_range, ← hsch]; omega) fun i h₁ _ => by
          simp [List.getD_eq_getElem?_getD, h₁]
      have hpos : (List.range R).map (fun l => positions low ((hiddenSchedule S.m).getD l ⟨0, 0, 0, 0⟩)
          (fcAt k.opening l).query.queries) ++ [positions low lvR k.opening.query.queries] =
          (List.range (R + 1)).map fun l =>
            if l < R then positions low ((hiddenSchedule S.m).getD l ⟨0, 0, 0, 0⟩) (fcAt k.opening l).query.queries
            else positions low lvR k.opening.query.queries := by
        rw [List.range_succ, List.map_append]
        congr 1
        · exact List.map_congr_left fun l hl => by simp only [List.mem_range.mp hl, ↓reduceIte]
        · simp
      rw [tCap, tPos, hpos]
      conv => enter [1, 1]; rw [hsch']
      rw [List.zip_map', List.zip_map', range_zipIdx, List.all_map, List.all_eq_true]
      intro i hi
      rw [List.mem_range] at hi
      dsimp only [Function.comp]
      have hg : ((List.range (R + 1)).map fun l => (hiddenSchedule S.m).getD l ⟨0, 0, 0, 0⟩).getD i ⟨0, 0, 0, 0⟩ =
          (hiddenSchedule S.m).getD i ⟨0, 0, 0, 0⟩ := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hi]; rfl
      rw [hg]
      by_cases hiR : i < R
      · simp only [hiR, ↓reduceIte]
        rw [ho i hiR]
        exact tPath i hiR
      · have : i = R := by omega
        subst this
        simp only [lt_irrefl, ↓reduceIte, hR0, Nat.add_zero]
        rw [hoR]
        show paths node leaf saltBits lvR (cmt R).2 _ _ = true
        rw [hcmtR]
        exact hpathR


end Constructions.FlockTyped

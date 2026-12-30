import Proofs.Constructions.FlockTyped.OpeningHiddenLevels

/-! The masked opening's levels below the last, prover and check side by side (`hidden_levels_track`): from the split
blinded front and the hand-over's start, after each level the check's claim is the front's, the front is its table,
every cap and position is the honest one and every path opens, level 0's at rows of `extraLanes` words more. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F] (ω : ℕ → F) (c : F) {Digest : Type} [Inhabited Digest]
  [DecidableEq Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)
  (low : F → ℕ) (pack : Word → F) (unpack : F → Word)
  (S : Constraints) (w : Witness S) (bl : Blinds F) (rep : ℕ) (b : Batched F F S) (k : HiddenCoins F)

/-- The prover's coins of level l: level 0's without its lane rounds. -/
def spentAt (k : HiddenCoins F) (l : ℕ) : FoldCoins F :=
  (k.opening.folds.modifyHead fun fc => { fc with rounds := [] }).getD l ⟨[], [], ⟨[], [], 0⟩⟩

/-- The split blinded front level 0 leaves. -/
def hFront : Front F :=
  (hiddenRounds ((hiddenSchedule S.m).getD 0 ⟨0, 0, 0, 0⟩) bl rep (firstFront S (packed pack w) b k.opening).1
    k.opening.lanes0 k.pair).1

/-- The masked prover after j levels below the last. -/
def hProverAt (j : ℕ) : Front F × Committed Digest × List (Fold Digest F) × Openings Digest :=
  ((List.range j).map fun l => (l, spentAt k l)).foldl
    (lvStep ω node leaf saltBits low unpack (hiddenSchedule S.m) w.tape)
    (hFront pack S w bl rep b k, (hiddenCommit ω c node leaf saltBits pack unpack S w bl).1, [], [])

/-- Level l's fold. -/
def hResAt (l : ℕ) : (Front F × Committed Digest) × Fold Digest F × Queried Digest :=
  foldLevel ω node leaf low saltBits unpack (hiddenSchedule S.m) l w.tape
    (hProverAt ω c node leaf saltBits low pack unpack S w bl rep b k l).2.1
    (hProverAt ω c node leaf saltBits low pack unpack S w bl rep b k l).1 (spentAt k l)

/-- Level l's commitment: level 0's hidden. -/
def hCmtAt (l : ℕ) : Committed Digest × List Digest :=
  if l = 0 then hiddenCommit ω c node leaf saltBits pack unpack S w bl else
    commitLevel ω node leaf unpack ((hiddenSchedule S.m).getD l ⟨0, 0, 0, 0⟩)
      (hProverAt ω c node leaf saltBits low pack unpack S w bl rep b k l).1.table
      (saltsAt saltBits (hiddenSchedule S.m) w.tape l)

/-- The check's start from the hand-over, on openings o. -/
def hStart (o : Openings Digest) : Carried F F :=
  let lv := (hiddenSchedule S.m).getD 0 ⟨0, 0, 0, 0⟩
  let q := (k.opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).query
  ⟨((hFront pack S w bl rep b k).inner + blindSum ω pack c lv rep k.pair (bl.padding lv rep k.opening.lanes0 k.pair)
      (positions low lv q.queries) q.alpha (o.headD ⟨[], [], []⟩).rows * q.batch, (hFront pack S w bl rep b k).message),
    [], [⟨k.opening.point, k.opening.batch, none⟩], []⟩

/-- The masked check after j levels below the last, on the openings o. -/
def hCheckAt (o : Openings Digest) (j : ℕ) : Carried F F × List (List Digest) × List (List ℕ) :=
  ((List.range j).map fun l =>
      (l, (hResAt ω c node leaf saltBits low pack unpack S w bl rep b k l).2.1, fcAt k.opening l)).foldl
    (chStep low pack (hiddenSchedule S.m) (cutRows (2 ^ ((hiddenSchedule S.m).getD 0 ⟨0, 0, 0, 0⟩).lanes) o))
    (hStart ω c low pack S w bl rep b k o, [(hiddenCommit ω c node leaf saltBits pack unpack S w bl).2], [])

omit [CharP F 2] [Extension F] [Inhabited Digest] [DecidableEq Digest] in
theorem cutRows_getD (L : ℕ) (o : Openings Digest) (l : ℕ) :
    (cutRows L o).getD l ⟨[], [], []⟩ =
      if l = 0 then { o.getD 0 ⟨[], [], []⟩ with rows := (o.getD 0 ⟨[], [], []⟩).rows.map (·.take L) }
      else o.getD l ⟨[], [], []⟩ := by
  cases o with
  | nil => split_ifs <;> rfl
  | cons q rest => cases l <;> rfl

omit [CharP F 2] [Extension F] in
theorem spentAt_succ (k : HiddenCoins F) (l : ℕ) : spentAt k (l + 1) = fcAt k.opening (l + 1) := by
  unfold spentAt fcAt
  cases k.opening.folds <;> rfl

omit [CharP F 2] [Extension F] in
theorem spentAt_zero (k : HiddenCoins F) :
    spentAt k 0 = { fcAt k.opening 0 with rounds := [] } := by
  unfold spentAt fcAt
  cases k.opening.folds <;> rfl

omit [CharP F 2] [Extension F] in
theorem lanes0_eq (k : HiddenCoins F) : k.opening.lanes0 = (fcAt k.opening 0).rounds := by
  unfold OpeningCoins.lanes0 fcAt
  cases k.opening.folds <;> rfl

/-- **The masked levels track the front**: after j ≥ 1 levels below the last, the prover's lists are its levels'
    answers, its front is its table at the next level's size and committed there, the check's claim is the front's, its
    caps and positions are the honest ones, every path so far opens, level 0's at rows of `extraLanes` words more, and
    it carries the coins it read. -/
theorem hidden_levels_track (o : Openings Digest) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35)
    (hfit : k.opening.FitAt (hiddenSchedule S.m) S) (hsalted : w.Salted saltBits) (hpack : ∀ e, pack (unpack e) = e)
    (hrep : rep < 2) :
    let sch := hiddenSchedule S.m
    let R := sch.length - 1
    let lvAt := fun l => sch.getD l ⟨0, 0, 0, 0⟩
    let fc := fcAt k.opening
    let P := hProverAt ω c node leaf saltBits low pack unpack S w bl rep b k
    let res := hResAt ω c node leaf saltBits low pack unpack S w bl rep b k
    let cmt := hCmtAt ω c node leaf saltBits low pack unpack S w bl rep b k
    let Q := hCheckAt ω c node leaf saltBits low pack unpack S w bl rep b k o
    (∀ l < R, o.getD l ⟨[], [], []⟩ = (res l).2.2) → ∀ j, 1 ≤ j → j ≤ R →
    (P j).2.2.1 = (List.range j).map (fun l => (res l).2.1) ∧ (P j).2.2.2 = (List.range j).map (fun l => (res l).2.2) ∧
      (P j).1.word = Wide.ofE ∘ (P j).1.table ∧ (P j).1.size = 2 ^ ((lvAt j).cols + (lvAt j).lanes) ∧
      (P j).2.1 = (cmt j).1 ∧ (Q j).1.claim = ((P j).1.inner, (P j).1.message) ∧
      (Q j).2.1 = (List.range (j + 1)).map (fun i => (cmt i).2) ∧
      (Q j).2.2 = (List.range j).map (fun l => positions low (lvAt l) (fc l).query.queries) ∧
      (∀ i < j, pathsAt node leaf saltBits (2 ^ (lvAt i).lanes + if i = 0 then extraLanes else 0) (lvAt i) (cmt i).2
        (positions low (lvAt i) (fc i).query.queries) (res i).2.2 = true) ∧
      (Q j).1.levels = (List.range j).tail.map (fun l => (fc l).rounds) ∧
      (Q j).1.samples = ⟨k.opening.point, k.opening.batch, none⟩ ::
        (List.range j).flatMap (fun l => (fc l).samples.map fun zb => (⟨zb.1, zb.2, some l⟩ : Sample F)) ∧
      (Q j).1.cons = (List.range j).map (fun l =>
        (⟨(lvAt l).cols, positions low (lvAt l) (fc l).query.queries, (fc l).query.alpha, (fc l).query.batch, l⟩ :
          Consistency F)) := by
  intro sch R lvAt fc P res cmt Q ho j hj1 hjR
  obtain ⟨hpt, hlen, hper, -, -⟩ := hfit
  have hsl : sch.length = levelsAt S.m := hiddenSchedule_length S.m
  obtain ⟨hL3, hfl, hsum⟩ := schedule_shape S.m (by omega) h2
  have hR : R = levelsAt S.m - 1 := by simp only [R, hsl]
  have hsh := fun l (hl : l < levelsAt S.m) => hiddenSchedule_shape S.m l hl
  have hsalt' : (sch.map fun lv => 2 ^ lv.d * saltBits).sum ≤ w.tape.length := by
    rw [hiddenSchedule_sizes]; exact hsalted
  have hcols : ∀ l < R, (lvAt (l + 1)).cols + 4 = (lvAt l).cols + 1 ∧ (lvAt (l + 1)).lanes = 4 := fun l hl => by
    obtain ⟨a, b', -⟩ := hsh (l + 1) (by omega)
    obtain ⟨a', -⟩ := hsh l (by omega)
    simp only [lvAt, sch] at a b' a' ⊢
    rw [a, b', a']
    refine ⟨?_, by simp [levelAt]⟩
    show S.m - 7 - firstLanes S.m - 3 * (l + 1) + 4 = S.m - 7 - firstLanes S.m - 3 * l + 1
    omega
  have hcoins : ∀ l < R, (fc l).rounds.length = (lvAt l).lanes ∧ (fc l).samples.length = 2 ∧
      (∀ zb ∈ (fc l).samples, zb.1.length = (lvAt (l + 1)).cols + 4) := fun l hl => by
    have hl' : l < k.opening.folds.length := by rw [hlen]; exact hl
    obtain ⟨hr, hs2, hz, -⟩ := hper l hl'
    have hg : k.opening.folds.get ⟨l, hl'⟩ = fc l := by
      simp [fc, fcAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hl']
    rw [hg] at hr hs2 hz
    exact ⟨hr, hs2, hz⟩
  induction j with
  | zero => omega
  | succ j ih =>
    rcases Nat.eq_zero_or_pos j with rfl | hjpos
    · -- level 0
      have h0R : 0 < R := by omega
      obtain ⟨hr, hs2, hz⟩ := hcoins 0 h0R
      obtain ⟨a₁, a₂, hsm⟩ := List.length_eq_two.mp hs2
      have hfck : fc 0 = ⟨(fc 0).rounds, [(a₁.1, a₁.2), (a₂.1, a₂.2)], (fc 0).query⟩ := by rw [← hsm]
      have hz₁ : a₁.1.length = (lvAt 0).cols + 1 := by rw [← (hcols 0 h0R).1]; exact hz a₁ (by rw [hsm]; simp)
      have hz₂ : a₂.1.length = (lvAt 0).cols + 1 := by rw [← (hcols 0 h0R).1]; exact hz a₂ (by rw [hsm]; simp)
      obtain ⟨hc0, hl0, -⟩ := hsh 0 (by omega)
      have hne : (fc 0).rounds ≠ [] := fun h => by
        rw [h] at hr; simp only [lvAt, sch] at hr hl0; rw [hl0] at hr; simp [levelAt] at hr; omega
      have HF := hiddenRounds_front (lvAt 0) bl rep (firstFront S (packed pack w) b k.opening).1 (packed pack w)
        (fc 0).rounds k.pair (by rw [firstFront_eq]) hr hne
      have hFr : hFront pack S w bl rep b k =
          (hiddenRounds (lvAt 0) bl rep (firstFront S (packed pack w) b k.opening).1 (fc 0).rounds k.pair).1 := by
        simp only [hFront, lanes0_eq]; rfl
      obtain ⟨HFw, HFs, -⟩ := HF
      have hsize : (hFront pack S w bl rep b k).size = 2 ^ ((lvAt 0).cols + 1) := by
        rw [hFr, HFs]
        show 2 * (2 ^ (S.m - 7) / 2 ^ (lvAt 0).lanes) = _
        simp only [lvAt, sch] at hc0 hl0 ⊢
        rw [hc0, hl0, Nat.pow_div (by simp [levelAt]; omega) (by norm_num), ← pow_succ']
        simp [levelAt]
      have hhead : k.opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩ = fc 0 := by
        simp only [fc, fcAt]; cases k.opening.folds <;> rfl
      have hres0 : res 0 = foldLevel ω node leaf low saltBits unpack sch 0 w.tape
          (commitRows node leaf (lvAt 0) (hiddenRow ω c unpack (lvAt 0) bl (packed pack w))
            (saltsAt saltBits sch w.tape 0)).1 (hFront pack S w bl rep b k)
          ⟨[], [(a₁.1, a₁.2), (a₂.1, a₂.2)], (fc 0).query⟩ := by
        show foldLevel ω node leaf low saltBits unpack sch 0 w.tape (P 0).2.1 (P 0).1 (spentAt k 0) = _
        rw [show (P 0).2.1 = (hiddenCommit ω c node leaf saltBits pack unpack S w bl).1 from rfl, hiddenCommit_eq,
          spentAt_zero, show fcAt k.opening 0 = fc 0 from rfl, hfck]
        rfl
      have hs : (hStart ω c low pack S w bl rep b k o).claim =
          ((hFront pack S w bl rep b k).inner + blindSum ω pack c (lvAt 0) rep k.pair
            (bl.padding (lvAt 0) rep (fc 0).rounds k.pair) (positions low (lvAt 0) (fc 0).query.queries)
            (fc 0).query.alpha (res 0).2.2.rows * (fc 0).query.batch, (hFront pack S w bl rep b k).message) := by
        simp only [hStart, lanes0_eq, hhead]
        rw [show o.headD ⟨[], [], []⟩ = o.getD 0 ⟨[], [], []⟩ by cases o <;> rfl, ho 0 h0R]
      have T := hidden_level0_tracks ω c node leaf saltBits low pack unpack sch w.tape bl rep (packed pack w)
        (hFront pack S w bl rep b k) (fc 0).rounds a₁.1 a₂.1 a₁.2 a₂.2 (fc 0).query k.pair
        (hStart ω c low pack S w bl rep b k o) (by rw [hFr]; exact HFw) hsize hr hz₁ hz₂ (Level.cap_le _)
        (saltsAt_length _ _ _ _) (saltsAt_bits saltBits sch w.tape 0 (by omega) hsalt') hpack hrep
        (by rw [hs, hres0])
      have N := foldLevel_next ω node leaf saltBits low unpack sch 0 w.tape
        (commitRows node leaf (lvAt 0) (hiddenRow ω c unpack (lvAt 0) bl (packed pack w))
          (saltsAt saltBits sch w.tape 0)).1 (hFront pack S w bl rep b k) [] (a₁.1, a₁.2) (a₂.1, a₂.2) (fc 0).query
      rw [← hres0] at T N
      obtain ⟨Tcl, Tpos, Tpath, Tw, Ts⟩ := T
      rw [← hfck] at Tcl Tpos
      obtain ⟨Ncm, Ncap, y₁, y₂, Nsam⟩ := N
      have hok : (cutRows (2 ^ (lvAt 0).lanes) o).getD 0 ⟨[], [], []⟩ =
          { (res 0).2.2 with rows := (res 0).2.2.rows.map (·.take (2 ^ (lvAt 0).lanes)) } := by
        rw [cutRows_getD]; simp only [↓reduceIte]; rw [ho 0 h0R]
      have hfck' : fc 0 = ⟨(fc 0).rounds, [a₁, a₂], (fc 0).query⟩ := by rw [← hsm]
      have C := level_carried pack low 0 (lvAt 0) (res 0).2.1 (fc 0).rounds a₁ a₂ (fc 0).query
        { (res 0).2.2 with rows := (res 0).2.2.rows.map (·.take (2 ^ (lvAt 0).lanes)) }
        (hStart ω c low pack S w bl rep b k o) y₁ y₂ Nsam
      rw [← hfck'] at C
      obtain ⟨Clev, Csam, Ccon⟩ := C
      have hQ : Q 1 = ((level pack low 0 (lvAt 0) (res 0).2.1 (fc 0)
          { (res 0).2.2 with rows := (res 0).2.2.rows.map (·.take (2 ^ (lvAt 0).lanes)) }
          (hStart ω c low pack S w bl rep b k o)).1,
          [(hiddenCommit ω c node leaf saltBits pack unpack S w bl).2, (res 0).2.1.cap],
          [(level pack low 0 (lvAt 0) (res 0).2.1 (fc 0)
            { (res 0).2.2 with rows := (res 0).2.2.rows.map (·.take (2 ^ (lvAt 0).lanes)) }
            (hStart ω c low pack S w bl rep b k o)).2]) := by
        show chStep low pack sch (cutRows (2 ^ (lvAt 0).lanes) o) (hStart ω c low pack S w bl rep b k o,
          [(hiddenCommit ω c node leaf saltBits pack unpack S w bl).2], []) (0, (res 0).2.1, fc 0) = _
        rw [chStep, hok]; rfl
      have hP1 : (P 1).1 = (res 0).1.1 := rfl
      have hcmt1 : cmt 1 = commitLevel ω node leaf unpack (sch.getD 1 ⟨0, 0, 0, 0⟩) (P 1).1.table
          (saltsAt saltBits sch w.tape 1) := by simp only [cmt, hCmtAt, Nat.one_ne_zero, ↓reduceIte]; rfl
      have hcmt0 : cmt 0 = hiddenCommit ω c node leaf saltBits pack unpack S w bl := by
        simp only [cmt, hCmtAt, ↓reduceIte]
      refine ⟨rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hP1]; exact Tw
      · rw [hP1, Ts, (hcols 0 h0R).2, ← (hcols 0 h0R).1]
      · rw [hcmt1, hP1]; exact Ncm
      · rw [hQ]; exact Tcl
      · rw [hQ, Ncap, show List.range (0 + 1 + 1) = [0, 1] from rfl, List.map_cons, List.map_cons, List.map_nil,
          hcmt0, hcmt1, hP1]
      · rw [hQ, Tpos]; rfl
      · intro i hi
        obtain rfl : i = 0 := by omega
        simp only [↓reduceIte, hcmt0, hiddenCommit_eq]
        exact Tpath
      · rw [hQ, Clev]; rfl
      · rw [hQ, Csam]; simp [hStart, hsm]
      · rw [hQ, Ccon]; rfl
    · -- a level above 0
      obtain ⟨ihF, ihO, ihW, ihS, ihC, ihCl, ihCap, ihPos, ihPath, ihLev, ihSam, ihCon⟩ := ih hjpos (by omega)
      have hk' : j < R := by omega
      have hj0 : j ≠ 0 := by omega
      obtain ⟨hr, hs2, hz⟩ := hcoins j hk'
      obtain ⟨a₁, a₂, hsm⟩ := List.length_eq_two.mp hs2
      have hfck : fc j = ⟨(fc j).rounds, [(a₁.1, a₁.2), (a₂.1, a₂.2)], (fc j).query⟩ := by rw [← hsm]
      have hz₁ : a₁.1.length = (lvAt j).cols + 1 := by rw [← (hcols j hk').1]; exact hz a₁ (by rw [hsm]; simp)
      have hz₂ : a₂.1.length = (lvAt j).cols + 1 := by rw [← (hcols j hk').1]; exact hz a₂ (by rw [hsm]; simp)
      have hr0 : (fc j).rounds ≠ [] := fun h => by
        obtain ⟨-, hl, -⟩ := hsh j (by omega)
        rw [h] at hr
        simp only [lvAt, sch] at hr hl
        rw [hl] at hr
        simp only [levelAt, List.length_nil, hj0, ↓reduceIte] at hr
        omega
      have T := level_tracks ω node leaf saltBits low pack unpack sch j w.tape (P j).1.table (P j).1 (fc j).rounds a₁.1
        a₂.1 a₁.2 a₂.2 (fc j).query (Q j).1 ihW ihS hr hr0 hz₁ hz₂ (Level.cap_le _) (saltsAt_length _ _ _ _)
        (saltsAt_bits saltBits sch w.tape j (by omega) hsalt') hpack ihCl
      have N := foldLevel_next ω node leaf saltBits low unpack sch j w.tape
        (commitLevel ω node leaf unpack (sch.getD j ⟨0, 0, 0, 0⟩) (P j).1.table (saltsAt saltBits sch w.tape j)).1 (P j).1
        (fc j).rounds (a₁.1, a₁.2) (a₂.1, a₂.2) (fc j).query
      have hcmt : cmt j = commitLevel ω node leaf unpack (sch.getD j ⟨0, 0, 0, 0⟩) (P j).1.table
          (saltsAt saltBits sch w.tape j) := by simp only [cmt, hCmtAt, hj0, ↓reduceIte]; rfl
      have hres : res j = foldLevel ω node leaf low saltBits unpack sch j w.tape
          (commitLevel ω node leaf unpack (sch.getD j ⟨0, 0, 0, 0⟩) (P j).1.table (saltsAt saltBits sch w.tape j)).1 (P j).1
          ⟨(fc j).rounds, [(a₁.1, a₁.2), (a₂.1, a₂.2)], (fc j).query⟩ := by
        show foldLevel ω node leaf low saltBits unpack sch j w.tape (P j).2.1 (P j).1 (spentAt k j) = _
        obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
        rw [ihC, hcmt, spentAt_succ, ← hfck]
      have hP : P (j + 1) = lvStep ω node leaf saltBits low unpack sch w.tape (P j) (j, spentAt k j) := by
        simp only [P, hProverAt, List.range_succ, List.map_append, List.map_cons, List.map_nil, List.foldl_append,
          List.foldl_cons, List.foldl_nil]
        rfl
      have hQ : Q (j + 1) = chStep low pack sch (cutRows (2 ^ (lvAt 0).lanes) o) (Q j) (j, (res j).2.1, fc j) := by
        simp only [Q, hCheckAt, List.range_succ, List.map_append, List.map_cons, List.map_nil, List.foldl_append,
          List.foldl_cons, List.foldl_nil]
        rfl
      have hP1 : (P (j + 1)).1 = (res j).1.1 := by rw [hP]; rfl
      obtain ⟨Tcl, Tpos, Tpath, Tw, Ts⟩ := T
      obtain ⟨Ncm, Ncap, y₁, y₂, Nsam⟩ := N
      rw [← hres] at Tcl Tpos Tpath Tw Ts Ncm Ncap Nsam
      have hok : (cutRows (2 ^ (lvAt 0).lanes) o).getD j ⟨[], [], []⟩ = (res j).2.2 := by
        rw [cutRows_getD, ite_eq_right hj0]; exact ho j hk'
      have hfck' : fc j = ⟨(fc j).rounds, [a₁, a₂], (fc j).query⟩ := by rw [← hsm]
      have C := level_carried pack low j (lvAt j) (res j).2.1 (fc j).rounds a₁ a₂ (fc j).query (res j).2.2 (Q j).1 y₁ y₂
        Nsam
      rw [← hfck'] at C
      obtain ⟨Clev, Csam, Ccon⟩ := C
      have hQ1 : (Q (j + 1)).1 = (level pack low j (lvAt j) (res j).2.1 (fc j) (res j).2.2 (Q j).1).1 := by
        rw [hQ, chStep, hok]
      have hQ2 : (Q (j + 1)).2.1 = (Q j).2.1 ++ [(res j).2.1.cap] := by rw [hQ]; rfl
      have hQ3 : (Q (j + 1)).2.2 = (Q j).2.2 ++ [(level pack low j (lvAt j) (res j).2.1 (fc j) (res j).2.2 (Q j).1).2] := by
        rw [hQ, chStep, hok]
      have hcmt' : cmt (j + 1) = commitLevel ω node leaf unpack (sch.getD (j + 1) ⟨0, 0, 0, 0⟩) (P (j + 1)).1.table
          (saltsAt saltBits sch w.tape (j + 1)) := by simp only [cmt, hCmtAt, Nat.succ_ne_zero, ↓reduceIte]; rfl
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hP]; show (P j).2.2.1 ++ _ = _; rw [ihF, List.range_succ, List.map_append]; rfl
      · rw [hP]; show (P j).2.2.2 ++ _ = _; rw [ihO, List.range_succ, List.map_append]; rfl
      · rw [hP1]; exact Tw
      · rw [hP1, Ts, (hcols j hk').2, ← (hcols j hk').1]
      · rw [hP, hcmt']; show (res j).1.2 = _; rw [Ncm, ← hP1]
      · rw [hQ1, hfck, Tcl, hP1]
      · rw [hQ2, ihCap, Ncap, show List.range (j + 1 + 1) = List.range (j + 1) ++ [j + 1] from List.range_succ,
          List.map_append, List.map_singleton, hcmt', hP1]
      · rw [hQ3, ihPos, hfck, Tpos, List.range_succ, List.map_append]; rfl
      · intro i hi
        rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hi | rfl
        · exact ihPath i hi
        · simp only [hj0, ↓reduceIte, Nat.add_zero, hcmt]
          exact Tpath
      · rw [hQ1, Clev, ihLev]
        simp only [hj0, ↓reduceIte]
        rw [List.range_succ, List.tail_append_of_ne_nil (by simp; omega), List.map_append]; rfl
      · rw [hQ1, Csam, ihSam, List.range_succ]; simp [hsm]
      · rw [hQ1, Ccon, ihCon, List.range_succ, List.map_append]; rfl

end Constructions.FlockTyped

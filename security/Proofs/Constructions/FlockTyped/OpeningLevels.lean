module

public import Proofs.Constructions.FlockTyped.OpeningShape

/-! The prover's and the check's levels side by side, at a field of characteristic 2: after each level below the last
the check's claim is the prover's front's, the front is its table, every cap and position is the honest one, and
every path opens (`levels_track`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F] (ω : ℕ → F)
  {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ) (pack : Word → F) (unpack : F → Word)

/-- The prover's step through a level below the last, as `openingLevels` takes it. -/
def lvStep (sch : List Level) (tape : List Bool) (st : Front F × Committed Digest × List (Fold Digest F) × Openings Digest)
    (p : ℕ × FoldCoins F) : Front F × Committed Digest × List (Fold Digest F) × Openings Digest :=
  ((foldLevel ω node leaf low saltBits unpack sch p.1 tape st.2.1 st.1 p.2).1.1,
    (foldLevel ω node leaf low saltBits unpack sch p.1 tape st.2.1 st.1 p.2).1.2,
    st.2.2.1 ++ [(foldLevel ω node leaf low saltBits unpack sch p.1 tape st.2.1 st.1 p.2).2.1],
    st.2.2.2 ++ [(foldLevel ω node leaf low saltBits unpack sch p.1 tape st.2.1 st.1 p.2).2.2])

/-- The check's step through a level below the last, as `checkOpening` takes it. -/
def chStep (sch : List Level) (o : Openings Digest) (st : Carried F F × List (List Digest) × List (List ℕ))
    (p : ℕ × Fold Digest F × FoldCoins F) : Carried F F × List (List Digest) × List (List ℕ) :=
  ((level pack low p.1 (sch.getD p.1 noLevel) p.2.1 p.2.2 (o.getD p.1 ⟨[], [], []⟩) st.1).1, st.2.1 ++ [p.2.1.cap],
    st.2.2 ++ [(level pack low p.1 (sch.getD p.1 noLevel) p.2.1 p.2.2 (o.getD p.1 ⟨[], [], []⟩) st.1).2])

/-- What the check does after its levels below the last. -/
def checkRest [DecidableEq Digest] (S : Constraints) (b : Batched F F S) (r : OpeningResponse Digest F) (c : OpeningCoins F) (o : Openings Digest)
    (st : Carried F F × List (List Digest) × List (List ℕ)) : List (Equation F) × Bool :=
  let sch := schedule S.m
  let R := sch.length - 1
  let s := { st.1 with claim := lanes st.1.claim r.last c.rounds, levels := st.1.levels ++ [c.rounds] }
  let qp := query pack low R (sch.getD R noLevel) c.rounds (o.getD R ⟨[], [], []⟩) c.query none s
  let weight := residual ω (S.m - 7) (lastCols S.m) (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
    (c.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).rounds qp.1.levels qp.1.samples qp.1.cons
  let shapes := r.folds.length == R && c.folds.length == R && o.length == R + 1 && r.last.length == 4 &&
    r.word.length == 2 ^ (lastCols S.m + 1) && r.folds.all (·.samples.length == 2) &&
    (r.folds.zipIdx.drop 1).all fun (f, l) => f.Sends sch l
  (lastEquation (lastCols S.m) weight r.word qp.1.claim.1,
    shapes && ((sch.zip (st.2.1.zip (st.2.2 ++ [qp.2]))).zipIdx.all fun ((lv, cp, ps), l) =>
      paths node leaf saltBits lv cp ps (o.getD l ⟨[], [], []⟩)) &&
      (r.folds.zipIdx.take 1).all fun (f, l) => f.Sends sch l)

omit [CharP F 2] [Inhabited Digest] in
/-- What the check computes, its fold named. -/
theorem checkOpening_eq [DecidableEq Digest] (S : Constraints) (cap : List Digest) (b : Batched F F S) (r : OpeningResponse Digest F)
    (c : OpeningCoins F) (o : Openings Digest) :
    checkOpening ω pack low node leaf saltBits S cap b r c o =
      checkRest ω node leaf saltBits low pack S b r c o (((List.range ((schedule S.m).length - 1)).zip
        (r.folds.zip c.folds)).foldl (chStep low pack (schedule S.m) o)
          (begin b.total r.value r.first c.point c.batch, [cap], [])) := rfl

omit [CharP F 2] in
/-- What `openingLevels` computes, its fold named. -/
theorem openingLevels_eq (S : Constraints) (w : Witness S) (b : Batched F F S) (c : OpeningCoins F) :
    openingLevels ω node leaf low saltBits pack unpack S w b c =
      let sch := schedule S.m
      let f₀ : Front F := ⟨2 ^ (S.m - 7), Wide.ofE ∘ packed pack w, fun y =>
        Wide.ofE (if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0) + (sample (packed pack w) c.point).1 y * c.batch⟩
      let st := ((List.range (sch.length - 1)).zip c.folds).foldl (lvStep ω node leaf saltBits low unpack sch w.tape)
        (f₀, (commitLevel ω node leaf unpack (sch.getD 0 noLevel) (packed pack w) (saltsAt saltBits sch w.tape 0)).1, [], [])
      (st.1, st.2.1, st.2.2.1, st.2.2.2, (sample (packed pack w) c.point).2, f₀) := by
  simp only [openingLevels, prepareOpening, firstFront, initialFront, memo_fn, Front.tabled_eq]
  rfl

/-- **Level 0's start tracks the front**: on a true batched claim, the check's first claim is the first front's. -/
theorem begin_tracks (S : Constraints) (w : Witness S) (b : Batched F F S) (c : OpeningCoins F)
    (hpt : c.point.length = S.m - 7) (hb : b.Holds pack w.table) :
    let f₀ : Front F := ⟨2 ^ (S.m - 7), Wide.ofE ∘ packed pack w, fun y =>
      Wide.ofE (if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0) + (sample (packed pack w) c.point).1 y * c.batch⟩
    (begin b.total (sample (packed pack w) c.point).2 f₀.message c.point c.batch).claim = (f₀.inner, f₀.message) := by
  intro f₀
  have hs := (sample_correct (F := F) (packed pack w) c.point).2
  rw [hpt] at hs
  simp only [begin, Prod.mk.injEq, and_true]
  have hT : (⟨b.total, Sent.zero F⟩ : Wide F) =
      ∑ y ∈ range (2 ^ (S.m - 7)), Wide.ofE (packed pack w y) * Wide.ofE (if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0) := by
    have hb' := hb
    unfold Batched.Holds at hb'
    rw [← hb', foldl_sum, zero_add, ← Fin.sum_univ_def, Finset.sum_range]
    rw [show (⟨∑ i : Fin (2 ^ (S.m - 7)), pack (fun v => bit w.table (128 * i.val + v.val)) * b.basis[i], Sent.zero F⟩ : Wide F)
      = Wide.ofE (∑ i : Fin (2 ^ (S.m - 7)), pack (fun v => bit w.table (128 * i.val + v.val)) * b.basis[i]) from rfl, ofE_sum]
    refine sum_congr rfl fun y _ => ?_
    simp only [y.isLt, ↓reduceDIte, ← ofE_mul]
    rfl
  rw [hT, inner_eq]
  simp only [f₀, Function.comp, mul_add, Finset.sum_add_distrib]
  congr 1
  rw [show (⟨(sample (packed pack w) c.point).2, Sent.zero F⟩ : Wide F) = Wide.ofE (sample (packed pack w) c.point).2 from rfl,
    hs, inner_eq, smul_ofE, Finset.sum_mul]
  refine sum_congr rfl fun y _ => ?_
  dsimp only [Function.comp_apply]
  rw [smul_ofE]
  ring

omit [CharP F 2] in
/-- A level's fold carries the next level's commitment and its cap. -/
theorem foldLevel_next (sch : List Level) (l : ℕ) (tape : List Bool) (cm : Committed Digest) (f : Front F)
    (rounds : List (Wide F)) (a₁ a₂ : List F × F) (q : QueryCoins F) :
    let res := foldLevel ω node leaf low saltBits unpack sch l tape cm f ⟨rounds, [a₁, a₂], q⟩
    res.1.2 = (commitLevel ω node leaf unpack (sch.getD (l + 1) noLevel) res.1.1.table (saltsAt saltBits sch tape (l + 1))).1 ∧
      res.2.1.cap = (commitLevel ω node leaf unpack (sch.getD (l + 1) noLevel) res.1.1.table
        (saltsAt saltBits sch tape (l + 1))).2 ∧ ∃ y₁ y₂, res.2.1.samples = [y₁, y₂] :=
  by
  simp only [foldLevel, Front.tabled_eq]
  exact ⟨rfl, rfl, _, _, rfl⟩

/-- The schedule's numbers at a level. -/
theorem level_numbers (m l : ℕ) (h1 : 22 ≤ m) (h2 : m ≤ 35) :
    (levelAt m l).cols = m - 7 - firstLanes m - 3 * l ∧ (levelAt m l).lanes = (if l = 0 then firstLanes m else 4) ∧
      1 ≤ firstLanes m ∧ firstLanes m + 3 * (levelsAt m - 1) ≤ m - 7 ∧ 3 ≤ levelsAt m := by
  obtain ⟨a, b', c'⟩ := schedule_shape m h1 h2
  exact ⟨rfl, rfl, b', c', a⟩

/-- Level l's coins below the last. -/
def fcAt (c : OpeningCoins F) (l : ℕ) : FoldCoins F := c.folds.getD l ⟨[], [], ⟨[], [], 0⟩⟩

/-- Level 0's front. -/
def front₀ (S : Constraints) (w : Witness S) (b : Batched F F S) (c : OpeningCoins F) : Front F :=
  ⟨2 ^ (S.m - 7), Wide.ofE ∘ packed pack w, fun y =>
    Wide.ofE (if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0) + (sample (packed pack w) c.point).1 y * c.batch⟩

variable (S : Constraints) (w : Witness S) (b : Batched F F S) (c : OpeningCoins F)

/-- The prover after k levels below the last. -/
def proverAt (k : ℕ) : Front F × Committed Digest × List (Fold Digest F) × Openings Digest :=
  ((List.range k).map fun l => (l, fcAt c l)).foldl (lvStep ω node leaf saltBits low unpack (schedule S.m) w.tape)
    (front₀ pack S w b c, (commitLevel ω node leaf unpack ((schedule S.m).getD 0 noLevel) (packed pack w)
      (saltsAt saltBits (schedule S.m) w.tape 0)).1, [], [])

/-- Level l's fold. -/
def resAt (l : ℕ) : (Front F × Committed Digest) × Fold Digest F × Queried Digest :=
  foldLevel ω node leaf low saltBits unpack (schedule S.m) l w.tape (proverAt ω node leaf saltBits low pack unpack S w b c l).2.1
    (proverAt ω node leaf saltBits low pack unpack S w b c l).1 (fcAt c l)

/-- Level l's commitment. -/
def cmtAt (l : ℕ) : Committed Digest × List Digest :=
  commitLevel ω node leaf unpack ((schedule S.m).getD l noLevel) (proverAt ω node leaf saltBits low pack unpack S w b c l).1.table
    (saltsAt saltBits (schedule S.m) w.tape l)

/-- The check after k levels below the last, on the openings o. -/
def checkAt (o : Openings Digest) (k : ℕ) : Carried F F × List (List Digest) × List (List ℕ) :=
  ((List.range k).map fun l => (l, (resAt ω node leaf saltBits low pack unpack S w b c l).2.1, fcAt c l)).foldl
    (chStep low pack (schedule S.m) o)
    (begin b.total (sample (packed pack w) c.point).2 (front₀ pack S w b c).message c.point c.batch,
      [(cmtAt ω node leaf saltBits low pack unpack S w b c 0).2], [])

/-- **The levels track the front**: after k levels below the last, the prover's lists are its levels' answers, its
    front is its table at the next level's size and committed there, the check's claim is the front's, its caps and
    positions are the honest ones, every path so far opens, and it carries the coins it read. -/
theorem levels_track [DecidableEq Digest] (o : Openings Digest) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (hfit : c.Fit S) (hsalted : w.Salted saltBits)
    (hpack : ∀ e, pack (unpack e) = e) (hb : b.Holds pack w.table) :
    let sch := schedule S.m
    let R := sch.length - 1
    let lvAt := fun l => sch.getD l noLevel
    let fc := fcAt c
    let P := proverAt ω node leaf saltBits low pack unpack S w b c
    let res := resAt ω node leaf saltBits low pack unpack S w b c
    let cmt := cmtAt ω node leaf saltBits low pack unpack S w b c
    let Q := checkAt ω node leaf saltBits low pack unpack S w b c o
    (∀ l < R, o.getD l ⟨[], [], []⟩ = (res l).2.2) → ∀ k ≤ R,
    (P k).2.2.1 = (List.range k).map (fun l => (res l).2.1) ∧ (P k).2.2.2 = (List.range k).map (fun l => (res l).2.2) ∧
      (P k).1.word = Wide.ofE ∘ (P k).1.table ∧ (P k).1.size = 2 ^ ((lvAt k).cols + (lvAt k).lanes) ∧
      (P k).2.1 = (cmt k).1 ∧ (Q k).1.claim = ((P k).1.inner, (P k).1.message) ∧
      (Q k).2.1 = (List.range (k + 1)).map (fun i => (cmt i).2) ∧
      (Q k).2.2 = (List.range k).map (fun l => positions low (lvAt l) (fc l).query.queries) ∧
      (∀ i < k, paths node leaf saltBits (lvAt i) (cmt i).2 (positions low (lvAt i) (fc i).query.queries)
        (res i).2.2 = true) ∧
      (Q k).1.levels = (List.range k).tail.map (fun l => (fc l).rounds) ∧
      (Q k).1.samples = ⟨c.point, c.batch, none⟩ ::
        (List.range k).flatMap (fun l => (fc l).samples.map fun zb => (⟨zb.1, zb.2, some l⟩ : Sample F)) ∧
      (Q k).1.cons = (List.range k).map (fun l =>
        (⟨(lvAt l).cols, positions low (lvAt l) (fc l).query.queries, (fc l).query.alpha, (fc l).query.batch, l⟩ :
          Consistency F)) := by
  intro sch R lvAt fc P res cmt Q ho k hk
  obtain ⟨hpt, hlen, hper, -, -⟩ := hfit
  have hsl : sch.length = levelsAt S.m := by simp [sch, schedule]
  obtain ⟨-, -, hfl, hsum, hL3⟩ := level_numbers S.m 0 h1 h2
  have hR : R = levelsAt S.m - 1 := by simp only [R, hsl]
  have hlv : ∀ l < R + 1, lvAt l = levelAt S.m l := fun l hl => schedule_getD S.m l (by omega)
  induction k with
  | zero =>
    refine ⟨rfl, rfl, rfl, ?_, rfl, begin_tracks pack S w b c hpt hb, rfl, rfl, fun i hi => absurd hi (Nat.not_lt_zero i), rfl,
      rfl, rfl⟩
    show 2 ^ (S.m - 7) = _
    rw [hlv 0 (by omega)]
    simp only [levelAt, ↓reduceIte]
    congr 1
    omega
  | succ k ih =>
    obtain ⟨ihF, ihO, ihW, ihS, ihC, ihCl, ihCap, ihPos, ihPath, ihLev, ihSam, ihCon⟩ := ih (by omega)
    have hk' : k < R := by omega
    have hlen' : c.folds.length = R := hlen
    have hkf : k < c.folds.length := by omega
    obtain ⟨hr, hs2, hz, -⟩ := hper k hkf
    have hg : c.folds.get ⟨k, hkf⟩ = fc k := by
      simp [fc, fcAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hkf]
    rw [hg] at hr hs2 hz
    obtain ⟨a₁, a₂, hsm⟩ := List.length_eq_two.mp hs2
    have hfck : fc k = ⟨(fc k).rounds, [(a₁.1, a₁.2), (a₂.1, a₂.2)], (fc k).query⟩ := by rw [← hsm]
    have hcols : (lvAt (k + 1)).cols + 4 = (lvAt k).cols + 1 ∧ (lvAt (k + 1)).lanes = 4 := by
      rw [hlv (k + 1) (by omega), hlv k (by omega)]
      refine ⟨?_, by simp [levelAt]⟩
      show S.m - 7 - firstLanes S.m - 3 * (k + 1) + 4 = S.m - 7 - firstLanes S.m - 3 * k + 1
      omega
    have hz₁ : a₁.1.length = (lvAt k).cols + 1 := by rw [← hcols.1]; exact hz a₁ (by rw [hsm]; simp)
    have hz₂ : a₂.1.length = (lvAt k).cols + 1 := by rw [← hcols.1]; exact hz a₂ (by rw [hsm]; simp)
    have hr0 : (fc k).rounds ≠ [] := fun h => by
      rw [h, schedule_getD S.m k (by omega)] at hr
      simp only [levelAt, List.length_nil] at hr
      split_ifs at hr; omega
    have T := level_tracks ω node leaf saltBits low pack unpack sch k w.tape (P k).1.table (P k).1 (fc k).rounds a₁.1
      a₂.1 a₁.2 a₂.2 (fc k).query (Q k).1 ihW ihS hr hr0 hz₁ hz₂ (Level.cap_le _) (saltsAt_length _ _ _ _)
      (saltsAt_bits saltBits sch w.tape k (by omega) hsalted) hpack ihCl
    have N := foldLevel_next ω node leaf saltBits low unpack sch k w.tape
      (commitLevel ω node leaf unpack (sch.getD k noLevel) (P k).1.table (saltsAt saltBits sch w.tape k)).1 (P k).1 (fc k).rounds
      (a₁.1, a₁.2) (a₂.1, a₂.2) (fc k).query
    have hres : res k = foldLevel ω node leaf low saltBits unpack sch k w.tape
        (commitLevel ω node leaf unpack (sch.getD k noLevel) (P k).1.table (saltsAt saltBits sch w.tape k)).1 (P k).1
        ⟨(fc k).rounds, [(a₁.1, a₁.2), (a₂.1, a₂.2)], (fc k).query⟩ := by
      show foldLevel ω node leaf low saltBits unpack sch k w.tape (P k).2.1 (P k).1 (fc k) = _
      rw [ihC, ← hfck]
      rfl
    have hP : P (k + 1) = lvStep ω node leaf saltBits low unpack sch w.tape (P k) (k, fc k) := by
      simp only [P, proverAt, List.range_succ, List.map_append, List.map_cons, List.map_nil, List.foldl_append,
        List.foldl_cons, List.foldl_nil]
      rfl
    have hQ : Q (k + 1) = chStep low pack sch o (Q k) (k, (res k).2.1, fc k) := by
      simp only [Q, checkAt, List.range_succ, List.map_append, List.map_cons, List.map_nil, List.foldl_append,
        List.foldl_cons, List.foldl_nil]
      rfl
    have hP1 : (P (k + 1)).1 = (res k).1.1 := by rw [hP]; rfl
    obtain ⟨Tcl, Tpos, Tpath, Tw, Ts⟩ := T
    obtain ⟨Ncm, Ncap, y₁, y₂, Nsam⟩ := N
    rw [← hres] at Tcl Tpos Tpath Tw Ts Ncm Ncap Nsam
    have hok := ho k hk'
    have hfck' : fc k = ⟨(fc k).rounds, [a₁, a₂], (fc k).query⟩ := by rw [← hsm]
    have C := level_carried pack low k (lvAt k) (res k).2.1 (fc k).rounds a₁ a₂ (fc k).query (res k).2.2 (Q k).1 y₁ y₂ Nsam
    rw [← hfck'] at C
    obtain ⟨Clev, Csam, Ccon⟩ := C
    have hQ1 : (Q (k + 1)).1 = (level pack low k (lvAt k) (res k).2.1 (fc k) (res k).2.2 (Q k).1).1 := by
      rw [hQ, chStep, hok]
    have hQ2 : (Q (k + 1)).2.1 = (Q k).2.1 ++ [(res k).2.1.cap] := by rw [hQ]; rfl
    have hQ3 : (Q (k + 1)).2.2 = (Q k).2.2 ++ [(level pack low k (lvAt k) (res k).2.1 (fc k) (res k).2.2 (Q k).1).2] := by
      rw [hQ, chStep, hok]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [hP]; show (P k).2.2.1 ++ _ = _; rw [ihF, List.range_succ, List.map_append]; rfl
    · rw [hP]; show (P k).2.2.2 ++ _ = _; rw [ihO, List.range_succ, List.map_append]; rfl
    · rw [hP1]; exact Tw
    · rw [hP1, Ts, hcols.2, ← hcols.1]
    · rw [hP]; show (res k).1.2 = _; rw [Ncm]; show _ = (commitLevel _ _ _ _ _ (P (k + 1)).1.table _).1; rw [hP1]
    · rw [hQ1, hfck, Tcl, hP1]
    · rw [hQ2, ihCap, Ncap, show List.range (k + 1 + 1) = List.range (k + 1) ++ [k + 1] from List.range_succ,
        List.map_append]
      show _ = _ ++ [(commitLevel _ _ _ _ _ (P (k + 1)).1.table _).2]
      rw [hP1]
    · rw [hQ3, ihPos, hfck, Tpos, List.range_succ, List.map_append]; rfl
    · intro i hi
      rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hi | rfl
      · exact ihPath i hi
      · exact Tpath
    · rw [hQ1, Clev, ihLev]
      rcases Nat.eq_zero_or_pos k with rfl | hpos
      · rfl
      · simp only [show ¬k = 0 by omega, ↓reduceIte]
        rw [List.range_succ, List.tail_append_of_ne_nil (by simp; omega), List.map_append]; rfl
    · rw [hQ1, Csam, ihSam, List.range_succ]; simp [hsm]
    · rw [hQ1, Ccon, ihCon, List.range_succ, List.map_append]; rfl

end Constructions.FlockTyped

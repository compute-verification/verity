module

public import Proofs.Constructions.FlockTyped.OpeningLevels

/-! The opening's law, at a field of characteristic 2 (`opening_holds`, the library's `OpeningHolds`): on a true batched
claim, coins of the schedule's lengths and a tape that holds the salts, the check of the honest opening at its
commitment holds its last equation and verifies every path. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F] (ω : ℕ → F)
  {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ) (pack : Word → F) (unpack : F → Word)

omit [Field F] [CharP F 2] [Extension F] in
theorem foldl_snd_length {α β γ : Type} (s : β × List γ → α → β × List γ) (hs : ∀ x a, (s x a).2.length = x.2.length + 1) :
    ∀ (L : List α) x, (L.foldl s x).2.length = x.2.length + L.length
  | [], _ => rfl
  | a :: L, x => by rw [List.foldl_cons, foldl_snd_length s hs L, hs, List.length_cons]; omega

omit [CharP F 2] in
theorem foldLevel_samples (sch : List Level) (l : ℕ) (tape : List Bool) (cm : Committed Digest) (f : Front F) (c : FoldCoins F) :
    (foldLevel ω node leaf low saltBits unpack sch l tape cm f c).2.1.samples.length = c.samples.length := by
  simp only [foldLevel]
  rw [foldl_snd_length _ (fun x a => by simp)]
  simp

omit [CharP F 2] in
theorem foldLevel_rounds (sch : List Level) (l : ℕ) (tape : List Bool) (cm : Committed Digest) (f : Front F)
    (c : FoldCoins F) :
    (foldLevel ω node leaf low saltBits unpack sch l tape cm f c).2.1.rounds.length = c.rounds.length :=
  Front.length_rounds true f c.rounds

/-- The last word's sum: a word of K against a split weight is its numbers against the weight's first words. -/
theorem split_inner_eq (W : ℕ → Wide F) (v : ℕ → Wide F) (N : ℕ) :
    (⟨2 ^ (N + 1), Wide.ofE ∘ splitOf W, splitW v⟩ : Front F).inner = ∑ y ∈ range (2 ^ N), W y * v y := by
  rw [inner_eq]
  simp only [pow_succ', sum_pairs]
  refine sum_congr rfl fun y _ => ?_
  have h0 : 2 * y % 2 = 0 := by omega
  have h1 : (2 * y + 1) % 2 = 1 := by omega
  simp only [Function.comp, splitOf, splitW, h0, h1, ↓reduceIte, one_ne_zero, show 2 * y / 2 = y by omega,
    show (2 * y + 1) / 2 = y by omega]
  conv_rhs => rw [wide_eta (W y)]
  ring

omit [CharP F 2] in
theorem residual_congr (n ext : ℕ) (b : ℕ → F) (initial : List (Wide F)) {L₁ L₂ : List (List (Wide F))}
    {S₁ S₂ : List (Sample F)} {C₁ C₂ : List (Consistency F)} (y : ℕ) (hL : L₁ = L₂) (hS : S₁ = S₂) (hC : C₁ = C₂) :
    residual ω n ext b initial L₁ S₁ C₁ y = residual ω n ext b initial L₂ S₂ C₂ y := by
  subst hL hS hC; rfl

/-- **The last equation holds** of the honest last word, at a weight that is the front's with a split weight batched
    in, against the claim the front and that weight's sum make. -/
theorem last_holds (ext : ℕ) (weight : ℕ → Wide F) (fl : Front F) (V : ℕ → Wide F) (β : F)
    (hsize : fl.size = 2 ^ ext) (hw : ∀ y < 2 ^ ext, weight y = fl.weight y + splitW V (2 * y) * β) :
    Hold (lastEquation ext weight ((List.range (2 * fl.size)).map (splitOf fl.word))
      (fl.inner + (⟨2 ^ (ext + 1), Wide.ofE ∘ splitOf fl.word, splitW V⟩ : Front F).inner * β)) := by
  suffices h : (List.range (2 ^ ext)).foldl (fun acc y =>
      acc + (⟨((List.range (2 * fl.size)).map (splitOf fl.word)).getD (2 * y) (Sent.zero F),
        ((List.range (2 * fl.size)).map (splitOf fl.word)).getD (2 * y + 1) (Sent.zero F)⟩ : Wide F) * weight y) 0 =
      fl.inner + (⟨2 ^ (ext + 1), Wide.ofE ∘ splitOf fl.word, splitW V⟩ : Front F).inner * β by
    intro e he
    simp only [lastEquation, List.mem_cons, List.mem_nil_iff, or_false] at he
    rcases he with rfl | rfl
    · exact congrArg Wide.c0 h
    · exact congrArg Wide.c1 h
  rw [foldl_range, split_inner_eq, inner_eq, hsize, smul_ofE, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine sum_congr rfl fun y hy => ?_
  rw [mem_range] at hy
  have h0 : 2 * y < 2 * 2 ^ ext := by omega
  have h1 : 2 * y + 1 < 2 * 2 ^ ext := by omega
  have e0 : 2 * y % 2 = 0 := by omega
  have e1 : (2 * y + 1) % 2 = 1 := by omega
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range h0, List.getElem?_range h1,
    Option.map_some, Option.getD_some, splitOf, e0, e1, ↓reduceIte, one_ne_zero, show 2 * y / 2 = y by omega,
    show (2 * y + 1) / 2 = y by omega, hw y hy, splitW]
  rw [show (⟨(fl.word y).c0, (fl.word y).c1⟩ : Wide F) = fl.word y from rfl, smul_ofE]
  ring

/-- **The opening's law** (`OpeningHolds`). -/
theorem opening_holds [DecidableEq Digest] : OpeningHolds node leaf saltBits ω low pack unpack := by
  intro S w b c h1 h2 hfit hsalted hpack hb r v
  set R := (schedule S.m).length - 1 with hRdef
  set P := proverAt ω node leaf saltBits low pack unpack S w b c with hPdef
  set res := resAt ω node leaf saltBits low pack unpack S w b c with hresdef
  have hlen : c.folds.length = R := hfit.2.1
  have hzip : (List.range R).zip c.folds = (List.range R).map fun l => (l, fcAt c l) :=
    List.ext_getElem (by simp; omega) fun i h₁ h₂ => by
      simp [fcAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show i < c.folds.length by simp at h₁; omega)]
  have hr : r = ((P R).2.2.2 ++ [(ask ω low ((schedule S.m).getD R noLevel) (P R).2.1 c.query).2],
      ⟨(sample (packed pack w) c.point).2, (front₀ pack S w b c).message, (P R).2.2.1,
        ((P R).1.rounds false c.rounds).2,
        (List.range (2 * ((P R).1.rounds false c.rounds).1.size)).map (splitOf ((P R).1.rounds false c.rounds).1.word)⟩) := by
    simp only [r, opening, openingLevels_eq]
    rw [← hRdef, hzip]
    rfl
  have T₀ := levels_track ω node leaf saltBits low pack unpack S w b c ((List.range R).map fun l => (res l).2.2) h1 h2
    hfit hsalted hpack hb (fun l hl => by rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hl]; rfl) R le_rfl
  obtain ⟨tF, tO, tW, tS, tC, -⟩ := T₀
  have ho : ∀ l < R, r.1.getD l ⟨[], [], []⟩ = (res l).2.2 := fun l hl => by
    rw [hr]
    simp only
    rw [tO, List.getD_eq_getElem?_getD, List.getElem?_append_left (by simpa using hl)]
    simp [hl, res]
  have T := levels_track ω node leaf saltBits low pack unpack S w b c r.1 h1 h2 hfit hsalted hpack hb ho R le_rfl
  obtain ⟨-, -, -, -, -, tCl, tCap, tPos, tPath, tLev, tSam, tCon⟩ := T
  have hv : v = checkRest ω node leaf saltBits low pack S b r.2 c r.1
      (checkAt ω node leaf saltBits low pack unpack S w b c r.1 R) := by
    simp only [v, checkOpening_eq, checkAt, commitment_eq]
    congr 2
    · rw [hr]; rfl
    · rw [hr]
      simp only
      rw [tF, ← hRdef]
      exact List.ext_getElem (by simp; omega) fun i h₁ h₂ => by
        simp [fcAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show i < c.folds.length by simp at h₁; omega)]
  -- the last level
  obtain ⟨hL3, hfl, hsum⟩ := schedule_shape S.m h1 h2
  have hsl : (schedule S.m).length = levelsAt S.m := by simp [schedule]
  have hR : R = levelsAt S.m - 1 := by rw [hRdef, hsl]
  set lvR := (schedule S.m).getD R noLevel with hlvR
  have hlvR' : lvR = levelAt S.m R := schedule_getD S.m R (by omega)
  have hext : lastCols S.m = lvR.cols := by rw [hlvR', lastCols, hR]
  have hlanes : lvR.lanes = 4 := by rw [hlvR']; simp [levelAt]; omega
  have hrl : c.rounds.length = 4 := hfit.2.2.2.1
  set fl := Front.rounds false (P R).1 c.rounds with hfl
  have hfl' : fl.1 = halveAll c.rounds (P R).1 := (rounds_halves c.rounds (P R).1).1
  have hflsize : fl.1.size = 2 ^ lastCols S.m := by
    rw [hfl', halveAll_size, tS, hrl]
    show 2 ^ (lvR.cols + lvR.lanes) / 2 ^ 4 = _
    rw [hlanes, hext, pow_add, Nat.mul_div_cancel _ (by positivity)]
  have hflword : fl.1.word = foldLow lvR.lanes (fun i => c.rounds.getD i.val 0) (Wide.ofE ∘ (P R).1.table) := by
    rw [hfl', halveAll_word, tW, foldList_eq, hrl, hlanes]
  have hr1 : r.1 = (P R).2.2.2 ++ [(ask ω low lvR (P R).2.1 c.query).2] := by rw [hr]
  have hr2 : r.2.last = fl.2 ∧ r.2.word = (List.range (2 * fl.1.size)).map (splitOf fl.1.word) ∧
      r.2.folds = (P R).2.2.1 := by rw [hr]; exact ⟨rfl, rfl, rfl⟩
  have hoR : r.1.getD R ⟨[], [], []⟩ = (ask ω low lvR (P R).2.1 c.query).2 := by
    rw [hr1, tO]
    simp [List.getD_eq_getElem?_getD]
  have hask := ask_correct ω node leaf saltBits low pack unpack lvR (P R).1.table (saltsAt saltBits (schedule S.m) w.tape R)
    c.rounds c.query (Level.cap_le _) (saltsAt_length _ _ _ _)
    (saltsAt_bits saltBits (schedule S.m) w.tape R (by omega) hsalted) (by rw [hrl, hlanes]) hpack
  have hpathR : paths node leaf saltBits lvR (commitLevel ω node leaf unpack lvR (P R).1.table
      (saltsAt saltBits (schedule S.m) w.tape R)).2 (positions low lvR c.query.queries)
      (ask ω low lvR (P R).2.1 c.query).2 = true := by rw [tC]; exact hask.1
  have henf : (enforced pack c.rounds c.query.alpha (ask ω low lvR (P R).2.1 c.query).2.rows).lift (A := F) =
      (⟨2 ^ (lvR.cols + 1), Wide.ofE ∘ splitOf fl.1.word, consistency ω lvR (positions low lvR c.query.queries)
        c.query.alpha⟩ : Front F).inner := by
    rw [tC, hflword]
    exact hask.2.2.trans (congrArg (fun more => (⟨_, _, more⟩ : Front F).inner) hask.2.1)
  have hdiv : 2 ^ c.rounds.length ∣ (P R).1.size := by
    rw [tS]; show 2 ^ _ ∣ 2 ^ (lvR.cols + lvR.lanes); rw [hrl, hlanes, pow_add]; exact Dvd.intro_left _ rfl
  have hlast : lanes (A := F) (checkAt ω node leaf saltBits low pack unpack S w b c r.1 R).1.claim r.2.last c.rounds =
      (fl.1.inner, fl.1.message) := by rw [tCl, hr2.1]; exact rounds_correct false (P R).1 c.rounds hdiv
  set V : ℕ → Wide F := fun cc => Wide.ofE ((positions low lvR c.query.queries).zipIdx.foldl (fun acc (p, j) =>
    acc + eqList c.query.alpha j * xhat ω (svTable ω (lvR.cols + 1)) lvR.cols p cc) 0) with hV
  have hcons : consistency ω lvR (positions low lvR c.query.queries) c.query.alpha = splitW V := by
    funext i; simp only [consistency, splitW, hV]
  have hOL : (openingLevels ω node leaf low saltBits pack unpack S w b c).1 = (P R).1 := by
    rw [openingLevels_eq]; simp only; rw [← hRdef, hzip]; rfl
  rw [hv, checkRest]
  simp only [← hRdef, ← hlvR, query, hoR, hlast]
  refine ⟨?_, ?_⟩
  · rw [henf, hcons, ← hext, hr2.2.1]
    refine last_holds (lastCols S.m) _ fl.1 V c.query.batch hflsize fun y hy => ?_
    have hRC := residual_correct node leaf saltBits ω low pack unpack S w b c h1 h2 hfit y hy
    beta_reduce at hRC
    rw [hOL, ← hlvR, hcons, ← hext] at hRC
    rw [hRC]
    have hfolds : c.folds = (List.range R).map (fcAt c) :=
      List.ext_getElem (by simp; omega) fun i h₁ _ => by simp [fcAt, List.getD_eq_getElem?_getD, h₁]
    refine residual_congr ω _ _ _ _ y ?_ ?_ ?_
    · rw [tLev, hfolds, ← List.map_tail, List.map_map]; rfl
    · rw [tSam, hzip, List.flatMap_map]
    · rw [tCon, hzip, List.map_map]; rfl
  · have hsch : schedule S.m = (List.range (R + 1)).map fun l => (schedule S.m).getD l noLevel :=
      List.ext_getElem (by simp; omega) fun i h₁ _ => by simp [List.getD_eq_getElem?_getD, h₁]
    have hpos : (List.range R).map (fun l => positions low ((schedule S.m).getD l noLevel) (fcAt c l).query.queries) ++
        [positions low lvR c.query.queries] = (List.range (R + 1)).map fun l =>
          if l < R then positions low ((schedule S.m).getD l noLevel) (fcAt c l).query.queries
          else positions low lvR c.query.queries := by
      rw [List.range_succ, List.map_append]
      congr 1
      · exact List.map_congr_left fun l hl => by simp only [List.mem_range.mp hl, ↓reduceIte]
      · simp
    have hsamples : ∀ l < R, ((res l).2.1.samples.length == 2) = true := fun l hl => by
      rw [show (res l).2.1.samples.length = (fcAt c l).samples.length from
        foldLevel_samples ω node leaf saltBits low unpack (schedule S.m) l w.tape (P l).2.1 (P l).1 (fcAt c l)]
      obtain ⟨-, h, -⟩ := hfit.2.2.1 l (by omega)
      simp only [fcAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show l < c.folds.length by omega),
        Option.getD_some]
      simpa using h
    have hsends : ∀ l (hl : l < r.2.folds.length), Fold.Sends (schedule S.m) r.2.folds[l] l = true := fun l hl => by
      have hl' : l < R := by rw [hr2.2.2, tF] at hl; simpa using hl
      rw [Fold.Sends, List.getElem_of_eq (hr2.2.2.trans tF)]
      simp only [List.getElem_map, List.getElem_range, beq_iff_eq]
      rw [show (res l).2.1.rounds.length = (fcAt c l).rounds.length from
        foldLevel_rounds ω node leaf saltBits low unpack (schedule S.m) l w.tape (P l).2.1 (P l).1 (fcAt c l)]
      obtain ⟨h, -⟩ := hfit.2.2.1 l (by omega)
      simp only [fcAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show l < c.folds.length by omega),
        Option.getD_some]
      simpa using h
    simp only [Bool.and_eq_true, beq_iff_eq]
    refine ⟨⟨⟨⟨⟨⟨⟨⟨?_, hlen⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, zipIdx_all_drop_of _ _ 1 fun l hl _ => hsends l hl⟩, ?_⟩,
      zipIdx_all_take_of _ _ 1 fun l hl _ => hsends l hl⟩
    · rw [hr2.2.2, tF]; simp
    · rw [hr1, tO]; simp
    · rw [hr2.1, Front.length_rounds, hrl]
    · rw [hr2.2.1, List.length_map, List.length_range, hflsize, pow_succ, mul_comm]
    · rw [hr2.2.2, tF, List.all_map, List.all_eq_true]
      intro l hl
      exact hsamples l (List.mem_range.mp hl)
    · rw [tCap, tPos, hpos]
      conv => enter [1, 1]; rw [hsch]
      rw [List.zip_map', List.zip_map', range_zipIdx, List.all_map, List.all_eq_true]
      intro i hi
      rw [List.mem_range] at hi
      dsimp only [Function.comp]
      have hg : ((List.range (R + 1)).map fun l => (schedule S.m).getD l noLevel).getD i noLevel =
          (schedule S.m).getD i noLevel := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hi]; rfl
      rw [hg]
      by_cases hiR : i < R
      · simp only [hiR, ↓reduceIte]
        rw [ho i hiR]
        exact tPath i hiR
      · have : i = R := by omega
        subst this
        simp only [lt_irrefl, ↓reduceIte]
        rw [hoR]
        exact hpathR

end Constructions.FlockTyped

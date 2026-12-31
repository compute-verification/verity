module

public import Proofs.Constructions.FlockTyped.OpeningPieces

/-! The last weight's law, at a field of characteristic 2 (`residual_correct`, the library's `ResidualCorrect`): the
honest weight on the last word, with the last level's queries' weight, is the check's `residual` at the coins. Every
weight the prover joins is carried through the levels after it (`pipe_steps`), and each is one of `residual`'s
pieces (`OpeningPieces.lean`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F]

theorem pipe_zero (L : List (List (Wide F))) : pipe L (fun _ => 0) = fun _ => 0 := by
  simpa using pipe_smul L 0 (fun _ => 0)

theorem pipe_sum {α : Type} (L : List (List (Wide F))) (l : List α) (g : α → ℕ → Wide F) (y : ℕ) :
    pipe L (fun i => (l.map fun a => g a i).sum) y = (l.map fun a => pipe L (g a) y).sum := by
  induction l with
  | nil => simpa using congrFun (pipe_zero L) y
  | cons a l ih => simp only [List.map_cons, List.sum_cons]; rw [pipe_add]; simp only [ih]

/-- **The levels' weights**: after k levels, the weight carried through the rest is the first weight's and each
    joined weight's, each carried through the levels after its own. -/
theorem pipe_steps (Ls : List (List (Wide F))) (R : ℕ) (hL : Ls.length = R + 1) (J : ℕ → ℕ → Wide F)
    (w₀ : ℕ → Wide F) : ∀ k ≤ R,
    pipe (Ls.drop k) ((List.range k).foldl (fun W l i => splitW (foldList (Ls.getD l []) W) i + J l i) w₀) =
      fun y => pipe Ls w₀ y + ∑ l ∈ range k, pipe (Ls.drop (l + 1)) (J l) y
  | 0, _ => by funext y; simp
  | k + 1, hk => by
    have h1 : k < Ls.length := by omega
    have h2 : k + 1 < Ls.length := by omega
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, pipe_add]
    have hd : Ls.drop k = Ls.getD k [] :: Ls[k + 1] :: Ls.drop (k + 2) := by
      rw [List.drop_eq_getElem_cons h1, List.drop_eq_getElem_cons h2]
      simp [List.getD_eq_getElem?_getD, h1]
    have hd' : Ls.drop (k + 1) = Ls[k + 1] :: Ls.drop (k + 2) := List.drop_eq_getElem_cons h2
    have ih := pipe_steps Ls R hL J w₀ k (by omega)
    rw [hd, pipe] at ih
    rw [hd', ih]
    funext y
    rw [sum_range_succ, hd']
    ring

theorem sum_flatMap' {α β : Type} [AddCommMonoid β] (L : List α) (g : α → List β) :
    (L.flatMap g).sum = (L.map fun a => (g a).sum).sum := by
  induction L with
  | nil => rfl
  | cons a L ih => simp [List.flatMap_cons, List.sum_append, ih]

theorem foldl_range_congr {β : Type} (f g : β → ℕ → β) (b : β) (k : ℕ) (h : ∀ l < k, ∀ x, f x l = g x l) :
    (List.range k).foldl f b = (List.range k).foldl g b := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_append, ih fun l hl => h l (by omega)]
    simp [h k (by omega)]

theorem schedule_shape (m : ℕ) (h1 : 22 ≤ m) (h2 : m ≤ 35) :
    3 ≤ levelsAt m ∧ 1 ≤ firstLanes m ∧ firstLanes m + 3 * (levelsAt m - 1) ≤ m - 7 := by
  have : ∀ m < 36, 22 ≤ m → 3 ≤ levelsAt m ∧ 1 ≤ firstLanes m ∧ firstLanes m + 3 * (levelsAt m - 1) ≤ m - 7 := by
    decide
  exact this m (by omega) h1

theorem schedule_getD (m l : ℕ) (hl : l < levelsAt m) : (schedule m).getD l noLevel = levelAt m l := by
  simp [schedule, List.getD_eq_getElem?_getD, hl]

variable {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (ω : ℕ → F) (low : F → ℕ)
  (pack : Word → F) (unpack : F → Word)

omit [Inhabited Digest] in
/-- **The last weight at a schedule of the plain one's shape**: the weight the levels below the last leave from the
    basis and level 0's sample, folded at the last level's lane coins, with the last level's queries' weight batched
    in, is the check's `residual` at the coins. -/
theorem residual_at (S : Constraints) (sch : List Level) (b : Batched F F S) (c : OpeningCoins F) (h1 : 22 ≤ S.m)
    (h2 : S.m ≤ 35) (hsl : sch.length = levelsAt S.m)
    (hshape : ∀ l < levelsAt S.m, (sch.getD l noLevel).cols = (levelAt S.m l).cols ∧
      (sch.getD l noLevel).lanes = (levelAt S.m l).lanes)
    (hfit : c.FitAt sch S) :
    let R := sch.length - 1
    let lvAt := fun l => sch.getD l noLevel
    let basis : ℕ → F := fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0
    let W := ((List.range R).zip c.folds).foldl (fun W p => stepW ω low sch p.1 p.2 W)
      (fun y => Wide.ofE (basis y) + Wide.ofE (eqList c.point y) * c.batch)
    let each := (List.range R).zip c.folds
    let samples := (⟨c.point, c.batch, none⟩ : Sample F) ::
      each.flatMap fun (l, fc) => fc.samples.map fun (z, β) => (⟨z, β, some l⟩ : Sample F)
    let cons := (each.map fun (l, fc) =>
        (⟨(lvAt l).cols, positions low (lvAt l) fc.query.queries, fc.query.alpha, fc.query.batch, l⟩ : Consistency F)) ++
      [⟨(lvAt R).cols, positions low (lvAt R) c.query.queries, c.query.alpha, c.query.batch, R⟩]
    ∀ y < 2 ^ lastCols S.m,
      roundsW false c.rounds W y +
          consistency ω (lvAt R) (positions low (lvAt R) c.query.queries) c.query.alpha (2 * y) * c.query.batch =
        residual ω (S.m - 7) (lastCols S.m) basis (c.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).rounds
          (c.folds.tail.map (·.rounds) ++ [c.rounds]) samples cons y := by
  intro R lvAt basis W each samples cons y hy
  obtain ⟨hpt, hlen, hper, hrl, -⟩ := hfit
  obtain ⟨hL3, hfl, hsum⟩ := schedule_shape S.m h1 h2
  have hR : R = levelsAt S.m - 1 := by simp only [R, hsl]
  have hlen' : c.folds.length = R := hlen
  have hcols : ∀ l, (levelAt S.m l).cols = S.m - 7 - firstLanes S.m - 3 * l := fun _ => rfl
  have hext : lastCols S.m = S.m - 7 - firstLanes S.m - 3 * R := by rw [lastCols, hcols]; simp only [R, hsl]
  set d : FoldCoins F := ⟨[], [], ⟨[], [], 0⟩⟩ with hd
  set fc : ℕ → FoldCoins F := fun l => c.folds.getD l d with hfc
  have hfolds : c.folds = (List.range R).map fc :=
    List.ext_getElem (by simp; omega) fun i h₁ _ => by simp [fc, List.getD_eq_getElem?_getD, h₁]
  have hper' : ∀ l < R, (fc l).rounds.length = (levelAt S.m l).lanes ∧
      ∀ zb ∈ (fc l).samples, zb.1.length = (levelAt S.m (l + 1)).cols + 4 := fun l hl => by
    obtain ⟨hr, -, hz, -⟩ := hper l (by omega)
    have hg : c.folds.get ⟨l, by omega⟩ = fc l := by
      simp [fc, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show l < c.folds.length by omega)]
    rw [hg, (hshape l (by omega)).2] at hr
    rw [hg, (hshape (l + 1) (by omega)).1] at hz
    exact ⟨hr, hz⟩
  have heach : each = (List.range R).map fun l => (l, fc l) := by
    simp only [each]
    rw [hfolds]
    exact List.ext_getElem (by simp) fun i _ _ => by simp
  set levels := c.folds.tail.map (·.rounds) ++ [c.rounds] with hlevels
  set initial := (c.folds.headD d).rounds with hinitial
  have hLs : (List.range R).map (fun l => (fc l).rounds) ++ [c.rounds] = initial :: levels := by
    rw [hlevels, hinitial, hfolds]
    obtain ⟨R', hR'⟩ : ∃ R', R = R' + 1 := ⟨R - 1, by omega⟩
    rw [hR', List.range_succ_eq_map]
    simp
  have hlevlen : levels.length = R := by simp [levels]; omega
  have hlv4 : ∀ l ∈ levels, l.length = 4 := by
    intro l hl
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hl
    by_cases hjR : j + 1 < R
    · have : levels[j] = (fc (j + 1)).rounds := by
        simp only [levels, hfolds]
        rw [List.getElem_append_left (by simp; omega)]
        simp
      rw [this, (hper' (j + 1) hjR).1]
      rfl
    · have : levels[j] = c.rounds := by
        simp only [levels]
        rw [List.getElem_append_right (by simp; omega)]
        simp
      rw [this, hrl]
  -- the honest weight, carried through the levels
  set Ls := initial :: levels with hLsdef
  have hLsl : Ls.length = R + 1 := by simp [Ls, hlevlen]
  have hget : ∀ l < R, Ls.getD l [] = (fc l).rounds := fun l hl => by
    rw [← hLs, List.getD_eq_getElem?_getD, List.getElem?_append_left (by simpa using hl)]
    simp [hl]
  set J : ℕ → ℕ → Wide F := fun l i => ((fc l).samples.map fun zb => Wide.ofE (eqList zb.1 i) * zb.2).sum +
    consistency ω (lvAt l) (positions low (lvAt l) (fc l).query.queries) (fc l).query.alpha i * (fc l).query.batch
    with hJ
  set w₀ : ℕ → Wide F := fun y => Wide.ofE (basis y) + Wide.ofE (eqList c.point y) * c.batch with hw₀
  have hsteps : W = (List.range R).foldl (fun W l i => splitW (foldList (Ls.getD l []) W) i + J l i) w₀ := by
    rw [show W = each.foldl (fun W p => stepW ω low sch p.1 p.2 W) w₀ from rfl, heach, List.foldl_map]
    refine foldl_range_congr _ _ _ _ fun l hl W => ?_
    funext i
    have hne : (fc l).rounds ≠ [] := fun h => by
      have := (hper' l hl).1
      rw [h] at this
      simp only [levelAt, List.length_nil] at this
      split_ifs at this; omega
    simp only [stepW, J, hget l hl, roundsW_true _ hne, add_assoc]
    rfl
  have hdropR : Ls.drop R = [c.rounds] := by
    rw [← hLs]
    simp
  have hleft : roundsW false c.rounds W y = pipe Ls w₀ y + ∑ l ∈ range R, pipe (levels.drop l) (J l) y := by
    have h := congrFun (pipe_steps Ls R hLsl J w₀ R le_rfl) y
    rw [hdropR, ← hsteps] at h
    rw [roundsW_false]
    exact h
  -- the check's weight, piece by piece
  have hsamp : (samples.map (resOod (lastCols S.m) initial levels y)).sum =
      resOod (lastCols S.m) initial levels y ⟨c.point, c.batch, none⟩ + ∑ l ∈ range R,
        ((fc l).samples.map fun zb => resOod (lastCols S.m) initial levels y ⟨zb.1, zb.2, some l⟩).sum := by
    simp only [samples, heach, List.map_cons, List.sum_cons, List.flatMap_map, List.map_flatMap, sum_flatMap',
      List.map_map, Function.comp_def]
    rw [range_sum]
  have hcons : (cons.map (resQuery ω (S.m - 7) (lastCols S.m) levels y)).sum =
      ∑ l ∈ range R, resQuery ω (S.m - 7) (lastCols S.m) levels y
        ⟨(lvAt l).cols, positions low (lvAt l) (fc l).query.queries, (fc l).query.alpha, (fc l).query.batch, l⟩ +
      resQuery ω (S.m - 7) (lastCols S.m) levels y
        ⟨(lvAt R).cols, positions low (lvAt R) c.query.queries, c.query.alpha, c.query.batch, R⟩ := by
    simp only [cons, heach, List.map_append, List.map_map, List.sum_append, Function.comp_def, List.map_cons,
      List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    rw [range_sum]
  rw [residual_eq, hsamp, hcons, hleft]
  have hinit : initial.length = firstLanes S.m := by
    have h0 : c.folds.headD d = fc 0 := by
      rw [hfolds]; obtain ⟨R', hR'⟩ : ∃ R', R = R' + 1 := ⟨R - 1, by omega⟩
      rw [hR', List.range_succ_eq_map]; rfl
    rw [hinitial, h0, (hper' 0 (by omega)).1]
    rfl
  have hlcols : ∀ l < R + 1, (lvAt l).cols = S.m - 7 - firstLanes S.m - 3 * l := fun l hl => by
    rw [(hshape l (by omega)).1, hcols]
  have hB := piece_basis (lastCols S.m) initial levels hlv4 (S.m - 7) basis (by omega) y hy
  have hO := piece_ood_none (lastCols S.m) initial levels hlv4 c.point c.batch (by omega) y
  have hQ := piece_last ω (lastCols S.m) levels (S.m - 7) (lvAt R) (positions low (lvAt R) c.query.queries)
    c.query.alpha c.query.batch (by rw [hlcols R (by omega)]; omega) (by rw [hlcols R (by omega)]; omega) y
  rw [hlevlen] at hQ
  have hJ' : ∀ l ∈ range R, pipe (levels.drop l) (J l) y =
      ((fc l).samples.map fun zb => resOod (lastCols S.m) initial levels y ⟨zb.1, zb.2, some l⟩).sum +
        resQuery ω (S.m - 7) (lastCols S.m) levels y
          ⟨(lvAt l).cols, positions low (lvAt l) (fc l).query.queries, (fc l).query.alpha, (fc l).query.batch, l⟩ := by
    intro l hl
    rw [mem_range] at hl
    simp only [J]
    rw [pipe_add]
    simp only
    rw [pipe_sum, piece_query ω (lastCols S.m) levels hlv4 (S.m - 7) (lvAt l) _ _ _ l (by omega)
      (by rw [hlcols l (by omega)]; omega) (by rw [hlcols l (by omega)]; omega)]
    congr 1
    congr 1
    refine List.map_congr_left fun zb hzb => (piece_ood_some (lastCols S.m) initial levels hlv4 zb.1 zb.2 l
      (by omega) ?_ y).symm
    rw [(hper' l hl).2 zb hzb, hcols]
    omega
  have hw : pipe Ls w₀ y = pipe Ls (fun i => Wide.ofE (basis i)) y +
      pipe Ls (fun i => Wide.ofE (eqList c.point i) * c.batch) y := congrFun (pipe_add Ls _ _) y
  rw [sum_congr rfl hJ', sum_add_distrib, hw, ← hB, ← hO, ← hQ]
  ring

/-- **The last weight's law** (`ResidualCorrect`). -/
theorem residual_correct : ResidualCorrect node leaf saltBits ω low pack unpack := by
  intro S w b c h1 h2 hfit sch R lvAt f basis each samples cons y hy
  have hsl : sch.length = levelsAt S.m := by simp [sch, schedule]
  have h := residual_at ω low S sch b c h1 h2 hsl (fun l hl => by rw [schedule_getD S.m l hl]; exact ⟨rfl, rfl⟩) hfit y hy
  simp only [f, rounds_weight, openingLevels_weight]
  exact h

end Constructions.FlockTyped

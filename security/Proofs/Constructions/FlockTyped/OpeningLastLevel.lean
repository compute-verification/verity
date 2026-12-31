module

public import Proofs.Constructions.FlockTyped.OpeningSound
public import Proofs.Constructions.FlockTyped.OpeningResidual
public import Proofs.Constructions.FlockTyped.OpeningLaw

/-! The last equation's count (`LastLevel`) is zero at a field of characteristic 2, on coins of the schedule's lengths
(`lastLevel_zero`): the check's `residual` is the weight `LastDoomed` reads (`residual_at`), whatever the prover sends,
so the last equation puts the last word on the claim. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable {F : Type} [Field F] [CharP F 2] [Extension F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)
  (ω : ℕ → F) {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : ℕ) (low : F → ℕ)

/-! ## The weight track is the honest one -/

omit [CharP F 2] [Extension F] in
theorem sampled_weight (samples : List (List F × F)) (f : Front F) :
    (f.sampled samples).weight = fun i => f.weight i + (samples.map fun zb => Wide.ofE (eqList zb.1 i) * zb.2).sum := by
  induction samples generalizing f with
  | nil => funext i; simp [Front.sampled]
  | cons zb zs ih =>
    obtain ⟨z, β⟩ := zb
    show ((f.join (fun y => Wide.ofE (eqList z y)) β).sampled zs).weight = _
    rw [ih]
    funext i
    simp only [Front.join, List.map_cons, List.sum_cons]
    exact congrArg₂ Wide.mk (add_assoc _ _ _) (add_assoc _ _ _)

omit [CharP F 2] in
theorem close_weight (sch : List Level) (l : ℕ) (f : Front F) (fc : FoldCoins F) :
    (f.close ω low (sch.getD l noLevel) fc).weight = stepW ω low sch l fc f.weight := by
  funext i
  simp only [Front.close, Front.join, sampled_weight, rounds_weight]
  rfl

omit [CharP F 2] in
/-- The weight before level k is the honest weight's fold of the levels below it (`stepW`). -/
theorem weightAt_weight (sch : List Level) (S : Constraints) (b : Batched F F S) (c : OpeningCoins F) : ∀ k,
    (weightAt ω low S b c k (fun l => sch.getD l noLevel)).weight = ((List.range k).map fun l => (l, foldCoinsAt c l)).foldl
      (fun W p => stepW ω low sch p.1 p.2 W)
      (fun y => Wide.ofE (if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0) + Wide.ofE (eqList c.point y) * c.batch)
  | 0 => by simp only [weightAt, firstFront_eq, sample_eq]; rfl
  | k + 1 => by
    rw [List.range_succ, List.map_append, List.foldl_append, ← weightAt_weight sch S b c k]
    exact close_weight ω low sch k _ _

/-! ## The check's lists, whatever the prover sends -/

omit [CharP F 2] in
/-- A level's lists: its lane coins (above level 0), its samples' points, its queries. -/
theorem level_lists {Digest : Type} (l : ℕ) (lv : Level) (f : Fold Digest F) (fc : FoldCoins F) (q : Queried Digest)
    (s : Carried F F) :
    let t := (level packing.pack low l lv f fc q s).1
    t.levels = (if l = 0 then s.levels else s.levels ++ [fc.rounds]) ∧
      t.samples = s.samples ++ (f.samples.zip fc.samples).map (fun p => (⟨p.2.1, p.2.2, some l⟩ : Sample F)) ∧
      t.cons = s.cons ++ [⟨lv.cols, positions low lv fc.query.queries, fc.query.alpha, fc.query.batch, l⟩] := by
  have h : ∀ (L : List ((F × Said F) × (List F × F))) (s : Carried F F),
      let t := L.foldl (fun s ((y, m), (z, β)) =>
        { s with claim := join s.claim ⟨y, Sent.zero F⟩ m β, samples := s.samples ++ [⟨z, β, some l⟩] }) s
      t.levels = s.levels ∧ t.cons = s.cons ∧
        t.samples = s.samples ++ L.map (fun p => (⟨p.2.1, p.2.2, some l⟩ : Sample F)) := by
    intro L
    induction L with
    | nil => intro s; simp
    | cons p L ih =>
      intro s
      obtain ⟨⟨y, m⟩, ⟨z, β⟩⟩ := p
      let s' : Carried F F :=
        { s with claim := join s.claim ⟨y, Sent.zero F⟩ m β, samples := s.samples ++ [⟨z, β, some l⟩] }
      obtain ⟨h1, h2, h3⟩ := ih s'
      refine ⟨h1, h2, h3.trans ?_⟩
      simp [s']
  obtain ⟨h1, h2, h3⟩ := h (f.samples.zip fc.samples)
    { s with claim := lanes s.claim f.rounds fc.rounds, levels := if l = 0 then s.levels else s.levels ++ [fc.rounds] }
  simp only [level, query]
  exact ⟨h1, h3, by rw [h2]⟩

omit [CharP F 2] [Extension F] in
/-- The levels below the last as the check zips them, at messages and coins of their many. -/
theorem zip_levels {Digest : Type} (R : ℕ) (r : OpeningResponse Digest F) (c : OpeningCoins F)
    (hr : r.folds.length = R) (hc : c.folds.length = R) :
    (List.range R).zip (r.folds.zip c.folds) = (List.range R).map fun l => (l, foldMessagesAt r l, foldCoinsAt c l) :=
  List.ext_getElem (by simp [hr, hc]) fun i h₁ _ => by
    simp only [List.length_zip, List.length_range, hr, hc, min_self] at h₁
    simp [foldMessagesAt, foldCoinsAt, List.getD_eq_getElem?_getD, hr, hc, h₁]

omit [CharP F 2] in
/-- The check's state before level k + 1 is level k's step from the state before level k, at messages and coins of
    the schedule's many levels. -/
theorem beforeLevel_succ {Digest : Type} (sch : List Level) (initial : Wide F × Said F) (r : OpeningResponse Digest F) (c : OpeningCoins F)
    (o : Openings Digest) (hr : r.folds.length = sch.length - 1) (hc : c.folds.length = sch.length - 1) (k : ℕ)
    (hk : k < sch.length - 1) : beforeLevel packing low sch initial r c o (k + 1) =
      (level packing.pack low k (sch.getD k noLevel) (foldMessagesAt r k) (foldCoinsAt c k) (o.getD k ⟨[], [], []⟩)
        (beforeLevel packing low sch initial r c o k)).1 := by
  have hz := zip_levels (sch.length - 1) r c hr hc
  simp only [beforeLevel, hz, ← List.map_take, List.take_range, Nat.min_eq_left (Nat.le_of_lt hk),
    Nat.min_eq_left (Nat.succ_le_of_lt hk), List.range_succ, List.map_append, List.foldl_append]
  rfl

omit [CharP F 2] in
/-- **The check's lists before level k**, on any messages: the lane coins of the levels from 1, every sample's point
    at its level, level 0's first, and each level's queries. -/
theorem carried_lists {Digest : Type} (sch : List Level) (initial : Wide F × Said F) (r : OpeningResponse Digest F)
    (c : OpeningCoins F) (o : Openings Digest) (hr : r.folds.length = sch.length - 1)
    (hc : c.folds.length = sch.length - 1)
    (hs : ∀ l < sch.length - 1, (foldCoinsAt c l).samples.length ≤ (foldMessagesAt r l).samples.length) :
    ∀ k ≤ sch.length - 1,
      let t := beforeLevel packing low sch initial r c o k
      t.levels = (List.range k).tail.map (fun l => (foldCoinsAt c l).rounds) ∧
        t.samples = ⟨c.point, c.batch, none⟩ :: (List.range k).flatMap
          (fun l => (foldCoinsAt c l).samples.map fun zb => (⟨zb.1, zb.2, some l⟩ : Sample F)) ∧
        t.cons = (List.range k).map fun l => (⟨(sch.getD l noLevel).cols, positions low (sch.getD l noLevel)
          (foldCoinsAt c l).query.queries, (foldCoinsAt c l).query.alpha, (foldCoinsAt c l).query.batch, l⟩ :
            Consistency F) := by
  have step := beforeLevel_succ packing low sch initial r c o hr hc
  intro k
  induction k with
  | zero => intro _; simp [beforeLevel]
  | succ k ih =>
    intro hk
    obtain ⟨h1, h2, h3⟩ := ih (by omega)
    obtain ⟨l1, l2, l3⟩ := level_lists packing low k (sch.getD k noLevel) (foldMessagesAt r k) (foldCoinsAt c k)
      (o.getD k ⟨[], [], []⟩) (beforeLevel packing low sch initial r c o k)
    have hk' : k < sch.length - 1 := by omega
    rw [step k hk']
    refine ⟨?_, ?_, ?_⟩
    · rw [l1, h1]
      rcases k with _ | k
      · simp
      · simp only [Nat.add_one_ne_zero, ↓reduceIte]
        rw [List.range_succ (n := k + 1)]
        rw [List.tail_append_of_ne_nil (by simp)]
        simp
    · have hm : (List.zip (foldMessagesAt r k).samples (foldCoinsAt c k).samples).map
          (fun p => (⟨p.2.1, p.2.2, some k⟩ : Sample F)) =
          (foldCoinsAt c k).samples.map fun zb => (⟨zb.1, zb.2, some k⟩ : Sample F) := by
        rw [show (fun p : (F × Said F) × (List F × F) => (⟨p.2.1, p.2.2, some k⟩ : Sample F)) =
            (fun zb : List F × F => (⟨zb.1, zb.2, some k⟩ : Sample F)) ∘ Prod.snd from rfl, ← List.map_map,
          List.map_snd_zip (hs k hk')]
      rw [l2, h2, hm, List.range_succ, List.flatMap_append]
      simp
    · rw [l3, h3, List.range_succ, List.map_append]
      rfl

/-! ## The last equation on a doomed word -/

omit [CharP F 2] in
theorem chStep_fst {Digest : Type} (sch : List Level) (o : Openings Digest) :
    ∀ (xs : List (ℕ × Fold Digest F × FoldCoins F)) (st : Carried F F × List (List Digest) × List (List ℕ)),
      (xs.foldl (chStep low packing.pack sch o) st).1 = xs.foldl (fun s (l, f, fc) =>
        (level packing.pack low l (sch.getD l noLevel) f fc (o.getD l ⟨[], [], []⟩) s).1) st.1
  | [], _ => rfl
  | ⟨_, _, _⟩ :: xs, _ => chStep_fst sch o xs _

omit [Field F] [CharP F 2] [Extension F] in
/-- A coin of repetition w in the session's coins is repetition w's of any coins that agree with them up to w. -/
theorem rep_of_agree {S : Constraints} (w : Fin 2) (c₀ c : SessionCoins F S) (rc : RepetitionCoins F S)
    (ag : Agree w (c₀.put w rc) c) : c.rep w = rc := by
  obtain ⟨-, h1, h2⟩ := ag
  fin_cases w
  · simpa [SessionCoins.rep, SessionCoins.put] using h1
  · simpa [SessionCoins.rep, SessionCoins.put] using h2 rfl


omit [CharP F 2] in
/-- **The last equation's claim**: where its equations hold, the claim is the word's sum against any weight that
    agrees with the equation's on the word. -/
theorem hold_last (ext : ℕ) (weight weight' : ℕ → Wide F) (word : List F) (claim : Wide F)
    (hw : ∀ y < 2 ^ ext, weight y = weight' y) (h : Hold (lastEquation ext weight word claim)) :
    claim = (⟨2 ^ ext, unsplit fun i => word.getD i 0, weight'⟩ : Front F).inner := by
  have he : lastEquation ext weight word claim = lastEquation ext weight' word claim := by
    unfold lastEquation
    rw [List.foldl_ext _ _ _ fun acc y hy => by rw [hw y (List.mem_range.mp hy)]]
  rw [he] at h
  have e0 := h _ List.mem_cons_self
  have e1 := h _ (List.mem_cons_of_mem _ List.mem_cons_self)
  obtain ⟨a, b⟩ := claim
  exact (congrArg₂ Wide.mk e0 e1).symm

/-- The final query claim from any initial claim and schedule. -/
def finalClaim (sch : List Level) (initial : Wide F × Said F) (r : OpeningResponse Digest F)
    (c : OpeningCoins F) (o : Openings Digest) : Wide F :=
  let R := sch.length - 1
  let st := beforeLevel packing low sch initial r c o R
  (query packing.pack low R (sch.getD R noLevel) c.rounds (o.getD R ⟨[], [], []⟩) c.query none
    { st with claim := lanes st.claim r.last c.rounds, levels := st.levels ++ [c.rounds] }).1.claim.1

/-- The final equation forces the claimed sum for any initial claim.
Only the schedule dimensions and the verifier's checks on sample
lengths matter. The query counts may differ between schedules. -/
theorem checkFrom_last (S : Constraints) (sch : List Level) (cap : List Digest) (b : Batched F F S)
    (initial : Wide F × Said F) (r : OpeningResponse Digest F) (c : OpeningCoins F) (o : Openings Digest)
    (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (hsl : sch.length = levelsAt S.m)
    (dims : ∀ l < levelsAt S.m, (sch.getD l noLevel).cols = (levelAt S.m l).cols ∧
      (sch.getD l noLevel).lanes = (levelAt S.m l).lanes)
    (hfit : c.FitAt sch S) :
    let R := sch.length - 1
    let lv := sch.getD R noLevel
    let start : Carried F F := ⟨initial, [], [⟨c.point, c.batch, none⟩], []⟩
    let test := checkFrom ω packing.pack low sch S cap b.sums r.folds r.last r.word c o start
    let W := weightAt ω low S b c R (fun l => sch.getD l noLevel)
    test.2.1 = true → Hold test.1 →
    finalClaim packing low sch initial r c o =
      (⟨2 ^ lv.cols, unsplit fun i => r.word.getD i 0, fun y =>
        (W.rounds false c.rounds).1.weight y + consistency ω lv (positions low lv c.query.queries)
          c.query.alpha (2 * y) * c.query.batch⟩ : Front F).inner := by
  intro R lv start test W bit hold
  have track : W.weight = _ := weightAt_weight ω low sch S b c R
  let xs := (List.range R).zip (r.folds.zip c.folds)
  let st := xs.foldl (chStep low packing.pack sch o) (start, [cap], [])
  simp only [test, checkFrom, Bool.and_eq_true, beq_iff_eq] at bit
  obtain ⟨⟨⟨⟨⟨⟨hrf, hcf⟩, -⟩, -⟩, -⟩, hsam⟩, -⟩ := bit
  have hc1 : st.1 = beforeLevel packing low sch initial r c o R := by
    unfold st xs
    rw [chStep_fst, beforeLevel, List.take_of_length_le (by
      simp only [List.length_zip, List.length_range]; exact Nat.min_le_left _ _)]
  have hR0 : R < levelsAt S.m := by
    have := (schedule_shape S.m h1 h2).1
    unfold R
    omega
  have hext : lastCols S.m = (sch.getD R noLevel).cols := by
    rw [(dims R hR0).1, lastCols]
    simp only [R, hsl]
  have hs : ∀ l < R, (foldCoinsAt c l).samples.length ≤ (foldMessagesAt r l).samples.length := by
    intro l hl
    obtain ⟨-, h, -⟩ := hfit.2.2.1 l (by rw [hfit.2.1]; exact hl)
    have hm := List.all_eq_true.mp hsam (r.folds[l]'(by rw [hrf]; exact hl)) (List.getElem_mem _)
    simp only [beq_iff_eq] at hm
    simp only [foldCoinsAt, foldMessagesAt, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem (show l < c.folds.length by rw [hfit.2.1]; exact hl),
      List.getElem?_eq_getElem (show l < r.folds.length by rw [hrf]; exact hl), Option.getD_some]
    rw [hm]
    simpa using h.le
  obtain ⟨tL, tS, tC⟩ := carried_lists packing low sch initial r c o hrf hfit.2.1 hs R le_rfl
  have hfolds : c.folds = (List.range R).map (foldCoinsAt c) :=
    List.ext_getElem (by rw [List.length_map, List.length_range]; exact hcf) fun i h₁ _ => by
      simp [foldCoinsAt, List.getD_eq_getElem?_getD, h₁]
  have hzip : (List.range R).zip c.folds = (List.range R).map fun l => (l, foldCoinsAt c l) := by
    rw [hfolds]; exact List.ext_getElem (by simp) fun i h₁ h₂ => by simp
  -- The check's weight is the doomed word's.
  have hw : ∀ y < 2 ^ lastCols S.m,
      residual ω (S.m - 7) (lastCols S.m) (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
        (c.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).rounds (st.1.levels ++ [c.rounds]) st.1.samples
        (st.1.cons ++ [⟨(sch.getD R noLevel).cols, positions low (sch.getD R noLevel) c.query.queries, c.query.alpha,
          c.query.batch, R⟩]) y =
      (W.rounds false c.rounds).1.weight y +
        consistency ω (sch.getD R noLevel) (positions low (sch.getD R noLevel) c.query.queries) c.query.alpha (2 * y) *
          c.query.batch := by
    intro y hy
    have h := residual_at ω low S sch b c h1 h2 hsl
      dims hfit y hy
    beta_reduce at h
    rw [rounds_weight, track, ← hzip]
    refine (h.trans ?_).symm
    refine residual_congr ω _ _ _ _ y ?_ ?_ ?_
    · rw [hc1, tL, hfolds, ← List.map_tail, List.map_map]; rfl
    · rw [hc1, tS, show (List.range (sch.length - 1)).zip c.folds = _ from hzip, List.flatMap_map]
    · rw [hc1, tC, show (List.range (sch.length - 1)).zip c.folds = _ from hzip, List.map_map]; rfl
  let qp := query packing.pack low R lv c.rounds (o.getD R ⟨[], [], []⟩) c.query none
    { st.1 with claim := lanes st.1.claim r.last c.rounds, levels := st.1.levels ++ [c.rounds] }
  have key := hold_last _ _ _ r.word qp.1.claim.1 hw hold
  have claim : qp.1.claim.1 = finalClaim packing low sch initial r c o := by
    unfold qp finalClaim
    rw [hc1]
  rw [hext, claim] at key
  exact key

/-- **No last equation holds on a doomed word**, at coins of the schedule's lengths, whatever the prover sends: the
    check's `residual` is the weight `LastDoomed` reads (`residual_at`), and its claim the one `LastDoomed` holds. -/
theorem lastDoomed_not_hold [DecidableEq Digest] (S : Constraints) (cap : List Digest) (b : Batched F F S)
    (r : OpeningResponse Digest F) (c : OpeningCoins F) (o : Openings Digest) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (hfit : c.Fit S) (bit : (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).2 = true)
    (doomed : LastDoomed packing ω low S b r c o) :
    ¬ Hold (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).1 := by
  intro hold
  have shape := bit
  rw [checkOpening_levels, Bool.and_eq_true, Bool.and_eq_true] at shape
  apply doomed
  have key := checkFrom_last packing ω low S (schedule S.m) cap b
    (begin b.total r.value r.first c.point c.batch).claim r c o h1 h2 (by simp [schedule])
    (fun l hl => by rw [schedule_getD S.m l hl]; exact ⟨rfl, rfl⟩) hfit shape.1.1 hold
  have claim : claimLast packing low S b r c o = finalClaim packing low (schedule S.m)
      (begin b.total r.value r.first c.point c.batch).claim r c o := by
    simp only [claimLast, claimLanes, laneMessages, laneCoins, lt_irrefl, ↓reduceIte, query]
    rfl
  exact claim.trans key

/-- **LastLevel at zero**: at a field of characteristic 2, 22 ≤ m ≤ 35 and coins of the schedule's lengths, no
    coins put the last equation on a doomed word, for any prover. -/
theorem lastLevel_zero [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := F) (Digest := Digest) S)
    (before : Fin 2 → ℕ → SessionCoins F S → X) (coins : List (RepetitionCoins F S)) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (fit : ∀ rc ∈ coins, rc.opening.Fit S) :
    LastLevel lagrange skip pinned packing ω node leaf saltBits low S run before coins 0 := by
  intro w c₀ _ w₀ words
  refine (hits.zero _ fun rc hrc ev => ?_).le
  obtain ⟨c, ag, m, -, o, bit, -, doomed, hold⟩ := ev
  have hfit : (c.rep w).opening.Fit S := by rw [rep_of_agree w c₀ c rc ag]; exact fit rc hrc
  exact lastDoomed_not_hold packing ω node leaf saltBits low S _ _ _ _ o h1 h2 hfit bit doomed hold

end Constructions.FlockTyped

module

public import Proofs.Constructions.FlockTyped.OpeningLevelsAgree

/-! **The opening's honest messages are fixed by the coins before them** (`opening_causal`): its point and batching
coin fix level 0's front, the levels below the last agree from it (`levels_agree`), and the last level from the front
they leave. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-! ## The opening -/

section opening
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : E → Nat)
  (saltBits : Nat) (pack : Word → E) (unpack : E → Word)

/-- The opening's messages, in the order it computes them. -/
theorem opening_view (S : Constraints) (w : Witness S) (b : Batched E E S) (c : OpeningCoins E) :
    (opening ω node leaf low saltBits pack unpack S w b c).2 =
      let sch := schedule S.m
      let g := packed pack w
      let ff := firstFront S g b c
      let lv := levelsFrom ω node leaf low saltBits unpack sch w.tape ff.1
        (commitLevel ω node leaf unpack (sch.getD 0 noLevel) g (saltsAt saltBits sch w.tape 0)).1 c.folds
      let r := lv.1.rounds false c.rounds
      ⟨ff.2, ff.1.message, lv.2.2.1, r.2, (List.range (2 * r.1.size)).map (splitOf r.1.word)⟩ := by
  simp only [opening, openingLevels, prepareOpening, lastLevel, memo_fn]

omit [Inv E] in
/-- A round's message reads the coins to it, where more rounds follow. -/
theorem Front.rounds_before (split : Bool) : ∀ (f : Front E) (rs rs' : List (Wide E)) (k : Nat), rs.length = rs'.length →
    k + 1 < rs.length → rs.take (k + 1) = rs'.take (k + 1) → (f.rounds split rs).2[k]? = (f.rounds split rs').2[k]?
  | f, r :: rs, r' :: rs', k, len, lt, same => by
    simp only [List.take_succ_cons, List.cons.injEq] at same
    obtain ⟨rfl, same⟩ := same
    simp only [List.length_cons, Nat.add_right_cancel_iff, Nat.add_lt_add_iff_right] at len lt
    have i : rs.isEmpty = rs'.isEmpty := by cases rs <;> cases rs' <;> simp_all
    rw [Front.rounds_cons, Front.rounds_cons, i]
    cases k with
    | zero => rfl
    | succ k => simpa using Front.rounds_before split _ rs rs' k len lt same
  | _, [], _, _, _, lt, _ => by simp at lt
  | _, _ :: _, [], _, len, _, _ => by simp at len

/-- The i-th level's messages are its own from what the levels before it leave. -/
theorem levelStep_get (sch : List Level) (tape : List Bool) : ∀ (xs : List (Nat × FoldCoins E))
    (s : Front E × Committed Digest × List (Fold Digest E) × Openings Digest) (i : Nat),
    (xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) s).2.2.1[s.2.2.1.length + i]? = xs[i]?.map fun p =>
      let s := (xs.take i).foldl (levelStep ω node leaf low saltBits unpack sch tape) s
      (foldLevel ω node leaf low saltBits unpack sch p.1 tape s.2.1 s.1 p.2).2.1
  | [], _, _ => by simp
  | x :: xs, s, 0 => by
    rw [List.foldl_cons, levelStep, levelStep_folds]
    simp
  | x :: xs, s, i + 1 => by
    have := levelStep_get sch tape xs (levelStep ω node leaf low saltBits unpack sch tape s x) i
    simpa [levelStep, Nat.add_assoc, Nat.add_comm 1] using this

variable (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)

omit [Inv E] in
/-- A level's lane messages after the first k coins, from the lists its lanes are. -/
theorem lanes_get (split : Bool) (f : Front E) {n : Nat} {a a' : Wide E} (r r' : Fin n → Wide E) (x x' : Said E)
    (i : Fin n) (e : a = a') (h : before r i.val = before r' i.val) :
    (f.rounds split (a :: List.ofFn r)).2.getD i.val x = (f.rounds split (a' :: List.ofFn r')).2.getD i.val x' := by
  have lt : i.val < (f.rounds split (a' :: List.ofFn r')).2.length := by rw [Front.length_rounds]; simp
  have := Front.rounds_before split f (a :: List.ofFn r) (a' :: List.ofFn r') i.val (by simp) (by simp)
    (by rw [List.take_succ_cons, List.take_succ_cons, before_take, before_take, e, h])
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, this, List.getElem?_eq_getElem lt]
  rfl

/-- **A level's close follows its coins**, after the same lanes, front and commitment. -/
theorem close_follows {T : Type} (fm : Format T) {q zcols : Nat} (l : Nat) (sch : List Level) (tape : List Bool)
    (cm : Committed Digest) (f : Front E) (rs : List (Wide E)) {t t' : T} (d d' : List E × E) (x x' : E × Said E)
    (z₀ z₁ z₀' z₁' : Fin (zcols + 4) → E) (β₀ β₁ β₀' β₁' : E) (qs qs' : Fin q → E)
    (al al' : Fin (Nat.log2 (q - 1) + 1) → E) (qb qb' : E) (ht : t = t') :
    let r := fun ss q => (foldLevel ω node leaf low saltBits unpack sch l tape cm f ⟨rs, ss, q⟩).2.1
    let a := r [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)] ⟨List.ofFn qs, List.ofFn al, qb⟩
    let a' := r [(List.ofFn z₀', β₀'), (List.ofFn z₁', β₁')] ⟨List.ofFn qs', List.ofFn al', qb'⟩
    (closePhase coin numberBits fm q zcols).Follows
      ((), fun i => [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)].getD i.val d, qs, al, (), qb)
      ((), fun i => [(List.ofFn z₀', β₀'), (List.ofFn z₁', β₁')].getD i.val d', qs', al', (), qb')
      (t, fun i => a.samples.getD i.val x, (), (), a.batch, ()) (t', fun i => a'.samples.getD i.val x', (), (),
      a'.batch, ()) := by
  subst ht
  simp only [closePhase, samplePhase, Phase.Follows, foldLevel_two, true_and, and_true, implies_true, forall_const]
  refine ⟨fun i h => ?_, fun e => ?_⟩
  · match i with
    | 0 =>
      intro e
      obtain rfl : z₀ = z₀' := (getD_ofFn z₀ β₀).symm.trans (.trans e (getD_ofFn z₀' β₀'))
      simp only [Fin.val_zero, List.getD_cons_zero]
    | 1 =>
      intro e
      have h0 : (List.ofFn z₀, β₀) = (List.ofFn z₀', β₀') := (List.cons.inj h).1
      obtain ⟨p0, rfl⟩ := Prod.mk.inj h0
      obtain rfl := List.ofFn_injective p0
      obtain rfl : z₁ = z₁' := (getD_ofFn z₁ β₁).symm.trans (.trans e (getD_ofFn z₁' β₁'))
      simp only [Fin.val_one, List.getD_cons_succ, List.getD_cons_zero]
  · have h0 : (List.ofFn z₀, β₀) = (List.ofFn z₀', β₀') := congrFun e 0
    have h1 : (List.ofFn z₁, β₁) = (List.ofFn z₁', β₁') := congrFun e 1
    obtain ⟨p0, rfl⟩ := Prod.mk.inj h0
    obtain ⟨p1, rfl⟩ := Prod.mk.inj h1
    obtain rfl := List.ofFn_injective p0
    obtain rfl := List.ofFn_injective p1
    rintro rfl rfl
    rfl

/-- **A level's messages follow its coins**, from one front and commitment. -/
theorem foldLevel_follows (m l : Nat) (sch : List Level) (tape : List Bool) (cm : Committed Digest) (f : Front E)
    (c c' : FoldCoins E) (fit : FoldFits m l c) (fit' : FoldFits m l c') :
    (foldPhase coin numberBits digest digestBits m l).Follows c c'
      (foldLevel ω node leaf low saltBits unpack sch l tape cm f c).2.1
      (foldLevel ω node leaf low saltBits unpack sch l tape cm f c').2.1 := by
  obtain ⟨a, r, z₀, z₁, β₀, β₁, qs, al, qb, rfl⟩ := foldFits_ofFn (lanesAt_pos m l) fit
  obtain ⟨a', r', z₀', z₁', β₀', β₁', qs', al', qb', rfl⟩ := foldFits_ofFn (lanesAt_pos m l) fit'
  simp only [foldPhase, lanesPhase, Phase.rounds, Phase.Follows, true_and, implies_true, getD_ofFn,
    List.getD_cons_zero, getD_cons]
  refine ⟨fun e i h => ?_, fun e => ?_⟩
  · simp only [foldLevel_two]
    exact ⟨lanes_get _ _ _ _ _ _ i e h, trivial⟩
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj e
    exact close_follows ω node leaf low saltBits unpack coin numberBits _ l sch tape cm f _ _ _ _ _ z₀ z₁ z₀' z₁' _ _ _
        _ _ _ _ _
      _ _ (by simp only [foldLevel_two])

/-- **The levels' messages follow their coins**, n levels from level k, from one front and commitment. -/
theorem folds_follow (m : Nat) (sch : List Level) (tape : List Bool) (k n : Nat)
    (f : Front E) (cm : Committed Digest) (fs fs' : List (FoldCoins E)) (fits : ∀ i (h : i < fs.length), FoldFits m (k
    + i) fs[i])
    (fits' : ∀ i (h : i < fs'.length), FoldFits m (k + i) fs'[i]) :
    let run := fun fs => (((List.range' k n).zip fs).foldl (levelStep ω node leaf low saltBits unpack sch tape)
      (f, cm, [], [])).2.2.1
    ∀ i, fs.take i = fs'.take i → ∀ x c c' r r', (List.range' k n)[i]? = some x → fs[i]? = some c → fs'[i]? = some c' →
      (run fs)[i]? = some r → (run fs')[i]? = some r' →
      (foldPhase coin numberBits digest digestBits m x).Follows c c' r r' := by
  intro run i same x c c' r r' hx hc hc' hr hr'
  obtain ⟨hi, rfl⟩ : i < n ∧ x = k + i := by
    obtain ⟨h, e⟩ := List.getElem?_eq_some_iff.mp hx
    exact ⟨by simpa using h, by simpa using e.symm⟩
  have get : ∀ {fs : List (FoldCoins E)} {a : FoldCoins E}, fs[i]? = some a →
      ((List.range' k n).zip fs)[i]? = some (k + i, a) := fun h => by simp [List.getElem?_zip_eq_some, hi, h]
  have at_ := fun fs => levelStep_get ω node leaf low saltBits unpack sch tape ((List.range' k n).zip fs) (f, cm, [],
      []) i
  have tk : ∀ (r : List Nat) (fs : List (FoldCoins E)), (r.zip fs).take i = (r.take i).zip (fs.take i) :=
    fun _ _ => List.take_zipWith
  have e := (at_ fs).symm.trans ((congrArg _ (Nat.zero_add i)).trans hr)
  have e' := (at_ fs').symm.trans ((congrArg _ (Nat.zero_add i)).trans hr')
  rw [get hc, Option.map_some, Option.some.injEq] at e
  rw [get hc', Option.map_some, Option.some.injEq, tk, ← same, ← tk] at e'
  obtain ⟨lt, rfl⟩ := List.getElem?_eq_some_iff.mp hc
  obtain ⟨lt', rfl⟩ := List.getElem?_eq_some_iff.mp hc'
  rw [← e, ← e']
  exact foldLevel_follows ω node leaf low saltBits unpack coin numberBits digest digestBits _ _ _ _ _ _ _ _ (fits i lt)
    (fits' i lt')

/-- **The honest opening's messages follow its coins.** -/
theorem opening_follows (S : Constraints) (w : Witness S) (b : Batched E E S) (c c' : OpeningCoins E) (fit : c.Fit S)
    (fit' : c'.Fit S) :
    (openingPhase coin numberBits digest digestBits S.m).Follows c c'
      (opening ω node leaf low saltBits pack unpack S w b c).2 (opening ω node leaf low saltBits pack unpack S w b c').2 := by
  obtain ⟨point, batch, folds, rounds, q⟩ := c
  obtain ⟨point', batch', folds', rounds', q'⟩ := c'
  obtain ⟨fp, ⟨nf, fits⟩, fr, -⟩ := (OpeningCoins.fit_iff S _).mp fit
  obtain ⟨fp', ⟨nf', fits'⟩, fr', -⟩ := (OpeningCoins.fit_iff S _).mp fit'
  dsimp only at fp nf fits fr fp' nf' fits' fr'
  rw [← Nat.sub_add_cancel (lanesAt_pos S.m (levelsAt S.m - 1))] at fr fr'
  obtain ⟨a, r, rfl⟩ := exists_cons_ofFn fr
  obtain ⟨a', r', rfl⟩ := exists_cons_ofFn fr'
  obtain ⟨point, rfl⟩ := exists_ofFn fp
  obtain ⟨point', rfl⟩ := exists_ofFn fp'
  rw [opening_view, opening_view]
  simp only [openingPhase, lastPhase, lanesPhase, Phase.rounds, Phase.Follows, levelsFrom_eq, length_schedule,
      true_and, and_true,
    implies_true, forall_const, getD_ofFn, getD_cons, List.getD_cons_zero]
  refine fun e => ?_
  obtain rfl := e
  refine ⟨rfl, fun e => ?_⟩
  obtain rfl := e
  refine ⟨rfl, ?_, fun e => ?_⟩
  · rw [List.range_eq_range']
    exact folds_follow ω node leaf low saltBits unpack coin numberBits digest digestBits S.m (schedule S.m) w.tape
      0 _ (firstFront S (packed pack w) b ⟨List.ofFn point, batch, [], [], q⟩).1 _ folds folds'
      (fun i h => by simpa using fits i h) (fun i h => by simpa using fits' i h)
  · obtain rfl := e
    refine ⟨fun e i h => lanes_get _ _ _ _ _ _ i e h, fun e => ?_⟩
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj e
    rfl

/-- The levels' folds: one a level, each with as many lane messages as its lane coins, and two samples. -/
theorem levelStep_shape (sch : List Level) (tape : List Bool) : ∀ (xs : List (Nat × FoldCoins E)) f cm
    (acc : List (Fold Digest E)) os, (∀ k (h : k < xs.length), xs[k].2.samples.length = 2) →
    ∃ fs : List (Fold Digest E),
      (xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, acc, os)).2.2.1 = acc ++ fs ∧
      fs.length = xs.length ∧
      ∀ k (h : k < fs.length) (h' : k < xs.length), fs[k].rounds.length = xs[k].2.rounds.length ∧ fs[k].samples.length = 2
  | [], _, _, acc, _, _ => ⟨[], by simp, rfl, fun k h => by simp at h⟩
  | (l, ⟨rs, ss, q⟩) :: xs, f, cm, acc, os, two => by
    have t₀ : ss.length = 2 := by have := two 0 (by simp); rw [List.getElem_cons_zero] at this; exact this
    match ss, t₀ with
    | [(z₀, β₀), (z₁, β₁)], _ =>
    simp only [List.foldl_cons, levelStep]
    obtain ⟨fs, e, len, each⟩ := levelStep_shape sch tape xs _ _ _ _
      (fun k h => by have := two (k + 1) (by simp; omega); rw [List.getElem_cons_succ] at this; exact this)
    refine ⟨(foldLevel ω node leaf low saltBits unpack sch l tape cm f ⟨rs, [(z₀, β₀), (z₁, β₁)], q⟩).2.1 :: fs,
      by rw [e]; simp, by simp [len], fun k h h' => ?_⟩
    cases k with
    | zero => simp [foldLevel_two, Front.length_rounds]
    | succ k => simpa using each k (by simp at h; omega) (by simp at h'; omega)

/-- **The honest opening has the schedule's shape**, at coins of the schedule's lengths. -/
theorem opening_shaped (S : Constraints) (w : Witness S) (b : Batched E E S) (c : OpeningCoins E) (fit : c.Fit S) :
    ((opening ω node leaf low saltBits pack unpack S w b c).2).Shaped S.m := by
  obtain ⟨-, ⟨nf, fits⟩, fr, -⟩ := (OpeningCoins.fit_iff S c).mp fit
  rw [opening_view]
  simp only [levelsFrom_eq, length_schedule]
  obtain ⟨fs, e, len, each⟩ := levelStep_shape ω node leaf low saltBits unpack (schedule S.m) w.tape
    ((List.range (levelsAt S.m - 1)).zip c.folds) (firstFront S (packed pack w) b c).1
    (commitLevel ω node leaf unpack ((schedule S.m).getD 0 noLevel) (packed pack w)
      (saltsAt saltBits (schedule S.m) w.tape 0)).1 [] [] (fun k h => by
        simp only [List.length_zip, List.length_range] at h
        simpa using (fits k (by omega)).2.1)
  rw [List.nil_append] at e
  refine ⟨by rw [e, len]; simp [nf], fun l h => ?_, by simp [Front.length_rounds, fr]⟩
  simp only [e] at h ⊢
  have h' : l < ((List.range (levelsAt S.m - 1)).zip c.folds).length := by rw [← len]; exact h
  obtain ⟨r, two⟩ := each l h h'
  refine ⟨?_, two⟩
  rw [r]
  simp only [List.length_zip, List.length_range] at h'
  simp [List.getElem_zip, (fits l (by omega)).1]

/-- **The opening agrees**, each message the same where the coins before it are. -/
theorem opening_agrees (long : ∀ e, (coin.encode e).length = numberBits)
    (back : ∀ e, coin.decode (coin.encode e) = some e) (S : Constraints) (w : Witness S) (b : Batched E E S)
    (c c' : OpeningCoins E) (fit : c.Fit S) (fit' : c'.Fit S) :
    Agrees (openingTurns S.m numberBits) (openingDraws coin numberBits S.m c) (openingDraws coin numberBits S.m c')
      (openingMessages coin numberBits digest digestBits S.m (opening ω node leaf low saltBits pack unpack S w b c).2)
      (openingMessages coin numberBits digest digestBits S.m (opening ω node leaf low saltBits pack unpack S w b c').2) :=
  Phase.agrees _ (openingPhase_backs coin numberBits digest digestBits long back False nofun S.m)
    ((openingPhase_fits ..).mpr fit) ((openingPhase_fits ..).mpr fit')
    ((openingPhase_shaped ..).mpr (opening_shaped ω node leaf low saltBits pack unpack S w b c fit))
    ((openingPhase_shaped ..).mpr (opening_shaped ω node leaf low saltBits pack unpack S w b c' fit'))
    (opening_follows ω node leaf low saltBits pack unpack coin numberBits digest digestBits S w b c c' fit fit')

end opening

section
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] (packing : Packing E) (ω : Nat → E)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat) (low : E → Nat)
  [Inhabited Digest]

/-- **`OpeningCausal`**, on codecs that write numbers of their width and read them back. -/
theorem opening_causal : OpeningCausal (coin := coin) (numberBits := numberBits) (digest := digest)
    (digestBits := digestBits) (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low)
    (packing := packing) :=
  fun S w b long back => causal_of_agrees fun c c' fit fit' =>
    opening_agrees ω node leaf low saltBits packing.pack packing.bit coin numberBits digest digestBits long back S w b
      c c' fit fit'

end

end Constructions.FlockTyped

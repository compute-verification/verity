import Proofs.Constructions.FlockTyped.FrontOrder
import Proofs.Constructions.FlockTyped.OpeningResidual

/-! **The opening's laws**, `Phase`'s at `openingPhase`: the responses and coins it reads back are those of the
schedule's lengths (`openingPhase_shaped`, `openingPhase_fits`), its messages and draws are as many as its turns say and
read back (`replied_opening`, `reads_opening`), and the draws of two coins mix (`mixes_opening`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-! ## Lists read by index -/

section lists
variable {X : Type}

theorem ofFn_getD_append (l : List X) (k : Nat) (x : X) :
    (List.ofFn fun i : Fin k => l.getD i.val x) ++ l.drop k = l ↔ k ≤ l.length := by
  constructor
  · intro h
    have := congrArg List.length h
    simp at this; omega
  · intro h
    conv_rhs => rw [← List.take_append_drop k l]
    congr 1
    refine List.ext_getElem (by simp [h]) fun i h₁ h₂ => ?_
    have : i < l.length := by simp at h₁; omega
    simp [List.getD_eq_getElem?_getD, this]

theorem ofFn_getD_eq (l : List X) (k : Nat) (x : X) :
    (List.ofFn fun i : Fin k => l.getD i.val x) = l ↔ l.length = k := by
  constructor
  · intro h; simpa using (congrArg List.length h).symm
  · rintro rfl; simp

theorem cons_getD_eq (l : List X) (k : Nat) (x : X) :
    (l.getD 0 x :: List.ofFn fun i : Fin k => l.getD (i.val + 1) x) = l ↔ l.length = k + 1 := by
  cases l with
  | nil => simp
  | cons y l => simpa using ofFn_getD_eq l k x

theorem exists_ofFn {l : List X} {k : Nat} (h : l.length = k) : ∃ v : Fin k → X, l = List.ofFn v := by
  subst h; exact ⟨l.get, (List.ofFn_get l).symm⟩

theorem exists_cons_ofFn {l : List X} {k : Nat} (h : l.length = k + 1) : ∃ x, ∃ v : Fin k → X, l = x :: List.ofFn v := by
  obtain ⟨v, rfl⟩ := exists_ofFn h; exact ⟨_, _, List.ofFn_succ⟩

/-- The coins before round i are a list's first i. -/
theorem before_take {n : Nat} (r : Fin n → X) (i : Nat) : (List.ofFn r).take i = before r i := by
  rw [before, List.map_take, ← List.ofFn_eq_map]

/-- What holds of a range zipped with a list holds at each index. -/
theorem forall_zip_range' (P : Nat → X → Prop) : ∀ (l : List X) (k n : Nat), l.length = n →
    ((∀ y ∈ (List.range' k n).zip l, P y.1 y.2) ↔ ∀ i (h : i < l.length), P (k + i) l[i])
  | [], k, _, e => by simp
  | x :: l, k, _, rfl => by
    simp only [List.length_cons, List.range'_succ, List.zip_cons_cons, List.forall_mem_cons,
      forall_zip_range' P l (k + 1) _ rfl]
    constructor
    · rintro ⟨zero, h⟩ (_ | i) lt
      · exact zero
      · simpa [Nat.add_assoc, Nat.add_comm 1] using h i (by omega)
    · exact fun h => ⟨h 0 (by omega), fun i lt => by
        simpa only [Nat.add_assoc, Nat.add_comm 1, List.getElem_cons_succ] using h (i + 1) (Nat.succ_lt_succ lt)⟩

theorem forall_zip_range (P : Nat → X → Prop) (l : List X) (n : Nat) (e : l.length = n) :
    (∀ y ∈ (List.range n).zip l, P y.1 y.2) ↔ ∀ i (h : i < l.length), P i l[i] := by
  simpa [List.range_eq_range'] using forall_zip_range' P l 0 n e

/-- What holds of a pair's two holds at both indices. -/
theorem forall_two (P : X → Prop) (l : List X) (d : X) (e : l.length = 2) :
    (∀ i : Fin 2, P (l.getD i.val d)) ↔ ∀ x ∈ l, P x := by
  match l, e with
  | [a, b], _ => simp [Fin.forall_fin_two]

end lists

/-! ## The schedule's lengths -/

theorem length_schedule (m : Nat) : (schedule m).length = levelsAt m := by simp [schedule]

theorem levelsAt_ge (m : Nat) : 3 ≤ levelsAt m := by unfold levelsAt; repeat (first | omega | split)

theorem lanesAt_pos (m l : Nat) : 1 ≤ lanesAt m l := by
  simp only [lanesAt, levelAt, firstLanes]
  repeat (first | omega | split)

theorem lanesAt_last (m : Nat) : lanesAt m (levelsAt m - 1) = 4 := by
  have := levelsAt_ge m
  simp only [lanesAt, levelAt]; split <;> omega

section
variable {E Digest : Type}

/-- Level l's coins have the schedule's lengths. -/
def FoldFits (m l : Nat) (fc : FoldCoins E) : Prop :=
  fc.rounds.length = lanesAt m l ∧ fc.samples.length = 2 ∧
    (∀ zb ∈ fc.samples, zb.1.length = (levelAt m (l + 1)).cols + 4) ∧
    fc.query.queries.length = (levelAt m l).queries ∧
    fc.query.alpha.length = Nat.log2 ((levelAt m l).queries - 1) + 1

/-- Level coins of the lengths k, zcols + 4, q and a are lists of those many. -/
theorem foldFits_ofFn {k zcols q a : Nat} (pos : 1 ≤ k) {fc : FoldCoins E} (fit : fc.rounds.length = k ∧
    fc.samples.length = 2 ∧
    (∀ zb ∈ fc.samples, zb.1.length = zcols) ∧ fc.query.queries.length = q ∧ fc.query.alpha.length = a) :
    ∃ (r : Wide E) (rs : Fin (k - 1) → Wide E) (z₀ z₁ : Fin zcols → E) (β₀ β₁ : E) (qs : Fin q → E) (al : Fin a → E)
        (qb : E),
      fc = ⟨r :: List.ofFn rs, [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)], ⟨List.ofFn qs, List.ofFn al, qb⟩⟩ := by
  obtain ⟨rs, ss, ⟨qs, al, qb⟩⟩ := fc
  obtain ⟨fr, fs, fz, fq, fa⟩ := fit
  dsimp only at fr fs fz fq fa
  rw [← Nat.sub_add_cancel pos] at fr
  match ss, fs with
  | [(z₀, β₀), (z₁, β₁)], _ =>
  obtain ⟨r, rs, rfl⟩ := exists_cons_ofFn fr
  obtain ⟨z₀, rfl⟩ := exists_ofFn (fz (z₀, β₀) (by simp))
  obtain ⟨z₁, rfl⟩ := exists_ofFn (fz (z₁, β₁) (by simp))
  obtain ⟨qs, rfl⟩ := exists_ofFn fq
  obtain ⟨al, rfl⟩ := exists_ofFn fa
  exact ⟨r, rs, z₀, z₁, β₀, β₁, qs, al, qb, rfl⟩

/-- The opening's coins have the schedule's lengths, level by level. -/
theorem OpeningCoins.fit_iff (S : Constraints) (c : OpeningCoins E) : c.Fit S ↔
    c.point.length = S.m - 7 ∧ (c.folds.length = levelsAt S.m - 1 ∧
      ∀ l (h : l < c.folds.length), FoldFits S.m l c.folds[l]) ∧ c.rounds.length = lanesAt S.m (levelsAt S.m - 1) ∧
      c.query.queries.length = (levelAt S.m (levelsAt S.m - 1)).queries ∧
      c.query.alpha.length = Nat.log2 ((levelAt S.m (levelsAt S.m - 1)).queries - 1) + 1 := by
  have R3 := levelsAt_ge S.m
  simp only [OpeningCoins.Fit, OpeningCoins.FitAt, length_schedule,
    schedule_getD S.m _ (show levelsAt S.m - 1 < _ by omega), lanesAt_last, FoldFits, List.get_eq_getElem, and_assoc]
  refine and_congr_right fun _ => and_congr_right fun n => and_congr_left fun _ => forall₂_congr fun l h => ?_
  rw [schedule_getD S.m l (by omega), schedule_getD S.m (l + 1) (by omega)]
  rfl

/-- An opening's response has the schedule's shape at m: a fold a level below the last, each with at least its
lanes' messages but one and two samples, and the last level with at least its lanes' but one. -/
def OpeningResponse.Shaped (m : Nat) (o : OpeningResponse Digest E) : Prop :=
  o.folds.length = levelsAt m - 1 ∧
    (∀ l (h : l < o.folds.length), lanesAt m l - 1 ≤ o.folds[l].rounds.length ∧ o.folds[l].samples.length = 2) ∧
    lanesAt m (levelsAt m - 1) - 1 ≤ o.last.length

variable (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
local notation "num" => Format.number coin numberBits
local notation "dig" => Format.fixed digest digestBits

attribute [phase] openingPhase lastPhase foldPhase closePhase samplePhase lanesPhase

theorem foldPhase_shaped (m l : Nat) (f : Fold Digest E) : (foldPhase coin numberBits digest digestBits m l).Shaped f ↔
    lanesAt m l - 1 ≤ f.rounds.length ∧ f.samples.length = 2 := by
  obtain ⟨rounds, cap, samples, batch⟩ := f
  simp only [phase, Fold.mk.injEq, ofFn_getD_append, ofFn_getD_eq, implies_true, true_and, and_true]

/-- **The responses the opening reads back** are those of the schedule's shape. -/
theorem openingPhase_shaped (m : Nat) (o : OpeningResponse Digest E) :
    (openingPhase coin numberBits digest digestBits m).Shaped o ↔ o.Shaped m := by
  obtain ⟨value, first, folds, last, word⟩ := o
  simp only [openingPhase, lastPhase, lanesPhase, Phase.rounds, Phase.Shaped, OpeningResponse.mk.injEq,
      ofFn_getD_append,
    foldPhase_shaped, OpeningResponse.Shaped, List.length_range, implies_true, true_and, and_true, and_assoc]
  rw [← and_assoc, ← and_assoc, and_congr_right (forall_zip_range
    (fun l (f : Fold Digest E) => lanesAt m l - 1 ≤ f.rounds.length ∧ f.samples.length = 2) folds (levelsAt m - 1))]

theorem foldPhase_fits (m l : Nat) (f : FoldCoins E) :
    (foldPhase coin numberBits digest digestBits m l).Fits f ↔ FoldFits m l f := by
  obtain ⟨rounds, samples, queries, alpha, batch⟩ := f
  simp only [phase, FoldCoins.mk.injEq, QueryCoins.mk.injEq, Prod.ext_iff, ofFn_getD_eq, cons_getD_eq,
    FoldFits, Nat.sub_add_cancel (lanesAt_pos m l), implies_true, true_and, and_true]
  have z := forall_two (fun z : List E × E => z.1.length = (levelAt m (l + 1)).cols + 4) samples ([], batch)
  tauto

/-- **The coins the opening reads back** are those of the schedule's lengths. -/
theorem openingPhase_fits (S : Constraints) (c : OpeningCoins E) :
    (openingPhase coin numberBits digest digestBits S.m).Fits c ↔ c.Fit S := by
  obtain ⟨point, batch, folds, rounds, queries, alpha, β⟩ := c
  rw [OpeningCoins.fit_iff]
  simp only [openingPhase, lastPhase, lanesPhase, Phase.rounds, Phase.Fits, OpeningCoins.mk.injEq, QueryCoins.mk.injEq,
      ofFn_getD_eq,
    cons_getD_eq, foldPhase_fits, Nat.sub_add_cancel (lanesAt_pos S.m _), List.length_range, implies_true, true_and,
    and_true]
  rw [and_congr_right (forall_zip_range (fun l f => FoldFits S.m l f) folds _)]
  tauto

/-! ## The laws -/

theorem length_openingMessages (m : Nat) (o : OpeningResponse Digest E) (shape : o.Shaped m) :
    (openingMessages coin numberBits digest digestBits m o).length = sendCount (openingTurns m numberBits) :=
  Phase.length_messages (openingPhase coin numberBits digest digestBits m) o ((openingPhase_shaped ..).mpr shape)

theorem length_openingDraws (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    (openingDraws coin numberBits S.m c).length = drawCount (openingTurns S.m numberBits) :=
  Phase.length_draws (openingPhase coin numberBits .nothing 0 S.m) c ((openingPhase_fits ..).mpr fit)

/-- **The draws of the opening's coins mix.** -/
theorem mixes_opening (S : Constraints) : Mixes (openingDraws coin numberBits S.m) (OpeningCoins.Fit (E := E) S) := by
  have h := (openingPhase coin numberBits .nothing 0 S.m).mixes
  rwa [show Phase.Fits _ = OpeningCoins.Fit (E := E) S from funext fun c => propext (openingPhase_fits ..)] at h

/-! ## The draws, one after another -/

theorem writeVector_eq (f : Format E) : ∀ (n : Nat) (v : Fin n → E),
    (Format.vector f n).write v = (Format.count f n).write (List.ofFn v)
  | 0, _ => rfl
  | n + 1, v => by
    rw [List.ofFn_succ]
    exact congrArg (f.write (v 0) ++ ·) (writeVector_eq f n fun i => v i.succ)

theorem lanesPhase_draws (c : Wide E) {k : Nat} (cs : Fin (k - 1) → Wide E) :
    (lanesPhase coin numberBits k).draws (c, cs) = (c :: List.ofFn cs).map (num).wide.write := by
  simp [lanesPhase, Phase.rounds, Phase.draws, Phase.flatten_ofFn_single, List.map_ofFn, Function.comp_def]

theorem foldPhase_draws (m l : Nat) (f : FoldCoins E) (fit : FoldFits m l f) :
    (foldPhase coin numberBits digest digestBits m l).draws f = foldDraws coin numberBits f := by
  obtain ⟨r, rs, z₀, z₁, β₀, β₁, qs, al, qb, rfl⟩ := foldFits_ofFn (lanesAt_pos m l) fit
  simp only [foldPhase, closePhase, samplePhase, Phase.draws, lanesPhase_draws, getD_ofFn, getD_cons,
      List.getD_cons_zero]
  simp [foldDraws, tailDraws, queryDraws, writeVector_eq, Format.count]

/-- The first n levels' draws are each its own. -/
theorem foldsPhase_draws (m n : Nat) (fs : List (FoldCoins E)) (len : fs.length = n)
    (fits : ∀ l (h : l < fs.length), FoldFits m l fs[l]) :
    (Phase.list (List.range n) (foldPhase coin numberBits digest digestBits m)).draws fs =
      fs.flatMap (foldDraws coin numberBits) := by
  rw [Phase.draws, List.flatMap_congr fun y my => foldPhase_draws coin numberBits digest digestBits m _ _
    ((forall_zip_range (fun l f => FoldFits m l f) fs _ len).mpr fits y my)]
  conv_rhs => rw [← List.map_snd_zip (l₁ := List.range n) (l₂ := fs) (by simp [len])]
  rw [List.flatMap_map]

/-- **The opening's draws**, one after another, of coins of the schedule's lengths. -/
theorem openingDraws_eq (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) : openingDraws coin numberBits S.m c =
    [(Format.count num c.point.length).write c.point, (num).write c.batch] ++
      (c.folds.flatMap (foldDraws coin numberBits) ++
        (c.rounds.map (num).wide.write ++ queryDraws coin numberBits c.query)) := by
  obtain ⟨point, batch, folds, rounds, ⟨qs, al, β⟩⟩ := c
  obtain ⟨fp, ⟨nf, fits⟩, fr, fq, fa⟩ := (OpeningCoins.fit_iff S _).mp fit
  dsimp only at fp nf fits fr fq fa
  rw [← Nat.sub_add_cancel (lanesAt_pos S.m (levelsAt S.m - 1))] at fr
  obtain ⟨r, rs, rfl⟩ := exists_cons_ofFn fr
  obtain ⟨point, rfl⟩ := exists_ofFn fp
  obtain ⟨qs, rfl⟩ := exists_ofFn fq
  obtain ⟨al, rfl⟩ := exists_ofFn fa
  have fo := foldsPhase_draws coin numberBits .nothing 0 S.m _ folds nf fits
  simp only [Phase.draws] at fo
  simp only [openingDraws, openingPhase, lastPhase, Phase.draws, lanesPhase_draws, getD_ofFn, getD_cons,
      List.getD_cons_zero, fo]
  simp [queryDraws, writeVector_eq, Format.count]

section back
variable (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

theorem reads_said (s : Said E) : Reads (Draws.next (num).said) ((num).said.write s) s :=
  reads_pair (reads_wide coin numberBits long back s.1) (reads_wide coin numberBits long back s.2)

/-- **The opening's formats read back what they write.** -/
theorem openingPhase_backs (sends : Prop) (dback : sends → ∀ d, Reads (Draws.next dig) ((dig).write d) d) (m : Nat) :
    (openingPhase coin numberBits digest digestBits m).Backs sends := by
  have n := reads_number coin numberBits long back
  have w := reads_wide coin numberBits long back
  have s := reads_said coin numberBits long back
  have l : sends → ∀ ds, Reads (Draws.next (Format.list dig)) ((Format.list dig).write ds) ds :=
    fun h => reads_list _ (dback h)
  simp +contextual [phase, n, w, s, l, reads_next_vector _ n, reads_pair, reads_list _ n, reads_list _ s,
    length_number coin numberBits long, length_vector coin numberBits long, length_wide coin numberBits long]

theorem replied_opening (longDigest : ∀ d, (digest.encode d).length = digestBits)
    (backDigest : ∀ d, digest.decode (digest.encode d) = some d) (m : Nat) (o : OpeningResponse Digest E)
    (shape : o.Shaped m) :
    Replied (readOpening coin numberBits digest digestBits m) (openingMessages coin numberBits digest digestBits m o) o :=
  Phase.replied _ (openingPhase_backs coin numberBits digest digestBits long back True
    (fun _ => reads_number digest digestBits longDigest backDigest) m) _ ((openingPhase_shaped ..).mpr shape)

theorem reads_opening (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    Reads (readOpeningCoins coin numberBits S.m) (openingDraws coin numberBits S.m c).flatten c :=
  Phase.drawn _ (openingPhase_backs coin numberBits .nothing 0 long back False nofun S.m) _
    ((openingPhase_fits ..).mpr fit)

theorem openingDraws_widths (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    (openingDraws coin numberBits S.m c).map List.length = drawWidths (openingTurns S.m numberBits) :=
  Phase.widths _ (openingPhase_backs coin numberBits .nothing 0 long back False nofun S.m) _
    ((openingPhase_fits ..).mpr fit)

end back

end

end Constructions.FlockTyped

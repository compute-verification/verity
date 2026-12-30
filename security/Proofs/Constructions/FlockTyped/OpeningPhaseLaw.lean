import constructions.FlockTyped.OpeningPhase
import Proofs.Constructions.FlockTyped.OpeningLevelsAgree
import Proofs.Constructions.FlockTyped.SessionBack

/-! **The opening's phase is the opening as written**: its turns are `openingTurns`; its readers are `readOpening` and
`readOpeningCoins`; its messages and draws are `openingMessages` and `openingDraws` on responses and coins of the
schedule's lengths, which are the ones it reads back (`openingPhase_shaped`, `openingPhase_fits`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-! ## Lists read by index -/

section lists
variable {X Y : Type}

theorem ofFn_getD_take (l : List X) (k : Nat) (x : X) (h : k ≤ l.length) :
    (List.ofFn fun i : Fin k => l.getD i.val x) = l.take k := by
  apply List.ext_getElem (by simp [h])
  intro i h₁ h₂
  have : i < l.length := by simp at h₁; omega
  simp [List.getD_eq_getElem?_getD, this]

theorem ofFn_getD_append (l : List X) (k : Nat) (x : X) :
    (List.ofFn fun i : Fin k => l.getD i.val x) ++ l.drop k = l ↔ k ≤ l.length := by
  constructor
  · intro h
    have := congrArg List.length h
    simp at this; omega
  · intro h; rw [ofFn_getD_take l k x h, List.take_append_drop]

theorem ofFn_getD_eq (l : List X) (k : Nat) (x : X) :
    (List.ofFn fun i : Fin k => l.getD i.val x) = l ↔ l.length = k := by
  constructor
  · intro h; simpa using (congrArg List.length h).symm
  · rintro rfl; rw [ofFn_getD_take l _ x (Nat.le_refl _), List.take_length]

theorem cons_getD_eq (l : List X) (k : Nat) (x : X) :
    (l.getD 0 x :: List.ofFn fun i : Fin k => l.getD (i.val + 1) x) = l ↔ l.length = k + 1 := by
  cases l with
  | nil => simp
  | cons y l => simpa using ofFn_getD_eq l k x

theorem ofFn_prepend {n : Nat} (x : X) (v : Fin n → X) : List.ofFn (prepend x v) = x :: List.ofFn v := by
  rw [List.ofFn_succ]; rfl

theorem listM_eq {B : Type} (r : StateT (List B) Option X) : ∀ n, listM r n = (do pure (List.ofFn (← vectorM r n)))
  | 0 => by simp [listM, vectorM]
  | n + 1 => by simp only [listM, vectorM, listM_eq r n, bind_assoc, pure_bind, ofFn_prepend]

/-- A zip with a list's indices, by the range it runs over. -/
theorem flatMap_zip_range' (g : Nat → X → List Y) : ∀ (l : List X) (k : Nat),
    ((List.range' k l.length).zip l).flatMap (fun y => g y.1 y.2) = (l.zipIdx k).flatMap fun p => g p.2 p.1
  | [], _ => rfl
  | x :: l, k => by
    simp only [List.length_cons, List.range'_succ, List.zip_cons_cons, List.flatMap_cons, List.zipIdx_cons,
      flatMap_zip_range' g l (k + 1)]

/-- What holds of a range zipped with a list holds at each index. -/
theorem forall_zip_range (P : Nat → X → Prop) (l : List X) (n : Nat) (e : l.length = n) :
    (∀ y ∈ (List.range n).zip l, P y.1 y.2) ↔ ∀ i (h : i < l.length), P i l[i] := by
  subst e
  constructor
  · intro h i lt
    exact h (i, l[i]) (List.mem_iff_getElem.mpr ⟨i, by simp [lt], by simp⟩)
  · rintro h y m
    obtain ⟨i, lt, rfl⟩ := List.mem_iff_getElem.mp m
    simp only [List.length_zip, List.length_range, Nat.min_self] at lt
    simpa using h i lt

end lists

section
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat) (z : E)

local notation "num" => Format.number coin numberBits
local notation "dig" => Format.fixed digest digestBits

/-! ## Turns -/

theorem numbersPhase_turns (k : Nat) : (numbersPhase coin numberBits z k).turns = [.draw (k * numberBits)] := rfl

theorem lanesPhase_turns (m l : Nat) :
    (lanesPhase coin numberBits z (lanesAt m l)).turns = laneTurns m l numberBits := by
  simp [phase, lanesPhase, laneTurns]

theorem foldPhase_turns (m l : Nat) : (foldPhase coin numberBits digest digestBits z m l).turns =
    laneTurns m l numberBits ++ foldTurns m l numberBits := rfl

/-- **The opening's turns.** -/
theorem openingPhase_turns (m : Nat) :
    (openingPhase coin numberBits digest digestBits z m).turns = openingTurns m numberBits := by
  have f := foldPhase_turns coin numberBits digest digestBits z m
  simp only [Phase.turns] at f
  simp [phase, openingPhase, lanesPhase, numbersPhase, openingTurns, laneTurns, lastTurns, f]

/-! ## Messages -/

theorem foldPhase_messages (m l : Nat) (f : Fold Digest E) (hr : lanesAt m l - 1 ≤ f.rounds.length)
    (hs : f.samples.length = 2) :
    (foldPhase coin numberBits digest digestBits z m l).messages f =
      foldMessages coin numberBits digest digestBits m l f := by
  obtain ⟨rounds, cap, samples, batch⟩ := f
  match samples, hs with
  | [s₀, s₁], _ =>
    simp [phase, foldPhase, lanesPhase, samplePhase, numbersPhase, foldMessages,
      ← ofFn_getD_take rounds _ (⟨z, z⟩, ⟨z, z⟩) hr, List.map_ofFn, Function.comp_def]

/-- **The opening's messages**, of a response of the schedule's shape. -/
theorem openingPhase_messages (m : Nat) (o : OpeningResponse Digest E) (shape : o.Shaped m) :
    (openingPhase coin numberBits digest digestBits z m).messages o =
      openingMessages coin numberBits digest digestBits m o := by
  obtain ⟨value, first, folds, last, word⟩ := o
  obtain ⟨nf, each, hl⟩ := shape
  dsimp only at nf each hl
  have fo : ((List.range (levelsAt m - 1)).zip folds).flatMap
      (fun y => (foldPhase coin numberBits digest digestBits z m y.1).messages y.2) =
        folds.zipIdx.flatMap fun (f, l) => foldMessages coin numberBits digest digestBits m l f := by
    rw [← flatMap_zip_range' (foldMessages coin numberBits digest digestBits m) folds 0, nf, ← List.range_eq_range']
    refine List.flatMap_congr fun y my => ?_
    have := (forall_zip_range (fun l f => lanesAt m l - 1 ≤ f.rounds.length ∧ f.samples.length = 2) folds _ nf).mpr
      each y my
    exact foldPhase_messages coin numberBits digest digestBits z m _ _ this.1 this.2
  simp [phase, openingPhase, lanesPhase, numbersPhase, openingMessages, fo,
    ← ofFn_getD_take last _ (⟨z, z⟩, ⟨z, z⟩) hl, List.map_ofFn, Function.comp_def]

/-! ## Draws -/

theorem writeVector_eq {X : Type} (f : Format X) : ∀ (n : Nat) (v : Fin n → X),
    Format.writeVector f n v = ((List.ofFn v).map f.write).flatten
  | 0, _ => rfl
  | n + 1, v => by simp [Format.writeVector, writeVector_eq f n, List.ofFn_succ]

theorem numbersPhase_draws (k : Nat) (c : List E) (h : c.length = k) :
    (numbersPhase coin numberBits z k).draws c = [(Format.count num c.length).write c] := by
  change [Format.writeVector num k _] = _
  rw [writeVector_eq, (ofFn_getD_eq c k z).mpr h]
  rfl

theorem lanesPhase_draws (k : Nat) (c : List (Wide E)) (h : c.length = k - 1 + 1) :
    (lanesPhase coin numberBits z k).draws c = c.map (num).wide.write := by
  conv_rhs => rw [← (cons_getD_eq c (k - 1) ⟨z, z⟩).mpr h]
  simp [phase, lanesPhase, List.map_ofFn, Function.comp_def]

theorem foldPhase_draws (m l : Nat) (f : FoldCoins E) (fit : FoldFits m l f) :
    (foldPhase coin numberBits digest digestBits z m l).draws f = foldDraws coin numberBits f := by
  obtain ⟨rounds, samples, query⟩ := f
  obtain ⟨hr, hs, hz, hq, ha⟩ := fit
  dsimp only at hr hs hz hq ha
  have pos := lanesAt_pos m l
  have r := lanesPhase_draws coin numberBits z (lanesAt m l) rounds (by omega)
  match samples, hs with
  | [(z₀, β₀), (z₁, β₁)], _ =>
    have s₀ := numbersPhase_draws coin numberBits z _ z₀ (hz (z₀, β₀) (by simp))
    have s₁ := numbersPhase_draws coin numberBits z _ z₁ (hz (z₁, β₁) (by simp))
    have q := numbersPhase_draws coin numberBits z _ _ hq
    have a := numbersPhase_draws coin numberBits z _ _ ha
    simp [Phase.draws, foldPhase, samplePhase, foldDraws, tailDraws, queryDraws, r, s₀, s₁, q, a]

/-- The opening's coins have the schedule's lengths, level by level. -/
theorem OpeningCoins.fit_iff (S : Constraints) (c : OpeningCoins E) : c.Fit S ↔
    c.point.length = S.m - 7 ∧ (c.folds.length = levelsAt S.m - 1 ∧
      ∀ l (h : l < c.folds.length), FoldFits S.m l c.folds[l]) ∧ c.rounds.length = lanesAt S.m (levelsAt S.m - 1) ∧
      c.query.queries.length = (levelAt S.m (levelsAt S.m - 1)).queries ∧
      c.query.alpha.length = Nat.log2 ((levelAt S.m (levelsAt S.m - 1)).queries - 1) + 1 := by
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  simp only [OpeningCoins.Fit, OpeningCoins.FitAt, length_schedule, schedule_getD S.m _ (show levelsAt S.m - 1 < _ by omega),
    lanesLast, FoldFits, List.get_eq_getElem, and_assoc]
  refine and_congr_right fun _ => and_congr_right fun n => and_congr_left fun _ => forall₂_congr fun l h => ?_
  rw [schedule_getD S.m l (by omega), schedule_getD S.m (l + 1) (by omega)]
  rfl

/-- **The opening's draws**, of coins of the schedule's lengths. -/
theorem openingPhase_draws (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    (openingPhase coin numberBits digest digestBits z S.m).draws c = openingDraws coin numberBits c := by
  obtain ⟨fp, ⟨nf, each⟩, fr, fq, fa⟩ := (c.fit_iff S).mp fit
  have pos := lanesAt_pos S.m (levelsAt S.m - 1)
  have fo : ((List.range (levelsAt S.m - 1)).zip c.folds).flatMap
      (fun y => (foldPhase coin numberBits digest digestBits z S.m y.1).draws y.2) =
        c.folds.flatMap (foldDraws coin numberBits) := by
    rw [List.flatMap_congr fun y my => foldPhase_draws coin numberBits digest digestBits z S.m _ _
      ((forall_zip_range (fun l f => FoldFits S.m l f) c.folds _ nf).mpr each y my)]
    conv_rhs => rw [← List.map_snd_zip (l₁ := List.range (levelsAt S.m - 1)) (l₂ := c.folds) (by simp [nf])]
    rw [List.flatMap_map]
  simp [Phase.draws, openingPhase, openingDraws, queryDraws, fo, numbersPhase_draws coin numberBits z _ _ fp,
    lanesPhase_draws coin numberBits z (lanesAt S.m (levelsAt S.m - 1)) c.rounds (by omega),
    numbersPhase_draws coin numberBits z _ _ fq, numbersPhase_draws coin numberBits z _ _ fa]

/-! ## The readers -/

theorem readCount_eq {X : Type} (f : Format X) : ∀ (n : Nat) (m : Message),
    Format.readCount f n m = (Format.readVector f n m).map fun p => (List.ofFn p.1, p.2)
  | 0, _ => by simp [Format.readCount, Format.readVector]
  | n + 1, m => by
    simp only [Format.readCount, Format.readVector]
    cases f.read m with
    | none => rfl
    | some p =>
      simp only [Option.bind_some, readCount_eq f n, Option.map_map, Function.comp_def, ofFn_prepend]

theorem numbersPhase_coins (k : Nat) : (numbersPhase coin numberBits z k).coins = Draws.next (Format.count num k) := by
  funext m
  simp only [numbersPhase, Phase.coins, Draws.next, Format.count, Format.vector, readCount_eq]
  simp only [bind, StateT.bind, pure, StateT.pure]
  cases Format.readVector num k m <;> rfl

theorem lanesPhase_coins (k : Nat) :
    (lanesPhase coin numberBits z k).coins = listM (Draws.next (num).wide) (k - 1 + 1) := by
  simp [lanesPhase, Phase.coins, Phase.rounds, listM, listM_eq]

theorem lanesPhase_reply (k : Nat) :
    (lanesPhase coin numberBits z k).reply = vectorM (Replies.next (num).said) (k - 1) := by
  simp [lanesPhase, Phase.reply, Phase.rounds]

theorem foldPhase_reply (m l : Nat) :
    (foldPhase coin numberBits digest digestBits z m l).reply = readFold coin numberBits digest digestBits m l := by
  simp [foldPhase, samplePhase, numbersPhase, Phase.reply, readFold, listM_eq, vectorM, lanesPhase_reply]
  rfl

/-- **The opening's reader.** -/
theorem openingPhase_reply (m : Nat) :
    (openingPhase coin numberBits digest digestBits z m).reply = readOpening coin numberBits digest digestBits m := by
  simp [openingPhase, numbersPhase, Phase.reply, readOpening, listM_eq, lanesPhase_reply, foldPhase_reply]

theorem foldPhase_coins (m l : Nat) :
    (foldPhase coin numberBits digest digestBits z m l).coins = readFoldCoins coin numberBits m l := by
  have k := Nat.sub_add_cancel (lanesAt_pos m l)
  simp [foldPhase, samplePhase, Phase.coins, readFoldCoins, readTail, readQuery, vectorM, lanesPhase_coins,
    numbersPhase_coins, k]
  rfl

/-- **The opening's coins, read.** -/
theorem openingPhase_coins (m : Nat) :
    (openingPhase coin numberBits digest digestBits z m).coins = readOpeningCoins coin numberBits m := by
  have k := Nat.sub_add_cancel (lanesAt_pos m (levelsAt m - 1))
  simp [openingPhase, Phase.coins, readOpeningCoins, readQuery, lanesPhase_coins, numbersPhase_coins, foldPhase_coins, k]

/-! ## The responses and the coins read back -/

theorem foldPhase_shaped (m l : Nat) (f : Fold Digest E) : (foldPhase coin numberBits digest digestBits z m l).Shaped f ↔
    lanesAt m l - 1 ≤ f.rounds.length ∧ f.samples.length = 2 := by
  obtain ⟨rounds, cap, samples, batch⟩ := f
  simp only [phase, foldPhase, lanesPhase, samplePhase, numbersPhase, Fold.mk.injEq, ofFn_getD_append, ofFn_getD_eq]
  simp

/-- **The responses the opening reads back** are those of the schedule's shape. -/
theorem openingPhase_shaped (m : Nat) (o : OpeningResponse Digest E) :
    (openingPhase coin numberBits digest digestBits z m).Shaped o ↔ o.Shaped m := by
  obtain ⟨value, first, folds, last, word⟩ := o
  simp only [phase, openingPhase, lanesPhase, numbersPhase, OpeningResponse.mk.injEq, ofFn_getD_append,
    foldPhase_shaped, OpeningResponse.Shaped, List.length_range]
  have each := and_congr_right (forall_zip_range
    (fun l (f : Fold Digest E) => lanesAt m l - 1 ≤ f.rounds.length ∧ f.samples.length = 2) folds (levelsAt m - 1))
  simp only [true_and, and_true, implies_true, each, and_assoc]

theorem numbersPhase_fits (k : Nat) (c : List E) : (numbersPhase coin numberBits z k).Fits c ↔ c.length = k := by
  simp only [numbersPhase, Phase.Fits, ofFn_getD_eq, true_and]

theorem lanesPhase_fits (k : Nat) (c : List (Wide E)) :
    (lanesPhase coin numberBits z k).Fits c ↔ c.length = k - 1 + 1 := by
  simp only [phase, lanesPhase, cons_getD_eq, true_and, implies_true]

theorem foldPhase_fits (m l : Nat) (f : FoldCoins E) :
    (foldPhase coin numberBits digest digestBits z m l).Fits f ↔ FoldFits m l f := by
  obtain ⟨rounds, samples, query⟩ := f
  simp only [foldPhase, Phase.Fits, samplePhase, lanesPhase_fits, numbersPhase_fits, FoldCoins.mk.injEq, ofFn_getD_eq,
    FoldFits, Nat.sub_add_cancel (lanesAt_pos m l)]
  simp only [true_and, and_true]
  constructor
  · rintro ⟨⟨hr, hz, hq, ha⟩, hs⟩
    refine ⟨hr, hs, fun s m => ?_, hq, ha⟩
    obtain ⟨i, lt, rfl⟩ := List.mem_iff_getElem.mp m
    simpa [List.getD_eq_getElem?_getD, lt] using hz ⟨i, by omega⟩
  · rintro ⟨hr, hs, hz, hq, ha⟩
    refine ⟨⟨hr, fun i => ?_, hq, ha⟩, hs⟩
    have lt : i.val < samples.length := by omega
    simpa [List.getD_eq_getElem?_getD, lt] using hz _ (List.getElem_mem lt)

/-- **The coins the opening reads back** are those of the schedule's lengths. -/
theorem openingPhase_fits (S : Constraints) (c : OpeningCoins E) :
    (openingPhase coin numberBits digest digestBits z S.m).Fits c ↔ c.Fit S := by
  rw [OpeningCoins.fit_iff]
  simp only [openingPhase, Phase.Fits, lanesPhase_fits, numbersPhase_fits, foldPhase_fits,
    Nat.sub_add_cancel (lanesAt_pos S.m _), List.length_range]
  simp only [true_and, and_true, and_congr_right (forall_zip_range (fun l f => FoldFits S.m l f) c.folds _)]

/-- **The opening's formats read back what they write.** -/
theorem openingPhase_backs (long : ∀ e, (coin.encode e).length = numberBits)
    (back : ∀ e, coin.decode (coin.encode e) = some e) (longDigest : ∀ d, (digest.encode d).length = digestBits)
    (backDigest : ∀ d, digest.decode (digest.encode d) = some d) (m : Nat) :
    (openingPhase coin numberBits digest digestBits z m).Backs := by
  have n := reads_number coin numberBits long back
  have d : ∀ d, Reads (Draws.next dig) ((dig).write d) d := reads_number digest digestBits longDigest backDigest
  have w := reads_wide coin numberBits long back
  have s := reads_said coin numberBits long back
  simp [phase, openingPhase, foldPhase, lanesPhase, samplePhase, numbersPhase, n, w, s, reads_next_vector _ n, reads_pair,
    reads_list _ n, reads_list _ d, reads_list _ s, length_number coin numberBits long, length_vector coin numberBits long,
    length_wide coin numberBits long]

end

end Constructions.FlockTyped

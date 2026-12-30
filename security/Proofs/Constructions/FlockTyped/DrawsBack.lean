import Proofs.Constructions.FlockTyped.FrontOrder
import Proofs.Constructions.FlockTyped.OpeningResidual

/-! The coins read back from what is drawn: each reader of `Conversation.lean` reads the values its writer writes, in
front of anything (`Reads`), so `readSessionCoins` reads every coin of the schedule's lengths back from its draws
(`readSessionCoins_back`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

section reads
variable {X Y : Type}

theorem reads_listM (r : Draws X) (w : X → Message) (back : ∀ x, Reads r (w x) x) :
    ∀ (xs : List X), Reads (listM r xs.length) (xs.map w).flatten xs
  | [] => reads_pure _
  | x :: xs => fun rest => by
    have tail := reads_listM r w back xs rest
    have first := back x ((xs.map w).flatten ++ rest)
    simp only [listM, List.length_cons, StateT.run_bind, List.map_cons, List.flatten_cons, List.append_assoc, first,
      tail, StateT.run_pure, Option.bind_eq_bind, Option.bind_some]
    rfl

theorem reads_mapM {F : Type} (body : Nat → Draws F) (w : F → Message) :
    ∀ (fs : List F) (k : Nat), (∀ i (h : i < fs.length), Reads (body (k + i)) (w fs[i]) fs[i]) →
      Reads ((List.range' k fs.length).mapM body) (fs.flatMap w) fs
  | [], _, _ => reads_pure _
  | f :: fs, k, each => fun rest' => by
    have first := each 0 (by simp) ((fs.flatMap w) ++ rest')
    simp only [Nat.add_zero, List.getElem_cons_zero] at first
    have tail := reads_mapM body w fs (k + 1) (fun i h => by
      have := each (i + 1) (by simp; omega)
      simpa [Nat.add_assoc, Nat.add_comm 1] using this) rest'
    simp only [List.length_cons, List.range'_succ, List.mapM_cons, List.flatMap_cons, StateT.run_bind,
      List.append_assoc, first, tail, StateT.run_pure, Option.bind_eq_bind, Option.bind_some]
    rfl

end reads

section formats
variable {E : Type} (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

theorem reads_query (lv : Level) (q : QueryCoins E) (fq : q.queries.length = lv.queries)
    (fa : q.alpha.length = Nat.log2 (lv.queries - 1) + 1) :
    Reads (readQuery coin numberBits lv) (queryDraws coin numberBits q).flatten q := fun rest => by
  simp only [readQuery, queryDraws, List.flatten_cons, List.flatten_nil, List.append_nil, List.append_assoc,
    StateT.run_bind, reads_count coin numberBits long back _ _ fq, reads_count coin numberBits long back _ _ fa,
    reads_number' coin numberBits long back, Option.bind_eq_bind, Option.bind_some, StateT.run_pure]
  rfl

omit long back in
theorem length_schedule (m : Nat) : (schedule m).length = levelsAt m := by simp [schedule]

omit long back in
theorem levelsAt_ge (m : Nat) : 3 ≤ levelsAt m := by unfold levelsAt; repeat (first | omega | split)

theorem reads_tail (lv : Level) (zcols : Nat) (samples : List (List E × E)) (q : QueryCoins E)
    (fs : samples.length = 2) (fz : ∀ zb ∈ samples, zb.1.length = zcols + 4) (fq : q.queries.length = lv.queries)
    (fa : q.alpha.length = Nat.log2 (lv.queries - 1) + 1) :
    Reads (readTail coin numberBits lv zcols) (tailDraws coin numberBits samples q).flatten (samples, q) := fun rest => by
  match samples, fs with
  | [(z₀, β₀), (z₁, β₁)], _ =>
    have h₀ := fz (z₀, β₀) (by simp)
    have h₁ := fz (z₁, β₁) (by simp)
    have qq := reads_query coin numberBits long back lv q fq fa
    simp only [Reads] at qq
    simp only [readTail, tailDraws, List.flatten_append, List.flatMap_cons, List.flatMap_nil, List.flatten_cons,
      List.flatten_nil, List.append_nil, List.append_assoc, StateT.run_bind,
      reads_count coin numberBits long back _ _ h₀, reads_count coin numberBits long back _ _ h₁,
      reads_number' coin numberBits long back, qq, Option.bind_eq_bind, Option.bind_some, StateT.run_pure]
    rfl

theorem reads_fold (m l : Nat) (f : FoldCoins E) (fr : f.rounds.length = lanesAt m l) (fs : f.samples.length = 2)
    (fz : ∀ zb ∈ f.samples, zb.1.length = (levelAt m (l + 1)).cols + 4)
    (fq : f.query.queries.length = (levelAt m l).queries)
    (fa : f.query.alpha.length = Nat.log2 ((levelAt m l).queries - 1) + 1) :
    Reads (readFoldCoins coin numberBits m l)
      (foldDraws coin numberBits f).flatten f := fun rest => by
  obtain ⟨rounds, samples, query⟩ := f
  have rr := reads_listM _ _ (reads_wide coin numberBits long back) rounds
  rw [fr] at rr
  have tt := reads_tail coin numberBits long back (levelAt m l) _ samples query fs fz fq fa
  simp only [Reads] at rr tt
  simp only [readFoldCoins, foldDraws, List.flatten_append, List.append_assoc, StateT.run_bind, rr, tt,
    Option.bind_eq_bind, Option.bind_some, StateT.run_pure]
  rfl

omit long back in
theorem flatten_flatMap' {F : Type} (l : List F) (g : F → List Message) :
    (l.flatMap g).flatten = l.flatMap fun x => (g x).flatten := by
  induction l with
  | nil => rfl
  | cons x l ih => simp [List.flatMap_cons, List.flatten_append, ih]

theorem reads_opening (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    Reads (readOpeningCoins coin numberBits S.m) (openingDraws coin numberBits c).flatten c := fun rest => by
  obtain ⟨fp, ff, each, fr, fq⟩ := fit
  rw [length_schedule] at ff
  have R3 := levelsAt_ge S.m
  have last : (schedule S.m).getD ((schedule S.m).length - 1) noLevel = levelAt S.m (levelsAt S.m - 1) := by
    rw [length_schedule]; exact schedule_getD S.m _ (by omega)
  rw [last] at fq
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  have folds := reads_mapM (readFoldCoins coin numberBits S.m) (fun f => (foldDraws coin numberBits f).flatten) c.folds 0
    (fun i h => by
      obtain ⟨g₁, g₂, g₃, g₄, g₅⟩ := each i h
      have lt : i < levelsAt S.m := by omega
      have lt' : i + 1 < levelsAt S.m := by omega
      rw [schedule_getD S.m i lt] at g₁ g₄ g₅
      rw [schedule_getD S.m (i + 1) lt'] at g₃
      simpa using reads_fold coin numberBits long back S.m i c.folds[i] g₁ g₂ g₃ g₄ g₅)
  rw [ff, ← List.range_eq_range'] at folds
  have rr := reads_listM _ _ (reads_wide coin numberBits long back) c.rounds
  rw [fr, ← lanesLast] at rr
  have qq := reads_query coin numberBits long back _ c.query fq.1 fq.2
  simp only [Reads] at folds rr qq
  simp only [readOpeningCoins, openingDraws, List.flatten_append, List.flatten_cons, List.flatten_nil,
    List.append_nil, flatten_flatMap', List.append_assoc, StateT.run_bind,
    reads_count coin numberBits long back _ _ fp, reads_number' coin numberBits long back, folds, rr, qq,
    Option.bind_eq_bind, Option.bind_some, StateT.run_pure]
  rfl

theorem reads_repetition (S : Constraints) (c : RepetitionCoins E S) (fit : c.opening.Fit S) :
    Reads (readRepetitionCoins coin numberBits S) (repetitionDraws coin numberBits c).flatten c := fun rest => by
  have fr := reads_front coin numberBits long back S c
  have op := reads_opening coin numberBits long back S c.opening fit
  simp only [Reads] at fr op
  simp only [readRepetitionCoins, repetitionDraws, List.flatten_append, List.append_assoc, StateT.run_bind, fr, op,
    Option.bind_eq_bind, Option.bind_some, StateT.run_pure]
  rfl

/-- **The coins read back from their draws.** -/
theorem readSessionCoins_back (S : Constraints) (c : SessionCoins E S) (fit : c.Fit) :
    (readSessionCoins coin numberBits S).all (sessionDraws coin numberBits c).flatten = some c := by
  have points := reads_next_vector _ (reads_next_vector _ (reads_number coin numberBits long back) (24 + S.blocksLog))
    2 c.points
  have r₁ := reads_repetition coin numberBits long back S c.first fit.1
  have r₂ := reads_repetition coin numberBits long back S c.second fit.2
  simp only [Reads] at points r₁ r₂
  have r₂' := r₂ []
  rw [List.append_nil] at r₂'
  have run : (readSessionCoins coin numberBits S).run ((sessionDraws coin numberBits c).flatten ++ []) = some (c, []) := by
    simp only [readSessionCoins, sessionDraws, List.flatten_append, List.flatten_cons, List.flatten_nil,
      List.append_nil, List.append_assoc, StateT.run_bind, points, r₁, r₂', Option.bind_eq_bind, Option.bind_some,
      StateT.run_pure]
    rfl
  rw [List.append_nil] at run
  unfold Draws.all
  rw [show (readSessionCoins coin numberBits S) (sessionDraws coin numberBits c).flatten = some (c, []) from run]

end formats

/-! ## As many draws as the moves draw -/

theorem drawsIn_length (ts : List Move) : drawsIn ts ts.length = drawCount ts := by
  simp only [drawsIn, drawCount, List.take_length]

theorem drawCount_rounds (n bits : Nat) : drawCount (rounds n bits) = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [rounds, List.replicate_succ, List.flatten_cons] at ih ⊢
    rw [drawCount_append, ih]
    simp [drawCount, Move.isDraw, List.countP_cons]
    omega

theorem lanesAt_pos (m l : Nat) : 1 ≤ lanesAt m l := by
  simp only [lanesAt, levelAt, firstLanes]
  repeat (first | omega | split)

theorem drawCount_flatMap {X : Type} (xs : List X) (g : X → List Move) :
    drawCount (xs.flatMap g) = (xs.map fun x => drawCount (g x)).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [List.flatMap_cons, drawCount_append, ih]

theorem drawCount_opening (m bits : Nat) : drawCount (openingTurns m bits) =
    2 + ((List.range (levelsAt m - 1)).map fun l => lanesAt m l + 7).sum + lanesAt m (levelsAt m - 1) + 3 := by
  have lane : ∀ l, drawCount (laneTurns m l bits) = lanesAt m l := fun l => by
    simp only [laneTurns]
    rw [show (Move.draw (2 * bits) :: rounds (lanesAt m l - 1) (2 * bits)) =
      [Move.draw (2 * bits)] ++ rounds (lanesAt m l - 1) (2 * bits) from rfl, drawCount_append, drawCount_rounds]
    have := lanesAt_pos m l
    simp [drawCount, Move.isDraw, List.countP_cons]; omega
  simp only [openingTurns, drawCount_append, drawCount_flatMap, lane]
  simp [drawCount, foldTurns, closeTurns, lastTurns, Move.isDraw, List.countP_cons]

variable {E : Type} (coin : Codec E) (numberBits : Nat)

theorem length_tailDraws (ss : List (List E × E)) (q : QueryCoins E) :
    (tailDraws coin numberBits ss q).length = 2 * ss.length + 3 := by
  have samples : ∀ ss : List (List E × E), (ss.flatMap fun (z, β) =>
      [(Format.count (Format.number coin numberBits) z.length).write z, (Format.number coin numberBits).write β]).length =
      2 * ss.length := fun ss => by
    induction ss with
    | nil => rfl
    | cons s ss ih' => simp [List.flatMap_cons, ih']; omega
  simp only [tailDraws, List.length_append, samples, queryDraws, List.length_cons, List.length_nil]

theorem length_foldsDraws (fs : List (FoldCoins E)) : (fs.flatMap (foldDraws coin numberBits)).length =
    (fs.map fun f => f.rounds.length + 2 * f.samples.length + 3).sum := by
  induction fs with
  | nil => rfl
  | cons f fs ih =>
    rw [List.flatMap_cons, List.length_append, ih, List.map_cons, List.sum_cons]
    simp only [foldDraws, List.length_append, List.length_map, length_tailDraws]
    omega

/-- The draws of the levels below the last, level by level, of coins of the schedule's lengths. -/
theorem folds_lengths (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    c.folds.map (fun f => f.rounds.length + 2 * f.samples.length + 3) =
      (List.range (levelsAt S.m - 1)).map fun l => lanesAt S.m l + 7 := by
  obtain ⟨-, ff, each, -, -⟩ := fit
  rw [length_schedule] at ff
  apply List.ext_getElem (by simp [ff])
  intro i h₁ h₂
  simp only [List.length_map] at h₁
  obtain ⟨g₁, g₂, -⟩ := each i h₁
  rw [schedule_getD S.m i (by omega)] at g₁
  simp only [List.getElem_map, List.getElem_range]
  simp only [List.get_eq_getElem] at g₁ g₂
  rw [g₁, g₂]
  rfl

theorem length_openingDraws (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    (openingDraws coin numberBits c).length =
      2 + ((List.range (levelsAt S.m - 1)).map fun l => lanesAt S.m l + 7).sum + lanesAt S.m (levelsAt S.m - 1) + 3 := by
  have folds := folds_lengths S c fit
  obtain ⟨-, -, -, fr, -⟩ := fit
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  have len := length_foldsDraws coin numberBits
  simp only [openingDraws, List.length_append, List.length_cons, List.length_nil, len, folds, List.length_map, fr,
    queryDraws, lanesLast]

theorem drawCount_repetition (S : Constraints) (bits : Nat) (r : RepetitionCoins E S) (fit : r.opening.Fit S) :
    drawCount (repetitionTurns S bits) = (repetitionDraws coin numberBits r).length := by
  simp only [repetitionTurns, drawCount_append, drawCount_opening, repetitionDraws, List.length_append,
    length_frontDraws coin numberBits S r bits, length_openingDraws coin numberBits S r.opening fit]

theorem draws_back (S : Constraints) (bits : Nat) (c : SessionCoins E S) (fit : c.Fit) :
    drawsIn (sessionTurns S bits) (sessionTurns S bits).length = (sessionDraws coin numberBits c).length := by
  rw [drawsIn_length]
  have e₁ := drawCount_repetition coin numberBits S bits c.first fit.1
  have e₂ := drawCount_repetition coin numberBits S bits c.second fit.2
  simp only [drawCount] at e₁ e₂
  simp only [sessionTurns, drawCount_append, sessionDraws, List.length_append]
  simp [drawCount, Move.isDraw, List.countP_cons]
  omega

/-- The draws among a prefix of the moves are its own. -/
theorem drawsIn_prefix (a b : List Move) : drawsIn (a ++ b) a.length = drawCount a := by
  simp [drawsIn, drawCount, List.take_left']

end Constructions.FlockTyped

import Proofs.Constructions.FlockTyped.DrawsBack
import constructions.FlockTyped.MaskedConversation

/-! Masked Flock's coins read back from what is drawn (`readMaskedSessionCoins_back`), and as many draws as its moves
draw (`masked_draws_back`): Flock's readers and counts, level 0 at the masked queries with the pair after its lanes,
and the inner argument's. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

theorem length_hiddenSchedule (m : Nat) : (hiddenSchedule m).length = levelsAt m := by
  simp [hiddenSchedule, length_schedule]

theorem hiddenSchedule_zero (m : Nat) : (hiddenSchedule m).getD 0 ⟨0, 0, 0, 0⟩ = hiddenLevel m := by
  have := levelsAt_ge m
  simp only [hiddenSchedule, schedule, hiddenLevel]
  obtain ⟨k, hk⟩ : ∃ k, levelsAt m = k + 1 := ⟨levelsAt m - 1, by omega⟩
  rw [hk, List.range_succ_eq_map, List.map_cons, List.modifyHead_cons]
  rfl

theorem hiddenSchedule_succ (m l : Nat) (h : l + 1 < levelsAt m) :
    (hiddenSchedule m).getD (l + 1) ⟨0, 0, 0, 0⟩ = levelAt m (l + 1) := by
  have := levelsAt_ge m
  obtain ⟨k, hk⟩ : ∃ k, levelsAt m = k + 1 := ⟨levelsAt m - 1, by omega⟩
  have e := schedule_getD m (l + 1) h
  simp only [hiddenSchedule, schedule] at e ⊢
  rw [hk, List.range_succ_eq_map, List.map_cons] at e ⊢
  rw [List.modifyHead_cons]
  simpa [List.getD_eq_getElem?_getD] using e

section formats
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] (coin : Codec E)
  (numberBits : Nat) (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
theorem reads_hiddenOpening (S : Constraints) (c : HiddenCoins E) (fit : c.opening.FitAt (hiddenSchedule S.m) S) :
    Reads (readHiddenOpeningCoins coin numberBits S.m) (hiddenOpeningDraws coin numberBits c).flatten c := fun rest => by
  obtain ⟨⟨point, batch, folds, rounds, query⟩, ρ₀, ρ₁⟩ := c
  obtain ⟨fp, ff, each, fr, fq⟩ := fit
  simp only at fp ff each fr fq
  rw [length_hiddenSchedule] at ff
  have R3 := levelsAt_ge S.m
  have last : (hiddenSchedule S.m).getD ((hiddenSchedule S.m).length - 1) ⟨0, 0, 0, 0⟩ =
      levelAt S.m (levelsAt S.m - 1) := by
    rw [length_hiddenSchedule, show levelsAt S.m - 1 = (levelsAt S.m - 2) + 1 by omega]
    exact hiddenSchedule_succ S.m _ (by omega)
  rw [last] at fq
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  match folds, ff, each with
  | [], ff, _ => exact absurd ff (by simp; omega)
  | f₀ :: fs, ff, each =>
    obtain ⟨g₁, g₂, g₃, g₄, g₅⟩ := each 0 (by simp)
    simp only [List.get_eq_getElem, List.getElem_cons_zero] at g₁ g₂ g₃ g₄ g₅
    rw [hiddenSchedule_zero] at g₁ g₄ g₅
    rw [hiddenSchedule_succ S.m 0 (by omega)] at g₃
    have r₀ := reads_listM _ _ (reads_wide coin numberBits long back) f₀.rounds
    rw [g₁] at r₀
    have t₀ := reads_tail coin numberBits long back (hiddenLevel S.m) (levelAt S.m 1).cols f₀.samples f₀.query g₂ g₃ g₄ g₅
    have later := reads_mapM (readFoldCoins coin numberBits S.m) (fun f => (foldDraws coin numberBits f).flatten) fs 1
      (fun i h => by
        obtain ⟨h₁, h₂, h₃, h₄, h₅⟩ := each (i + 1) (by simp; omega)
        simp only [List.get_eq_getElem, List.getElem_cons_succ] at h₁ h₂ h₃ h₄ h₅
        have lt : i + 1 < levelsAt S.m := by simp at ff; omega
        have lt' : i + 1 + 1 < levelsAt S.m := by simp at ff; omega
        rw [hiddenSchedule_succ S.m i lt] at h₁ h₄ h₅
        rw [hiddenSchedule_succ S.m (i + 1) lt'] at h₃
        have := reads_fold coin numberBits long back S.m (i + 1) fs[i] h₁ h₂ h₃ h₄ h₅
        simpa [Nat.add_comm 1] using this)
    have flen : fs.length = levelsAt S.m - 2 := by simp at ff; omega
    rw [flen] at later
    have rr := reads_listM _ _ (reads_wide coin numberBits long back) rounds
    rw [fr, ← lanesLast] at rr
    have qq := reads_query coin numberBits long back _ query fq.1 fq.2
    have lanes₀ : lanesAt S.m 0 = (hiddenLevel S.m).lanes := rfl
    rw [← lanes₀] at r₀
    have w₀ := reads_wide coin numberBits long back ρ₀
    have w₁ := reads_wide coin numberBits long back ρ₁
    simp only [Reads] at r₀ t₀ later rr qq w₀ w₁
    simp only [readHiddenOpeningCoins, hiddenOpeningDraws, List.headD_cons, List.tail_cons, List.flatten_append,
      List.flatten_cons, List.flatten_nil, List.append_nil, flatten_flatMap', List.append_assoc, StateT.run_bind,
      reads_count coin numberBits long back _ _ fp, reads_number' coin numberBits long back,
      w₀, w₁, r₀, t₀, later, rr, qq,
      Option.bind_eq_bind, Option.bind_some, StateT.run_pure]
    rfl

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
theorem reads_inner (c : InnerCoins E) (fb : c.batch.length = 10) (fc : c.columns.length = innerQueries) :
    Reads (readInnerCoins coin numberBits) (innerDraws coin numberBits c).flatten c := fun rest => by
  simp only [readInnerCoins, innerDraws, List.flatten_cons, List.flatten_nil, List.append_nil, List.append_assoc,
    StateT.run_bind, reads_number' coin numberBits long back, reads_count coin numberBits long back _ _ fb,
    reads_count coin numberBits long back _ _ fc, Option.bind_eq_bind, Option.bind_some, StateT.run_pure]
  rfl

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
theorem reads_maskedRepetition (S : Constraints) (c : MaskedCoins E S) (fit : c.Fit) :
    Reads (readMaskedRepetitionCoins coin numberBits S) (maskedRepetitionDraws coin numberBits c).flatten c :=
    fun rest => by
  obtain ⟨fo, fb, fc⟩ := fit
  have fr := reads_front coin numberBits long back S c.plain
  have op := reads_hiddenOpening coin numberBits long back S c.opening fo
  have inn := reads_inner coin numberBits long back c.inner fb fc
  simp only [Reads] at fr op inn
  simp only [readMaskedRepetitionCoins, maskedRepetitionDraws, List.flatten_append, List.append_assoc, StateT.run_bind,
    fr, op, inn, Option.bind_eq_bind, Option.bind_some, StateT.run_pure]
  rfl

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
/-- **The masked coins read back from their draws.** -/
theorem readMaskedSessionCoins_back (S : Constraints) (c : MaskedSessionCoins E S) (fit : c.Fit) :
    (readMaskedSessionCoins coin numberBits S).all (maskedSessionDraws coin numberBits c).flatten = some c := by
  have points := reads_next_vector _ (reads_next_vector _ (reads_number coin numberBits long back) (24 + S.blocksLog))
    2 c.points
  have r₁ := reads_maskedRepetition coin numberBits long back S c.first fit.1
  have r₂ := reads_maskedRepetition coin numberBits long back S c.second fit.2
  simp only [Reads] at points r₁ r₂
  have r₂' := r₂ []
  rw [List.append_nil] at r₂'
  have run : (readMaskedSessionCoins coin numberBits S) (maskedSessionDraws coin numberBits c).flatten = some (c, []) := by
    have := (show (readMaskedSessionCoins coin numberBits S).run ((maskedSessionDraws coin numberBits c).flatten ++ []) =
        some (c, []) by
      simp only [readMaskedSessionCoins, maskedSessionDraws, List.flatten_append, List.flatten_cons, List.flatten_nil,
        List.append_nil, List.append_assoc, StateT.run_bind, points, r₁, r₂', Option.bind_eq_bind, Option.bind_some,
        StateT.run_pure]
      rfl)
    rwa [List.append_nil] at this
  unfold Draws.all
  rw [run]

end formats

/-! ## As many draws as the moves draw -/

theorem drawCount_hiddenOpening (m bits : Nat) : drawCount (hiddenOpeningTurns m bits) =
    2 + lanesAt m 0 + 2 + 7 + ((List.range' 1 (levelsAt m - 2)).map fun l => lanesAt m l + 7).sum +
      lanesAt m (levelsAt m - 1) + 3 := by
  have lane : ∀ l, drawCount (laneTurns m l bits) = lanesAt m l := fun l => by
    simp only [laneTurns]
    rw [show (Move.draw (2 * bits) :: rounds (lanesAt m l - 1) (2 * bits)) =
      [Move.draw (2 * bits)] ++ rounds (lanesAt m l - 1) (2 * bits) from rfl, drawCount_append, drawCount_rounds]
    have := lanesAt_pos m l
    simp [drawCount, Move.isDraw]; omega
  simp only [hiddenOpeningTurns, drawCount_append, drawCount_flatMap, lane]
  simp [drawCount, foldTurns, closeTurns, lastTurns, Move.isDraw, List.countP_cons]

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] (coin : Codec E)
  (numberBits : Nat)

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
theorem length_hiddenOpeningDraws (S : Constraints) (c : HiddenCoins E) (fit : c.opening.FitAt (hiddenSchedule S.m) S) :
    (hiddenOpeningDraws coin numberBits c).length =
      2 + lanesAt S.m 0 + 2 + 7 + ((List.range' 1 (levelsAt S.m - 2)).map fun l => lanesAt S.m l + 7).sum +
        lanesAt S.m (levelsAt S.m - 1) + 3 := by
  obtain ⟨⟨point, batch, folds, rounds, query⟩, ρ₀, ρ₁⟩ := c
  obtain ⟨-, ff, each, fr, -⟩ := fit
  simp only at ff each fr
  rw [length_hiddenSchedule] at ff
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  match folds, ff, each with
  | [], ff, _ => exact absurd ff (by simp; omega)
  | f₀ :: fs, ff, each =>
    obtain ⟨g₁, g₂, -⟩ := each 0 (by simp)
    simp only [List.get_eq_getElem, List.getElem_cons_zero] at g₁ g₂
    rw [hiddenSchedule_zero] at g₁
    have later : fs.map (fun f => f.rounds.length + 2 * f.samples.length + 3) =
        (List.range' 1 (levelsAt S.m - 2)).map fun l => lanesAt S.m l + 7 := by
      apply List.ext_getElem (by simp at ff ⊢; omega)
      intro i h₁ h₂
      simp only [List.length_map] at h₁
      obtain ⟨h₁', h₂', -⟩ := each (i + 1) (by simp; omega)
      simp only [List.get_eq_getElem, List.getElem_cons_succ] at h₁' h₂'
      rw [hiddenSchedule_succ S.m i (by simp at ff; omega)] at h₁'
      simp only [List.getElem_map, List.getElem_range']
      rw [h₁', h₂']
      simp [lanesAt, Nat.add_comm 1]
    simp only [hiddenOpeningDraws, List.headD_cons, List.tail_cons, List.length_append, List.length_cons,
      List.length_nil, List.length_map, length_tailDraws, length_foldsDraws, later, queryDraws, fr, g₁, g₂, lanesLast]
    simp only [hiddenLevel, lanesAt]

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
theorem drawCount_maskedRepetition (S : Constraints) (bits : Nat) (r : MaskedCoins E S)
    (fit : r.opening.opening.FitAt (hiddenSchedule S.m) S) :
    drawCount (maskedRepetitionTurns S bits) = (maskedRepetitionDraws coin numberBits r).length := by
  simp only [maskedRepetitionTurns, frontTurns, drawCount_append, drawCount_rounds, drawCount_hiddenOpening,
    maskedRepetitionDraws, frontDraws, List.length_append, List.length_ofFn,
    length_hiddenOpeningDraws coin numberBits S r.opening fit, innerTurns, innerDraws]
  simp [drawCount, Move.isDraw, List.countP_cons]

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
theorem masked_draws_back (S : Constraints) (bits : Nat) (c : MaskedSessionCoins E S) (fit : c.Fit) :
    drawsIn (maskedSessionTurns S bits) (maskedSessionTurns S bits).length =
      (maskedSessionDraws coin numberBits c).length := by
  rw [drawsIn_length]
  have e₁ := drawCount_maskedRepetition coin numberBits S bits c.first fit.1.1
  have e₂ := drawCount_maskedRepetition coin numberBits S bits c.second fit.2.1
  simp only [drawCount] at e₁ e₂
  simp only [maskedSessionTurns, drawCount_append, maskedSessionDraws, List.length_append]
  simp [drawCount, Move.isDraw, List.countP_cons]
  omega

end Constructions.FlockTyped

module

public import Proofs.Constructions.FlockTyped.OpeningSuffixRows
public import Proofs.Constructions.FlockTyped.OpeningTerminalBound

/-! Causal lane messages and their lengths at every level after the hand-over. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F Digest : Type} [Field F] [Extension F] {S : Constraints}

omit [Extension F] in
/-- A uniform statement for intermediate folds and the terminal word. -/
theorem hidden_suffix_lane_order (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (a b : HiddenCoins F) (u v : HiddenResponse Digest F F)
    (fa : a.opening.FitAt (hiddenSchedule S.m) S) (fb : b.opening.FitAt (hiddenSchedule S.m) S)
    (su : u.Shaped S.m) (sv : v.Shaped S.m)
    (point : a.opening.point = b.opening.point) (batch : a.opening.batch = b.opening.batch)
    (pair : a.pair = b.pair)
    (order : (hiddenOpeningPhase coin bits digest width S.m).Follows a b u v)
    (l : ℕ) (pos : 0 < l) (hl : l ≤ lastIndex S.m)
    (prior : a.opening.folds.take l = b.opening.folds.take l) :
    let ms := fun r : HiddenResponse Digest F F => laneMessages S ⟨r.value, r.first, r.folds, r.last, r.word⟩ l
    ∀ j, j + 1 < (levelOf S.m l).lanes →
      (laneCoins S a.opening l).take (j + 1) = (laneCoins S b.opening l).take (j + 1) →
      (ms u).getD j (0, 0) = (ms v).getD j (0, 0) := by
  intro ms j hj same
  have valid : l ≤ levelsAt S.m - 1 := by simpa only [lastIndex, length_schedule] using hl
  have n := levelsAt_ge S.m
  rw [levelOf, schedule_getD S.m l (by omega)] at hj
  change j + 1 < lanesAt S.m l at hj
  have la := fa.2.1
  have lb := fb.2.1
  rw [hiddenSchedule_length] at la lb
  by_cases mid : l < lastIndex S.m
  · have lt : l < levelsAt S.m - 1 := by simpa only [lastIndex, length_schedule] using mid
    have ia : l < a.opening.folds.length := by omega
    have ib : l < b.opening.folds.length := by omega
    have iu : l < u.folds.length := by rw [su.2.1]; exact lt
    have iv : l < v.folds.length := by rw [sv.2.1]; exact lt
    have hu := su.2.2.1 l iu
    have hv := sv.2.2.1 l iv
    have h := hidden_fold_at coin bits digest width (S := S) _ _ _ _ point batch pair order l pos lt prior ia ib iu iv
    simp only [laneCoins, ms, laneMessages, mid, ↓reduceIte, foldCoinsAt, foldMessagesAt,
      List.getD_eq_getElem?_getD, List.getElem?_eq_getElem ia, List.getElem?_eq_getElem ib,
      List.getElem?_eq_getElem iu, List.getElem?_eq_getElem iv, Option.getD_some] at same ⊢
    exact (fold_cut coin bits digest width h (hidden_fold_fits _ fa l pos ia)
      (hidden_fold_fits _ fb l pos ib) ⟨hu.1 pos, hu.2⟩ ⟨hv.1 pos, hv.2⟩).1 j (by omega) (0, 0) same
  · have eq : l = levelsAt S.m - 1 := by
      simp only [lastIndex, length_schedule] at mid
      omega
    rw [eq] at hj
    rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega)] at prior
    simp only [laneCoins, ms, laneMessages, mid, ↓reduceIte] at same ⊢
    have h := hidden_last_order coin bits digest width S.m a b u v point batch pair prior order
      (by rw [lanesAt_last]; exact fa.2.2.2.1) (by rw [lanesAt_last]; exact fb.2.2.2.1)
    have hu := su.2.2.2
    have hv := sv.2.2.2
    rw [getD_lt (show j < u.last.length by omega) _ u.first, getD_lt (show j < v.last.length by omega) _ v.first]
    exact h.1 j (by omega) same

theorem hidden_lane_length [DecidableEq F] [DecidableEq Digest]
    (ω : ℕ → F) (pack : Word → F) (low : F → ℕ) (padding : F)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)
    (rep : ℕ) (cap : List Digest) (b : Batched F F S)
    (r : HiddenResponse Digest F F) (k : HiddenCoins F) (o : Openings Digest)
    (bit : (checkHidden ω pack low padding node leaf saltBits S rep cap b r k o).2.2 = true)
    (l : ℕ) (pos : 0 < l) (hl : l ≤ lastIndex S.m) :
    (laneMessages S ⟨r.value, r.first, r.folds, r.last, r.word⟩ l).length = (levelOf S.m l).lanes := by
  simp only [checkHidden, checkHiddenOn, checkHiddenWith, Bool.and_eq_true] at bit
  obtain ⟨⟨⟨⟨⟨⟨shapes, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩ := bit
  obtain ⟨rf, _, _, last⟩ := checkFrom_shapes ω low pack (hiddenSchedule S.m) S cap b.sums _ _ _ _ _ _ shapes
  have n := levelsAt_ge S.m
  rw [hiddenSchedule_length] at rf
  unfold laneMessages
  split
  · rename_i mid
    simp only [lastIndex, length_schedule] at mid
    have h := checkFrom_sends ω low pack (hiddenSchedule S.m) S cap b.sums _ _ _ _ _ _ shapes l pos (by omega)
    rw [hidden_level_eq S.m l pos (by omega)] at h
    have len : l < r.folds.length := by rw [List.length_modifyHead] at rf; omega
    rw [List.getElem_modifyHead, dite_eq_right pos.ne'] at h
    simpa only [foldMessagesAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem len, Option.getD_some] using h
  · rename_i endLevel
    have eq := le_antisymm hl (Nat.le_of_not_lt endLevel)
    rw [eq, lastIndex, length_schedule, levelOf, schedule_getD _ _ (by omega)]
    exact last.trans (lanesAt_last S.m).symm

end Constructions.FlockTyped

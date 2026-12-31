module

public import Proofs.Constructions.FlockTyped.OpeningHiddenTerminal
public import Proofs.Constructions.FlockTyped.OpeningSuffixLanes

/-! The final query bound for all masked continuations of a prefix. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2] [Extension F]
  (packing : Packing F) (ω : ℕ → F) (low : F → ℕ)

omit [CharP F 2] in
/-- The change to the first query count preserves every weight size. -/
theorem hidden_weight_size (S : Constraints) (b : Batched F F S) (c : OpeningCoins F)
    (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (fit : c.FitAt (hiddenSchedule S.m) S) :
    ∀ l ≤ lastIndex S.m, (weightAt ω low S b c l (fun j => (hiddenSchedule S.m).getD j noLevel)).size =
      2 ^ ((levelOf S.m l).lanes + (levelOf S.m l).cols) := by
  apply weightAt_size_of_rounds ω low S b c h1 h2
  intro l hl
  simp only [lastIndex, length_schedule] at hl
  have hc : l < c.folds.length := by rw [fit.2.1, hiddenSchedule_length]; exact hl
  have h := (fit.2.2.1 l hc).1
  rw [(hiddenSchedule_shape S.m l (by omega)).2.1] at h
  rw [levelOf, schedule_getD _ _ (by omega)]
  simpa [foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hc] using h

/-- Count query blocks with any successful continuation. The prior
claim, weight and recovered word are fixed. The prover chooses its own
terminal word, with no assumption that any continuation succeeds. -/
theorem hidden_queries_last {ι Digest : Type} (coin : Codec F) (bits : ℕ)
    (digest : Codec Digest) (width : ℕ) (elements : List F) (nodup : elements.Nodup)
    (S : Constraints) (rad : ℕ → ℕ) (word : ℕ → List Word) (W : Front F)
    (rounds : List (Wide F)) (A : Wide F)
    (size : W.size = 2 ^ ((levelOf S.m (lastIndex S.m)).lanes + (levelOf S.m (lastIndex S.m)).cols))
    (len : rounds.length = (levelOf S.m (lastIndex S.m)).lanes)
    (hfold : Folds packing ω S rad word (lastIndex S.m) W rounds)
    (hoff : ∀ g, Near packing ω (levelOf S.m (lastIndex S.m)) (rad (lastIndex S.m)) word g →
      A ≠ (foldedAt W rounds g).inner)
    (uniform : ∀ t ≤ (levelOf S.m (lastIndex S.m)).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (c : ι → HiddenCoins F) (r : ι → HiddenResponse Digest F F)
    (same : ∀ x y, (c x).opening.point = (c y).opening.point ∧
      (c x).opening.batch = (c y).opening.batch ∧ (c x).pair = (c y).pair ∧
      (c x).opening.folds = (c y).opening.folds)
    (lanes : ∀ x, (c x).opening.rounds = rounds)
    (order : ∀ x y, (hiddenOpeningPhase coin bits digest width S.m).Follows (c x) (c y) (r x) (r y)) :
    let R := lastIndex S.m
    let Q := slotCount S R
    let K := alphaCount S R
    hits (draws elements (Q + K + 1)) (fun t =>
      ∃ x, (c x).opening.query = toQueryCoins Q K t ∧
        Terminal packing ω low (levelOf S.m R) word W rounds A
          (fun i => (r x).word.getD i 0) (c x).opening.query) ≤
      queriesBound S rad elements.length 1 R := by
  intro R Q K
  have length : ∀ x, (c x).opening.rounds.length = lanesAt S.m (levelsAt S.m - 1) := by
    intro x
    have pos : 0 < levelsAt S.m := by unfold levelsAt; split_ifs <;> omega
    rw [lanes, len, levelOf, lastIndex, length_schedule, schedule_getD _ _ (by omega)]
    rfl
  refine hits_of_some _ _ _ ?_
  rintro _ _ ⟨x, _, _⟩
  refine (hits.mono _ ?_).trans (terminal_count packing ω low elements nodup S rad word W rounds A
    (fun i => (r x).word.getD i 0) hfold hoff (folded_shape _ W rounds size len) uniform)
  rintro t ⟨y, eq, test⟩
  obtain ⟨pt, batch, pair, folds⟩ := same y x
  have fixed := (Prod.mk.inj ((hidden_last_order coin bits digest width S.m _ _ _ _ pt batch pair folds
    (order y x) (length y) (length x)).2 ((lanes y).trans (lanes x).symm))).2
  rw [fixed, eq] at test
  exact test

end Constructions.FlockTyped

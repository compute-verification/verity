module

public import Proofs.Constructions.FlockTyped.ChallengeFields

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Rounds

/-- Each draw fits in one block of `n` field elements. -/
def fitsBlock (n : ℕ) (ts : List Move) : Prop := ∀ w ∈ drawWidths ts, w ≤ n * 128

private theorem fits_append (n : ℕ) (a b : List Move) :
    fitsBlock n (a ++ b) ↔ fitsBlock n a ∧ fitsBlock n b := by
  simp only [fitsBlock, drawWidths_append, List.mem_append, or_imp, forall_and]

private theorem fits_draw (n w : ℕ) (ts : List Move) :
    fitsBlock n (.draw w :: ts) ↔ w ≤ n * 128 ∧ fitsBlock n ts := by
  simp only [fitsBlock, drawWidths, List.forall_mem_cons]

private theorem fits_send (n : ℕ) (ts : List Move) : fitsBlock n (.send :: ts) ↔ fitsBlock n ts := Iff.rfl

private theorem fits_rounds (n k w : ℕ) (h : w ≤ n * 128) : fitsBlock n (rounds k w) := by
  induction k with
  | zero => simp [fitsBlock, show rounds 0 w = [] from rfl, drawWidths]
  | succ k ih =>
    rw [rounds_succ]
    simp only [fitsBlock, drawWidths, List.forall_mem_cons]
    exact ⟨h, ih⟩

private theorem fits_lanes {n : ℕ} (cap : 277 ≤ n) (m l : ℕ) :
    fitsBlock n (laneTurns m l 128) := by
  simp only [fitsBlock, laneTurns, drawWidths, List.forall_mem_cons]
  exact ⟨by omega, fits_rounds n _ _ (by omega)⟩

private theorem query_bound (m l : ℕ) : (levelAt m l).queries ≤ 277 := by
  simp only [levelAt]
  split
  · decide
  · by_cases h : l < queriesAt.length
    · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h, Option.getD_some]
      exact (by decide : ∀ q ∈ queriesAt, q ≤ 277) _ (List.getElem_mem h)
    · simp [List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_gt h)]

private theorem fits_close {n m q : ℕ} (cap : 277 ≤ n) (small : m ≤ 35) (l : ℕ)
    (bound : q ≤ 277) : fitsBlock n (closeTurns q (levelAt m l).cols 128) := by
  have := Nat.log2_le_self (q - 1)
  simp only [fitsBlock, closeTurns, levelAt, drawWidths, List.forall_mem_cons, List.not_mem_nil,
    false_implies, implies_true, and_true]
  omega

private theorem fits_openings {n m : ℕ} (cap : 277 ≤ n) (small : m ≤ 35) :
    fitsBlock n (openingTurns m 128) ∧ fitsBlock n (hiddenOpeningPhase .nothing 128 .nothing 0 m).turns := by
  let ls := List.range' 1 (levelsAt m - 2)
  have folds (ls : List ℕ) : fitsBlock n (ls.flatMap fun l => laneTurns m l 128 ++ foldTurns m l 128) := by
    induction ls with
    | nil => simp [fitsBlock, drawWidths]
    | cons l is ih =>
      rw [List.flatMap_cons, fits_append, fits_append]
      exact ⟨⟨fits_lanes cap m l, fits_close cap small _ (query_bound m l)⟩, ih⟩
  have last : fitsBlock n (lastTurns m 128) := by
    have := query_bound m (levelsAt m - 1)
    have := Nat.log2_le_self ((levelAt m (levelsAt m - 1)).queries - 1)
    simp only [fitsBlock, lastTurns, drawWidths, List.forall_mem_cons, List.not_mem_nil,
      false_implies, implies_true, and_true]
    omega
  constructor
  · change fitsBlock n ([.draw ((m - 7) * 128), .send, .draw 128, .send] ++
      (((List.range (levelsAt m - 1)).flatMap fun l => laneTurns m l 128 ++ foldTurns m l 128) ++
        (laneTurns m (levelsAt m - 1) 128 ++ lastTurns m 128)))
    simp only [fits_append, fits_lanes cap, folds, last, and_true]
    simp [fitsBlock, drawWidths]
    omega
  have hidden : hiddenQueries m ≤ 277 := by unfold hiddenQueries; split_ifs <;> omega
  change fitsBlock n ([.draw ((m - 7) * 128), .send, .draw 128, .send] ++
    (laneTurns m 0 128 ++ ([.send, .draw (2 * 128), .draw (2 * 128)] ++
    (closeTurns (hiddenQueries m) (levelAt m 1).cols 128 ++
    ((ls.flatMap fun l => laneTurns m l 128 ++ foldTurns m l 128) ++
    (laneTurns m (levelsAt m - 1) 128 ++ lastTurns m 128))))))
  simp only [fits_append, fits_lanes cap, fits_close cap small 1 hidden, folds, last, and_true, true_and]
  simp [fitsBlock, drawWidths]
  omega

private theorem fits_front {n : ℕ} (cap : 277 ≤ n) (S : Constraints) (small : S.m ≤ 35) :
    fitsBlock n (frontPhase .nothing 128 S).turns ↔ S.claims ≤ n := by
  simp only [frontPhase, zerocheckPhase, lincheckPhase, ringSwitchPhase, Phase.turns_via,
    Phase.turns_append, Phase.turns_send, Phase.turns_draw, Phase.rounds, Phase.turns_each,
    List.cons_append, List.nil_append, Phase.flatten_rounds]
  simp only [fits_draw, fits_send, fits_append,
    fits_rounds n _ 128 (by omega), fits_rounds n _ (7 * 128) (by omega), true_and]
  simp [fitsBlock, drawWidths]
  omega

private theorem fits_rep {n : ℕ} (cap : 277 ≤ n) (S : Constraints) (small : S.m ≤ 35) :
    fitsBlock n (maskedRepetitionTurns S 128) ↔ S.claims ≤ n := by
  change fitsBlock n ((frontPhase .nothing 128 S).append
    ((hiddenOpeningPhase .nothing 128 .nothing 0 S.m).append
      (innerPhase .nothing 128 .nothing 0))).turns ↔ _
  rw [Phase.turns_append, Phase.turns_append, fits_append, fits_append]
  have inner : fitsBlock n (innerPhase .nothing 128 .nothing 0).turns := by
    change ∀ w ∈ [128, 10 * 128, 128, innerQueries * 128], w ≤ n * 128
    simp [innerQueries]
    omega
  simp only [(fits_openings cap small).2, inner, and_true, fits_front cap S small]

theorem fitsBlock_session {n : ℕ} (cap : 277 ≤ n) (S : Constraints) (small : S.m ≤ 35) (zk : Bool) :
    fitsBlock n (if zk then maskedSessionTurns S 128 else sessionTurns S 128) ↔
      2 + 2 * S.regions.length ≤ n := by
  have plain : fitsBlock n (repetitionTurns S 128) ↔ S.claims ≤ n := by
    rw [repetitionTurns_eq, fits_append, and_iff_left (fits_openings cap small).1]
    exact fits_front cap S small
  cases zk <;>
    simp only [Bool.false_eq_true, ↓reduceIte, sessionTurns_eq, maskedSessionTurns_eq, fits_append,
      fits_rep cap S small, plain] <;>
    unfold Constraints.m at small <;>
    simp [fitsBlock, drawWidths, Constraints.claims] <;> omega

/-- A repetition of the deployed tree has 512 rounds, including the
unused first draw. Fitting those rounds already bounds every field count. -/
theorem fits_deployed (S : Constraints) (small : S.m ≤ 35)
    (room : drawCount (maskedRepetitionTurns S 128) + 1 ≤ 512) :
    fitsBlock 512 (maskedSessionTurns S 128) := by
  rw [show fitsBlock 512 (maskedSessionTurns S 128) ↔ _ from fitsBlock_session (by decide) S small true]
  rw [drawCount_maskedRepetition, drawCount_front, Constraints.claims] at room
  omega

theorem blockFields_le (S : Constraints) (small : S.m ≤ 35)
    (room : drawCount (maskedRepetitionTurns S 128) + 1 ≤ 512) (j : ℕ) :
    blockFields S j ≤ 512 := by
  unfold blockFields
  dsimp only
  split
  · decide
  · let i := usedCount (drawCount (maskedRepetitionTurns S 128)) j
    let ws := drawWidths (maskedSessionTurns S 128)
    change ws.getD i 0 / 128 ≤ 512
    rw [List.getD_eq_getElem?_getD]
    by_cases h : i < ws.length
    · rw [List.getElem?_eq_getElem h, Option.getD_some]
      have := fits_deployed S small room _ (List.getElem_mem h)
      omega
    · simp [List.getElem?_eq_none (Nat.le_of_not_gt h)]

/-- The deployed reader never takes its out-of-range branch on a requested field. -/
theorem requested_field (S : Constraints) (small : S.m ≤ 35)
    (room : drawCount (maskedRepetitionTurns S 128) + 1 ≤ 512) (j : ℕ)
    (b : FlockDeploy.Coin) (i : Fin (blockFields S j)) :
    b.at i.val = b ⟨i.val, by have := blockFields_le S small room j; omega⟩ := by
  have := blockFields_le S small room j
  unfold FlockDeploy.Coin.at
  split <;> first | rfl | omega

end Constructions.FlockTyped.Deployed

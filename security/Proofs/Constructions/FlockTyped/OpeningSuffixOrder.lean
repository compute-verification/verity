module

public import Proofs.Constructions.FlockTyped.OpeningHiddenOrder
public import Proofs.Constructions.FlockTyped.OpeningOrder

/-! The ordinary levels in the masked conversation. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F Digest : Type} (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width m : ℕ)

/-- After the first query batch, the remaining folds follow the
ordinary phase at their original indices. -/
theorem hidden_tail_order (a b : HiddenCoins F) (u v : HiddenResponse Digest F F)
    (point : a.opening.point = b.opening.point) (batch : a.opening.batch = b.opening.batch)
    (pair : a.pair = b.pair) (first : a.opening.folds.head? = b.opening.folds.head?)
    (order : (hiddenOpeningPhase coin bits digest width m).Follows a b u v) :
    (Phase.list (List.range' 1 (levelsAt m - 2)) (foldPhase coin bits digest width m)).Follows
      a.opening.folds.tail b.opening.folds.tail u.folds.tail v.folds.tail := by
  have head : ∀ d, a.opening.folds.headD d = b.opening.folds.headD d := by
    intro d
    rw [List.headD_eq_head?_getD, List.headD_eq_head?_getD, first]
  simp only [hiddenOpeningPhase, Phase.Follows, point, batch, pair, head, true_and, true_implies] at order
  exact order.2.2.2.2.2.1

/-- Fixing the first k ordinary folds leaves the next one free to
adapt only within its own phase. -/
theorem hidden_fold_order (a b : HiddenCoins F) (u v : HiddenResponse Digest F F)
    (point : a.opening.point = b.opening.point) (batch : a.opening.batch = b.opening.batch)
    (pair : a.pair = b.pair) (first : a.opening.folds.head? = b.opening.folds.head?)
    (order : (hiddenOpeningPhase coin bits digest width m).Follows a b u v)
    (k : ℕ) (valid : k < levelsAt m - 2)
    (prior : a.opening.folds.tail.take k = b.opening.folds.tail.take k)
    {c d : FoldCoins F} {f g : Fold Digest F}
    (ca : a.opening.folds[k + 1]? = some c) (cb : b.opening.folds[k + 1]? = some d)
    (fu : u.folds[k + 1]? = some f) (gv : v.folds[k + 1]? = some g) :
    (foldPhase coin bits digest width m (k + 1)).Follows c d f g := by
  refine hidden_tail_order coin bits digest width m a b u v point batch pair first order
    k prior (k + 1) c d f g ?_ ?_ ?_ ?_ ?_
  · rw [List.getElem?_eq_getElem (by simpa using valid)]
    simp [Nat.add_comm]
  all_goals simp only [List.getElem?_tail, ca, cb, fu, gv]

/-- The next cap is sent before either sample point, even if the
remaining messages have the wrong lengths. -/
theorem fold_cap_order (l : ℕ) (c d : FoldCoins F) (f g : Fold Digest F)
    (length : c.rounds.length = lanesAt m l) (lanes : c.rounds = d.rounds)
    (order : (foldPhase coin bits digest width m l).Follows c d f g) :
    f.cap = g.cap := by
  have first := getD_lt (show 0 < c.rounds.length by rw [length]; exact lanesAt_pos m l)
    (⟨c.query.batch, c.query.batch⟩ : Wide F) ⟨d.query.batch, d.query.batch⟩
  have rest : (fun i : Fin (lanesAt m l - 1) =>
      c.rounds.getD (i.val + 1) ⟨c.query.batch, c.query.batch⟩) =
      fun i => c.rounds.getD (i.val + 1) ⟨d.query.batch, d.query.batch⟩ := by
    funext i
    exact getD_lt (by omega) _ _
  simp only [foldPhase, closePhase, Phase.Follows, ← lanes, first, rest, true_implies] at order
  exact (Prod.mk.inj order.2.1).2

end Constructions.FlockTyped

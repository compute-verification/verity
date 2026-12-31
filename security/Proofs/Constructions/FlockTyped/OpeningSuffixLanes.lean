module

public import Proofs.Constructions.FlockTyped.OpeningSuffixOrder
public import Proofs.Constructions.FlockTyped.OpeningLanePrefix

/-! The final word is fixed before the verifier chooses its queries. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F Digest : Type} (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width m : ℕ)

/-- The last lane messages depend on challenges so far. The terminal
word may use all lane challenges, but no query or batching challenge. -/
theorem hidden_last_order (a b : HiddenCoins F) (u v : HiddenResponse Digest F F)
    (point : a.opening.point = b.opening.point) (batch : a.opening.batch = b.opening.batch)
    (pair : a.pair = b.pair) (folds : a.opening.folds = b.opening.folds)
    (order : (hiddenOpeningPhase coin bits digest width m).Follows a b u v)
    (len : a.opening.rounds.length = lanesAt m (levelsAt m - 1))
    (len' : b.opening.rounds.length = lanesAt m (levelsAt m - 1)) :
    (∀ k < lanesAt m (levelsAt m - 1) - 1,
      a.opening.rounds.take (k + 1) = b.opening.rounds.take (k + 1) →
      u.last.getD k u.first = v.last.getD k v.first) ∧
    (a.opening.rounds = b.opening.rounds →
      (u.last.drop (lanesAt m (levelsAt m - 1) - 1), u.word) =
      (v.last.drop (lanesAt m (levelsAt m - 1) - 1), v.word)) := by
  simp only [hiddenOpeningPhase, Phase.Follows, point, batch, pair, folds, true_and, true_implies] at order
  have last := order.2.2.2.2.2.2
  rw [← Nat.sub_add_cancel (lanesAt_pos m (levelsAt m - 1))] at len len'
  obtain ⟨a₀, x, hx⟩ := exists_cons_ofFn len
  obtain ⟨b₀, y, hy⟩ := exists_cons_ofFn len'
  simp only [lastPhase, lanesPhase, Phase.rounds, Phase.Follows, true_and, and_true, implies_true,
    hx, hy, getD_cons, List.getD_cons_zero] at last
  rw [hx, hy]
  constructor
  · intro k hk same
    simp only [List.take_succ_cons, List.cons.injEq, before_take] at same
    exact last.1 same.1 ⟨k, hk⟩ same.2
  · intro same
    obtain ⟨rfl, h⟩ := List.cons.inj same
    exact last.2 (by rw [List.ofFn_injective h])

end Constructions.FlockTyped

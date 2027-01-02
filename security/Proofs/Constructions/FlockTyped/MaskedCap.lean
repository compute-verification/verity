module

public import Proofs.Constructions.FlockTyped.OpeningSuffixOrder

/-! Every cap after the root is fixed by a challenge prefix. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F Digest : Type} {S : Constraints}

/-- The challenges available when sending the cap in fold l.
Neither sample of this fold has yet been drawn. -/
def sameCapPrefix [OfNat F 0] (l : ℕ) (a b : HiddenCoins F) : Prop :=
  a.opening.point = b.opening.point ∧ a.opening.batch = b.opening.batch ∧ a.pair = b.pair ∧
  a.opening.folds.take l = b.opening.folds.take l ∧
  (foldCoinsAt a.opening l).rounds = (foldCoinsAt b.opening l).rounds

/-- No agreement on the current lanes is needed for the order law. -/
theorem hidden_fold_at (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (a b : HiddenCoins F) (u v : HiddenResponse Digest F F)
    (point : a.opening.point = b.opening.point) (batch : a.opening.batch = b.opening.batch)
    (pair : a.pair = b.pair)
    (order : (hiddenOpeningPhase coin bits digest width S.m).Follows a b u v)
    (l : ℕ) (pos : 0 < l) (valid : l < levelsAt S.m - 1)
    (prior : a.opening.folds.take l = b.opening.folds.take l)
    (ia : l < a.opening.folds.length) (ib : l < b.opening.folds.length)
    (iu : l < u.folds.length) (iv : l < v.folds.length) :
    (foldPhase coin bits digest width S.m l).Follows a.opening.folds[l] b.opening.folds[l] u.folds[l] v.folds[l] := by
  cases l with
  | zero => omega
  | succ k =>
    have first : a.opening.folds.head? = b.opening.folds.head? := by
      simpa [List.head?_take] using congrArg List.head? prior
    have tail : a.opening.folds.tail.take k = b.opening.folds.tail.take k := by
      have eq (xs : List (FoldCoins F)) : (xs.take (k + 1)).tail = xs.tail.take k := by
        cases xs <;> simp
      simpa only [eq] using congrArg List.tail prior
    exact hidden_fold_order coin bits digest width S.m a b u v point batch pair first order k
      (by omega) tail (List.getElem?_eq_getElem ia) (List.getElem?_eq_getElem ib)
      (List.getElem?_eq_getElem iu) (List.getElem?_eq_getElem iv)

/-- The blinded first fold and the subsequent ordinary folds agree
on which challenges precede their caps. -/
theorem hidden_cap_order [OfNat F 0] (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (a b : HiddenCoins F) (u v : HiddenResponse Digest F F)
    (fa : a.opening.FitAt (hiddenSchedule S.m) S) (fb : b.opening.FitAt (hiddenSchedule S.m) S)
    (su : u.Shaped S.m) (sv : v.Shaped S.m)
    (order : (hiddenOpeningPhase coin bits digest width S.m).Follows a b u v)
    (l : ℕ) (valid : l < levelsAt S.m - 1) (same : sameCapPrefix l a b) :
    (u.folds.map (·.cap)).getD l [] = (v.folds.map (·.cap)).getD l [] := by
  obtain ⟨point, batch, pair, prior, lanes⟩ := same
  have ia : l < a.opening.folds.length := by rw [fa.2.1, hiddenSchedule_length]; exact valid
  have ib : l < b.opening.folds.length := by rw [fb.2.1, hiddenSchedule_length]; exact valid
  have iu : l < u.folds.length := by rw [su.2.1]; exact valid
  have iv : l < v.folds.length := by rw [sv.2.1]; exact valid
  simp only [foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem ia,
    List.getElem?_eq_getElem ib, Option.getD_some] at lanes
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem iu,
    List.getElem?_eq_getElem iv, Option.map_some, Option.getD_some]
  cases l with
  | zero =>
    exact (hidden_close_order coin bits digest width S.m a b u v u.folds[0] v.folds[0]
      a.opening.folds[0] b.opening.folds[0] (by simp [List.head?_eq_getElem?, iu])
      (by simp [List.head?_eq_getElem?, iv]) (by simp [List.head?_eq_getElem?, ia])
      (by simp [List.head?_eq_getElem?, ib]) point batch lanes pair order).2.2.1
  | succ k =>
    have len := (fa.2.2.1 _ ia).1
    rw [hiddenSchedule_succ S.m k (by omega)] at len
    exact fold_cap_order coin bits digest width S.m (k + 1) _ _ _ _ len lanes
      (hidden_fold_at coin bits digest width (S := S) a b u v point batch pair order
        (k + 1) (by omega) valid prior ia ib iu iv)

end Constructions.FlockTyped

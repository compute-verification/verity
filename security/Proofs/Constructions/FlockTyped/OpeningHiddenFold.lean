module

public import Proofs.Constructions.FlockTyped.OpeningHiddenLanes
public import Proofs.Constructions.FlockTyped.OpeningHiddenSound
import Proofs.Constructions.FlockTyped.FrontCount
import Proofs.Constructions.FlockTyped.Counts.Prefix
import security.Proofs.Finite

/-! The first fold in masked Flock. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- For a fixed candidate and fixed masking words, a false initial
sum becomes correct after the lanes and the hand-over on at most
(2n + 1)/Q of the draws. The reference responses only serve to express
the order of the messages. Later messages may depend on all draws. -/
theorem hits_hidden_fold {F Digest : Type} [Field F] [CharP F 2] [Extension F] [IsDomain (Wide F)]
    {S : Constraints} (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (xs : List (Wide F)) (nd : xs.Nodup) (n : ℕ) (count : n = lanesAt S.m 0) (pos : 0 < n)
    (f : Front F) (size : 2 ^ n ∣ f.size) (u v : ℕ → Wide F) (h : Fin (padCount S) → F) (T : F)
    (c : (Fin n → Wide F) → HiddenCoins F) (m : (Fin n → Wide F) → MaskedMessages Digest F F S)
    (coins : ∀ x, (c x).opening.lanes0 = List.ofFn x)
    (points : ∀ x y, (c x).opening.point = (c y).opening.point)
    (batch : ∀ x y, (c x).opening.batch = (c y).opening.batch)
    (shape : ∀ x, (m x).opening.Shaped S.m)
    (order : ∀ x y, (hiddenOpeningPhase coin bits digest width S.m).Follows
      (c x) (c y) (m x).opening (m y).opening) :
    let lanes := draws xs n
    let pairs := Transfer.pairs xs xs
    hits (Transfer.pairs lanes pairs) (fun (x, p) =>
      let k := (c x).opening
      let g := halveAll (List.ofFn x) f
      ∃ a : MaskedMessages Digest F F S,
        let r := (cover h a).opening
        a.opening.Shaped S.m ∧
        (hiddenOpeningPhase coin bits digest width S.m).Follows ⟨k, p⟩ (c x) a.opening (m x).opening ∧
        (begin T r.value r.first k.point k.batch).claim.1 ≠ f.inner ∧
        Hold (handOver (laneClaim T r k) r.handOver p) ∧
        r.handOver.blinded = ({ g with word := fun y => g.word y + u y * p.1 + v y * p.2 } : Front F).inner)
      ≤ (2 * n + 1) * xs.length ^ (n + 1) := by
  intro lanes pairs
  let bad := fun x =>
    let k := (c x).opening
    let r := (cover h (m x)).opening
    (begin T r.value r.first k.point k.batch).claim.1 ≠ f.inner ∧
      laneClaim T r k = (halveAll (List.ofFn x) f).inner
  have early : hits lanes bad ≤ n * (2 * xs.length ^ (n - 1)) :=
    hits_hidden_lanes coin bits digest width xs nd n count pos f size h T c m coins points batch shape order
  rw [← Nat.mul_one (hits _ _)]
  refine (prefix_bound lanes pairs _ bad _ xs.length 1
    ((hits.mono _ fun _ h => h.1).trans early) ?_).trans ?_
  rotate_left
  · unfold lanes pairs
    rw [length_pairs, length_draws]
    obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero pos.ne'
    simp only [Nat.succ_sub_one, pow_succ]
    exact le_of_eq (by ring)
  intro x no
  rw [Nat.mul_one]
  refine (hits.mono _ ?_).trans (hits_hidden_pair coin bits digest width xs nd (halveAll (List.ofFn x) f)
    u v (c x).opening (c x).pair (m x) (shape x) h T)
  intro p hp
  obtain ⟨a, sa, ord, off, held, truth⟩ := hp
  refine ⟨a, sa, ord, ?_, held, truth⟩
  intro eq
  have same := hidden_lane_order coin bits digest width ⟨(c x).opening, p⟩ (c x) rfl rfl a (m x) sa (shape x) ord h
  have claim := (handOver_fixed coin bits digest width (c x).opening p (c x).pair a (m x) sa (shape x) ord h T).1
  apply no
  refine ⟨?_, claim.symm.trans eq⟩
  rw [← same.1, ← same.2.1]
  exact off

end Constructions.FlockTyped

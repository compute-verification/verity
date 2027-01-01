module

public import Proofs.Constructions.FlockTyped.OpeningHiddenBound
public import Proofs.Constructions.FlockTyped.OpeningHiddenSample
import Proofs.Constructions.FlockTyped.Counts.Prefix
import Proofs.Constructions.FlockTyped.OpeningLanesSum
import security.Proofs.Finite

/-! A false batched claim through sampling, folding and blinding. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Constructions.Common FlockSoundness FlockSoundness.Model
open _root_.Flock (F128)
open FlockSoundness.Refine (fOf)

/-- At any fixed opening point, a claim false for all padded candidates
survives up to the next table with at most one additional bad batching
challenge per candidate. Later responses may depend on every prior draw. -/
theorem hidden_start_bound {Digest : Type} {S : Constraints}
    (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (lv : Level) (hd : lv.d ≤ 40) (cols : lv.cols + 1 ≤ lv.d) (hy : lv.tPad ≤ 2 ^ lv.cols)
    (hk : 1 < 2 ^ lv.cols + lv.tPad) (hr : 0 < (modelLevel lv).padRadius lv.tPad)
    (radius : ℕ) (within : (radius : ℝ) ≤ 2 ^ lv.d * (modelLevel lv).padRadius lv.tPad)
    (xs : List (Wide F128)) (nd : xs.Nodup) (count : lv.lanes = lanesAt S.m 0) (pos : 0 < lv.lanes)
    (h7 : 7 ≤ S.m) (dims : S.m - 7 = lv.lanes + lv.cols)
    (elements : List F128) (uniq : elements.Nodup) (b : Batched F128 F128 S)
    (padding : F128) (word : ℕ → List Word) (rep : ℕ) (h : Fin (padCount S) → F128)
    (c : F128 → (Fin lv.lanes → Wide F128) → HiddenCoins F128)
    (m : F128 → (Fin lv.lanes → Wide F128) → MaskedMessages Digest F128 F128 S)
    (len : (c 0 0).opening.point.length = S.m - 7)
    (coins : ∀ β x, (c β x).opening.lanes0 = List.ofFn x)
    (points : ∀ β x, (c β x).opening.point = (c 0 0).opening.point)
    (batch : ∀ β x, (c β x).opening.batch = β)
    (shape : ∀ β x, (m β x).opening.Shaped S.m)
    (order : ∀ β x y, (hiddenOpeningPhase coin bits digest width S.m).Follows
      (c β x) (c β y) (m β x).opening (m β y).opening) :
    let l := modelLevel lv
    let candidates := padList execArith l lv.tPad lv.lanes 2 rep (laneTable word)
    let trials := Transfer.pairs (draws xs lv.lanes) (Transfer.pairs xs xs)
    (∀ M ∈ candidates, ¬ b.Holds packing.pack
      (unpackTable packing S (tableOf (padWit (fOf padding) M)))) →
    hits (Transfer.pairs elements trials) (fun (β, x, p) =>
      let k := (c β x).opening
      let W := weightAt omega low S b k 0
      let rs := List.ofFn x
      ∃ (a : MaskedMessages Digest F128 F128 S) (u : ℕ → F128),
        let r := (cover h a).opening
        a.opening.Shaped S.m ∧
        (∀ γ y, (hiddenOpeningPhase coin bits digest width S.m).Follows
          ⟨k, p⟩ (c γ y) a.opening (m γ y).opening) ∧
        Hold (handOver (laneClaim b.total r k) r.handOver p) ∧
        r.handOver.blinded = ((W.rounds true rs).1.withTable u).inner ∧
        r.handOver.padding.length = lv.tPad ∧
        hits (List.range (2 ^ lv.d)) (fun j =>
          (word j).length ≠ 2 ^ lv.lanes + extraLanes ∨
          hiddenFold packing omega padding lv rep p r.handOver.padding rs word j ≠ encodeAt omega lv u j) ≤ radius) ≤
      l.padListBound lv.tPad * trials.length + elements.length *
      (((2 ^ lv.lanes + 1) * ⌊l.padMcaA lv.tPad⌋₊ +
        l.padListBound lv.tPad * (2 * lv.lanes + 1)) * xs.length ^ (lv.lanes + 1)) := by
  intro l candidates trials off
  have room : 2 ^ lv.cols + lv.tPad ≤ 2 ^ lv.d := by
    have hp := Nat.pow_le_pow_right (n := 2) (by decide) cols
    rw [pow_succ] at hp
    omega
  have early := hidden_first_sample h7 coin bits digest width lv hd room padding word rep
    elements uniq b h (c 0 0) len (m 0 0) off
  apply Nat.le_of_mul_le_mul_right _ (by decide : 0 < 1)
  rw [Nat.add_mul, Nat.mul_one (elements.length * _)]
  refine prefix_bound elements trials _ _ _ _ 1 ((hits.mono _ fun _ e => e.1).trans early) ?_
  intro β no
  rw [Nat.mul_one]
  let W := weightAt omega low S b (c β 0).opening 0
  have size : W.size = 2 ^ lv.lanes * 2 ^ lv.cols := by
    simp only [W, weightAt, firstFront, initialFront, Front.tabled_eq, dims, pow_add]
  refine (hits.mono _ ?_).trans (hidden_fold_bound coin bits digest width lv hd cols hy hk hr
    radius within xs nd count pos W size padding word rep h b.total (c β) (m β) (coins β)
    (fun x y => (points β x).trans (points β y).symm)
    (fun x y => (batch β x).trans (batch β y).symm) (shape β) (order β))
  rintro ⟨x, p⟩ ⟨a, u, sa, ord, held, eq, plen, near⟩
  have same : weightAt omega low S b (c β x).opening 0 = W := by
    simp only [W, weightAt, firstFront, initialFront, points, batch]
  rw [same] at eq
  refine ⟨a, u, sa, ord β x, ?_, held, eq, plen, near⟩
  intro M mem matchClaim
  apply no
  refine ⟨a, ⟨(c β x).opening, p⟩, points β x, batch β x, ord 0 0, M, mem, ?_⟩
  rw [same]
  exact matchClaim

end Constructions.FlockTyped.Deployed

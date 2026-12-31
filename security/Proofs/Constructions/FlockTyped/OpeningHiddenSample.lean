module

public import Proofs.Constructions.FlockTyped.OpeningFirstSample
public import Proofs.Constructions.FlockTyped.OpeningHiddenMisses
public import Proofs.Constructions.FlockTyped.MaskedStrategy

/-! The first sample, before the masked lane challenges. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Finset

/-- Before the batching challenge only the point is public to the
prover in this phase. Its value, unmasked at fixed pads, is fixed. -/
theorem hidden_value_fixed {F Digest : Type} [Add F] {S : Constraints}
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (c c' : HiddenCoins F) (p : c.opening.point = c'.opening.point)
    (len : c'.opening.point.length = S.m - 7)
    (m n : MaskedMessages Digest F F S)
    (order : (hiddenOpeningPhase coin bits digest width S.m).Follows c c' m.opening n.opening)
    (h : Fin (padCount S) → F) :
    (cover h m).opening.value = (cover h n).opening.value := by
  simp only [hiddenOpeningPhase, Phase.Follows, p, true_implies, true_and] at order
  have value := (order (by
    funext i
    have hi : i.val < c'.opening.point.length := by rw [len]; exact i.isLt
    simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi])).1
  simp only [cover, MaskedMessages.over, HiddenResponse.over, value]

/-- A false batched claim becomes true for a fixed table at at most
one challenge. No restriction on messages sent after the value. -/
theorem first_sample_off {F : Type} [Field F] [CharP F 2] [Extension F] {S : Constraints}
    (packing : Packing F) (pack_bit : ∀ e, packing.pack (packing.bit e) = e)
    (ω : ℕ → F) (low : F → ℕ) (elements : List F) (nd : elements.Nodup) (h7 : 7 ≤ S.m)
    (b : Batched F F S) (z : List F) (value : F) (g : ℕ → F)
    (off : ¬ b.Holds packing.pack (unpackTable packing S g)) :
    hits elements (fun β => ∃ (c : OpeningCoins F) (first : Said F),
      c.point = z ∧ c.batch = β ∧
      (begin b.total value first c.point c.batch).claim.1 = ((weightAt ω low S b c 0).withTable g).inner) ≤ 1 := by
  let A : Wide F := ⟨b.total, Sent.zero F⟩
  let u : Wide F := ⟨value, Sent.zero F⟩
  let B := ∑ y ∈ range (2 ^ (S.m - 7)), Wide.ofE (g y) *
    Wide.ofE (if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
  let v := ∑ y ∈ range (2 ^ (S.m - 7)), Wide.ofE (g y) * Wide.ofE (eqList z y)
  have apart : B ≠ A := by
    intro eq
    refine holds_unpackTable packing S h7 pack_bit b g off ?_
    have same := congrArg Wide.c0 eq
    simp only [B, A, sum_c0, wide_mul, wide_ofE, mul_zero, add_zero] at same
    simpa [sent_zero] using same
  refine (hits.mono _ ?_).trans (hits_batch_off elements nd A B u v apart)
  rintro β ⟨c, first, point, batch, same⟩
  rw [first_inner, point, batch] at same
  exact same

namespace Deployed
open FlockSoundness FlockSoundness.Model
open _root_.Flock (F128)
open FlockSoundness.Refine (fOf)

/-- At a fixed point, if no padded candidate satisfies the original
claim, the batching challenge puts some candidate on the claim at
most once per candidate. The value may depend on the point. -/
theorem hidden_first_sample {Digest : Type} {S : Constraints} (h7 : 7 ≤ S.m)
    (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (lv : Level) (hd : lv.d ≤ 40) (room : 2 ^ lv.cols + lv.tPad ≤ 2 ^ lv.d)
    (padding : F128) (word : ℕ → List Word) (rep : ℕ)
    (elements : List F128) (nd : elements.Nodup) (b : Batched F128 F128 S)
    (h : Fin (padCount S) → F128) (q : HiddenCoins F128)
    (len : q.opening.point.length = S.m - 7) (n : MaskedMessages Digest F128 F128 S) :
    let l := modelLevel lv
    let candidates := padList execArith l lv.tPad lv.lanes 2 rep (laneTable word)
    let table := fun M => tableOf (padWit (k0 := lv.lanes) (e := 2) (cols := lv.cols)
      (t := lv.tPad) (fOf padding) M)
    (∀ M ∈ candidates, ¬ b.Holds packing.pack (unpackTable packing S (table M))) →
    hits elements (fun β =>
      ∃ (m : MaskedMessages Digest F128 F128 S) (c : HiddenCoins F128),
        let r := (cover h m).opening
        c.opening.point = q.opening.point ∧ c.opening.batch = β ∧
        (hiddenOpeningPhase coin bits digest width S.m).Follows c q m.opening n.opening ∧
        ∃ M ∈ candidates, (begin b.total r.value r.first c.opening.point c.opening.batch).claim.1 =
          ((weightAt omega low S b c.opening 0).withTable (table M)).inner) ≤ l.padListBound lv.tPad := by
  intro l candidates table off
  let event := fun M (β : F128) => ∃ (c : OpeningCoins F128) (first : Said F128),
    c.point = q.opening.point ∧ c.batch = β ∧
    (begin b.total (cover h n).opening.value first c.point c.batch).claim.1 =
      ((weightAt omega low S b c 0).withTable (table M)).inner
  have each := hits.union elements candidates.toList event (fun _ => 1) fun M mem =>
    first_sample_off packing packing_facts.pack_bit omega low elements nd h7 b q.opening.point
      (cover h n).opening.value (table M) (off M (mem_toList.mp mem))
  rw [Verity.sum_const, Nat.mul_one, length_toList] at each
  refine (hits.mono _ ?_).trans (each.trans (hidden_list_bound lv hd room rep word))
  rintro β ⟨m, c, p, bc, order, M, mem, eq⟩
  refine ⟨M, mem_toList.mpr mem, c.opening, (cover h m).opening.first, p, bc, ?_⟩
  rw [← hidden_value_fixed coin bits digest width c q p len m n order h]
  exact eq

end Deployed
end Constructions.FlockTyped

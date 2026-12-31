module

public import Proofs.Constructions.FlockTyped.MaskedBlocks

/-! Vary the batch, first lanes and blinding pair together. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F : Type} (elements : List F) (S : Constraints)

/-- Challenges in the first masked fold, in order of delivery. -/
def startDraws :=
  let xs := wides elements
  Transfer.pairs elements (Transfer.pairs (draws xs (hiddenLevel0 S.m).lanes) (Transfer.pairs xs xs))

/-- At fixed front and opening point, move the subsequent samples and
queries before the batch and lanes. Keep the blinding pair in the block. -/
theorem masked_start_blocks [OfNat F 0] :
    InBlocks (maskedDraws elements S) (startDraws elements S) fun f =>
      (∀ t u, ((f t).plain.zerocheck, (f t).plain.lincheck, (f t).plain.ringSwitch,
        (f t).plain.opening.point) = ((f u).plain.zerocheck, (f u).plain.lincheck,
        (f u).plain.ringSwitch, (f u).plain.opening.point) ∧ ((f t).Fit → (f u).Fit)) ∧
      ∀ t, (f t).plain.opening.batch = t.1 ∧ (f t).plain.opening.lanes0 = List.ofFn t.2.1 ∧
        (f t).pair = t.2.2 ∧ ∀ p, (f (t.1, t.2.1, p)).plain.opening = (f t).plain.opening := by
  have lt : 0 < (hiddenSchedule S.m).length - 1 := by
    rw [hiddenSchedule_length]
    have := levelsAt_ge S.m
    omega
  unfold maskedDraws everyRepetition laterDraws
  rw [opening_at_cap elements _ S 0 lt]
  simp only [beforeCap, List.range_zero, List.map_nil, vectors, List.flatMap_singleton,
    List.flatMap_assoc, List.flatMap_map, List.map_flatMap, List.map_map, Function.comp_def]
  iterate 4 refine InBlocks.flatMap fun _ _ => ?_
  rename_i z _ l _ r _ p _
  let xs := wides elements
  let lanes := draws xs (hiddenLevel0 S.m).lanes
  let pairs := Transfer.pairs xs xs
  let later := afterCap elements (hiddenSchedule S.m) 0
  let put := fun (t : F × (Fin (hiddenLevel0 S.m).lanes → Wide F)) y q i =>
    (⟨⟨z, l, r, joinAtCap (p, t.1, [], List.ofFn t.2) y⟩, q, i⟩ : MaskedCoins F S)
  let rest := fun t y => pairs.flatMap fun q => (everyInner elements).map (put t y q)
  have perm := flatMap_exchange (Transfer.pairs elements lanes) later rest
  refine InBlocks.perm (ys := later.flatMap fun y =>
    (Transfer.pairs elements lanes).flatMap fun t => rest t y) ?_ ?_
  · simpa only [rest, put, lanes, pairs, xs, later, hiddenLevel0, Transfer.pairs, seqs_draws,
      List.flatMap_assoc, List.flatMap_map, List.map_flatMap, List.map_map, Function.comp_def] using perm
  · refine InBlocks.flatMap fun y _ => ?_
    have eq : ((Transfer.pairs elements lanes).flatMap fun t => rest t y) =
        (startDraws elements S).flatMap fun t =>
          (everyInner elements).map (put (t.1, t.2.1) y t.2.2) := by
      simp only [rest, pairs, startDraws, xs, lanes, Transfer.pairs, List.flatMap_assoc, List.flatMap_map,
        List.map_flatMap, List.map_map, Function.comp_def]
    rw [eq]
    refine InBlocks.swap ?_
    intro i _
    refine ⟨fun t u => ⟨rfl, ?_⟩, fun t => ⟨rfl, rfl, rfl, fun _ => rfl⟩⟩
    rintro ⟨⟨point, len, folds, last⟩, inner⟩
    refine ⟨⟨point, len, ?_, last⟩, inner⟩
    rintro (_ | j) hj
    · exact ⟨List.length_ofFn, (folds 0 hj).2⟩
    · exact folds (j + 1) hj

end Constructions.FlockTyped

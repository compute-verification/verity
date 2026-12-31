module

public import Proofs.Constructions.FlockTyped.OpeningCapDraws
public import Proofs.Constructions.FlockTyped.MaskedLaterRows
public import Proofs.Constructions.FlockTyped.MaskedCompleteness

/-! The actual masked session as prefixes and continuations of a cap. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F : Type} [OfNat F 0] (elements : List F) (S : Constraints) (l : ℕ)

/-- Move the blinding pair ahead of the suffix in the enumeration.
This is a permutation of draws, even for repeated field elements. -/
theorem masked_at_cap (valid : l < levelsAt S.m - 1) :
    ∃ (P : Type) (Q : Type) (xs : List P) (ys : List Q) (join : P → Q → MaskedCoins F S),
      Splits (maskedDraws elements S) xs ys join ∧
      ∀ x ∈ xs, ∀ y z,
        let a := join x y
        let b := join x z
        (a.plain.zerocheck, a.plain.lincheck, a.plain.ringSwitch) =
          (b.plain.zerocheck, b.plain.lincheck, b.plain.ringSwitch) ∧
        sameCapPrefix l a.opening b.opening := by
  let sch := hiddenSchedule S.m
  let pairs := Transfer.pairs (wides elements) (wides elements)
  let pre := (zerocheckDraws elements S).flatMap fun z =>
    (lincheckDraws elements S).flatMap fun r => (ringSwitchDraws elements S).flatMap fun t =>
      (beforeCap elements sch S l).flatMap fun x => pairs.map fun p => (z, r, t, x, p)
  let post := Transfer.pairs (afterCap elements sch l) (everyInner elements)
  refine ⟨_, _, pre, post, fun (z, r, t, x, p) (y, i) => ⟨⟨z, r, t, joinAtCap x y⟩, p, i⟩, ?_, ?_⟩
  · have cut := opening_at_cap elements sch S l (by rw [length_hiddenSchedule]; exact valid)
    unfold Splits maskedDraws everyRepetition laterDraws
    rw [cut]
    simp only [pre, post, pairs, Transfer.pairs, List.map_flatMap, List.flatMap_assoc,
      List.flatMap_map, List.map_map, Function.comp_def]
    iterate 4 refine List.Perm.flatMap_left _ fun _ _ => ?_
    rename_i z _ b _ t _ x _
    simpa only [pairs, Transfer.pairs, List.flatMap_assoc, List.flatMap_map, Function.comp_def] using
      flatMap_exchange (afterCap elements sch l) pairs (fun y p => (everyInner elements).map fun i =>
        (⟨⟨z, b, t, joinAtCap x y⟩, p, i⟩ : MaskedCoins F S))
  · intro x hx y z
    simp only [pre, List.mem_flatMap, List.mem_map] at hx
    obtain ⟨a, _, b, _, c, _, x, hx, p, _, rfl⟩ := hx
    exact ⟨rfl, joined_cap_prefix elements sch S l p x hx y.1 z.1⟩

/-- At every cap of either repetition, the deployed challenge list
splits into prefixes and independent continuations. The first repetition
does not fix any challenges from the second one. -/
theorem masked_session_at_cap (second : Bool) (valid : l < levelsAt S.m - 1) :
    ∃ (P : Type) (Q : Type) (xs : List P) (ys : List Q) (join : P → Q → MaskedSessionCoins F S),
      Splits (everyMaskedSession elements S) xs ys join ∧
      ∀ x ∈ xs, ∀ y z, sameSessionPrefix second l (join x y) (join x z) := by
  obtain ⟨P, Q, xs, ys, join, split, same⟩ := masked_at_cap elements S l valid
  let pts := draws (draws elements (24 + S.blocksLog)) 2
  let reps := maskedDraws elements S
  cases second with
  | false =>
    refine ⟨_, _, Transfer.pairs pts xs, Transfer.pairs ys reps,
      fun (p, x) (y, b) => ⟨p, join x y, b⟩, ?_, ?_⟩
    · unfold Splits everyMaskedSession
      simp only [pts, reps, Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map,
        List.map_map, Function.comp_def]
      refine List.Perm.flatMap_left _ fun p _ => ?_
      have h := split.flatMap_right fun a => reps.map fun b => (⟨p, a, b⟩ : MaskedSessionCoins F S)
      simpa only [pts, reps, Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map,
        List.map_map, Function.comp_def] using h
    · rintro ⟨p, x⟩ hx ⟨y, b⟩ ⟨z, d⟩
      exact ⟨rfl, by simp, same x (mem_pairs.mp hx).2 y z⟩
  | true =>
    refine ⟨_, _, Transfer.pairs pts (Transfer.pairs reps xs), ys,
      fun (p, a, x) y => ⟨p, a, join x y⟩, ?_, ?_⟩
    · unfold Splits everyMaskedSession
      simp only [pts, reps, Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map,
        List.map_map, Function.comp_def]
      refine List.Perm.flatMap_left _ fun p _ => List.Perm.flatMap_left _ fun a _ => ?_
      simpa only [Transfer.pairs, List.map_flatMap, List.map_map, Function.comp_def] using
        split.map (fun b => (⟨p, a, b⟩ : MaskedSessionCoins F S))
    · rintro ⟨p, a, x⟩ hx y z
      exact ⟨rfl, fun _ => rfl, same x (mem_pairs.mp (mem_pairs.mp hx).2).2 y z⟩

end Constructions.FlockTyped

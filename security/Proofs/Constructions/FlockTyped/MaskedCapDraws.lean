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
    ∃ (P : Type) (Q : Type) (xs : List P) (ys : List Q) (join : P → Q → MaskedCoins F S)
      (read : MaskedCoins F S → P),
      Splits (maskedDraws elements S) xs ys join ∧
      (∀ x ∈ xs, ∀ y, read (join x y) = x) ∧
      ∀ a b, read a = read b ↔
        (a.plain.zerocheck, a.plain.lincheck, a.plain.ringSwitch) =
          (b.plain.zerocheck, b.plain.lincheck, b.plain.ringSwitch) ∧
        sameCapPrefix l a.opening b.opening := by
  let sch := hiddenSchedule S.m
  let pairs := Transfer.pairs (wides elements) (wides elements)
  let pre := (zerocheckDraws elements S).flatMap fun z =>
    (lincheckDraws elements S).flatMap fun r => (ringSwitchDraws elements S).flatMap fun t =>
      (beforeCap elements sch S l).flatMap fun x => pairs.map fun p => (z, r, t, x, p)
  let post := Transfer.pairs (afterCap elements sch l) (everyInner elements)
  refine ⟨_, _, pre, post, fun (z, r, t, x, p) (y, i) => ⟨⟨z, r, t, joinAtCap x y⟩, p, i⟩,
    fun a => (a.plain.zerocheck, a.plain.lincheck, a.plain.ringSwitch,
      openingPrefix l a.plain.opening, a.pair), ?_, ?_, ?_⟩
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
  · intro x hx y
    simp only [pre, List.mem_flatMap, List.mem_map] at hx
    obtain ⟨a, _, b, _, c, _, x, hx, p, _, rfl⟩ := hx
    rcases y with ⟨y, i⟩
    simp only [joined_cap_prefix elements sch S l x hx y]
  · intro a b
    simp only [Prod.mk.injEq, openingPrefix, sameCapPrefix, MaskedCoins.opening]
    tauto

/-- At every cap of either repetition, the deployed challenge list
splits into prefixes and independent continuations. The first repetition
does not fix any challenges from the second one. -/
theorem masked_session_at_cap (second : Bool) (valid : l < levelsAt S.m - 1) :
    ∃ (P : Type) (Q : Type) (xs : List P) (ys : List Q) (join : P → Q → MaskedSessionCoins F S)
      (read : MaskedSessionCoins F S → P),
      Splits (everyMaskedSession elements S) xs ys join ∧
      (∀ x ∈ xs, ∀ y, read (join x y) = x) ∧
      ∀ a b, read a = read b ↔ sameSessionPrefix second l a b := by
  obtain ⟨P, Q, xs, ys, join, read, split, back, same⟩ := masked_at_cap elements S l valid
  let pts := draws (draws elements (24 + S.blocksLog)) 2
  let reps := maskedDraws elements S
  cases second with
  | false =>
    refine ⟨_, _, Transfer.pairs pts xs, Transfer.pairs ys reps,
      fun (p, x) (y, b) => ⟨p, join x y, b⟩, fun c => (c.points, read c.first), ?_, ?_, ?_⟩
    · unfold Splits everyMaskedSession
      simp only [pts, reps, Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map,
        List.map_map, Function.comp_def]
      refine List.Perm.flatMap_left _ fun p _ => ?_
      have h := split.flatMap_right fun a => reps.map fun b => (⟨p, a, b⟩ : MaskedSessionCoins F S)
      simpa only [pts, reps, Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map,
        List.map_map, Function.comp_def] using h
    · rintro ⟨p, x⟩ hx ⟨y, b⟩
      exact congrArg (Prod.mk p) (back x (mem_pairs.mp hx).2 y)
    · intro a b
      simp [sameSessionPrefix, same]
  | true =>
    refine ⟨_, _, Transfer.pairs pts (Transfer.pairs reps xs), ys,
      fun (p, a, x) y => ⟨p, a, join x y⟩, fun c => (c.points, c.first, read c.second), ?_, ?_, ?_⟩
    · unfold Splits everyMaskedSession
      simp only [pts, reps, Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map,
        List.map_map, Function.comp_def]
      refine List.Perm.flatMap_left _ fun p _ => List.Perm.flatMap_left _ fun a _ => ?_
      simpa only [Transfer.pairs, List.map_flatMap, List.map_map, Function.comp_def] using
        split.map (fun b => (⟨p, a, b⟩ : MaskedSessionCoins F S))
    · rintro ⟨p, a, x⟩ hx y
      exact congrArg (fun t => (p, a, t)) (back x (mem_pairs.mp (mem_pairs.mp hx).2).2 y)
    · intro a b
      simp [sameSessionPrefix, same]

end Constructions.FlockTyped

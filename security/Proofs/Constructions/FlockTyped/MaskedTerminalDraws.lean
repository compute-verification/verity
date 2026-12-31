module

public import Proofs.Constructions.FlockTyped.OpeningQueryDraws
public import Proofs.Constructions.FlockTyped.MaskedCapDraws

/-! The final query block of either masked repetition. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F : Type} {S : Constraints}

/-- Replace exactly the final query of one repetition. -/
def withTerminal (c : MaskedCoins F S) (q : QueryCoins F) : MaskedCoins F S :=
  { c with plain := { c.plain with opening := { c.plain.opening with query := q } } }

def sessionTerminal (second : Bool) (c : MaskedSessionCoins F S) (q : QueryCoins F) :
    MaskedSessionCoins F S :=
  if second then { c with second := withTerminal c.second q }
  else { c with first := withTerminal c.first q }

variable [OfNat F 0] (elements : List F) (S : Constraints)

/-- Fix all other challenges. The last query is drawn independently,
including of the challenges used later by the inner argument. -/
theorem masked_terminal_split :
    let Q := slotCount S (lastIndex S.m)
    let K := alphaCount S (lastIndex S.m)
    ∃ xs, Splits (maskedDraws elements S) xs (draws elements (Q + K + 1))
      fun c t => withTerminal c (toQueryCoins Q K t) := by
  intro Q K
  let sch := hiddenSchedule S.m
  let R := sch.length - 1
  let lv := sch.getD R noLevel
  have len : sch.length = levelsAt S.m := hiddenSchedule_length _
  have pos := levelsAt_ge S.m
  have eq : lv = levelOf S.m (lastIndex S.m) := by
    have idx : lastIndex S.m = R := by simp [lastIndex, length_schedule, R, len]
    have lt : R < levelsAt S.m := by unfold R; omega
    have ne : R ≠ 0 := by unfold R; omega
    unfold lv sch
    rw [hiddenSchedule_getD _ _ lt, ite_eq_right ne, idx, levelOf, schedule_getD _ _ lt]
  have block := everyQuery_draws elements lv Q K
    (by rw [eq]; exact Deployed.slots_length _) (by rw [eq])
  let pairs := Transfer.pairs (wides elements) (wides elements)
  let rest := Transfer.pairs pairs (everyInner elements)
  let xs := (zerocheckDraws elements S).flatMap fun z =>
    (lincheckDraws elements S).flatMap fun l => (ringSwitchDraws elements S).flatMap fun r =>
    (seqs elements (S.m - 7)).flatMap fun p => elements.flatMap fun b =>
    (vectors ((List.range R).map (foldChoices elements sch))).flatMap fun f =>
    (seqs (wides elements) 4).flatMap fun a => rest.map fun y =>
      (⟨⟨z, l, r, ⟨p, b, f, a, ⟨[], [], 0⟩⟩⟩, y.1, y.2⟩ : MaskedCoins F S)
  refine ⟨xs, ?_⟩
  unfold Splits maskedDraws everyRepetition laterDraws everyOpening
  dsimp only [lv, R, sch] at block
  rw [block]
  simp only [xs, rest, pairs, Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map,
    List.map_map, Function.comp_def]
  iterate 7 refine List.Perm.flatMap_left _ fun _ _ => ?_
  rename_i z _ l _ r _ p _ b _ f _ a _
  simpa only [rest, pairs, Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map,
    List.map_map, Function.comp_def, withTerminal] using
    flatMap_map_swap (fun t y =>
      (⟨⟨z, l, r, ⟨p, b, f, a, toQueryCoins Q K t⟩⟩, y.1, y.2⟩ : MaskedCoins F S))
      (draws elements (Q + K + 1)) rest


/-- In either repetition isolate exactly one query block. For the
first repetition, exchange that block with the entire second draw. -/
theorem session_terminal_split (second : Bool) :
    let Q := slotCount S (lastIndex S.m)
    let K := alphaCount S (lastIndex S.m)
    ∃ xs, Splits (everyMaskedSession elements S) xs (draws elements (Q + K + 1))
      fun c t => sessionTerminal second c (toQueryCoins Q K t) := by
  intro Q K
  obtain ⟨xs, split⟩ := masked_terminal_split elements S
  let pts := draws (draws elements (24 + S.blocksLog)) 2
  let reps := maskedDraws elements S
  let mk := fun (as bs : List (MaskedCoins F S)) => pts.flatMap fun p =>
    as.flatMap fun a => bs.map fun b => (⟨p, a, b⟩ : MaskedSessionCoins F S)
  cases second with
  | false =>
    refine ⟨mk xs reps, ?_⟩
    unfold Splits everyMaskedSession
    simp only [mk, pts, Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map,
      List.map_map, Function.comp_def]
    refine List.Perm.flatMap_left _ fun p _ => ?_
    refine (split.flatMap_right fun a => reps.map fun b => (⟨p, a, b⟩ : MaskedSessionCoins F S)).trans ?_
    simp only [Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map, List.map_map,
      Function.comp_def]
    refine List.Perm.flatMap_left _ fun a _ => ?_
    exact flatMap_map_swap (fun t b =>
      (⟨p, withTerminal a (toQueryCoins Q K t), b⟩ : MaskedSessionCoins F S))
      (draws elements (Q + K + 1)) reps
  | true =>
    refine ⟨mk reps xs, ?_⟩
    unfold Splits everyMaskedSession
    simp only [mk, pts, Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map,
      List.map_map, Function.comp_def]
    refine List.Perm.flatMap_left _ fun p _ => List.Perm.flatMap_left _ fun a _ => ?_
    simpa only [Transfer.pairs, List.map_flatMap, List.map_map, Function.comp_def, sessionTerminal,
      ↓reduceIte] using split.map fun b => (⟨p, a, b⟩ : MaskedSessionCoins F S)

end Constructions.FlockTyped

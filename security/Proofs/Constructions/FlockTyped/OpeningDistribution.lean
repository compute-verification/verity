module
public import Proofs.Constructions.FlockTyped.OpeningBlocks
public import Proofs.Constructions.FlockTyped.OpeningCoinBlocks

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common
variable {F : Type} [Field F] (es : List F) (S : Constraints)

local notation "sch" => schedule S.m
local notation "slot" => OpeningSlot.block es S
local notation "choices" => foldChoices es (schedule S.m)

private theorem query_choices (i : Nat) :
    everyQuery es (levelOf S.m i) =
      (draws es (slotCount S i + alphaCount S i + 1)).map (toQueryCoins (slotCount S i) (alphaCount S i)) :=
  everyQuery_draws es _ _ _ (slotCount_eq S i) rfl

/-- Setting the three blocks of a fold overwrites just that fold. -/
private theorem choose_fold (i : Nat) (rest : List (CoinBlock (OpeningCoins F)))
    (oc : OpeningCoins F) (pre post : List (FoldCoins F)) (x : FoldCoins F)
    (pos : pre.length = i) (align : oc.folds = pre ++ x :: post) :
    blocksProduct (slot (.lanes i) :: slot (.samples i) :: slot (.query i) :: rest) oc =
      (choices i).flatMap fun y => blocksProduct rest {oc with folds := pre ++ y :: post} := by
  subst i
  unfold foldChoices everyFold
  rw [two_samples,show (sch).getD pre.length noLevel = levelOf S.m pre.length from rfl,query_choices es S]
  simp only [blocksProduct,OpeningSlot.block,OpeningSlot.drawn,OpeningSlot.set,
    List.flatMap_assoc,List.flatMap_map,List.map_map,Function.comp_def]
  refine List.flatMap_congr fun r _ => List.flatMap_congr fun sm _ => List.flatMap_congr fun q _ => ?_
  simp [setFold,foldCoinsAt,align,List.getD_eq_getElem?_getD]

private theorem choose_folds (n i : Nat) (rest : List (CoinBlock (OpeningCoins F)))
    (oc : OpeningCoins F) (pre post : List (FoldCoins F))
    (pos : pre.length = i) (align : oc.folds = pre ++ post) (count : post.length = n) :
    let is := List.range' i n
    blocksProduct (((is.flatMap fun l => [.lanes l,.samples l,.query l]).map slot) ++ rest) oc =
      (vectors (is.map choices)).flatMap fun fs => blocksProduct rest {oc with folds := pre ++ fs} := by
  induction n generalizing i oc pre post with
  | zero =>
    have h : post = [] := List.length_eq_zero_iff.mp count
    subst post
    simp [List.range',vectors,← show oc.folds = pre by simpa using align]
  | succ n ih =>
    cases post with
    | nil => contradiction
    | cons x post =>
      simp only [List.range',List.flatMap_cons,List.map_cons,
        List.cons_append,List.nil_append,vectors,List.flatMap_assoc,List.flatMap_map]
      rw [choose_fold es S i _ oc pre post x pos align]
      refine List.flatMap_congr fun f _ => ?_
      simpa only [List.append_assoc,List.cons_append,List.nil_append] using
        ih (i+1) {oc with folds := pre ++ f :: post} (pre ++ [f]) post
          (by simp [pos]) (by simp) (Nat.succ.inj count)

/-- Blocking the opening challenges for the soundness proof preserves
their enumeration exactly, including order and multiplicity. -/
theorem openingProduct_eq (base : OpeningCoins F) (n : base.folds.length = lastIndex S.m) :
    openingProduct es S base = everyOpening es sch S := by
  let R := lastIndex S.m
  let rest := [slot .lastRounds,slot .lastQuery]
  have lane : (levelOf S.m R).lanes = 4 := by
    have pos := levelsAt_ge S.m
    simp only [R,lastIndex,length_schedule]
    rw [levelOf_eq _ _ (by omega)]
    simp [levelAt]; omega
  have tail (oc : OpeningCoins F) : blocksProduct rest oc =
      (seqs (wides es) 4).flatMap fun rs => (everyQuery es (levelOf S.m R)).map fun q =>
        {oc with rounds := rs,query := q} := by
    rw [query_choices es S R,← lane]
    simp only [rest,blocksProduct,OpeningSlot.block,OpeningSlot.drawn,OpeningSlot.set,
      List.map_map,Function.comp_def]
    exact List.flatMap_congr fun _ _ => List.map_eq_flatMap.symm
  have folds := choose_folds es S R 0 rest
  unfold openingProduct openingSlots everyOpening
  rw [List.map_append,List.map_append,List.append_assoc]
  rw [seqs_draws es (S.m - 7),List.flatMap_map]
  simp only [List.map_cons,List.map_nil,List.cons_append,List.nil_append,blocksProduct,
    OpeningSlot.block,OpeningSlot.drawn,OpeningSlot.set]
  erw [List.flatMap_map]
  refine List.flatMap_congr fun p _ => List.flatMap_congr fun b _ => ?_
  have go := folds {base with point := List.ofFn p,batch := b} [] base.folds rfl rfl n
  rw [← List.range_eq_range'] at go
  exact go.trans (List.flatMap_congr fun fs _ => tail _)

end Constructions.FlockTyped

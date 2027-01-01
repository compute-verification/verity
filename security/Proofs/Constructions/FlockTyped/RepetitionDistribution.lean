module
public import Proofs.Constructions.FlockTyped.OpeningDistribution
public import Proofs.Constructions.FlockTyped.SoundBounds

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F : Type} (elements : List F) (S : Constraints)

/-- The enumeration draws the last lincheck challenge before its rounds.
The algebraic count lists them in delivery order. -/
theorem repetition_front_perm (sch : List Level) :
    (everyRepetition elements sch S).Perm ((frontCoinDraws elements S).flatMap fun t =>
      (everyOpening elements sch S).map fun o => frontCoins o t) := by
  simp only [everyRepetition, laterDraws, zerocheckDraws, lincheckDraws, ringSwitchDraws,
    frontCoinDraws, Transfer.pairs, List.flatMap_map, List.map_flatMap, List.flatMap_assoc,
    List.map_map, Function.comp_def, frontCoins]
  iterate 5 refine List.Perm.flatMap_left _ fun _ _ => ?_
  exact flatMap_exchange _ _ _

variable [Field F]

theorem repetitionProduct_perm :
    (repetitionProduct elements S (zeroOpeningCoins S.m) (frontCoinDraws elements S)).Perm
      (everyRepetition elements (schedule S.m) S) := by
  have n : (zeroOpeningCoins (E := F) S.m).folds.length = lastIndex S.m := by
    simp [zeroOpeningCoins,lastIndex,length_schedule]
  rw [repetitionProduct,openingProduct_eq elements S _ n]
  simp only [Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def]
  exact (repetition_front_perm elements S _).symm

/-- The challenge samples in the completeness and knowledge games
coincide as multisets. This also applies to nonuniform field lists. -/
theorem sessions_perm :
    (sessions (draws (draws elements (24 + S.blocksLog)) 2)
      (repetitionProduct elements S (zeroOpeningCoins S.m) (frontCoinDraws elements S))).Perm
      (everySession elements S) := by
  let p := repetitionProduct_perm elements S
  unfold sessions everySession
  simp only [Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def]
  exact List.Perm.flatMap_left _ fun _ _ => p.flatMap fun _ _ => p.map _

end Constructions.FlockTyped

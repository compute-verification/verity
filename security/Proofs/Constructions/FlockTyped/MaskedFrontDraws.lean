module

public import Proofs.Constructions.FlockTyped.MaskedBlocks
public import Proofs.Constructions.FlockTyped.FrontCount

/-! Group the front challenges independently of the opening schedule. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F : Type} (elements : List F) (S : Constraints)

/-- The enumeration draws the last lincheck challenge before its rounds.
The algebraic count lists them in delivery order. -/
theorem repetition_front_blocks (sch : List Level) :
    InBlocks (everyRepetition elements sch S) (frontCoinDraws elements S) fun f =>
      ∃ o, ∀ t, f t = frontCoins o t := by
  refine InBlocks.perm (ys := (frontCoinDraws elements S).flatMap fun t =>
    (everyOpening elements sch S).map fun o => frontCoins o t) ?_ (InBlocks.swap fun o _ => ⟨o, fun _ => rfl⟩)
  simp only [everyRepetition, laterDraws, zerocheckDraws, lincheckDraws, ringSwitchDraws,
    frontCoinDraws, Transfer.pairs, List.flatMap_map, List.map_flatMap, List.flatMap_assoc,
    List.map_map, Function.comp_def, frontCoins]
  iterate 5 refine List.Perm.flatMap_left _ fun _ _ => ?_
  exact flatMap_exchange _ _ _

/-- A single block fixes the opening, blinding pair and inner argument. -/
theorem masked_front_blocks :
    InBlocks (maskedDraws elements S) (frontCoinDraws elements S) fun f =>
      ∃ o p i, ∀ t, f t = ⟨frontCoins o t, p, i⟩ := by
  rw [maskedDraws_eq]
  refine InBlocks.right (maskedExtras elements) (fun c y => (⟨c, y.1, y.2⟩ : MaskedCoins F S))
    (repetition_front_blocks elements S _) ?_
  rintro f ⟨o, ok⟩ y _
  exact ⟨o, y.1, y.2, fun t => by simp only [ok]⟩

end Constructions.FlockTyped

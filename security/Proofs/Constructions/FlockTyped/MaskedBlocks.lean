module

public import Proofs.Constructions.FlockTyped.OpeningBlocks
public import Proofs.Constructions.FlockTyped.MaskedCapDraws

/-! Lift any opening challenge block to either repetition of the full
masked session. The other challenges remain fixed throughout the block. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F T : Type} (elements : List F) (S : Constraints)

/-- What remains fixed before the opening, including the blinding pair. -/
def sameMaskedFront (a b : MaskedCoins F S) : Prop :=
  (a.plain.zerocheck, a.plain.lincheck, a.plain.ringSwitch) =
    (b.plain.zerocheck, b.plain.lincheck, b.plain.ringSwitch) ∧ a.pair = b.pair

theorem masked_blocks {ts : List T} {valid : (T → OpeningCoins F) → Prop}
    (h : InBlocks (everyOpening elements (hiddenSchedule S.m) S) ts valid) :
    InBlocks (maskedDraws elements S) ts fun f =>
      (∀ t u, sameMaskedFront S (f t) (f u)) ∧ valid (fun t => (f t).plain.opening) := by
  let rest := Transfer.pairs (Transfer.pairs (wides elements) (wides elements)) (everyInner elements)
  have eq : maskedDraws elements S =
      (everyRepetition elements (hiddenSchedule S.m) S).flatMap fun p => rest.map fun y => ⟨p, y.1, y.2⟩ := by
    simp only [maskedDraws, rest, Transfer.pairs, List.map_flatMap, List.map_map, Function.comp_def]
  rw [eq]
  unfold everyRepetition laterDraws
  simp only [List.flatMap_map, List.map_flatMap, List.flatMap_assoc, List.map_map, Function.comp_def]
  iterate 3 refine InBlocks.flatMap fun _ _ => ?_
  rename_i z _ l _ r _
  exact InBlocks.right rest (fun o y => (⟨⟨z, l, r, o⟩, y.1, y.2⟩ : MaskedCoins F S)) h
    fun _ ok _ _ => ⟨fun _ _ => ⟨rfl, rfl⟩, ok⟩

theorem masked_session_blocks {ts : List T} {valid : (T → OpeningCoins F) → Prop}
    (h : InBlocks (everyOpening elements (hiddenSchedule S.m) S) ts valid) (second : Bool) :
    InBlocks (everyMaskedSession elements S) ts fun f =>
      let k := fun t => if second then (f t).second else (f t).first
      (∀ t u, (f t).points = (f u).points ∧ (second = true → (f t).first = (f u).first) ∧
        sameMaskedFront S (k t) (k u)) ∧ valid (fun t => (k t).plain.opening) := by
  have block := masked_blocks elements S h
  unfold everyMaskedSession
  refine InBlocks.flatMap fun p _ => ?_
  cases second with
  | false =>
    exact InBlocks.right (maskedDraws elements S) (fun a b => (⟨p, a, b⟩ : MaskedSessionCoins F S))
      block fun _ ok _ _ => ⟨fun t u => ⟨rfl, by simp, ok.1 t u⟩, ok.2⟩
  | true =>
    refine InBlocks.flatMap fun a _ => ?_
    exact InBlocks.map (fun b => (⟨p, a, b⟩ : MaskedSessionCoins F S))
      block fun _ ok => ⟨fun t u => ⟨rfl, fun _ => rfl, ok.1 t u⟩, ok.2⟩

end Constructions.FlockTyped

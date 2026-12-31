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

def maskedExtras := Transfer.pairs (Transfer.pairs (wides elements) (wides elements)) (everyInner elements)

/-- Separate the plain challenges from the blinding pair and inner proof. -/
theorem maskedDraws_eq :
    maskedDraws elements S = (everyRepetition elements (hiddenSchedule S.m) S).flatMap fun p =>
      (maskedExtras elements).map
        fun y => ⟨p, y.1, y.2⟩ := by
  simp only [maskedDraws, maskedExtras, Transfer.pairs, List.map_flatMap, List.map_map, Function.comp_def]

theorem masked_blocks {ts : List T} {valid : (T → OpeningCoins F) → Prop}
    (h : InBlocks (everyOpening elements (hiddenSchedule S.m) S) ts valid) :
    InBlocks (maskedDraws elements S) ts fun f =>
      (∀ t u, sameMaskedFront S (f t) (f u)) ∧ valid (fun t => (f t).plain.opening) := by
  rw [maskedDraws_eq]
  unfold everyRepetition laterDraws
  simp only [List.flatMap_map, List.map_flatMap, List.flatMap_assoc, List.map_map, Function.comp_def]
  iterate 3 refine InBlocks.flatMap fun _ _ => ?_
  rename_i z _ l _ r _
  exact InBlocks.right (maskedExtras elements) (fun o y => (⟨⟨z, l, r, o⟩, y.1, y.2⟩ : MaskedCoins F S)) h
    fun _ ok _ _ => ⟨fun _ _ => ⟨rfl, rfl⟩, ok⟩

/-- Lift a partition of either repetition, keeping the link points and
the other repetition fixed. -/
theorem masked_repetition_blocks {ts : List T} {valid : (T → MaskedCoins F S) → Prop}
    {ok : (T → MaskedSessionCoins F S) → Prop}
    (block : InBlocks (maskedDraws elements S) ts valid) (second : Bool)
    (step : ∀ f : T → MaskedSessionCoins F S, (∀ t u, (f t).points = (f u).points) →
      (∀ t u, (if second then (f t).first else (f t).second) =
        (if second then (f u).first else (f u).second)) →
      valid (fun t => if second then (f t).second else (f t).first) → ok f) :
    InBlocks (everyMaskedSession elements S) ts ok := by
  unfold everyMaskedSession
  refine InBlocks.flatMap fun p _ => ?_
  cases second with
  | false =>
    exact InBlocks.right (maskedDraws elements S) (fun a b => (⟨p, a, b⟩ : MaskedSessionCoins F S))
      block fun _ ok _ _ => step _ (fun _ _ => rfl) (fun _ _ => rfl) ok
  | true =>
    refine InBlocks.flatMap fun a _ => ?_
    exact InBlocks.map (fun b => (⟨p, a, b⟩ : MaskedSessionCoins F S))
      block fun _ ok => step _ (fun _ _ => rfl) (fun _ _ => rfl) ok

theorem masked_session_blocks {ts : List T} {valid : (T → OpeningCoins F) → Prop}
    (h : InBlocks (everyOpening elements (hiddenSchedule S.m) S) ts valid) (second : Bool) :
    InBlocks (everyMaskedSession elements S) ts fun f =>
      let k := fun t => if second then (f t).second else (f t).first
      (∀ t u, (f t).points = (f u).points ∧ (second = true → (f t).first = (f u).first) ∧
        sameMaskedFront S (k t) (k u)) ∧ valid (fun t => (k t).plain.opening) := by
  refine masked_repetition_blocks elements S (masked_blocks elements S h) second ?_
  intro f points other block
  refine ⟨fun t u => ⟨points t u, ?_, block.1 t u⟩, block.2⟩
  rintro rfl
  exact other t u

end Constructions.FlockTyped

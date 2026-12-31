module

public import Proofs.Constructions.FlockTyped.MaskedBlocks
public import Proofs.Constructions.FlockTyped.MaskedAllRows

/-! Vary the inner challenges of one repetition in the full experiment. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F : Type} {S : Constraints}

def innerSession (second : Bool) (points : LinkPoints F S) (other : MaskedCoins F S)
    (plain : RepetitionCoins F S) (pair : Wide F × Wide F) (i : InnerCoins F) :
    MaskedSessionCoins F S :=
  let c : MaskedCoins F S := ⟨plain, pair, i⟩
  if second then ⟨points, other, c⟩ else ⟨points, c, other⟩

/-- The bound within a block may depend on having correctly sized challenges.
The event can inspect the entire session, including both deferred replies. -/
theorem session_inner_count [Add F] [Mul F] [OfNat F 0] [OfNat F 1]
    (elements : List F) (second : Bool) (event : MaskedSessionCoins F S → Prop) (cost : ℕ)
    (each : ∀ points (other : MaskedCoins F S), other.Fit → ∀ (plain : RepetitionCoins F S) pair,
      plain.opening.FitAt (hiddenSchedule S.m) S →
      hits (everyInner elements) (fun i => event (innerSession second points other plain pair i)) ≤ cost) :
    let cs := everyMaskedSession elements S
    hits cs event * (everyInner elements).length ≤ cs.length * cost := by
  intro cs
  let valid := fun f : InnerCoins F → MaskedSessionCoins F S =>
    ∃ points other plain pair, f = innerSession second points other plain pair ∧
      other.Fit ∧ plain.opening.FitAt (hiddenSchedule S.m) S
  suffices blocks : InBlocks cs (everyInner elements) valid by
    refine blocks.count event cost ?_
    rintro _ ⟨p, o, c, q, rfl, fit, sizes⟩ _
    exact each p o fit c q sizes
  have rep : InBlocks (maskedDraws elements S) (everyInner elements) fun f =>
      ∃ plain pair, f = (fun i => ⟨plain, pair, i⟩) ∧ plain.opening.FitAt (hiddenSchedule S.m) S := by
    unfold maskedDraws
    refine InBlocks.flatMap fun p hp => InBlocks.flatMap fun q _ => ?_
    exact InBlocks.single ⟨p, q, rfl, fit_repetitionDraws hp⟩
  unfold cs everyMaskedSession
  refine InBlocks.flatMap fun p _ => ?_
  cases second
  · refine InBlocks.right (maskedDraws elements S) (fun a b => (⟨p, a, b⟩ : MaskedSessionCoins F S)) rep ?_
    rintro _ ⟨c, q, rfl, sizes⟩ o ho
    exact ⟨p, o, c, q, rfl, fit_maskedDraws ho, sizes⟩
  · refine InBlocks.flatMap fun o ho => InBlocks.map (fun b => (⟨p, o, b⟩ : MaskedSessionCoins F S)) rep ?_
    rintro _ ⟨c, q, rfl, sizes⟩
    exact ⟨p, o, c, q, rfl, fit_maskedDraws ho, sizes⟩

end Constructions.FlockTyped

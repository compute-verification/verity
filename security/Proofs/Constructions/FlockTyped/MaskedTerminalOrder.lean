module

public import Proofs.Constructions.FlockTyped.MaskedTerminalDraws
public import Proofs.Constructions.FlockTyped.MaskedTerminalCheck
public import Proofs.Constructions.FlockTyped.MaskedAllRows

/-! The information available before a masked repetition's last query. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution Common

variable {F Digest : Type} [Field F] {S : Constraints}

/-- Every cap precedes the last query. All recovered words can therefore
use the same pools throughout the block. -/
theorem terminal_pools (root : List (Entry Digest))
    (later : Bool × Fin (levelsAt S.m - 1) → MaskedSessionCoins F S → List (Entry Digest))
    (fixed : ∀ i a b, sameSessionPrefix i.1 i.2.val a b → later i a = later i b)
    (second : Bool) (c : MaskedSessionCoins F S) (q : QueryCoins F) :
    maskedPools root later (sessionTerminal second c q) second = maskedPools root later c second := by
  funext j
  cases j with
  | zero => rfl
  | succ j =>
    simp only [maskedPools]
    split
    · apply fixed
      cases second <;> simp [sameSessionPrefix, sameCapPrefix, sessionTerminal, withTerminal,
        MaskedCoins.opening, foldCoinsAt]
    · rfl

/-- Vary only the last queries. The verifier's basis, root and opening
order are fixed by the same prover, including in repetition two. -/
theorem terminal_order (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)
    (σ : Strategy) (d : MaskedSessionResponse Digest F S) (second : Bool)
    (c : MaskedSessionCoins F S) (q t : QueryCoins F)
    (fq : (sessionTerminal second c q).Fit) (ft : (sessionTerminal second c t).Fit) :
    let run := (maskedSessionPhase coin bits digest width S).sent d σ
    let k := fun x => if second then (sessionTerminal second c x).second else (sessionTerminal second c x).first
    let sent := fun x => run (sessionTerminal second c x)
    let msg := fun x => if second then (sent x).second else (sent x).first
    let basis := fun x => openingBasis lagrange skip pinned packing (link S c.points)
      (msg x).covered (k x).plain
    (sent q).root = (sent t).root ∧ basis q = basis t ∧
      (hiddenOpeningPhase coin bits digest width S.m).Follows (k q).opening (k t).opening
        (msg q).covered.opening (msg t).covered.opening := by
  intro run k sent msg basis
  have pts : (sessionTerminal second c q).points = (sessionTerminal second c t).points := by
    cases second <;> rfl
  have prior : second = true → (sessionTerminal second c q).first = (sessionTerminal second c t).first := by
    rintro rfl
    rfl
  have front : ((k q).plain.zerocheck, (k q).plain.lincheck, (k q).plain.ringSwitch) =
      ((k t).plain.zerocheck, (k t).plain.lincheck, (k t).plain.ringSwitch) := by cases second <;> rfl
  obtain ⟨_, messages, order⟩ := masked_opening_order coin bits digest width σ d second _ _ fq ft pts prior front
  exact ⟨(masked_sent_order coin bits digest width σ d _ _ fq ft pts).1,
    openingBasis_congr lagrange skip pinned packing _ _ _ _ _ messages front, order⟩

end Constructions.FlockTyped

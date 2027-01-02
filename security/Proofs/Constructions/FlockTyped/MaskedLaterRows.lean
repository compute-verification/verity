module

public import Proofs.Constructions.FlockTyped.MaskedCap
public import Proofs.Constructions.FlockTyped.MaskedPool

/-! Rerunning either masked repetition after an intermediate cap. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {F Digest : Type} [OfNat F 0]

/-- All challenges through the lanes of fold l, including the first
repetition only when the second is being rerun. -/
def sameSessionPrefix {S : Constraints} (second : Bool) (l : ℕ) (a b : MaskedSessionCoins F S) : Prop :=
  let c := if second then a.second else a.first
  let d := if second then b.second else b.first
  let front := fun k : MaskedCoins F S => (k.plain.zerocheck, k.plain.lincheck, k.plain.ringSwitch)
  a.points = b.points ∧ (second = true → a.first = b.first) ∧ front c = front d ∧
    sameCapPrefix l c.opening d.opening

omit [OfNat F 0] in
/-- The selected repetition of a parsed live session. -/
def laterEntries {S : Constraints} (low : F → ℕ) (second : Bool)
    (c : MaskedSessionCoins F S) (reply : Option (MaskedSessionResponse Digest F S)) : List (Entry Digest) :=
  match reply with
  | none => []
  | some r => maskedRepEntries low r.root (if second then c.second else c.first)
      (if second then r.second else r.first) (if second then r.openings.2 else r.openings.1)

/-- At a common challenge prefix, every parsed entry for this level
refers to the same cap and is in range. A failed parse supplies no entries. -/
def FixedCap {S : Constraints} (second : Bool) (l : ℕ)
    (entries : MaskedSessionCoins F S → List (Entry Digest)) : Prop :=
  let lv := (hiddenSchedule S.m).getD (l + 1) noLevel
  ∃ cap : MaskedSessionCoins F S → List Digest,
    (∀ (a b : MaskedSessionCoins F S), a.Fit → b.Fit → sameSessionPrefix second l a b → cap a = cap b) ∧
    ∀ c : MaskedSessionCoins F S, c.Fit → ∀ e ∈ entries c, e.level = l + 1 → e.cap = cap c ∧ e.pos < 2 ^ lv.d

theorem fixedCap_of_replies {S : Constraints}
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (σ : Strategy) (d : MaskedSessionResponse Digest F S)
    (shape : (maskedSessionPhase coin bits digest width S).Shaped d)
    (run : MaskedSessionCoins F S → Option (MaskedSessionResponse Digest F S))
    (agrees : ∀ (c : MaskedSessionCoins F S) r, c.Fit → run c = some r →
      (maskedSessionPhase coin bits digest width S).sent d σ c = r)
    (low : F → ℕ) (second : Bool) (l : ℕ) (valid : l < levelsAt S.m - 1) :
    FixedCap second l (fun c => laterEntries low second c (run c)) := by
  let k := fun x : MaskedSessionCoins F S => if second then x.second else x.first
  let u := fun r : MaskedSessionResponse Digest F S => if second then r.second else r.first
  let phase := maskedSessionPhase coin bits digest width S
  let sent := phase.sent d σ
  let cap := fun c => ((u (sent c)).covered.opening.folds.map (·.cap)).getD l []
  have fk : ∀ c : MaskedSessionCoins F S, c.Fit → (k c).Fit := by
    intro c hc
    cases second
    · exact hc.1
    · exact hc.2
  have su : ∀ c, (u (sent c)).covered.opening.Shaped S.m := by
    intro c
    have ok : phase.Shaped (sent c) := phase.fill_shaped d _ shape
    have both := (maskedSessionPhase_shaped coin bits digest width _ _).mp ok
    cases second
    · exact both.1
    · exact both.2
  refine ⟨cap, ?_, ?_⟩
  · rintro c a hc ha ⟨points, prior, front, same⟩
    have order := (masked_opening_order coin bits digest width σ d second c a
      hc ha points prior front).2.2
    exact hidden_cap_order coin bits digest width (k c).opening (k a).opening _ _
      (fk c hc).1 (fk a ha).1 (su c) (su a) order l valid same
  · intro c hc e mem level
    dsimp only [laterEntries] at mem
    cases h : run c with
    | none => rw [h] at mem; exact False.elim (List.not_mem_nil mem)
    | some r =>
      rw [h] at mem
      have eq : sent c = r := agrees c r hc h
      rw [← eq] at mem
      have info := masked_rep_entry low (sent c).root (k c) (u (sent c))
        (if second then (sent c).openings.2 else (sent c).openings.1) (fk c hc) (su c) e mem
      rw [level] at info
      exact ⟨info.1, info.2.2⟩

end Constructions.FlockTyped

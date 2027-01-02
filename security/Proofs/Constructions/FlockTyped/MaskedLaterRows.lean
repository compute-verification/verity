module

public import Proofs.Constructions.FlockTyped.MaskedPool
public import Proofs.Constructions.FlockTyped.OpeningCapDraws

/-! Rerunning either masked repetition after an intermediate cap. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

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
  ∀ c : MaskedSessionCoins F S, c.Fit → ∃ cap : List Digest,
    ∀ a : MaskedSessionCoins F S, a.Fit → sameSessionPrefix second l c a →
      ∀ e ∈ entries a, e.level = l + 1 → e.cap = cap ∧ e.pos < 2 ^ lv.d

end Constructions.FlockTyped

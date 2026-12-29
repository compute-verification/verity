import constructions.Flock.Verifier.Sumchecks

/-! A migration test for the two existing sumchecks: each round's claim update,
    written as an ordinary function of the claim, the held message and the coin,
    is the old verifier's round for every `Held`. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier.Pilot
open _root_.Flock
open _root_.Flock.Transcript (TM)

variable {A : Type} (h : Held A)

/-- The claim after a lincheck round, from the round's two numbers and its coin. -/
def lincheck (claim : A) (q : A × A) (r : F128) : A :=
  let e₀ := h.add claim q.1
  let e₁ := h.add (h.add e₀ q.1) q.2
  h.add (h.add (h.times q.2 (r * r)) (h.times e₁ r)) e₀

/-- The claim after a zerocheck round at its coordinate z. -/
def zerocheck (z : F128) (claim : A) (g : A × A) (r : F128) : A :=
  let g₀ := h.times (h.add claim (h.times g.1 z)) (1 + z).inv
  h.add (h.add (h.times g₀ (1 + r)) (h.times g.1 r)) (h.times g.2 (r * (1 + r)))

/-- The interaction sees the original message. Only the arithmetic uses
    the interpretation of each field element at its slot. -/
def round (slot : Nat → Slot) (update : A → A × A → F128 → A)
    (m : F128 × F128) (state : A × Array F128) : TM (A × Array F128) := do
  let r ← challenge m
  let q := (h.one m.1 (slot 0), h.one m.2 (slot 1))
  return (update state.1 q r, state.2.push r)

variable (p : _root_.Flock.Proof) (i : Nat) (zs : Array F128) (state : A × Array F128)

theorem lincheck_round :
    round h (.lincheck i ·) (lincheck h) p.lincheck.rounds[i]! state =
      (lincheckRounds h).round zs p i state := rfl

theorem zerocheck_round :
    round h (.zerocheck i ·) (zerocheck h zs[i]!) p.zerocheck.rounds[i]! state =
      (zerocheckRounds h).round zs p i state := rfl

end Verity.Flock.Argument.Verifier.Pilot

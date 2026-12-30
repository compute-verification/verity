import constructions.FlockTyped.Pads
import constructions.FlockTyped.Session

/-! The masked front of a repetition: its zerocheck, lincheck and ring switch, composed as the plain repetition composes
them, on the response read through the pads; with the rows it owes the inner argument, chosen by position. -/
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {Digest E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)

/-- Claim k of the ring switch, past the two of the zerocheck and the lincheck: link claim k − 2. -/
def linkClaim (S : Constraints) (i : Fin (2 * S.regions.length)) : Fin S.claims :=
  ⟨i.val + 2, by have := i.isLt; unfold Constraints.claims; omega⟩

/-- **The masked front.** On the response m as sent, the link claims and the repeated c as the inner argument sends it:
    the batched claim the opening takes; the link claims' ring-switch equations, decided in the clear; and the five rows
    in the deployed order: the c rows' value against the repeated c, the zerocheck's product, the lincheck's end, the
    ring switch's for ab, and its for c against the repeated c. -/
def maskedFront (S : Constraints) (links : Fin (2 * S.regions.length) → Claim E E S) (m : RepetitionResponse Digest E E S)
    (c' : E) (c : RepetitionCoins E S) :
    Batched E (Affine E (padCount S)) S × List (Equation E) × List (Equation (Affine E (padCount S))) :=
  let r := read m
  let (ev, p) := checkZerocheck skip pinned S r.zerocheck c.zerocheck
  let (ab, e₂) := checkLincheck lagrange S ev r.lincheck c.lincheck
  let (b, _) := checkRingSwitch packing S (gather ab (ev.cClaim lagrange) fun i => (links i).lift) r.ringSwitch c.ringSwitch
  let cRows := through (Affine.received c' (Slot.c : Slot S).index)
    (switchEquation (ev.cClaim lagrange) (r.ringSwitch.slices ⟨1, by unfold Constraints.claims; omega⟩))
  (b, (List.finRange (2 * S.regions.length)).map (fun i => switchEquation (links i).lift (m.ringSwitch.slices (linkClaim S i))),
    [cRows.1, Product.row (Slot.product : Slot S).index p, e₂.headD (0, 0),
      switchEquation ab (r.ringSwitch.slices ⟨0, by unfold Constraints.claims; omega⟩), cRows.2])

end Constructions.FlockTyped

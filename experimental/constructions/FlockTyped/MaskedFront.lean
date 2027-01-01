module

public import constructions.FlockTyped.Pads
public import constructions.FlockTyped.Session

/-! The masked front of a repetition: its zerocheck, lincheck and ring switch, composed as the plain repetition composes
them, on the response read through the pads; with the rows it owes the inner argument, chosen by position. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {Digest E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)

/-- **The masked front**: `checkFront` on the response m read through the pads, with c' the zerocheck's c as the inner
    argument sends it. It gives the batched claim the opening takes; the link claims' equations, whose forms read no pad,
    decided in the clear; and the five rows in the deployed order: the c rows' value against the repeated c, the
    zerocheck's product, the lincheck's end, the ring switch's equation for ab, and its for c against the repeated c.
    `fold` and `form` are `checkFront`'s. -/
def maskedFront (S : Constraints) (links : Fin (2 * S.regions.length) → Claim E E S) (m : MaskedMessages Digest E E S)
    (c' : E) (c : RepetitionCoins E S) (fold : RowFold E S := foldedRow lagrange S)
    (form : BasisForm E S := basisTable packing S)
    (switch : CheckSwitch E (Affine E (padCount S)) S form :=
      fun cs r k => checkRingSwitch packing S cs r k form) :
    Batched E (Affine E (padCount S)) S form.Basis × List (Equation E) × List (Equation (Affine E (padCount S))) :=
  let r := read m
  let (b, es, p) := checkFront lagrange skip pinned packing S (fun i => (links i).lift) r.zerocheck r.lincheck r.ringSwitch c
    fold form switch
  let owed := fun i => es.getD i (0, 0)
  let cRows := through (Affine.received c' (Slot.c : Slot S).index) (owed 2)
  (b, (es.drop 3).map fun e => (e.1.const, e.2.const),
    [cRows.1, Product.row (Slot.product : Slot S).index p, owed 0, owed 1, cRows.2])

end Constructions.FlockTyped

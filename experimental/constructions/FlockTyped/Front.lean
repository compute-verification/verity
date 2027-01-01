module

public import constructions.FlockTyped.Lincheck
public import constructions.FlockTyped.Zerocheck
public import constructions.FlockTyped.RingSwitch

/-! The front of a repetition: its zerocheck, lincheck and ring switch in order, each on what the one before leaves, the
ring switch on both their claims and the link claims. `honestFront` is the prover's computation; `checkFront` the
verifier's check, at any numbers A the coins act on. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)

/-- The claims the ring switch takes, in order: lincheck's, zerocheck's c, the link claims. -/
def gather {A : Type} {S : Constraints} (ab c : Claim E A S) (links : Fin (2 * S.regions.length) → Claim E A S)
    (i : Fin S.claims) : Claim E A S :=
  if h : i.val < 2 then (if i.val = 0 then ab else c)
  else links ⟨i.val - 2, by have := i.isLt; unfold Constraints.claims at this; omega⟩

/-- **The honest front** on a table at the link claims. Its useful value is the batched claim the opening takes, and the
    zerocheck's c, which the masked prover repeats; its response is each phase's. -/
def honestFront (S : Constraints) (z : Table S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c : RepetitionCoins E S) :
    (Batched E E S × E) × ZerocheckResponse E S × LincheckResponse E S × RingSwitchResponse E S :=
  let (ev, zr) := zerocheck lagrange skip pinned S z c.zerocheck
  let (ab, lr) := lincheck lagrange S z ev c.lincheck
  let (b, sr) := ringSwitch packing S z (gather ab (ev.cClaim lagrange) links) c.ringSwitch
  ((b, ev.c), zr, lr, sr)

abbrev CheckSwitch (E A : Type) (S : Constraints) (form : BasisForm E S) :=
  (Fin S.claims → Claim E A S) → RingSwitchResponse E S → RingSwitchCoins E S →
    Batched E A S form.Basis × List (Equation A)

/-- **The front's check** on the three responses at the link claims: the batched claim the opening takes; the equations,
    the lincheck's and then one a claim in `gather`'s order; and the zerocheck's product. The folded circuit is `fold`'s
    and the basis in the form `form`: a caller that has faster ways to both gives them here. -/
def checkFront {A : Type} [Sent E A] (S : Constraints) (links : Fin (2 * S.regions.length) → Claim E A S)
    (z : ZerocheckResponse A S) (l : LincheckResponse A S) (r : RingSwitchResponse E S) (c : RepetitionCoins E S)
    (fold : RowFold E S := foldedRow lagrange S) (form : BasisForm E S := basisTable packing S)
    (switch : CheckSwitch E A S form := fun cs m k => checkRingSwitch packing S cs m k form) :
    Batched E A S form.Basis × List (Equation A) × Product A :=
  let (ev, p) := checkZerocheck skip pinned S z c.zerocheck
  let (ab, e₂) := checkLincheck lagrange S ev l c.lincheck fold
  let (b, e₃) := switch (gather ab (ev.cClaim lagrange) links) r c.ringSwitch
  (b, e₂ ++ e₃, p)

/-- **The front** of a repetition: its front's check on its response. -/
def front {Digest A : Type} [Sent E A] (S : Constraints) (links : Fin (2 * S.regions.length) → Claim E A S)
    (m : RepetitionResponse Digest E A S) (c : RepetitionCoins E S) : Batched E A S × List (Equation A) × Product A :=
  checkFront lagrange skip pinned packing S links m.zerocheck m.lincheck m.ringSwitch c

end Constructions.FlockTyped

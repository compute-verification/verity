module

public import constructions.FlockTyped.PlainVerifier
public import constructions.FlockTyped.Front
public import constructions.FlockTyped.SwitchVerifier

/-! The serialized sumchecks feed the ring switch.
Only six fields come back. All coordinates come from the verifier's challenges. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Plain
open Arithmetic Linear
variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (S : Constraints) (links : Fin (2 * S.regions.length) → Claim E E S)
  (z : ZerocheckResponse E S) (l : LincheckResponse E S)
  (r : RingSwitchResponse E S) (c : RepetitionCoins E S) (fold : RowFold E S) (form : BasisForm E S)

def sides (p : Pair.Pos → E) : Equation E := (p (.inl 0), p (.inr 0))

/-- Continue verification from the two equations and two values. The original
sumcheck messages are no longer needed, even for non-honest transcripts. -/
def resume (y : Output.Pos → E) : Batched E E S form.Basis × List (Equation E) × Equation E :=
  let product := sides (y ∘ Sum.inl)
  let equation := sides (y ∘ Sum.inr ∘ Sum.inl)
  let (a,b) := sides (y ∘ Sum.inr ∘ Sum.inr)
  let ab : Claim E E S := ⟨a, lagrange c.lincheck.last, lincheckPoint S c.lincheck.rounds c.zerocheck.ρ⟩
  let third : Claim E E S := ⟨b, lagrange c.zerocheck.z, outerPoint pinned c.zerocheck.outer⟩
  let (batch,checks) := Switch.checkClaims packing S r c.ringSwitch (gather ab third links) form
  (batch,equation :: checks,product)

/-- The complete input to the opening phase and every pending equation
agree with the original verifier, for any folded row and basis implementation. -/
theorem front_eq :
    let (b,es,p) := checkFront lagrange skip pinned packing S links z l r c fold form
    let row := coefficients S c.zerocheck c.lincheck fold
    let x := inputs lagrange skip pinned S z l c.zerocheck c.lincheck row
    resume lagrange pinned packing S links r c form (run (sumchecks S) x) =
      (b,es,(p.claim,p.a * p.b)) := by
  obtain ⟨lhs,rhs,h,eval⟩ := sumchecks_eq lagrange skip pinned S z l c.zerocheck c.lincheck fold
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (List.cons.inj h).1
  simp only [checkFront,eval,resume,Switch.checkClaims_eq]
  rfl

end Constructions.FlockTyped.Plain

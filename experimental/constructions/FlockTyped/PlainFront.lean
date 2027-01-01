module

public import constructions.FlockTyped.PlainVerifier
public import constructions.FlockTyped.Front
public import constructions.FlockTyped.SwitchVerifier

/-! The sumchecks and ring switch evaluate independently.
Their outputs meet in the two equations for the new claims. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Plain
open Verity.Circuit Arithmetic Linear
variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (S : Constraints) (links : Fin (2 * S.regions.length) → Claim E E S)
  (z : ZerocheckResponse E S) (l : LincheckResponse E S)
  (r : RingSwitchResponse E S) (c : RepetitionCoins E S) (fold : RowFold E S) (form : BasisForm E S)

def sides (p : Pair.Pos → E) : Equation E := (p (.inl 0), p (.inr 0))

def claims (a b : E) : Fin S.claims → Claim E E S :=
  gather ⟨a, lagrange c.lincheck.last, lincheckPoint S c.lincheck.rounds c.zerocheck.ρ⟩
    ⟨b, lagrange c.zerocheck.z, outerPoint pinned c.zerocheck.outer⟩ links

local notation "points" => claims lagrange pinned S links c

/- Only the coordinates enter the arithmetic. The claimed values can
be supplied later, even when the prover has sent inconsistent messages. -/
omit [Inv E] [Add E] [Mul E] in
private theorem arguments_eq (a b : E) :
    Switch.arguments packing S r c.ringSwitch (points 0 0) =
    Switch.arguments packing S r c.ringSwitch (points a b) := by
  funext i
  rcases i with _ | (_ | ⟨i,j⟩)
  · rfl
  · rfl
  · simp only [Switch.arguments,Sum.elim_inr,claims,gather]
    split
    · split <;> rfl
    · rfl

def front : Circuit ((Input S).sum (Switch.Inputs S.claims)) (Output.sum (Switch.Results S.claims)) :=
  (sumchecks S).parallel (Switch.verifyClaims S.claims)

def verifyFront : Batched E E S form.Basis × List (Equation E) × Equation E :=
  let row := coefficients S c.zerocheck c.lincheck fold
  let x := inputs lagrange skip pinned S z l c.zerocheck c.lincheck row
  let u := Switch.arguments packing S r c.ringSwitch (points 0 0)
  collect (M := Id) (front S) (Sum.elim x u) fun out =>
    let y := out ∘ Sum.inl
    let product := sides (y ∘ Sum.inl)
    let equation := sides (y ∘ Sum.inr ∘ Sum.inl)
    let (a,b) := sides (y ∘ Sum.inr ∘ Sum.inr)
    let (batch,checks) := Switch.result S c.ringSwitch (points a b) form (out ∘ Sum.inr)
    (batch,equation :: checks,product)

/-- The complete input to the opening phase and every pending equation
agree with the original verifier, for any folded row and basis implementation. -/
theorem front_eq :
    let (b,es,p) := checkFront lagrange skip pinned packing S links z l r c fold form
    verifyFront lagrange skip pinned packing S links z l r c fold form =
      (b,es,(p.claim,p.a * p.b)) := by
  obtain ⟨lhs,rhs,h,eval⟩ := sumchecks_eq lagrange skip pinned S z l c.zerocheck c.lincheck fold
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (List.cons.inj h).1
  simp only [verifyFront,collect_eq,front,run]
  erw [Program.run_parallel]
  simp only [← run.eq_def,eval,Sum.elim_comp_inl,Sum.elim_comp_inr,sides,
    Function.comp_apply,Sum.elim_inr,Sum.elim_inl]
  rw [arguments_eq lagrange pinned packing S links r c _ _,Switch.result_eq]
  rfl

end Constructions.FlockTyped.Plain

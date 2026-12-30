module

public import constructions.PearlPlus.Protocol

/-! Useful output and committed words from one product, with the same row selection as the verifier. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus

variable {Y : Type}

namespace Scheme
variable (S : Scheme) (decode : Nat → Operands → S.Product → Y)

/-- Keep the words the verifier checks alongside the result computed from them.
    If the product fails, there is no pair. -/
def decodedProduct (challenge : Nat) (x : Operands) : Option (Y × S.Product) :=
  (S.product challenge x).map fun T => (decode challenge x T, T)

/-- A local arithmetic law. The relation can express equality or a rounding bound. -/
def Denoises (R : Nat → Operands → S.Product → Y → Prop) : Prop :=
  ∀ c x T, S.product c x = some T → R c x T (decode c x T)

/-- The honest graph hashes exactly the response used in the calculation.
    A failed product keeps the wire format's zero placeholder. -/
theorem leaves (w : Witness) (c : Nat) :
    w.leaves S c = (w.inputs S).mapIdx fun u x =>
      ((S.decodedProduct decode c x).map fun (_, T) => S.digest T).getD 0 :: w.blind u := by
  simp only [Witness.leaves, decodedProduct, Option.map_map, Function.comp_def]

end Scheme

/-- The equation from the verifier yields a useful result for the opened rows,
    the committed digest and the actual bound flag, including false. -/
theorem Tile.Holds.result {S : Scheme} {roots : List Nat} {σ : Nat} {t : Ticket} {u : Nat}
    {o : TileOpening} {inBound : Bool} (eq : Tile.Holds S roots σ t u o inBound)
    {decode : Nat → Operands → S.Product → Y} {R} (law : S.Denoises decode R) :
    ∃ c g root y T, (tiles S t)[u]? = some (c, g) ∧ roots[c.operand]? = some root ∧
      let x : Operands := ⟨root, c.shape, g, o.a.map Prod.fst, o.b.map Prod.fst⟩
      S.decodedProduct decode σ x = some (y, T) ∧ R σ x T y ∧
      S.opens (domainT σ (tiles S t).length roots) t.root u (S.digest T :: o.blind) o.path = true ∧
      S.within c.shape g T = inBound := by
  obtain ⟨c,g,root,T,atTile,atRoot,_,_,prod,digest,_,bound⟩ := eq
  let x : Operands := ⟨root, c.shape, g, o.a.map Prod.fst, o.b.map Prod.fst⟩
  refine ⟨c,g,root,decode σ x T,T,atTile,atRoot,?_,law σ x T prod,digest,bound⟩
  simp only [Scheme.decodedProduct,prod,Option.map_some]
  rfl

end Constructions.PearlPlus

module

public import security.Proofs.Examples.Transfer.TwoMul
public import security.Proofs.Transfer.Columns

/-! Apply the general column theorem to the three properties of the masked
    products. The conclusion concerns an arbitrary prover's entire trace. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.TwoMul
open Program InputComplexity
variable {n : Nat} (w : Bool) (J : Fin n → Bool)

/-- One circuit, arbitrary sharing, fixed readout. On success the entire
trace can be reconstructed after replacing n output gates. -/
theorem transfer (distinct : Function.Injective J)
    (xs : List Input) (C : CircuitDescription BitOp) (feed : C.Gate → Port) (pin : Fin n → C.Gate)
    (often : 3 * (pairs xs challenges).length <
      4 * hits (pairs xs challenges) (fun p =>
        trace C feed inputs p ∘ pin = (forcedMul w p.1 p.2).2 ∘ J)) :
    let B := C.computedGates.length - n
    2*n ≤ C.computedGates.length ∧
      ∀ r, CommOn (FixedGates.data bit) ⟨1,2,2+B,2+2*B⟩
        (fun x => trace C feed inputs (x,r) ∘ pin = (forcedMul w x r).2 ∘ J)
        (fun x => trace C feed inputs (x,r)) :=
  by_columns (f := fun x r => (forcedMul w x r).2 ∘ J)
    C feed pin (hardness w J distinct) (sources w J distinct)
    (fun r => simplicity w J r (k := 2) (by decide)) (Nat.le_refl _) (Nat.le_refl _) (by decide) often

end Verity.Transfer.TwoMul

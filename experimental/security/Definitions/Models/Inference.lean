module

public import security.Definitions.Protocols.Policy

/-! One choice of 𝒞₊. Specify the requested behavior independently of the
    block limits. Apply the limits to the actual computation. Applying the
    same test to a declaration alone gives no permission for C. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Inference
variable {Op : Nat → Type}

def permitted {I : Type} (eval : ∀ {a}, Op a → (Fin a → Bool) → Bool) (c k n : Nat)
    (task : (C : CircuitDescription Op) → C.Trace → Prop)
    (θ : I → Bool) (ref : (C : CircuitDescription Op) → C.Gate → Option I)
    (C : CircuitDescription Op) (inputs : C.Trace) :=
  let τ := C.evaluate eval inputs
  task C τ ∧ Security.Registered θ (ref C) τ ∧
  ∃ blockOf : C.Gate → Fin n, Security.Within C (fun g => ∃ i, ref C g = some i) blockOf c k

end Verity.Inference

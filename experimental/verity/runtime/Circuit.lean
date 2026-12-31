module
public import verity.runtime.Endpoint
public import verity.circuits.Structured

/-! Evaluate a local gate at its definition, sharing the result across all reads. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Circuit.Program
open Dataflow.Projection
variable {Op : Nat → Type} {I O L V : Type} {src : I → L} {out : O → L}
  (net : Network (Instruction Op GatesOnly) src out)
  (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool) (x : I → V)

def stepGate : ∀ {A B}, Dataflow.LocalOp L (Instruction Op GatesOnly) A B →
    (A → V) → Endpoint L V (B → V)
  | _, _, .op (.action g), args =>
    let y := eval g args
    .done fun _ => y
  | _, _, .op (.compute w), _ => nomatch w
  | _, _, op, args => Endpoint.handle (interpret eval) op args

/-- Start the projected programs. Each local gate stores one value even if many wires read it. -/
def endpoints (l : L) : Endpoint L V (Here out l → V) :=
  (net l).run (stepGate eval) test (localValues src x l)

theorem endpoints_eq : endpoints net eval test x = start net (interpret eval) test x := by
  have h : @stepGate Op L V eval = @Endpoint.handle L V (Instruction Op GatesOnly) (@interpret Op V eval) := by
    funext A B op args
    cases op with
    | op a =>
      cases a with
      | action => rfl
      | compute w => nomatch w
    | _ => rfl
  funext l
  unfold endpoints
  rw [h]
  rfl

end Verity.Circuit.Program

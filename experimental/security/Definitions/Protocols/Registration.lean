module

public import security.Definitions.Causality

/-! Registration designates values. The fixed decoder supplies references.
    Any gate can be named, including a computed output. Policy separately
    determines when entries may be added and which uses are exempt. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security
variable {I G V : Type}

def Registered (θ : I → V) (ref : G → Option I) (values : G → V) :=
  ∀ g i, ref g = some i → values g = θ i

variable {W S : Type} {Gate : W → Type}

/-- Compare all periods and continuations of each setup. The experiment
    supplies the initial history, before any period. Both the entry domain
    and its values are fixed there. References may vary with the declaration. -/
def RegisteredAtSetup (setup : W → S) (θ : W → I → V) (one : W → Prop)
    (ref : ∀ w, Gate w → Option I) (values : ∀ w, Gate w → V) : Prop :=
  (setup ⟶[∞,0] θ) ∧ ∀ w, one w → Registered (θ w) (ref w) (values w)

end Verity.Security

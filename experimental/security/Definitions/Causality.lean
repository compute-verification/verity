module

@[expose] public section

set_option autoImplicit false
namespace Verity

namespace Security
variable {Ω H X : Type}
/-- Vary the run. Equal information so far forces equal values.
    The experiment specifies the information available at this point. -/
def FixedBy (past : Ω → H) (value : Ω → X) : Prop :=
  ∀ ⦃u v⦄, past u = past v → value u = value v

end Security

/-- At unlimited cost an arbitrary function on the reachable inputs suffices.
    This also applies to histories and to values without a bit encoding. -/
scoped notation:50 X:51 " ⟶[∞,0] " Y:51 => Security.FixedBy X Y

end Verity

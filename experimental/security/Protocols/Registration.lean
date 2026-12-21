import security.Causality

/-! Registration designates values. The fixed decoder supplies references.
    Any gate can be named, including a computed output. Policy separately
    determines when entries may be added and which uses are exempt. -/
set_option autoImplicit false
namespace Verity.Security
variable {I G V : Type}

def Registered (θ : I → V) (ref : G → Option I) (values : G → V) :=
  ∀ g i, ref g = some i → values g = θ i

/-- Even across different circuits, two references to the same entry
    of the same registration force equal values. -/
theorem Registered.agree {G' : Type} {θ : I → V} {ref : G → Option I} {next : G' → Option I}
    {x : G → V} {y : G' → V} (left : Registered θ ref x) (right : Registered θ next y)
    {g : G} {g' : G'} {i : I} (a : ref g = some i) (b : next g' = some i) :
    x g = y g' :=
  (left g i a).trans (right g' i b).symm

variable {W S : Type} {Gate : W → Type}

/-- Compare all periods and continuations of each setup. The experiment
    supplies the initial history, before any period. Both the entry domain
    and its values are fixed there. References may vary with the declaration. -/
def RegisteredAtSetup (setup : W → S) (θ : W → I → V) (one : W → Prop)
    (ref : ∀ w, Gate w → Option I) (values : ∀ w, Gate w → V) : Prop :=
  FixedBy setup θ ∧ ∀ w, one w → Registered (θ w) (ref w) (values w)

/-- A later declaration can reuse an entry at a new address, never rebind it. -/
theorem RegisteredAtSetup.agree {setup : W → S} {θ : W → I → V} {one : W → Prop}
    {ref : ∀ w, Gate w → Option I} {values : ∀ w, Gate w → V}
    (ok : RegisteredAtSetup setup θ one ref values) {u v : W}
    (same : setup u = setup v) (hu : one u) (hv : one v)
    {g : Gate u} {h : Gate v} {i : I} (a : ref u g = some i) (b : ref v h = some i) :
    values u g = values v h :=
  (ok.2 u hu).agree (ok.1 same ▸ ok.2 v hv : Registered (θ u) (ref v) (values v)) a b

end Verity.Security

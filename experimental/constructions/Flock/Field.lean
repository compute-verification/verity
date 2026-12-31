module
public import verity.Layout
public import Base.Field

/- All phases of Flock use the low limb first, with each limb low bit first. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Flock
open Verity.Dataflow
open _root_.Flock (F128)

instance : Layout F128 :=
  Layout.via (fun a => (a.lo,a.hi)) (fun p => ⟨p.1,p.2⟩) (fun _ => rfl)

end Constructions.Flock

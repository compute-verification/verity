import verity.protocols.proof.SPOT

set_option autoImplicit false
namespace Verity.Properties
open Rounds

/-- Every base statement is an encoding of the indicated child. The
    base argument must still establish its correctness. -/
def Encodes {A R B : Type} (s : Verity.SPOT.SamplingDesign A R B) (w : A × R)
    (encode : A → (b : B) → Fin (s.children b) → Option Message) (statements : List Message) :=
  (s.selected w).map (fun i => encode w.1 i.1 i.2) = statements.map some

end Verity.Properties

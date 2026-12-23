import verity.protocols.proof.SPOT

set_option autoImplicit false
namespace Verity.Properties
open Rounds

/-- Every child gets its statement, in order and with repetitions.
    The base argument must still establish their local correctness. -/
def Encodes {A R B : Type} {n : B → Nat} (s : SPOT.SamplingDesign A R n) (w : A × R)
    (encode : (b : B) → Fin (n b) → Option Message) (statements : List Message) :=
  ∃ xs, s.stageTwo w.1 w.2 = some xs ∧
    xs.map (fun i => encode i.fst i.snd) = statements.map some

end Verity.Properties

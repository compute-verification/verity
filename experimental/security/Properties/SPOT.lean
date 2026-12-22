import verity.protocols.proof.SPOT

set_option autoImplicit false
namespace Verity.Properties
open Rounds

/-- In the open protocol, the parent supplies the first commitments at 0.
    The second challenge depends on the second commitments. The base
    argument gets both challenges and both commitments in transcript order. -/
def SPOT {I : Inputs} (p v : Party) (g : Rounds.Protocol I)
    (base : Nat → List Nat → List Nat → Rounds.Protocol I) :=
  (g.take 3).map (fun r => (r.party,r.dependencies)) =
    [(v,[0]), (p,[1]), (v,[2])] ∧ g.drop 3 = base 4 [1,3] [0,1,2,3]

end Verity.Properties

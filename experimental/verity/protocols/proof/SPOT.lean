import verity.protocols.Dataflow

namespace Rounds
variable {I : Inputs} {X : Type}

/-- The argument gets the next index, the prover's two samples and
    the verifier's four statement inputs. -/
def spot (p v : Party) (witness : I p X) (first second : I v Message × Nat)
    (commit : X → Message → Option Message)
    (base : Nat → List Nat → List Nat → Protocol I) : Protocol I :=
  [challenge v [0] first,
   reply p witness 1 commit,
   challenge v [2] second] ++ base 4 [1,3] [0,1,2,3]

end Rounds

import verity.protocols.Composition

namespace Rounds
variable {I : Inputs}

/-- Each child sees one common declaration at index zero. -/
def checks (v : Party) (declaration : Protocol I) (policy : Message → Bool)
    (proof : Protocol I) (accounting : List (Protocol I)) : Except String (Protocol I) := do
  let check := verdict (I := I) v [0] fun xs => xs.head?.any policy
  let children := [check] :: proof :: accounting
  unless children.all (fun child => (Protocol.outputs child).length == 1) do throw "expected one verdict per child"
  let body ← interleave children 1
  declaration.connect 1 body

/-- The verifier makes a single decision on the labelled checks. -/
def period (v : Party) (declaration : Protocol I) (policy : Message → Bool)
    (proof : Protocol I) (accounting : List (Protocol I)) : Except String (Protocol I) :=
  (checks v declaration policy proof accounting).bind (·.conjunction v)

end Rounds

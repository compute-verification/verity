module

public import security.Definitions.Protocols.Sampled
public import security.Proofs.Protocols.SPOT.Layout
public import constructions.Flock.Spot

/-! Two-stage SPOT over the chain as a design of `Sampled`: the two
    commitment messages, one block and one child of it, and the statement
    `selected` for that child under Flock's row commitment. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument
open Verity.Security Verity.Security.Sampled
variable {D : CircuitDescription Op} (L : PortLayout D)

/-- The protocol's design: the two commitment messages, one block and one
    child of it, and the statement `selected` for that child. -/
def design : Sampled.Design Unit ByteArray (Fin L.blocks) ByteArray (Fin L.children) L.design.Child
    (CircuitStatement D rowCommitment) where
  selected _ a r := L.design.selected (a,r)
  statement _ stageOne _ stageTwo _ j := selected L stageOne stageTwo j.1 j.2

/-- The stage-one commitments of a message, by block and index. -/
def first (stageOne : ByteArray) (j : Fin L.blocks) (q : Nat) : Bits 1024 := rowBits 1024 (entry stageOne (L.ones*j.val+q))

/-- The stage-two commitments sent after each first challenge. -/
def second (stageTwo : Fin L.blocks → ByteArray) (i : Fin L.blocks) (q : Nat) : Bits 1024 := rowBits 1024 (entry (stageTwo i) q)

end Verity.Flock.Argument

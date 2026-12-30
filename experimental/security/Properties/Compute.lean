module

public import verity.protocols.accounting.compute.Compute
public import security.Definitions.Protocols.SPOT
public import security.Definitions.Protocols.PoUW

@[expose] public section

set_option autoImplicit false
namespace Verity.Compute
variable {Pos R Block : Type}

/-- Compute harm counts lost positions. Several incorrect prerequisites
    of one position invalidate it only once. -/
def Batch.harmful (b : Batch Pos Block) (t : Target) (M : Block → Bool) :=
  (PoUW.credited b.positions b.needs M).length < t.minSurvivors

/-- The executable test certifies a particular design against this target. -/
def Sufficient [DecidableEq Pos] (s : SPOT.Table Pos R Block) (t : Target) : Prop :=
  sufficient s t = true → Security.Coverage s.design s.first s.second ((nominations s).harmful t) t.error

end Verity.Compute

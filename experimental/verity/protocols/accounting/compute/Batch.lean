module

/-! Positions and their prerequisites, independent of the sampling design. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Compute

structure Batch (Pos Block : Type) where
  positions : List Pos
  needs : Pos → List Block

/-- Keep each occurrence whose prerequisites all survive. A position
    with several excluded prerequisites is removed only once. -/
def Batch.survivors {Pos Block : Type} (b : Batch Pos Block) (excluded : Block → Bool) :=
  b.positions.filter fun i => (b.needs i).all fun j => !excluded j

-- Two failed prerequisites remove one position. Surviving repeats remain.
#guard (Batch.mk [0,1,2,1] (fun p => if p == 0 then [0,1] else [2])).survivors (· < 2) == [1,2,1]

end Verity.Compute

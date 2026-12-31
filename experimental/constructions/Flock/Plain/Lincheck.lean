module

public import constructions.Flock.Plain.Rounds

@[expose] public section

/- Both parties carry their own evaluation of the preceding phase. Only
   the verifier supplies the challenges and checks the terminal row. -/
set_option autoImplicit false
namespace Constructions.Flock.Plain
open Verity.Dataflow FlockTyped Party
open scoped Verity.Dataflow.Named
local infixr:25 " ⟶ " => Flow

variable {E : Type} {S : Constraints}
abbrev Values (E : Type) (S : Constraints) := Evaluations E E S
abbrev PointClaim (E : Type) (S : Constraints) := Claim E E S
abbrev Draws (E : Type) (S : Constraints) := E × E × (Fin (S.kLog - 6) → E) × E

instance [Layout E] : Layout (Values E S) :=
  Layout.via (fun v => (v.z,v.ρ,v.outer,v.a,v.b,v.c))
    (fun (z,r,o,a,b,c) => ⟨z,r,o,a,b,c⟩) (fun _ => rfl)
instance [Layout E] : Layout (PointClaim E S) :=
  Layout.via (fun v => (v.value,v.skip,v.point))
    (fun (a,s,p) => ⟨a,s,p⟩) (fun _ => rfl)

namespace Linear
variable [Zero E] [OfNat E 1] [Add E] [Mul E] (lagrange : E → Row E)

def prepare (S : Constraints) (x : Table S × Values E S × E × E) :
    Block E (S.kLog - 6) × Block E (S.kLog - 6) :=
  let (z, ev, α, β) := x
  let c := circuitTable lagrange S ev.z ev.ρ α β
  let w := witnessTable S ev.ρ z
  (restrict _ (entryOr 0 c), restrict _ w.fn)

def initial (x : Values E S × E × E) : E :=
  let (ev, α, β) := x
  ev.a * α + ev.b + β

def claim (x : Values E S × Row E × (Fin (S.kLog - 6) → E) × E) : PointClaim E S :=
  let (ev, row, r, last) := x
  ⟨dot row (skipWeights lagrange last), lagrange last, lincheckPoint S r ev.ρ⟩

/-- Cache both vectors before the ring switch reads their coordinates. -/
def storedClaim (x : Values E S × Row E × (Fin (S.kLog - 6) → E) × E) : PointClaim E S :=
  let c := claim lagrange x
  {c with skip := entry (Vector.ofFn c.skip), point := entry (Vector.ofFn c.point)}

@[csimp] theorem claim_stored : @claim = @storedClaim := by
  funext E S z add mul l x
  simp only [storedClaim, entry_ofFn]

def finish [DecidableEq E] (S : Constraints) (fold : RowFold E S)
    (x : Values E S × E × Row E × Draws E S) : PointClaim E S × Bool × E :=
  let (ev, a, row, α, β, r, last) := x
  let weights := fold ev.z ev.ρ α β r
  (claim lagrange (ev,row,r,last), decide (dot row (weights.toArray.getD · 0) = a), last)

end Linear

open Linear in
def lincheck [Zero E] [OfNat E 1] [Add E] [Mul E] [DecidableEq E] [Layout E]
    (lagrange : E → Row E) (S : Constraints) (fold : RowFold E S := foldedRow lagrange S) :
    (Table S × Values E S × Values E S × Draws E S) ⟶ (PointClaim E S × PointClaim E S × Bool) :=
  named "lincheck" <|
  program (table, pe, ve, α, β, challenges, last) do
    let (c, z) ← atParty prover (named "prepare" (compute (prepare lagrange S))) (table, pe, α, β)
    let a ← atParty verifier (compute (initial (E := E) (S := S))) (ve, α, β)
    let (row, received, finalClaim) ← rounds (E := E) (S.kLog - 6) (c, z, a, challenges)
    let (vc, ok, issued) ← atParty verifier (named "checkRow" (compute (finish lagrange S fold)))
      (ve, finalClaim, row, α, β, challenges, last)
    let pc ← atParty prover (compute (claim (S := S) lagrange)) (pe, row, received, issued)
    return (pc, vc, ok)

end Constructions.Flock.Plain

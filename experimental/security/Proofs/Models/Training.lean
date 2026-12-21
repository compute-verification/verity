import security.Definitions.Models.Training
import security.Proofs.Complexity
import security.Proofs.Finite
namespace Verity.Learning
variable {W Model U : Type}
/-- If the target costs more than the budget under the enforced constraint,
    a candidate satisfying that constraint cannot belong to 𝒞₋. The dataset
    population need not coincide with the verifier's random trials. -/
theorem lowerBound.excludes {datasets : List W} {quality : W → Model → Prop}
    {required budget floor : Nat} {produce : U → W → Model} {cost : U → Nat}
    {constraint : U → Prop}
    (estimate : lowerBound
      (fun u => learns datasets quality required (produce u))
      cost constraint floor) (gap : budget < floor)
    {u : U} (enforced : constraint u) :
    ¬prohibited datasets quality required (cost u ≤ budget) (produce u) :=
  fun h => Nat.not_le_of_gt gap (Nat.le_trans (estimate u h.2 enforced) h.1)

end Verity.Learning

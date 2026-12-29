module

public import security.Definitions.Models.Training
public import security.Proofs.Complexity
public import security.Proofs.Finite

@[expose] public section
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

/-- Extend a gate lower bound F on enforced tensor circuits to every
    enforced learner. Cross multiplication avoids rounding F / γ. -/
theorem Universality.lower_bound {task enforced tensor : U → Prop} {size : U → Nat}
    {a b F : Nat} (h : Universality task size enforced tensor a b)
    (bound : lowerBound task size (fun C => enforced C ∧ tensor C) F) :
    lowerBound task (fun C => a * size C) enforced (b * F) := by
  intro C pass allowed
  obtain ⟨D, hD, shape, success, cost⟩ := h.replace C allowed pass
  exact Nat.le_trans (Nat.mul_le_mul_left b (bound D success ⟨hD, shape⟩)) cost

end Verity.Learning

module

public import security.Proofs.Training.Cost

@[expose] public section

/- Apply the Core block decoder at the actual distinct import count of
   each block. This uses the local_cost_at specialization of local_cost.
   See calibration/learning/README.md for the naive matrix calculation and
   empirical tests. Here p/q prices distinct source bits. The word prices
   in that calculation use different units and require a packing argument. -/
set_option autoImplicit false
namespace Verity.Learning.Training
open CircuitDescription

variable {Op : Nat → Type} {Run T : Type} {n c p q r a b G : Nat}
    (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Run → Prop) (X : Run → T → Bool)
    (d : CircuitDescription Op) (x : Run → d.Trace) (blockOf : d.Gate → Fin n)
    {ports : d.Gate → Words d} {pass : Prop} {miss : Fin n → Nat}
    (reg : d.Gate → Bool) (name : d.Gate → T)
    (registered : ∀ w, E w → ∀ g, d.computed g = false → reg g = true → x w g = X w (name g))
    (ok : ∀ j, (d.blockGates blockOf j).length ≤ c ∧
      b * (d.chargedSources reg blockOf j).length ≤ a * (d.blockGates blockOf j).length)
    (hardness : Hardness eval E X d x ports c p q G pass) (success : pass)

include registered ok in
private theorem price {U S : Words d} (hard : Joint eval E X d x c p q U)
    (j : Fin n) (sub : S ⊆ U) (seen : ∀ g ∈ bits d S, Visible d blockOf j g) :
    p * (bits d S).length ≤ q * (d.chargedSources reg blockOf j).length :=
  local_bound eval E X d x blockOf j hard sub seen
    (fun _ read visible => local_cost_at eval E X d reg blockOf j x name registered
      (ok j).1 (Nat.le_refl _) read visible)

include registered ok hardness success

/-- What follows without any packing assumption. Success gives a hard set
    covering G gates. Count distinct source bits once per block where a
    selected word is visible in full. The price applies to that count. -/
theorem visible_cost :
    ∃ U : Words d, U ⊆ d.computedGates.flatMap ports ∧
      G ≤ (d.computedGates.filter (touches d ports U)).length ∧ Joint eval E X d x c p q U ∧
      ∀ S : Fin n → Words d, (∀ j, S j ⊆ U) →
        (∀ j, ∀ g ∈ bits d (S j), Visible d blockOf j g) →
        b * (p * ((List.finRange n).map fun j => (bits d (S j)).length).sum) ≤
          q * (a * d.computedGates.length) := by
  obtain ⟨U,valid,coverage,hard⟩ := hardness success
  refine ⟨U,valid,coverage,hard,?_⟩
  intro S sub seen
  have h := sum_rate (p := p) (q := q) (u := fun j => (bits d (S j)).length)
    (v := fun j => (d.chargedSources reg blockOf j).length)
    (fun j => price eval E X d x blockOf reg name registered ok hard j (sub j) (seen j))
  have step := Nat.mul_le_mul_left b h
  rw [Nat.mul_left_comm b q] at step
  exact Nat.le_trans step (Nat.mul_le_mul_left q
    (total_budget d blockOf (budget := fun j => (d.chargedSources reg blockOf j).length)
      (fun j => (ok j).2)))

/-- A passing declaration under an occupied-gate rate cap pays in actual
    gates. Cross-multiply β = p/q and the import rate α = a/b. -/
theorem occupied_cost
    (geometry : ∀ U, Joint eval E X d x c p q U → Packed d blockOf ports U r miss) :
    b * (p * G) ≤ b * (p * ((List.finRange n).map miss).sum) +
      r * q * (a * d.computedGates.length) := by
  obtain ⟨U,_,coverage,hard⟩ := hardness success
  exact policy_cost d blockOf reg coverage (geometry U hard)
    (fun j _ => price eval E X d x blockOf reg name registered ok hard j) (fun j => (ok j).2)

omit hardness success in
/-- Apply the bound to the same successful runs and the same circuit that
    delivers the model. The budget counts this description's computed gates.
    A bound on the declaration alone needs a transfer theorem to bound the actual circuit. -/
theorem excludes (runs : List Run) (quality : Run → (Fin d.outputCount → Bool) → Prop)
    (required budget : Nat)
    (family : ∀ w, E w ↔ quality w (d.evaluate eval (x w) ∘ d.output))
    (hard : Hardness eval E X d x ports c p q G
      (required ≤ hits runs E))
    (geometry : ∀ U, Joint eval E X d x c p q U → Packed d blockOf ports U r miss)
    (gap : b * (p * ((List.finRange n).map miss).sum) + r * q * (a * budget) < b * (p * G)) :
    ¬prohibited runs quality required (d.computedGates.length ≤ budget)
      (fun w => d.evaluate eval (x w) ∘ d.output) := by
  rintro ⟨cheap,pass⟩
  have count : required ≤ hits runs E := by
    rw [show E = (fun w => quality w (d.evaluate eval (x w) ∘ d.output)) from funext fun w => propext (family w)]
    exact pass
  have lb := occupied_cost eval E X d x blockOf reg name registered ok hard count geometry
  have grow := Nat.mul_le_mul_left (r * q) (Nat.mul_le_mul_left a cheap)
  omega

end Verity.Learning.Training

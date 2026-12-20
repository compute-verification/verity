import Training.Cost

/- Apply the Core block decoder at the actual distinct import count of
   each block. This uses the local_cost_at specialization of local_cost. -/
set_option autoImplicit false
namespace Verity.Learning.Training
open CircuitDescription PoUW

variable {Op : Nat → Type} {Run T : Type} {n c p q r a b G : Nat}
    (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Run → Prop) (X : Run → T → Bool)
    (d : CircuitDescription Op) (x : Run → d.Trace) (group : d.Gate → Fin n)
    {ports : d.Gate → Words d} {pass : Prop} {miss : Fin n → Nat}
    (reg : d.Gate → Bool) (name : d.Gate → T)
    (registered : ∀ w, E w → ∀ g, d.computed g = false → reg g = true → x w g = X w (name g))
    (ok : ∀ j, (d.groupGates group j).length ≤ c ∧
      b * (d.chargedSources reg group j).length ≤ a * (d.groupGates group j).length)
    (blue : Hardness eval E X d x ports c p q G pass) (success : pass)

include registered ok in
private theorem price {U S : Words d} (hard : Joint eval E X d x c p q U)
    (j : Fin n) (sub : S ⊆ U) (seen : ∀ g ∈ bits d S, Visible d group j g) :
    p * (bits d S).length ≤ q * (d.chargedSources reg group j).length :=
  local_bound eval E X d x group j hard sub seen
    (fun _ read visible => local_cost_at eval E X d reg group j x name registered
      (ok j).1 (Nat.le_refl _) read visible)

include registered ok blue success

/-- What follows without any packing assumption. Success gives a hard set
    covering G gates. Count distinct source bits once per block where a
    selected word is visible in full. The price applies to that count. -/
theorem visible_cost :
    ∃ U : Words d, U ⊆ (gates d).flatMap ports ∧
      G ≤ ((gates d).filter (touches d ports U)).length ∧ Joint eval E X d x c p q U ∧
      ∀ S : Fin n → Words d, (∀ j, S j ⊆ U) →
        (∀ j, ∀ g ∈ bits d (S j), Visible d group j g) →
        b * (p * ((List.finRange n).map fun j => (bits d (S j)).length).sum) ≤
          q * (a * (gates d).length) := by
  obtain ⟨U,valid,coverage,hard⟩ := blue success
  refine ⟨U,valid,coverage,hard,?_⟩
  intro S sub seen
  have h := sum_rate (p := p) (q := q) (u := fun j => (bits d (S j)).length)
    (v := fun j => (d.chargedSources reg group j).length)
    (fun j => price eval E X d x group reg name registered ok hard j (sub j) (seen j))
  have step := Nat.mul_le_mul_left b h
  rw [Nat.mul_left_comm b q] at step
  exact Nat.le_trans step (Nat.mul_le_mul_left q
    (total_budget d group (budget := fun j => (d.chargedSources reg group j).length)
      (fun j => (ok j).2)))

/-- A passing declaration under an occupied-gate rate cap pays in actual
    gates. Cross-multiply β = p/q and the import rate α = a/b. -/
theorem occupied_cost
    (geometry : ∀ U, Joint eval E X d x c p q U → Packed d group ports U r miss) :
    b * (p * G) ≤ b * (p * ((List.finRange n).map miss).sum) +
      r * q * (a * (gates d).length) := by
  obtain ⟨U,_,coverage,hard⟩ := blue success
  exact policy_cost d group reg coverage (geometry U hard)
    (fun j _ => price eval E X d x group reg name registered ok hard j) (fun j => (ok j).2)

end Verity.Learning.Training

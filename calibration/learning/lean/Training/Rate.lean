import Training.Cost

/- Apply the Core block decoder at the actual distinct import count of
   each block. This uses the local_cost_at specialization of local_cost. -/
set_option autoImplicit false
namespace Verity.Learning.Training
open CircuitDescription PoUW

/-- A passing declaration under an occupied-gate rate cap pays in actual
    gates. Cross-multiply β = p/q and the import rate α = a/b. -/
theorem occupied_cost {Op : Nat → Type} {Run T : Type} {n c p q r a b G : Nat}
    (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Run → Prop) (X : Run → T → Bool)
    (d : CircuitDescription Op) (x : Run → d.Trace) (group : d.Gate → Fin n)
    {ports : d.Gate → Words d} {pass : Prop} {miss : Fin n → Nat}
    (reg : d.Gate → Bool) (name : d.Gate → T)
    (registered : ∀ w, E w → ∀ g, d.computed g = false → reg g = true → x w g = X w (name g))
    (ok : ∀ j, (d.groupGates group j).length ≤ c ∧
      b * (d.chargedSources reg group j).length ≤ a * (d.groupGates group j).length)
    (blue : Hardness eval E X d x ports c p q G pass) (success : pass)
    (geometry : ∀ U, Joint eval E X d x c p q U → Packed d group ports U r miss) :
    b * (p * G) ≤ b * (p * ((List.finRange n).map miss).sum) +
      r * q * (a * (gates d).length) := by
  obtain ⟨U,_,coverage,hard⟩ := blue success
  refine policy_cost d group reg coverage (geometry U hard) ?_ (fun j => (ok j).2)
  exact fun j _ sub seen => local_bound eval E X d x group j hard sub seen
    (fun _ read visible => local_cost_at eval E X d reg group j x name registered
      (ok j).1 (Nat.le_refl _) read visible)

end Verity.Learning.Training

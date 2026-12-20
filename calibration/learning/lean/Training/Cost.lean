import Blocks
import Training.Bound

/- Conditional training cost, at one fixed reconstruction budget and zero error.
   Use the actual number of Boolean operations, including in partial blocks. -/
set_option autoImplicit false
namespace Verity.Learning.Training
open CircuitDescription PoUW

variable {Op : Nat → Type} {Run T : Type} {n : Nat}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Run → Prop) (X : Run → T → Bool)
  (d : CircuitDescription Op) (x : Run → d.Trace) (group : d.Gate → Fin n)

/-- E selects successful runs. X includes the prior and training data.
    A rate p/q is encoded by cross multiplication, with q positive. -/
def Joint (c p q : Nat) (U : Words d) : Prop :=
  ∀ S : Words d, S ⊆ U →
    p * (bits d S).length ≤
      q * K eval E X (fun w => d.evaluate eval (x w) ∘ (bits d S).get) c

/-- The task fixes pass and the successful family E. Only the one budget
    consumed by the application is needed from the joint hardness curve. -/
def Hardness (ports : d.Gate → Words d) (c p q G : Nat) (pass : Prop) : Prop :=
  pass → ∃ U : Words d, U ⊆ (gates d).flatMap ports ∧
    G ≤ ((gates d).filter (touches d ports U)).length ∧ Joint eval E X d x c p q U

abbrev Packed := Packing d group (Visible d group)

/-- A block decoder can read all of S at once. Reuse never multiplies K. -/
theorem local_bound {c p q k : Nat} {U S : Words d} (j : Fin n)
    (hard : Joint eval E X d x c p q U) (sub : S ⊆ U)
    (seen : ∀ g ∈ bits d S, Visible d group j g)
    (decoder : ∀ (m : Nat) (read : Fin m → d.Gate), (∀ i, Visible d group j (read i)) →
      Possible eval E X (fun w => d.evaluate eval (x w) ∘ read) c k) :
    p * (bits d S).length ≤ q * k :=
  Nat.le_trans (hard S sub) (Nat.mul_le_mul_left q ((K_le eval E).mpr
    (decoder _ _ fun i => seen _ (List.get_mem _ i))))

variable {ports : d.Gate → Words d} {pass : Prop} {c p q r G : Nat}
  {miss budget : Fin n → Nat}

/-- Sum over actual charged work. A different advice budget may apply to
    every block. No lower bound on occupancy or limit on fanout is implicit. -/
theorem cost
    (blue : Hardness eval E X d x ports c p q G pass)
    (success : pass)
    (geometry : ∀ U, Joint eval E X d x c p q U → Packed d group ports U r miss)
    (decodes : ∀ j (m : Nat) (read : Fin m → d.Gate), (∀ i, Visible d group j (read i)) →
      Possible eval E X (fun w => d.evaluate eval (x w) ∘ read) c (budget j)) :
    p * G ≤ p * ((List.finRange n).map miss).sum +
      r * q * ((List.finRange n).map budget).sum := by
  obtain ⟨U,_,coverage,hard⟩ := blue success
  exact sum_blocks d group coverage (geometry U hard)
    (fun j _ sub seen => local_bound eval E X d x group j hard sub seen (decodes j))

/-- Uniform Core policy. This bounds the number of blocks. It does not
    identify the product of the number of blocks and c with circuit size. -/
theorem blocks {k : Nat} (reg : d.Gate → Bool) (name : d.Gate → T)
    (registered : ∀ w, E w → ∀ g, d.computed g = false → reg g = true → x w g = X w (name g))
    (ok : d.policy reg group c k = true)
    (blue : Hardness eval E X d x ports c p q G pass) (success : pass)
    (geometry : ∀ U, Joint eval E X d x c p q U → Packed d group ports U r miss) :
    p * G ≤ p * ((List.finRange n).map miss).sum + r * q * (n * k) := by
  have total (js : List (Fin n)) : (js.map (fun _ => k)).sum = js.length * k := by
    induction js with
    | nil => simp
    | cons _ _ ih => simp [ih,Nat.add_mul,Nat.add_comm]
  have h := cost eval E X d x group (budget := fun _ => k) blue success geometry
    (fun j _ read seen => local_cost eval E X d reg group j x name registered ok read seen)
  simpa only [total,List.length_finRange] using h

end Verity.Learning.Training

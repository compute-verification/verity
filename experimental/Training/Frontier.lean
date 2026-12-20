import security.Composition
import Training.Task
import Training.Weights

/-! The empirical claim concerns all candidate learners in a fixed
    experiment. It carries no verifier, salts or declared circuit. -/
set_option autoImplicit false
namespace Verity.Learning
variable {U W : Type} {task shape : U → Prop} {size : U → Nat} {G : Nat}

theorem counterexample (a : U) (learns : task a) (cheap : size a < G)
    (structureOK : shape a) : ¬lowerBound task size shape G :=
  fun floor => Nat.not_le_of_gt cheap (floor a learns structureOK)

/-- Equivalent phrasing for a training experiment. A successful learner
    within budget B must violate the proposed structural constraint. -/
theorem below_iff {B : Nat} : lowerBound task size shape (B+1) ↔
    ∀ a, task a → size a ≤ B → ¬shape a := by
  constructor
  · exact fun floor a ok cheap fitsShape => Nat.not_le_of_gt (floor a ok fitsShape) cheap
  · intro necessary a ok eligible
    exact Nat.lt_of_not_ge fun cheap => necessary a ok cheap eligible

/-- A permitted alternative learner may cost extra. Reproducing an
    output licenses this step only if the task is preserved. -/
theorem lowerBound.transfer (floor : lowerBound task size shape G)
    {a b : U} {extra : Nat} (sameTask : task a → task b) (eligible : shape b)
    (cost : size b ≤ size a + extra) (ok : task a) : G ≤ size a + extra :=
  Nat.le_trans (floor b (sameTask ok) eligible) cost

/-- A learning task is a property of the fixed candidate, evaluated on
    its whole task family. Verdict randomness is a different population.
    The evidence must imply a family property, even on a single good run. -/
theorem lowerBound.sound (floor : lowerBound task size shape G)
    (a : U) {B δ : Nat} (gap : B < G)
    (runs : List W) (one evidence : W → Prop)
    (miss : hits runs (fun w => one w ∧ ¬evidence w) ≤ δ)
    (enforce : ∀ w, one w → evidence w → shape a) :
    hits runs (fun w => one w ∧ task a ∧ size a ≤ B) ≤ δ := by
  refine Nat.le_trans (hits.mono runs ?_) miss
  intro w h
  exact ⟨h.1,fun good => Nat.not_le_of_gt gap
    (Nat.le_trans (floor a h.2.1 (enforce w h.1 good)) h.2.2)⟩

/-- Rule out cheap successful training except on the original accounting
    exceptions. The structure of the empirical conjecture is fixed before
    any interaction. Its input family W is independent of the choice
    of verification trial V in the sense of quantifier order. -/
theorem weights_sound {Op : Nat → Type} {I V Check : Type} {p q t c k B : Nat}
    (eval : ∀ {a}, Op a → Bits a → Bool) (free : W → I → Bool)
    (code : U → CircuitDescription Op) (x : ∀ a, W → (code a).Trace)
    (macs : ∀ a, MACs (code a))
    (floor : lowerBound task (fun a => (PoUW.gates (code a)).length)
      (fun a => (macs a).phi3 eval free (fun w => (code a).evaluate eval (x a w)) p q (t*c) (t*k)) G)
    (a : U) (gap : B < G) (pos : 0 < p) (valid : p ≤ q)
    (runs : List V) (one : V → Prop) (checks : List Check)
    (claim : Check → V → Prop) (error : Check → Nat)
    (miss : ∀ i ∈ checks, hits runs (fun v => one v ∧ ¬claim i v) ≤ error i)
    (account : ∀ v, one v → (∀ i ∈ checks, claim i v) → ∃ r loss,
      (macs a).blockCover eval free (fun w => (code a).evaluate eval (x a w)) c k t r loss ∧
      r * (p * (macs a).total) ≤ q * ((macs a).total - loss)) :
    hits runs (fun v => one v ∧ task a ∧ (PoUW.gates (code a)).length ≤ B) ≤
      (checks.map error).sum := by
  let evidence := fun v => ∀ i ∈ checks, claim i v
  apply floor.sound a gap runs one evidence
  · exact Security.joint runs one checks claim error miss
  intro v yes ok
  obtain ⟨_,_,cover,share⟩ := account v yes ok
  exact (macs a).covered eval free _ cover pos valid share

end Verity.Learning

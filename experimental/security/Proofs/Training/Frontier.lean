import security.Definitions.Models.Enwik8
import security.Proofs.Composition
import security.Proofs.Training.Task
import security.Proofs.Training.Reconstruction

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

end Verity.Learning

namespace Verity.Learning.Enwik8.Study
open Training
variable {Op : Nat → Type} {A W I : Type} {n : Nat} (s : Study Op A W I n)

/-- The selected bits in the same actual trace used to grade the learner. -/
def values (a : A) (S : Words (s.code a)) (w : W) :=
  s.trace a w ∘ (bits (s.code a) S).get

/-- One cheap joint decoder contradicts hardness for this subset.
    Constants are already included in the supplied input bits. -/
theorem cheap_iff (a : A) (S : Words (s.code a)) :
    (∃ k, 2 * k < (bits (s.code a) S).length ∧
      (s.given ⟶[s.eval, (fun _ => True), budget, k] s.values a S)) ↔
    2 * Complexity.K s.eval (fun _ => True) s.given (s.values a S) budget <
      (bits (s.code a) S).length := by
  simp only [← Complexity.K_le]
  constructor
  · rintro ⟨k, small, costs⟩
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 2 costs) small
  · exact fun small => ⟨_, small, Nat.le_refl _⟩

/-- Exact negation. One passing learner suffices. Every collection big
    enough to witness the conjecture must admit a cheap subset. The subset
    and decoder may depend on the collection, but not on the input. -/
theorem red_iff : ¬s.conjecture ↔
    ∃ a, s.passes a ∧
      ∀ U : Words (s.code a), U ⊆ ((s.code a).computedGates).flatMap (s.ports a) →
        floor ≤ (((s.code a).computedGates).filter (touches (s.code a) (s.ports a) U)).length →
        ∃ S : Words (s.code a), S ⊆ U ∧ ∃ k,
          2 * k < (bits (s.code a) S).length ∧
          (s.given ⟶[s.eval, (fun _ => True), budget, k] s.values a S) := by
  classical
  simp only [conjecture, Hardness, Joint, Classical.not_forall, exists_prop,
    not_exists, not_and, Nat.not_le, Nat.one_mul, s.cheap_iff]
  rfl

end Verity.Learning.Enwik8.Study

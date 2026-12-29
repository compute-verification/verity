import security.Proofs.Complexity.Subtract

/-! One multiplication over F₂. Fix the two public operands and vary the
challenge over all four possibilities. The verifier checks the raw bit.
The same actual wire must supply the response throughout this family. -/
set_option autoImplicit false
namespace Verity.Example.TinyMul
open Complexity

abbrev Pair := Bool × Bool

def mul (x c : Pair) : Bool × Bool :=
  let (a, b) := x
  let (s, t) := c
  let v := (a ^^ s) && (b ^^ t)
  (v ^^ (a && t) ^^ (s && b) ^^ (s && t), v)

theorem correct : ∀ x c : Pair, (mul x c).1 = (x.1 && x.2) := by
  simp only [Prod.forall]
  decide

def target (x c : Pair) (_ : Unit) := (mul x c).2
def check (x c : Pair) (r : Bool) := r == target x c ()
def allChallenges (_ : Pair) : Prop := True

variable {G : Type} {x : Pair} {τ : Pair → G → Bool}

/-- The construction supplies the source and proves that it carries the
    target. A fixed message slot alone would not identify this wire. -/
theorem correspondence (wire : G) (passes : ∀ c, check x c (τ c wire) = true) :
    Matches allChallenges τ (target x) (fun _ => True) (· ∈ [()]) := by
  intro i _
  exact ⟨wire, trivial, fun c _ => eq_of_beq (passes c)⟩

/-- The available wires are 0, 1, s and t. The fixed operands are constants. -/
def inputs (c : Pair) : Bits 4 := #v[false, true, c.1, c.2].get

theorem novel : ∀ x : Pair, ¬∃ i, ∀ c, inputs c i = target x c () := by
  simp only [Prod.forall]
  decide

/-- Hardness uses only the correspondence, plus a model for reproducing τ.
    The saving is conditional on supplying the target for free. -/
theorem saving {Op : Nat → Type} {eval : ∀ {n}, Op n → Bits n → Bool} {g k : Nat}
    (located : Matches allChallenges τ (target x) (fun _ => True) (· ∈ [()]))
    (run : inputs ⟶[eval, allChallenges, g, k] τ) :
    ∃ u b, u ≤ g ∧ b ≤ k ∧ u + b + 1 ≤ g + k ∧
      joint inputs (target x) ⟶[eval, allChallenges, u, b] τ := by
  apply Complexity.subtract run [()] located
  · simp [DistinctOn]
  · rintro _ _ ⟨i, hi⟩
    exact novel x ⟨i, fun c => hi c trivial⟩

/-- The two arguments compose without an adapter. -/
example {Op : Nat → Type} {eval : ∀ {n}, Op n → Bits n → Bool} {g k : Nat}
    (wire : G) (passes : ∀ c, check x c (τ c wire) = true)
    (run : inputs ⟶[eval, allChallenges, g, k] τ) :
    ∃ u b, u ≤ g ∧ b ≤ k ∧ u + b + 1 ≤ g + k ∧
      joint inputs (target x) ⟶[eval, allChallenges, u, b] τ :=
  saving (correspondence wire passes) run

end Verity.Example.TinyMul

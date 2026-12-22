/-! Finite experiments. Counts keep all outcomes, including refusals. -/
set_option autoImplicit false
namespace Verity
variable {Run : Type}

open Classical in
/-- Number of outcomes on the original finite experiment. Repeated entries
    encode weights. No conditioning on a declaration or on a verdict. -/
noncomputable def hits (runs : List Run) (event : Run → Prop) :=
  runs.countP (fun w => decide (event w))

/-- The event holds on at most an ε share of the runs. Every finite
    experiment states its error bound this way. An empty list satisfies
    every bound, so a claim takes its runs from a `uniform` list. -/
def atMost (runs : List Run) (ε : Rat) (event : Run → Prop) : Prop :=
  (hits runs event : Rat) ≤ ε * runs.length

/-- There is a run, and every run appears exactly once, so a share of the
    runs is a uniform probability. -/
def uniform (runs : List Run) : Prop :=
  runs ≠ [] ∧ runs.Nodup ∧ ∀ r, r ∈ runs

end Verity

namespace Verity.Accounting
variable {W A : Type}
/-- At most n distinct observations across the specified runs. Counting
    alternatives handles timing, variable formats and shared inputs. -/
def possibilities (E : W → Prop) (f : W → A) (n : Nat) : Prop :=
  ∃ values : List A, values.length ≤ n ∧ ∀ w, E w → f w ∈ values

end Verity.Accounting

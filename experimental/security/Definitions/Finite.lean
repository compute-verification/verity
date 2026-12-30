module

/-! Finite experiments. Counts keep all outcomes, including refusals. -/

@[expose] public section
set_option autoImplicit false
namespace Verity
variable {Run : Type}

open Classical in
/-- Number of outcomes on the original finite experiment. Repeated entries
    encode weights. No conditioning on a declaration or on a verdict. -/
noncomputable def hits (runs : List Run) (event : Run → Prop) :=
  runs.countP (fun w => decide (event w))

/-- Independent finite draws with their given multiplicities. -/
def Transfer.pairs {X Y : Type} (xs : List X) (ys : List Y) := xs.flatMap fun x => ys.map (Prod.mk x)

end Verity

namespace Verity.Accounting
variable {W A : Type}
/-- At most n distinct observations across the specified runs. Counting
    alternatives handles timing, variable formats and shared inputs. -/
def possibilities (E : W → Prop) (f : W → A) (n : Nat) : Prop :=
  ∃ values : List A, values.length ≤ n ∧ ∀ w, E w → f w ∈ values

end Verity.Accounting
